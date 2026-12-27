"""Single shared value scorer with parent-preserving selective readout."""
import copy
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from r179_plan import OUT,BASE,read,write,r
from r179_cache import load
from r179_probe import with_blocks
import r178_probe as p

CFG = dict(seed=179,width=96,batch=128,epochs=8,lr=.001,methods=["A","B"],
    trigger_B="A dev global absorption below .20 or retention below .95",
    B="extra weight on reliable recommended vs original pairs and predicted standard error",
    select="maximize net + 0.6 absorbed, keep >=.95 per group and positive net; only development")


class Value(nn.Module):
    def __init__(self,dim,width=96):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim,width),nn.SiLU(),nn.Linear(width,48),nn.SiLU())
        self.head = nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,2))

    def forward(self,x,mask):
        h = self.fc(x)
        pool = (h*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
        y = self.head(torch.cat((h,pool[:,None].expand_as(h)),2))
        return y[:,:,0],F.softplus(y[:,:,1])


def features(z,method):
    # The input interface accepts no world values, rewards or chosen teacher actions.
    context = np.broadcast_to(z["context"],(len(z["base"]),len(z["context"])))
    extra = z["extra"]
    if method=="D":
        v = np.column_stack(list(z["blocks"].values()))
        extra = np.pad(v,((0,0),(0,extra.shape[1]-v.shape[1])))
    elif method=="B":
        extra = np.zeros_like(extra)
    return np.column_stack((context,z["base"],extra))


def inputs(rows,selected):
    xs = [torch.from_numpy(features(z,selected[z["kind"]])) for z in rows]
    x = nn.utils.rnn.pad_sequence(xs,batch_first=True)
    valid = torch.arange(x.shape[1])[None]<torch.tensor([len(z) for z in xs])[:,None]
    return x,valid


def labels(rows,size,hard):
    target = np.zeros((len(rows),size,size),np.float32)
    err,weights,keep = np.zeros_like(target),np.zeros_like(target),np.zeros_like(target)
    for i,z in enumerate(rows):
        v = z["values"]
        m = len(v)
        diff = v[:,None]-v[None,:]
        mu = diff.mean(2)
        se = diff.std(2,ddof=1)/np.sqrt(v.shape[1])
        target[i,:m,:m] = mu*10
        err[i,:m,:m] = se*10
        w = np.triu((abs(mu)+.015)/(abs(mu)+.015+se),1)
        raw = z["raw"]
        if raw>=0:
            w[raw] *= 2
            w[:,raw] *= 2
            if raw==z["choice"]:
                keep[i,raw,:m] = 1/(m-1)
                keep[i,raw,raw] = 0
            elif hard and z["high"]:
                j,k = sorted((raw,z["choice"]))
                w[j,k] *= 3
        weights[i,:m,:m] = w/(m*(m-1)/2)
    return [torch.from_numpy(x) for x in (target,err,weights,keep)]


def forward(net,x,mask,mu,sd,hard):
    q,s = net(((x-mu)/sd).clamp(-6,6),mask)
    return (q-.35*s if hard else q)/10


def cuts(rows,pred):
    diff,alt = p.alerts(rows,pred)
    raw = np.array([z["raw"] for z in rows])
    target = np.array([z["choice"] for z in rows])
    high = np.array([z["high"] for z in rows])
    agree = raw==target
    best = dict(cut=1e6,score=0.,gain=0,lost=0,absorbed=0)
    for t in np.unique(diff[diff>0]):
        fire = diff>=t
        correct = fire & (target==alt)
        lost = int((fire & agree).sum())
        gain = int((correct & ~agree).sum())
        absorbed = int((correct & high).sum())
        score = gain-lost+.6*absorbed
        if (gain>lost and lost<=.05*agree.sum() and (score,-lost)>(best["score"],-best["lost"])):
            best = dict(cut=float(t),score=score,gain=gain,lost=lost,absorbed=absorbed)
    return best


def fit(tag,selected,train,dev):
    hard = tag=="B"
    torch.manual_seed(179)
    rows = [z for z in train if z["kind"] in selected]
    x,m = inputs(rows,selected)
    mu,sd = x[m].mean(0),x[m].std(0).clamp_min(.05)
    x = ((x-mu)/sd).clamp(-6,6)
    targets = labels(rows,x.shape[1],hard)
    model = Value(x.shape[-1])
    opt = torch.optim.AdamW(model.parameters(),lr=CFG["lr"])
    val = {k:[z for z in dev if z["kind"]==k] for k in selected}
    vx = {k:inputs(v,selected) for k,v in val.items()}
    log = []
    best = None
    for epoch in range(CFG["epochs"]):
        batches = torch.randperm(len(x)).split(CFG["batch"])
        for step,ix in enumerate(batches,1):
            y,se,w,keep = [item[ix] for item in targets]
            opt.zero_grad(set_to_none=True)
            q,u = model(x[ix],m[ix])
            delta = q[:,:,None]-q[:,None,:]
            loss = F.huber_loss(delta,y,delta=.5,reduction="none")
            loss += .12*F.softplus(-y.sign()*delta)*y.abs().clamp(max=1)
            if hard:
                unc = (u[:,:,None]+u[:,None,:])*.5
                loss += .2*F.smooth_l1_loss(unc,se,reduction="none")
            obj = (loss*w+.18*keep*F.relu(.1-delta)).sum()/len(ix)
            obj.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step!=len(batches) and (epoch or step not in (1,len(batches)//4,len(batches)//2)):
                continue
            with torch.inference_mode():
                by = {}
                for k,chunk in val.items():
                    v = forward(model,*vx[k],mu,sd,hard).numpy()
                    by[k] = cuts(chunk,[z[:len(row["ids"])] for z,row in zip(v,chunk)])
            record = dict(epoch=epoch+1,step=step,groups=by,
                **{s:sum(v[s] for v in by.values()) for s in ("score","gain","lost","absorbed")})
            log.append(record)
            if best is None or record["score"]>best["record"]["score"]:
                best = dict(record=record,tag=tag,selected=selected,mu=mu,sd=sd,
                    weights=copy.deepcopy(model.state_dict()),parent=r.digest(BASE))
            if epoch==0:
                with (OUT/f"{tag}_early_{step}.pt").open("xb") as f:
                    torch.save(dict(weights=model.state_dict(),record=record,mu=mu,sd=sd,tag=tag,selected=selected),f)
    with (OUT/f"{tag}_best.pt").open("xb") as f:
        torch.save(best,f)
    print(tag,best["record"],flush=True)
    return best,log


class Policy:
    def __init__(self,path):
        self.ck = torch.load(path,weights_only=False)
        assert self.ck["parent"]==r.digest(BASE)
        self.model = Value(len(self.ck["mu"]))
        self.model.load_state_dict(self.ck["weights"])
        self.model.eval().requires_grad_(False)

    @torch.inference_mode()
    def decide(self,z):
        k = z["kind"]
        raw = z["raw"]
        if k not in self.ck["selected"] or raw<0:
            return raw,None
        x = torch.from_numpy(features(z,self.ck["selected"][k]))[None]
        mask = torch.ones(x.shape[:2],dtype=torch.bool)
        q = forward(self.model,x,mask,self.ck["mu"],self.ck["sd"],self.ck["tag"]=="B")[0].numpy()
        diff,alt = p.alerts([z],[q])
        cut = self.ck["record"]["groups"][k]["cut"]
        return (int(alt[0]) if diff[0]>=cut else raw),q


def main():
    start = time.monotonic()
    g = read(OUT/"g1-report.json")
    assert g["upper"]>=.20 and g["selected"]
    write(OUT/"training-plan.json",CFG)
    train,dev = load("train"),load("dev")
    high = sum(z["high"] for z in dev)
    agree = sum(z["choice"]==z["raw"] for z in dev)
    best,history = fit("A",g["selected"],train,dev)
    logs = {"A":history}
    if best["record"]["absorbed"]<.2*high or best["record"]["lost"]>.05*agree:
        other,logs["B"] = fit("B",g["selected"],train,dev)
        if other["record"]["score"]>best["record"]["score"]:
            best = other
    path = OUT/"candidate.pt"
    with path.open("xb") as f:
        torch.save(best,f)
    candidate = Policy(path)
    assert all(torch.equal(v,candidate.model.state_dict()[k]) for k,v in best["weights"].items())
    write(OUT/"candidate.json",dict(tag=best["tag"],sha=r.digest(path),parent=r.digest(BASE),
        params=sum(v.numel() for v in candidate.model.parameters()),dev_high=high,dev_agree=agree,
        history=logs,seconds=time.monotonic()-start,selected=best["selected"],record=best["record"]))


if __name__=="__main__":
    main()
