"""Permutation-equivariant proposal scores. No card embeddings or rollout inputs."""
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
import r185_policy as legacy
from r186_data import OUT, REF, r, init, load, save, read, write, root, legal


def features(view,prior,ids,db):
    # Discard legacy context, raw argmax flag and candidate placement hints.
    z = legacy.inputs(view,prior,ids,ids[0],db)
    state = np.broadcast_to(prior["state"],(len(ids),len(prior["state"])))
    cats = np.eye(len(r.a.ACTION_CATEGORIES))[np.asarray(prior["categories"])[ids]]
    x = np.column_stack([state,cats,z["extra"],z["space"].reshape(len(ids),-1),*z["blocks"].values()])
    p = np.asarray(prior["probabilities"])[ids]
    rank = (p[:,None]>p).sum(0)
    aux = np.column_stack([p,np.log(p.clip(1e-12)),1/(rank+1)])
    assert np.isfinite(x).all() and np.isfinite(aux).all()
    return torch.tensor(np.column_stack([x,aux]),dtype=torch.float32)


class Proposal(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.register_buffer("mean",torch.zeros(n))
        self.register_buffer("scale",torch.ones(n))
        self.encode = nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.head = nn.Sequential(nn.Linear(144,48),nn.SiLU(),nn.Linear(48,1))

    def forward(self,x,mask):
        h = self.encode(((x[...,:len(self.mean)]-self.mean)/self.scale).clamp(-5,5))
        m = mask.unsqueeze(-1)
        avg = (h*m).sum(1,keepdim=True)/m.sum(1,keepdim=True)
        best = h.masked_fill(~m,-1e6).amax(1,keepdim=True)
        logits = self.head(torch.cat([h,h-avg,h-best],-1)).squeeze(-1)
        return logits.masked_fill(~mask,-1e6)


def example(i):
    z = root("train",i)
    ref = load(OUT/"train"/f"ref-{i}.pt")
    ids,v = ref["ids"],ref["values"]
    assert ref["valid"] and ids==legal(z["frame"]) and np.isfinite(v[0]).all()
    x = features(z["view"],z["prior"],ids,r._DB)
    q = np.nanmean(v,(0,2))
    # Estimate pair uncertainty from matched worlds only.
    d = v[:,:,None,:]-v[:,None,:,:]
    n = np.isfinite(d).sum((0,3))
    gap = np.nanmean(d,(0,3))
    se = np.nanstd(d,(0,3),ddof=1)/np.sqrt(n)
    weight = np.clip((gap-.005)/(.025+se*2),0,2)
    if len(v)>1:
        weight*=np.where((d.mean(3)>0).all(0),1.5,np.where(n>6,.25,1))
    stderr = np.nanstd(v-v[:,[ids.index(ref["v4"][0])],:],(0,2))/np.sqrt(np.isfinite(v).sum((0,2)))
    return x,torch.tensor(q-.5*stderr,dtype=torch.float32),torch.tensor(weight,dtype=torch.float32)


def loss(model,batch):
    x,q,w = zip(*batch)
    mask = pad_sequence([torch.ones(len(a),dtype=torch.bool) for a in x],True)
    scores = model(pad_sequence(x,True),mask)
    target = (pad_sequence(q,True,-1e5)/.035).softmax(1)
    width = mask.shape[1]
    weight = torch.stack([F.pad(a,(0,width-len(a),0,width-len(a))) for a in w])
    pairs = F.softplus(scores[:,None,:]-scores[:,:,None])*weight
    scale = weight.amax((1,2)).clamp(0,1)
    rank = -(target*scores.log_softmax(1)).sum(1)
    regret = ((target.amax(1,keepdim=True)-target)*scores.softmax(1)).sum(1)
    return ((rank+regret)*scale+pairs.sum((1,2))/weight.sum((1,2)).clamp_min(1)).mean()


def train(stage,n):
    init()
    t = time.monotonic()
    data = [example(i) for i in range(n)]
    all_x = torch.cat([x for x,_,_ in data])
    stats = dict(n=n,prepare_s=time.monotonic()-t)
    for name in "CD":
        t = time.monotonic()
        torch.manual_seed(186)
        x = all_x[:,:-3] if name=="C" else all_x
        net = Proposal(x.size(1))
        net.mean.copy_(x.mean(0))
        net.scale.copy_(x.std(0).clamp_min(.1))
        opt = torch.optim.AdamW(net.parameters(),lr=.002)
        history = []
        rng = np.random.default_rng(186)
        for epoch in range(16):
            order = rng.permutation(n)
            losses = []
            for start in range(0,n,32):
                obj = loss(net,[data[i] for i in order[start:start+32]])
                opt.zero_grad()
                obj.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
                opt.step()
                losses.append(obj.item())
            history.append(float(np.mean(losses)))
        path = OUT/f"{stage}-{name}.pt"
        save(path,net.state_dict())
        stats[name] = dict(params=sum(p.numel() for p in net.parameters()),seconds=time.monotonic()-t,
                           loss=history,sha=r.digest(path))
        print(name,stats[name],flush=True)
    write(OUT/f"{stage}-fit.json",stats)


models = {}


def prepare(stage):
    init()
    assert r.digest(REF/"ranker.pt")==read(REF/"ranker.json")["sha"]
    legacy.ranker = load(REF/"ranker.pt")
    for name in "CD":
        path = OUT/f"{stage}-{name}.pt"
        assert r.digest(path)==read(OUT/f"{stage}-fit.json")[name]["sha"]
        state = load(path)
        net = Proposal(len(state["mean"]))
        net.load_state_dict(state)
        models[name] = net.eval()


class Learned(legacy.V5):
    @torch.inference_mode()
    def _propose_candidates(self,frame,probs):
        base = r.WorldChecked._propose_candidates(self,frame,probs)
        self.width = len(base)
        if frame["t"]!="main_action" or not base:
            return base
        start = time.perf_counter_ns()
        sync = dict(frame["sync"],moves=self._moves_this_turn)
        if self._last_move_pair:
            sync["last"] = dict(zip(("from","to"),self._last_move_pair))
        ids = legal(dict(frame,sync=sync))
        assert set(base)<=set(ids)
        x = features(self.view,self.prior,ids,self.db)
        net = models[self.structure]
        scores = net(x[None],torch.ones(1,len(ids),dtype=torch.bool))[0]
        assert torch.isfinite(scores).all()
        self.ranking = dict(zip(ids,scores.tolist()))
        # An exact semantic tie remains interchangeable. No identity or index feature.
        keys = {j:x[i,:len(net.mean)].numpy().tobytes() for i,j in enumerate(ids)}
        order = sorted((j for j in ids if j!=base[0]),key=lambda j:(self.ranking[j],keys[j]),reverse=True)
        self.proposed = [base[0]]+order[:len(base)-1+int(self.name=="E")]
        self.extra_ms = (time.perf_counter_ns()-start)/1e6
        return self.proposed


def create(spec,p,name,structure):
    if name in ("A","B"):
        return legacy.create(spec,p,"A" if name=="A" else "C","C")
    return Learned(r._MODEL,r._DB,r._DECK_IDS[spec[p]],r._DECK_IDS[spec[3-p]],name,structure)
