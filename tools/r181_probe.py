"""Main-only G1. All ablations use the same split, optimizer and shuffle."""
from copy import deepcopy
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from r181_cache import OUT,LAST,PREV,PLAN,read,write,verify,r
from r180_model import Hierarchy,batch,alternatives,public,choose
from r180_screen import record,report,count,tune,Policy
from r180_candidate import Candidate


class StageNet(nn.Module):
    def __init__(self,dim,channels,vocab,method):
        super().__init__()
        self.method = method
        self.drop = .30 if method=="B" else 0.
        self.node = nn.Sequential(nn.Linear(channels,12),nn.SiLU())
        self.edge = nn.Sequential(nn.Linear(24,12),nn.SiLU())
        adj = torch.tensor([[0,1,0,1,0],[1,0,1,1,1],[0,1,0,0,1],
                            [1,1,0,0,1],[0,1,1,1,0]],dtype=torch.float32)
        self.register_buffer("adj",adj/adj.sum(1,keepdim=True))
        self.card = nn.Embedding(vocab+2,8,padding_idx=0)
        self.head = Hierarchy(dim+68,PLAN["width"])

    def masked(self,ids):
        # 0 = no card; 1 = unknown or deliberately masked. No scaling.
        if self.training and self.drop:
            ids = ids.masked_fill((ids>1)&(torch.rand_like(ids,dtype=torch.float32)<self.drop),1)
        return ids

    def forward(self,x,v,p,space,ids):
        h = self.node(space)
        graph = self.edge(torch.cat((h,self.adj@h),-1)).flatten(2)
        identity = self.card(self.masked(ids))
        if self.method=="static":
            graph = torch.zeros_like(graph)
        if self.method not in ("A","B"):
            identity = torch.zeros_like(identity)
        return self.head(torch.cat((x,graph,identity),2),v,p)


def encode(cids,vocab):
    return torch.tensor([vocab.get(c,1) if c else 0 for c in cids])


def inputs(rows,vocab):
    x,v,p = batch([public(z) for z in rows])
    pad = lambda xs: nn.utils.rnn.pad_sequence(xs,batch_first=True)
    return x,v,p,pad([torch.from_numpy(z["space"]) for z in rows]),pad([encode(z["cids"],vocab) for z in rows])


def dataset(rows,vocab,scale=None):
    x,v,p,s,i = inputs(rows,vocab)
    if scale is None:
        scale = (x[v].mean(0),x[v].std(0).clamp_min(.05))
    args = (((x-scale[0])/scale[1]).clamp(-6,6),v,p,s,i)
    y = nn.utils.rnn.pad_sequence([torch.as_tensor(z["values"],dtype=torch.float32)*10 for z in rows],batch_first=True)
    delta = y[:,:,None]-y[:,None]
    d,e = delta.mean(3),delta.std(3)/np.sqrt(6)
    w = v[:,:,None]*v[:,None]*(~torch.eye(v.shape[1],dtype=torch.bool))
    w = w/w.sum((1,2),keepdim=True).clamp_min(1)
    return args,(d,e,w*(d.abs()+.15)/(d.abs()+.15+e)),scale


def loss(net,data,idx):
    args,labels,_ = data
    x,v,p,s,i = [a[idx] for a in args]
    d,e,w = [a[idx] for a in labels]
    c,l,u = net(x,v,p,s,i)
    pair = lambda a:a[:,:,None]-a[:,None]
    reg = lambda a,b:F.smooth_l1_loss(a,b,reduction="none",beta=.3)
    return ((reg(pair(c+l),d)+.5*reg(pair(c),p@d@p.transpose(1,2))+
        .25*reg(u[:,:,None]+u[:,None],e)+.5*reg(pair(l),d)*(p>0))*w).sum()/len(idx)


def fit(method,tr,dev,vocab):
    torch.manual_seed(PLAN["seed"])
    x,_,_,s,_ = tr[0]
    net = StageNet(x.shape[-1],s.shape[-1],len(vocab),method)
    shuffle = torch.Generator().manual_seed(181)
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    best,history = float("inf"),[]
    for _ in range(PLAN["epochs"]):
        net.train()
        for idx in torch.randperm(len(x),generator=shuffle).split(128):
            opt.zero_grad()
            loss(net,tr,idx).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val = float(loss(net,dev,torch.arange(len(dev[0][0]))))
        history.append(val)
        if val<best:
            best,state = val,deepcopy(net.state_dict())
    net.load_state_dict(state)
    return net.eval(),history


@torch.inference_mode()
def options(net,args,rows):
    output = torch.stack(net(*args),2).numpy()
    return [[(j,c,float(a)) for j,c,_,a in alternatives(public(z),o[:len(z["ids"])])]
            for z,o in zip(rows,output)]


def records(net,data,rows,cuts):
    return [record(z,choose(o,z["raw"],cuts,"C")) for z,o in zip(rows,options(net,data[0],rows))]


def describe(rows,seq,vocab):
    pos,unknown = [],[]
    for z,a in zip(rows,seq,strict=True):
        i,j,k = a["indices"]
        src,dst = (json.loads(z["keys"][h]) for h in (i,k))
        if i!=k and src["kind"]==dst["kind"]=="play_char" and src["instance"]==dst["instance"]:
            pos.append(a)
        if any(c and c not in vocab for c in z["cids"]):
            unknown.append(a)
    res = report(seq)
    res.update(opportunities=len(pos),fixed=sum(a["out"]=="gain" for a in pos),
               position_net=res["subsets"].get("position",{}).get("net",0),unknown=count(unknown))
    return res


def experiment(parts,hold=()):
    def excluded(z):
        return bool(set(hold).intersection(z["decks"]))
    train,dev = [[z for z in parts[k] if not excluded(z)] for k in ("train","dev")]
    vocab = {c:i+2 for i,c in enumerate(sorted({c for z in train for c in z["cids"] if c}))}
    tr = dataset(train,vocab)
    va = dataset(dev,vocab,tr[2])
    tests = {"g1":[z for z in parts["g1"] if not hold or excluded(z)]}
    if not hold:
        tests["historical"] = parts["g2"]
    data = {k:dataset(v,vocab,tr[2]) for k,v in tests.items()}
    out = {}
    for m in PLAN["methods"]:
        net,hist = fit(m,tr,va,vocab)
        cuts = tune(dev,options(net,va[0],dev),"main_action","C")
        entry = out[m] = dict(cuts=cuts,loss=hist,vocab=len(vocab))
        for key,rows in tests.items():
            seq = records(net,data[key],rows,cuts)
            if hold:
                entry["control"] = count([a for a in seq if a["deck"] in hold])
                entry["facing"] = count([a for z,a in zip(rows,seq) if
                    sum(x in hold for x in z["decks"])>int(z["deck"] in hold)])
                entry["unknown"] = describe(rows,seq,vocab)["unknown"]
            else:
                entry[key] = describe(rows,seq,vocab)
        print(hold,m,cuts,entry["control" if hold else "g1"]["net"],flush=True)
    if not hold:
        for name,policy in (("R179",Policy(PREV/"candidate.pt")),("R180",Candidate())):
            out[name] = {k:describe(rows,[record(z,policy.decide(public(z))[0]) for z in rows],vocab)
                         for k,rows in tests.items()}
    return out


def run():
    torch.set_num_threads(1)
    plan = read(OUT/"plan.json")
    assert plan["config"]==PLAN and plan["parent"]==r.digest(r.CHAMP_CKPT)
    parts = {k:torch.load(OUT/f"{k}.pt",weights_only=False) for k in plan["parts"]}
    full = experiment(parts)
    assert full["R180"]["historical"]["opportunities"]==77
    folds = [experiment(parts,hold) for hold in PLAN["folds"]]
    for m in PLAN["methods"]:
        a = full[m]["g1"]
        a["positive_folds"] = sum(f[m]["control"]["net"]>0 for f in folds)
        a["passed"] = (a["games"]>=12 and a["agree"]>=50 and a["high"]>=10 and a["changes"]>=4
            and a["keep"]>=.95 and a["net"]>0 and a["unsupported"]<=.05 and a["positive_folds"]>=2
            and a["net"]>=max(full[k]["g1"]["net"] for k in ("static","R180")) and a["position_net"]>0)
    write(OUT/"summary.json",dict(plan=plan,main=full,folds=folds,protected=verify()["protected"]))


if __name__=="__main__":
    run()
