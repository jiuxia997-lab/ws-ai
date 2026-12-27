"""Two-level relative value probe and disjoint three-outcome calibration."""
from collections import Counter
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GROUPS = ("main_action","clock","climax_play","attack_mode")
FIELDS = ("kind","context","base","extra","blocks","raw","valid")


def public(z):
    return {k:z[k] for k in FIELDS}


def matrix(z):
    base = z["base"]
    b = z["blocks"]
    p,r,s,h = (b[k] for k in ("position","resources","support","replacement"))
    # Joint opportunity costs from the visible before/payment/after snapshots.
    ready, margin, usable = p[:,34],p[:,43],r[:,32]
    joint = np.stack([ready*r[:,15],ready*usable,ready*p[:,22],margin*p[:,19],
        p[:,30]*s[:,9],p[:,31]*s[:,9],s[:,9]*p[:,23],h[:,13]*h[:,4],
        h[:,2]*h[:,9],h[:,13]*ready,r[:,42]*usable,r[:,46]*ready,
        r[:,53]*r[:,18],r[:,52]*r[:,19],r[:,57]*r[:,18],r[:,58]*r[:,15],
        p[:,47]*r[:,18],p[:,47]*p[:,24],s[:,-1]*r[:,15]],1)
    return np.column_stack((np.broadcast_to(z["context"],(len(base),len(z["context"]))),
        base,z["extra"],p,r,s,h,joint)).astype(np.float32)


def batch(rows):
    pad = lambda seq: nn.utils.rnn.pad_sequence([torch.as_tensor(x) for x in seq],batch_first=True)
    x = pad([matrix(z) for z in rows])
    cat = pad([z["base"][:,-24:-3] for z in rows])
    valid = pad([z["valid"] for z in rows]).bool()
    same = cat@cat.transpose(1,2)*valid[:,None]
    return x,valid,same/same.sum(2,keepdim=True).clamp_min(1)


class Hierarchy(nn.Module):
    def __init__(self,dim,width):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(dim,width),nn.SiLU())
        self.group = nn.Sequential(nn.Linear(width*2,24),nn.SiLU(),nn.Linear(24,1))
        self.local = nn.Sequential(nn.Linear(width*2,24),nn.SiLU(),nn.Linear(24,2))

    def forward(self,x,valid,pool):
        h = self.enc(x)
        menu = (valid.float()/valid.sum(1,keepdim=True).clamp_min(1))[:,None]@h
        g = pool@h
        c = self.group(torch.cat([g,menu.expand_as(g)],2)).squeeze(2)
        y = self.local(torch.cat([h,g],2))
        return c,(y-pool@y)[:,:,0],F.softplus(y[:,:,1])


def fit(train,dev,width=32,epochs=5,balanced=False):
    torch.manual_seed(180)
    x,v,p = batch(train)
    mu,sd = x[v].mean(0),x[v].std(0).clamp_min(.05)
    net = Hierarchy(len(mu),width)
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    counts = Counter(z["seed"] for z in train)
    def data(rows,x,v,p):
        y = nn.utils.rnn.pad_sequence([torch.tensor(z["values"],dtype=torch.float32)*10 for z in rows],batch_first=True)
        d = y[:,:,None]-y[:,None]
        err = d.std(3)/np.sqrt(6)
        diff = d.mean(3)
        w = v[:,:,None]*v[:,None]*(~torch.eye(v.shape[1],dtype=torch.bool))
        w = w/w.sum((1,2),keepdim=True).clamp_min(1)
        if balanced and rows is train:
            w *= torch.tensor([len(rows)/len(counts)/counts[z["seed"]] for z in rows])[:,None,None]
        return ((x-mu)/sd).clamp(-6,6),v,p,diff,err,w*(diff.abs()+.15)/(diff.abs()+.15+err)
    tr,va = data(train,x,v,p),data(dev,*batch(dev))
    def loss(data,idx):
        x,v,p,d,e,w = (a[idx] for a in data)
        c,l,u = net(x,v,p)
        pair = lambda a:a[:,:,None]-a[:,None]
        # Group supervision is only the mean difference of observed options.
        dc = p@d@p.transpose(1,2)
        reg = lambda a,b:F.smooth_l1_loss(a,b,reduction="none",beta=.3)
        return ((reg(pair(c+l),d)+.5*reg(pair(c),dc)+
            .25*reg(u[:,:,None]+u[:,None],e)+.5*reg(pair(l),d)*(p>0))*w).sum()/len(idx)
    log,best = [],float("inf")
    for epoch in range(epochs):
        for idx in torch.randperm(len(train)).split(128):
            opt.zero_grad()
            loss(tr,idx).backward()
            opt.step()
        with torch.no_grad():
            val = float(loss(va,torch.arange(len(dev))))
        log.append(val)
        if val<best:
            best,weights,checkpoint = val,deepcopy(net.state_dict()),epoch
        elif epoch-checkpoint>=2:
            break
    net.load_state_dict(weights)
    return dict(net=net.eval().requires_grad_(False),mu=mu,sd=sd,loss=log,epoch=checkpoint)


@torch.no_grad()
def predict(model,rows):
    x,v,p = batch([public(z) for z in rows])
    out = model["net"](((x-model["mu"])/model["sd"]).clamp(-6,6),v,p)
    return [a[:len(z["base"])] for a,z in zip(torch.stack(out,2).numpy(),rows)]


def alternatives(z,out):
    i = z["raw"]
    if i<0 or not z["valid"][i]:
        return
    c,l,u = out.T
    q = c+l
    base = z["base"]
    cat = base[:,-24:-3]
    for j in range(len(q)):
        if i==j or not z["valid"][j] or base[j,-3]>=base[i,-3]:
            continue
        cross = bool((cat[i]!=cat[j]).any())
        dc,dq,se = c[j]-c[i],q[j]-q[i],u[i]+u[j]
        margin = q[j]-max(q[k] for k in range(len(q)) if k!=j and z["valid"][k])
        f = np.r_[dq,se,dc,l[j]-l[i],margin,abs(margin),cross,base[i,-3],base[j,-3],
                  base[j,-2]-base[i,-2],z["context"][-5],cat[i],cat[j],dq*cross,se*cross]
        yield j,cross,f,dq-.35*se if not cross or dc>0 else -np.inf


def calibrate(rows,outs):
    data = [(f,0 if j==z["choice"] else 1 if z["raw"]==z["choice"] else 2)
            for z,o in zip(rows,outs) for j,_,f,_ in alternatives(z,o)]
    x = torch.tensor(np.stack([a for a,b in data]),dtype=torch.float32)
    y = torch.tensor([b for a,b in data])
    mu,sd = x.mean(0),x.std(0).clamp_min(.1)
    w = torch.zeros(x.shape[1],3,requires_grad=True)
    bias = torch.zeros(3,requires_grad=True)
    opt = torch.optim.LBFGS([w,bias],max_iter=50,line_search_fn="strong_wolfe")
    def step():
        opt.zero_grad()
        loss = F.cross_entropy((x-mu)/sd@w+bias,y)+.005*w.square().sum()
        loss.backward()
        return loss
    opt.step(step)
    return [v.detach().numpy() for v in (mu,sd,w,bias)]


def scores(z,out,cal):
    for j,cross,f,adv in alternatives(z,out):
        mu,sd,w,b = cal
        logits = (f-mu)/sd@w+b
        prob = np.exp(logits-logits.max())
        prob /= prob.sum()
        yield j,cross,float(adv),float(prob[0]-prob[1]) if adv>0 else -np.inf,prob,f


def choose(options,raw,cuts,method):
    ix = 2 if method=="C" else 3
    good = [(o[ix],o[0]) for o in options if o[ix]>cuts[int(o[1])]]
    good.sort(reverse=True)
    return good[0][1] if good and (len(good)==1 or good[0][0]>good[1][0]+1e-7) else raw
