"""Shared antisymmetric advantage and symmetric uncertainty, no identity or rollout inputs."""
from itertools import combinations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from r180_model import matrix,public

WEIGHTS = {"tie":.25,"weak":.35,"uncertain":.5,"stable":1.}


def grade(delta):
    gap = delta.mean()
    if gap==0:
        return "tie"
    if abs(gap)<=.01:
        return "weak"
    se = delta.std(ddof=1)/np.sqrt(6)
    if abs(gap)<=2*se or (np.sign(gap)*(delta.sum()-delta)<=0).any():
        return "uncertain"
    return "stable"


def features(z):
    # Public R180 resources and relations plus R181 before/after interactions.
    s = z["space"]
    post = s[:,:,35:70]
    pressure = post[:,:,10]*(post[:,:,18]+post[:,:,17])
    support = post[:,:,21:35:3].sum(-1)
    r = z["blocks"]["resources"]
    opportunity = np.column_stack((pressure,support,pressure*support,
        pressure.sum(1)*r[:,18],r[:,42]*r[:,32],r[:,15]*r[:,18]))
    return np.column_stack((matrix(public(z)),opportunity)),s


class Advantage(nn.Module):
    def __init__(self,dim,channels):
        super().__init__()
        self.slot = nn.Sequential(nn.Linear(channels,8),nn.SiLU())
        self.encode = nn.Sequential(nn.Linear(dim+40,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.compare = nn.Sequential(nn.Linear(96,32),nn.SiLU(),nn.Linear(32,2))

    def forward(self,x,s):
        h = self.encode(torch.cat((x,self.slot(s).flatten(2)),2))
        a,b = torch.broadcast_tensors(h[:,:,None],h[:,None])
        y = self.compare(torch.cat((a,b,a-b),-1))
        q,u = y.unbind(-1)
        return (q-q.mT)/2,F.softplus((u+u.mT)/2)


def batch(rows,scale=None):
    pad = lambda arrays:nn.utils.rnn.pad_sequence([torch.as_tensor(a,dtype=torch.float32)
        for a in arrays],batch_first=True)
    xs,ss = zip(*(features(z) for z in rows))
    if scale is None:
        t = torch.from_numpy(np.concatenate([x[np.asarray(z["valid"],bool)] for x,z in zip(xs,rows)]))
        scale = t.mean(0),t.std(0).clamp_min(.05)
    return ((pad(xs)-scale[0])/scale[1]).clamp(-6,6),pad(ss),scale


def labels(rows,width):
    d,e,w = np.zeros((3,len(rows),width,width),np.float32)
    for k,z in enumerate(rows):
        pairs = list(combinations(np.flatnonzero(z["valid"]),2))
        for i,j in pairs:
            delta = z["values"][i]-z["values"][j]
            d[k,i,j] = delta.mean()*10
            e[k,i,j] = delta.std(ddof=1)*10/np.sqrt(6)
            w[k,i,j] = WEIGHTS[grade(delta)]/len(pairs)
    return tuple(map(torch.from_numpy,(d,e,w)))


def fit(train,dev):
    torch.manual_seed(183)
    x,s,scale = batch(train)
    u,v,_ = batch(dev,scale)
    tr = x,s,*labels(train,x.shape[1])
    va = u,v,*labels(dev,u.shape[1])
    net = Advantage(x.shape[-1],s.shape[-1])
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    def loss(data,idx):
        x,s,d,e,w = (a[idx] for a in data)
        q,se = net(x,s)
        value = F.smooth_l1_loss(q,d,reduction="none",beta=.25)
        err = F.smooth_l1_loss(se,e,reduction="none",beta=.15)
        direction = F.binary_cross_entropy_with_logits(q/.25,torch.sigmoid(d/.25),reduction="none")
        return ((value+.25*err+.12*direction)*w).sum()/len(idx)
    history = []
    for _ in range(6):
        for idx in torch.randperm(len(train)).split(128):
            opt.zero_grad()
            loss(tr,idx).backward()
            opt.step()
        with torch.no_grad():
            history.append(float(loss(va,torch.arange(len(dev)))))
        if history[-1]==min(history):
            best = {k:v.detach().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(best)
    return net.eval(),scale,history


@torch.inference_mode()
def predict(model,rows):
    net,scale,_ = model
    x,s,_ = batch(rows,scale)
    q,err = net(x,s)
    return (q/10).numpy(),(err/10).numpy()


def decide(raw,valid,prior,q,err):
    if raw<0 or not valid[raw]:
        return raw
    # Existing LiveSearch margin and R180 uncertainty penalty, no cutoff search.
    scores = [(q[j,raw]-.35*err[j,raw],j) for j,ok in enumerate(valid)
              if ok and j!=raw and prior[j]<prior[raw]]
    scores.sort(reverse=True)
    if not scores or scores[0][0]<.015 or (len(scores)>1 and scores[0][0]-scores[1][0]<=1e-7):
        return raw
    return scores[0][1]
