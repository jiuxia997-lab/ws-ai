"""Conditional same-instance position probe. Only public features enter the ranker."""
from collections import defaultdict
from itertools import combinations
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def groups(actions,valid):
    by_card = defaultdict(list)
    for j,(a,ok) in enumerate(zip(actions,valid,strict=True)):
        if ok and a["kind"]=="play_char" and a.get("instance") is not None:
            by_card[a["instance"]].append(j)
    for ids in by_card.values():
        if len(ids)>1:
            assert len(set(actions[j]["slot"] for j in ids))==len(ids)
            yield ids


def actions(z):
    return [json.loads(z["keys"][i]) for i in z["ids"]]


def features(space,base,blocks):
    # Shared slot attributes, actual placement lane, flanking support and pressures.
    marks = space[:,:,-2]
    placed = (space[:,:,:105]*marks[:,:,None]).sum(1)
    board = space[:,:,35:70]
    ready = board[:,:,10]
    direct = board[:,:,18]
    advantage = board[:,:,17]
    support = board[:,:,21:35:3].sum(2)
    power = board[:,:,7]
    relations = np.stack((ready,direct,advantage,support,power,
        ready*support,ready*power,marks*support,marks*advantage,
        marks*board[:,:,13],marks*direct),2)
    return np.column_stack((placed,relations.reshape(len(space),-1),
        blocks["replacement"],blocks["position"],blocks["support"],base)).astype(np.float32)


def public(z):
    return features(z["space"],z["base"],z["blocks"])


def quality(delta):
    # Paired common random worlds. A diagnostic of sensitivity, not independent trials.
    gap = abs(float(delta.mean()))
    se = float(delta.std(ddof=1)/np.sqrt(6))
    if gap<=.01:
        return "weak"
    if gap<=2*se or (np.sign(delta.mean())*(delta.sum()-delta)<=0).any():
        return "sensitive"
    return "stable"


def train(rows,seed):
    torch.manual_seed(seed)
    xs,weights,targets = [],[],[]
    for z in rows:
        x = public(z)
        for group in groups(actions(z),z["valid"]):
            pairs = list(combinations(group,2))
            for i,j in pairs:
                delta = z["values"][i]-z["values"][j]
                gap = float(delta.mean())
                xs.append(x[[i,j]])
                weights.append(dict(stable=1.,sensitive=.35,weak=.1)[quality(delta)]/len(pairs))
                targets.append(gap)
    x = torch.from_numpy(np.stack(xs))
    mu,sd = x.mean((0,1)),x.std((0,1)).clamp_min(.05)
    x = ((x-mu)/sd).clamp(-5,5)
    w = torch.tensor(weights)
    target = torch.tensor(targets)
    net = nn.Sequential(nn.Linear(len(mu),32),nn.SiLU(),nn.Linear(32,1,bias=False))
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    for _ in range(8):
        for idx in torch.randperm(len(w)).split(64):
            score = net(x[idx]).squeeze(-1)
            diff = score[:,0]-score[:,1]
            loss = F.binary_cross_entropy_with_logits(diff,torch.sigmoid(target[idx]/.025),reduction="none")
            opt.zero_grad()
            (loss*w[idx]).mean().backward()
            opt.step()
    return net.eval(),mu,sd


@torch.inference_mode()
def predict(model,z):
    net,mu,sd = model
    return net(((torch.from_numpy(public(z))-mu)/sd).clamp(-5,5)).flatten().numpy()


def top(scores,group,parent):
    best = max(scores[j] for j in group)
    tied = [j for j in group if scores[j]>=best-1e-7]
    return tied[0] if len(tied)==1 else parent


def proposal(scores,menu,valid,parent):
    for ids in groups(menu,valid):
        if parent in ids:
            j = top(scores,ids,parent)
            other = max(scores[k] for k in ids if k!=j)
            return j,float(scores[j]-other),ids
    return parent,0.,[]
