"""R177 gate probe. Only the public policy tensors enter features()."""
from collections import Counter
import json
import time

import numpy as np
import torch
from torch import nn

from r176_protocol import OUT as PREV, BASE, old, r, a, verify, write, read

OUT = PREV.parent/"r177"
GROUPS = a.DECISION_GROUP_NAMES[:4]
KINDS = tuple(old.POL["windows"])
CONFIG = dict(seed=177, probes=["linear","mlp48"], epochs=12, batch=128,
              lr=.003, weight_decay=.01, min_positive=20, min_negative=40,
              min_binary_triggers=10, min_trigger_games=5, boot=1000,
              threshold="dev recall >=.25; prefer precision >=.68 then >=.58, max recall in tier, else max precision",
              grades=dict(A=[.70,.65,.20], B=[.60,.55,.20]),
              stop="no A/B or upper bound below .20 on both dev and diagnostic",
              final_seeds=list(range(1771000000,1771000032)))


def split():
    prior = read(PREV/"plan.json")
    assert prior["parent"]==r.digest(BASE)
    s = prior["splits"]
    parts = dict(train=s["train"][20:],dev=s["train"][:20]+s["dev"],
                 diagnostic=s["A"]+s["B"])
    seeds = [x[0] for v in parts.values() for x in v]
    assert len(set(seeds))==len(seeds)==267 and not set(seeds).intersection(CONFIG["final_seeds"])
    return parts


def features(state,candidates,categories,probabilities,kind):
    """Dense legal menu. Tie-safe aggregation, no position or identity channel."""
    p = np.asarray(probabilities,dtype=np.float32)
    x = np.asarray(candidates,dtype=np.float32)
    cats = np.asarray(categories,dtype=int)
    assert len(x)==len(p)==len(cats)>=2 and abs(p.sum()-1)<1e-4
    count = len(a.ACTION_CATEGORIES)
    mass = np.bincount(cats,weights=p,minlength=count)
    freq = np.bincount(cats,minlength=count)/len(p)
    q = np.sort(p)[::-1]
    best = x[p==q[0]].mean(0)
    second = x[p==q[1]].mean(0)
    stats = [np.log(len(p)),q[0],q[1],q[0]-q[1],np.log((q[0]+1e-8)/(q[1]+1e-8)),
             -p@np.log(p+1e-30),p@p,q[:3].sum(),mass.max(),len(set(cats))]
    return np.concatenate([state,best,best-second,x.mean(0),x.std(0),mass,freq,
                           [kind==k for k in KINDS],stats]).astype(np.float32)


def menu(z):
    return features(z["state"],z["candidates"],z["categories"],z["probabilities"],z["kind"])


def collect(specs):
    xs,meta = [],[]
    smoke = {x[0] for x in old_plan["schedule"]["smoke"]}
    for spec in specs:
        tag = "smoke" if spec[0] in smoke else "sample"
        game = torch.load(old.OUT/tag/f"{spec[0]}.pt",weights_only=False)
        assert game["game"]["valid"] and game["game"]["spec"]==spec
        for z in game["rows"]:
            assert z["valid"] and all(z["mask"]) and z["spec"]==spec
            assert z["raw"]==int(np.argmax(z["probabilities"]))
            assert z["changed"]==(z["raw"]!=z["choice"])
            assert {a.DECISION_GROUP_FOR_CATEGORY[c] for c in z["categories"]}=={z["group"]}
            y = int(z["confidence"]>=.5) if z["changed"] else -1
            xs.append(menu(z))
            meta.append((spec[0],z["deck"],z["group"],z["kind"],y,z["decision"]))
    return torch.from_numpy(np.stack(xs)),np.array(meta,dtype=[
        ("seed","i8"),("deck","U40"),("group","i4"),("kind","U24"),("label","i4"),("decision","i4")])


old_plan = read(old.OUT/"plan.json")


def network(width,name):
    return (nn.Linear(width,1) if name=="linear" else
            nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,1)))


def fit(x,y,name):
    x = x[y!=0]
    labels = torch.tensor(y[y!=0]==1,dtype=torch.float32)
    mu,scale = x.mean(0),x.std(0).clamp_min(.05)
    x = ((x-mu)/scale).clamp(-8,8)
    net = network(x.shape[1],name)
    opt = torch.optim.AdamW(net.parameters(),lr=CONFIG["lr"],weight_decay=CONFIG["weight_decay"])
    loss = nn.BCEWithLogitsLoss(pos_weight=(1-labels.mean())/labels.mean())
    for _ in range(CONFIG["epochs"]):
        for ix in torch.randperm(len(x)).split(CONFIG["batch"]):
            opt.zero_grad()
            obj = loss(net(x[ix]).flatten(),labels[ix])
            obj.backward()
            opt.step()
    return dict(name=name,weights=net.state_dict(),mu=mu,scale=scale)


@torch.inference_mode()
def predict(model,x):
    net = network(len(model["mu"]),model["name"])
    net.load_state_dict(model["weights"])
    return net.eval()(((x-model["mu"])/model["scale"]).clamp(-8,8)).flatten().numpy()


def choose(y,score):
    idx = np.where(y!=0)[0]
    idx = idx[np.argsort(-score[idx])]
    tp = (y[idx]==1).cumsum()
    precision = tp/np.arange(1,len(idx)+1)
    recall = tp/tp[-1]
    valid = np.flatnonzero((recall>=.25) & np.r_[np.diff(score[idx])!=0,True])
    def key(i):
        p,t = precision[i],recall[i]
        tier = 2 if p>=.68 else int(p>=.58)
        return (tier,t,p) if tier else (0,p,t)
    best = max(valid,key=key)
    return key(best),float(score[idx[best]])


def train(parts):
    tx,tm = collect(parts["train"])
    vx,vm = collect(parts["dev"])
    selected,records = {},{}
    for g,key in enumerate(GROUPS):
        train_ix,dev_ix = tm["group"]==g,vm["group"]==g
        candidates = []
        for name in CONFIG["probes"]:
            model = fit(tx[train_ix],tm["label"][train_ix],name)
            scores = predict(model,vx[dev_ix])
            rank,model["cut"] = choose(vm["label"][dev_ix],scores)
            candidates.append((rank,model))
        records[key] = [dict(name=m["name"],cut=m["cut"],rank=keyscore) for keyscore,m in candidates]
        selected[g] = max(candidates,key=lambda x:x[0])[1]
    with (OUT/"probes.pt").open("xb") as f:
        torch.save(selected,f)
    write(OUT/"selection.json",records)
    return selected,vx,vm


def scored(x,m,models,tag):
    scores = np.zeros(len(m))
    cuts = np.zeros(len(m))
    for g,model in models.items():
        ix = m["group"]==g
        scores[ix] = predict(model,x[ix])
        cuts[ix] = model["cut"]
    assert np.isfinite(scores).all()
    with (OUT/f"{tag}.npz").open("xb") as f:
        np.savez_compressed(f,meta=m,scores=scores,cuts=cuts)


def main():
    start = time.monotonic()
    OUT.mkdir()
    parts = split()
    write(OUT/"plan.json",dict(config=CONFIG,splits=parts,parent=r.digest(BASE),
              protected=verify()["protected"]))
    torch.manual_seed(CONFIG["seed"])
    selected,vx,vm = train(parts)
    print("frozen",[(g,m["name"],m["cut"]) for g,m in selected.items()],flush=True)
    scored(vx,vm,selected,"dev")
    scored(*collect(parts["diagnostic"]),selected,"diagnostic")
    print("seconds",time.monotonic()-start)


if __name__=="__main__":
    main()
