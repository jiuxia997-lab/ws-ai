"""Adapter-only distillation from complete R175 shards."""
from collections import Counter, defaultdict
import random
import sys

import torch
from torch.nn.utils.rnn import pad_sequence

from r175_generalist import OUT, BASE, a, r, read, write, route

PLAN = read(OUT/"plan.json")
CFG = PLAN["config"]


def load(path):
    return r.wire.load_policy(path, sync_a2=True, v2_sha256=r.digest(path))


def target(row):
    p = torch.tensor(row["probabilities"])
    y = p.clone()
    ids = row["proposed"]
    alpha = .85*row["confidence"]
    mass = p[ids].sum()
    y[ids] *= 1-alpha
    y[row["choice"]] += mass*alpha
    assert abs(float(y.sum())-1)<1e-4
    return y


def dataset(stage):
    groups = defaultdict(list)
    for spec in PLAN["schedule"][stage]:
        shard = torch.load(OUT/stage/f"{spec[0]}.pt",weights_only=False)
        assert shard["game"]["spec"] == spec
        if not shard["game"]["valid"]:
            continue
        for row in shard["rows"]:
            assert row["valid"] and row["spec"]==spec and row["kind"] in r.POLICIES["v4"]["windows"]
            row["target"] = target(row)
            groups[row["group"]].append(row)
    for rows in groups.values():
        counts = Counter((z["deck"],z["kind"]) for z in rows)
        for z in rows:
            z["weight"] = (1+3*z["confidence"]*z["changed"])*len(rows)/(
                len(counts)*counts[z["deck"],z["kind"]])
    return groups


def batch(rows):
    def pad(k):
        return pad_sequence([torch.as_tensor(x[k]) for x in rows],batch_first=True)
    return dict(states=pad("state"), candidates=pad("candidates"), card_ids=pad("card_ids"),
                categories=pad("categories"), mask=pad("mask")), pad("target"), torch.tensor([z["weight"] for z in rows])


def loss(model, data):
    args,y,w = data
    logp,_,_,v = model.policy_distribution(**args)
    ce = -(y*logp.masked_fill(~args["mask"],0)).sum(1)
    return (ce*w).sum()/w.sum(), logp, v


def batches(rows):
    n = CFG["batch"]
    for i in range(0,len(rows),n):
        yield rows[i:i+n]


@torch.no_grad()
def metrics(model, rows):
    c = Counter()
    for chunk in batches(rows):
        data = batch(chunk)
        ce, lp, _ = loss(model,data)
        c["ce"] += float(ce)*float(data[2].sum())
        c["weight"] += float(data[2].sum())
        for z,logp in zip(chunk,lp):
            p = torch.tensor(z["probabilities"])
            c["kl"] += float((p*(p.clamp_min(1e-35).log()-logp[:len(p)])).sum())
            same = int(logp.argmax())==z["choice"]
            c["match"] += same
            if z["changed"] and z["confidence"]>=.5:
                c["high"] += 1
                c["absorbed"] += same
            if not z["changed"]:
                c["agree"] += 1
                c["kept"] += same
    return dict(n=len(rows),loss=c["ce"]/c["weight"], kl=c["kl"]/len(rows),
                agreement=c["match"]/len(rows), high=c["high"], absorbed=c["absorbed"],
                retained=c["kept"]/max(1,c["agree"]))


def save(model,path):
    ckpt = a.load_checkpoint(BASE)
    ckpt.update(model=model.state_dict(),parent_sha256=PLAN["parent"],
                parent_checkpoint_sha256=PLAN["parent"],r175=CFG)
    with path.open("xb") as f:
        torch.save(ckpt,f)
    loaded = load(path)
    assert all(torch.equal(x,loaded.state_dict()[k]) for k,x in model.state_dict().items())
    return loaded


def compare(model, ref, data):
    with torch.no_grad():
        _,lp,v = loss(model,data)
        _,other,value = loss(ref,data)
        assert torch.equal(lp,other) and torch.equal(v,value)


def check_frozen(model,parent,groups):
    changed = [k for k,x in model.state_dict().items() if not torch.equal(x,parent.state_dict()[k])]
    assert changed and all(k.startswith(tuple(f"group_adapters.{g}." for g in groups)) for k in changed)
    return changed


def train(smoke=False):
    torch.manual_seed(CFG["seed"])
    parent = load(BASE)
    val = dataset("smoke")
    trainset = dataset("sample") if not smoke else val
    tests = {g:batch(rows[:16]) for g,rows in val.items()}
    report = {}
    for g,rows in sorted(trainset.items()):
        if g not in val:
            continue
        model = load(BASE)
        head = model.group_adapters[g].requires_grad_(True)
        opt = torch.optim.AdamW(head.parameters(),lr=CFG["lr"],weight_decay=0.)
        rng = random.Random(CFG["seed"]+g)
        info = report[g] = dict(decks=Counter(z["deck"] for z in rows),
            kinds=Counter(z["kind"] for z in rows),turns=Counter(z["turn"] for z in rows),
            base=metrics(parent,val[g]), epochs=[])
        best = info["base"]["loss"]
        best_epoch = 0
        for epoch in range(1,2 if smoke else CFG["epochs"]+1):
            rng.shuffle(rows)
            total = weight = 0.
            for chunk in batches(rows):
                data = batch(chunk)
                opt.zero_grad()
                ce,lp,_ = loss(model,data)
                if smoke:
                    for z,p in zip(chunk,lp.exp()):
                        assert route(model,z)==g
                        torch.testing.assert_close(p[:len(z["mask"])],torch.tensor(z["probabilities"]),atol=2e-5,rtol=2e-5)
                ce.backward()
                norm = torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                if not total:
                    assert norm>0
                    info["grad_norm"]=float(norm)
                opt.step()
                total += float(ce.detach())*float(data[2].sum())
                weight += float(data[2].sum())
                if smoke:
                    break
            info["changed"] = check_frozen(model,parent,[g])
            for h,test in tests.items():
                if h!=g:
                    compare(model,parent,test)
            metric = metrics(model,val[g])
            info["epochs"].append(dict(train=total/weight,validation=metric))
            if smoke or (metric["loss"]<best and metric["retained"]>=.9):
                best,best_epoch = metric["loss"],epoch
                path = OUT/("smoke" if smoke else "fit")/f"g{g}_{epoch}.pt"
                compare(model,save(model,path),tests[g])
                info.update(path=str(path),sha256=r.digest(path),best=epoch)
            if epoch-best_epoch>=CFG["patience"]:
                break
        print(g,len(rows),best_epoch,best,flush=True)
    write(OUT/("checks.json" if smoke else "heads.json"),report)


if __name__=="__main__":
    if sys.argv[1]=="fit":
        (OUT/"fit").mkdir()
    train(sys.argv[1]=="check")
