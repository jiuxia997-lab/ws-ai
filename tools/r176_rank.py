"""Rank final hierarchical log probabilities; no access to formal game records."""
from collections import Counter, defaultdict
import copy
import random
import sys

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.nn.functional import softplus

from r176_protocol import BASE, OUT, Moves, a, load, old, r, read, route, verify, write
from r175_fit import target

CFG = read(OUT/"plan.json")


def chunks(rows):
    n = CFG["batch"]
    for start in range(0,len(rows),n):
        yield rows[start:start+n]


def pack(rows):
    def pad(name):
        return pad_sequence([z[name] for z in rows],batch_first=True)
    inputs = dict(states=pad("state"),candidates=pad("candidates"),card_ids=pad("card_ids"),
                  categories=pad("categories"),mask=pad("mask"))
    return inputs,pad("probabilities"),pad("target"),pad("allow"),pad("searched")


def unpack(z,moves,parent):
    n = len(z["order"])
    assert z["valid"] and z["source"]=="WorldChecked/v4" and z["mask"]==[True]*n
    assert z["yesno_v1"] is None and len(z["worlds"])==6
    assert z["group"]==route(parent,z)
    pick,raw = z["choice"],z["raw"]
    assert z["changed"]==(pick!=raw) and pick in z["q"]
    allow = [True]*n
    if z["kind"]=="main_action":
        allow = moves.mask(z["order"])
        moves.commit(z["order"][pick])
    assert allow[pick]
    # Only compare actions actually evaluated in the same six worlds.
    advantage = 0.
    if raw in z["q"] and raw!=pick and allow[raw]:
        diff = np.subtract(z["values"][pick],z["values"][raw])
        advantage = max(0.,float(diff.mean()))/(.015+abs(float(diff.mean()))+float(diff.std(ddof=1))/6**.5)
    row = dict(seed=z["spec"][0],deck=z["deck"],group=z["group"],kind=z["kind"],
               pick=pick,raw=raw,high=z["changed"] and z["confidence"]>=.5,
               rank=z["confidence"]*advantage,allow=torch.tensor(allow),target=target(z),
               searched=torch.tensor([i in z["q"] for i in range(n)]))
    for key in ("state","candidates","card_ids","categories","mask","probabilities"):
        row[key] = torch.tensor(z[key])
    return row


def data(split,parent):
    rows = []
    tag = "smoke" if split=="dev" else "sample"
    for spec in CFG["splits"][split]:
        payload = torch.load(old.OUT/tag/f"{spec[0]}.pt",weights_only=False)
        assert payload["game"]["valid"] and payload["game"]["spec"]==spec
        history = defaultdict(Moves)
        for z in payload["rows"]:
            assert z["spec"]==spec and z["deck"]==spec[z["seat"]]
            rows.append(unpack(z,history[z["turn"],z["seat"]],parent))
    return rows


@torch.no_grad()
def compatibility(parent,rows):
    counts = Counter()
    max_error = 0.
    for chunk in chunks(rows):
        inputs,p,_,allow,_ = pack(chunk)
        prob = parent.policy_distribution(**inputs)[0].exp()
        delta = (p-prob).abs().amax(1)
        for i,z in enumerate(chunk):
            assert delta[i]<2e-5
            assert z["raw"]==int(p[i].argmax())
            if z["raw"]!=int(prob[i].argmax()):
                assert abs(float(prob[i].max()-prob[i,z["raw"]]))<2e-5
                counts["near_ties"]+=1
            counts["rows"]+=1
            counts["guard_menus"]+=int((~allow[i] & inputs["mask"][i]).any())
            counts["guard_raw"]+=int(not allow[i,z["raw"]])
            counts["rank_pairs"]+=int(z["rank"]>0)
            counts["high"]+=int(z["high"])
            counts["high_rankable"]+=int(z["high"] and z["rank"]>0)
        max_error = max(max_error,float(delta.max()))
    return dict(counts,max_error=max_error)


def check():
    parent = load(BASE)
    results = {}
    for split in CFG["splits"]:
        results[split] = compatibility(parent,data(split,parent))
        print(split,results[split],flush=True)
    assert sum(results[k]["rows"] for k in ("train","A","B"))==29944
    write(OUT/"inputs.json",results)


def objective(model,rows,strong):
    args,p,y,_,_ = pack(rows)
    lp = model.policy_distribution(**args,actor_only=True)[0].masked_fill(~args["mask"],0)
    idx = torch.arange(len(rows))
    pick = torch.tensor([z["pick"] for z in rows])
    raw = torch.tensor([z["raw"] for z in rows])
    w = torch.tensor([z["rank"] for z in rows])
    diff = lp[idx,pick]-lp[idx,raw]
    kl = (p*(p.clamp_min(1e-35).log()-lp)).sum(1)
    ce = -(y*lp).sum(1)
    rank = softplus(CFG["margin"]-diff)*w
    # Full-menu KL on every row, strongest on agreement; no class-specific offsets.
    penalty = CFG["kl"]*(2 if strong else 1)*torch.where(raw==pick,1.,.2)
    return CFG["rank"]*rank.sum()/w.sum().clamp_min(1)+(penalty*kl+CFG["soft"]*ce).mean()


@torch.inference_mode()
def predictions(model,rows):
    for chunk in chunks(rows):
        args,p,_,allow,searched = pack(chunk)
        lp = model.policy_distribution(**args)[0]
        # Resolve numeric near-ties in the same single-menu mode as execution.
        top2 = lp.exp().topk(2,dim=1).values
        for j in torch.where(top2[:,0]-top2[:,1]<2e-5)[0].tolist():
            single = pack([chunk[j]])[0]
            one = model.policy_distribution(**single)[0][0]
            lp[j,:len(one)] = one
        q = lp.exp()
        kl = (p*(p.clamp_min(1e-35).log()-lp.masked_fill(~args["mask"],0))).sum(1)
        for i,z in enumerate(chunk):
            raw,pick = z["raw"],z["pick"]
            changed = raw!=pick
            top = int(lp[i].argmax())
            selected = int(lp[i].masked_fill(~allow[i],-torch.inf).argmax())
            old = int(p[i].masked_fill(~allow[i],-1).argmax())
            yield z,dict(n=1,hit=int(selected==pick),base=int(old==pick),
                high=int(z["high"]),absorbed=int(z["high"] and top==pick and selected==pick),
                agree=int(not changed),kept=int(not changed and selected==raw),
                changed=int(changed),flip=int(changed and selected==pick),
                up=int(changed and q[i,pick]>p[i,pick]+1e-6),
                better=int(changed and (q[i]>q[i,pick]).sum()<(p[i]>p[i,pick]).sum()),
                gap0=float((p[i,pick].clamp_min(1e-35).log()-p[i,raw].log())*changed),
                gap=float(lp[i,pick]-lp[i,raw])*changed,
                dp=float(q[i,pick]-p[i,pick])*changed,kl=float(kl[i]),
                outside=float((q[i]-p[i])[~searched[i]].sum()),
                outside_abs=abs(float((q[i]-p[i])[~searched[i]].sum())),
                raw_top=int(top==pick),overtake=int(changed and lp[i,pick]>lp[i,raw]))


def rates(c):
    def ratio(x,y):
        return c[x]/max(c[y],1)
    return dict(counts=dict(c),absorption=ratio("absorbed","high"),retention=ratio("kept","agree"),
        agreement=ratio("hit","n"),parent=ratio("base","n"),kl=ratio("kl","n"),
        probability_up=ratio("up","changed"),rank_up=ratio("better","changed"),
        flip=ratio("flip","changed"),overtake=ratio("overtake","changed"),
        gap_before=ratio("gap0","changed"),gap_after=ratio("gap","changed"),
        dp=ratio("dp","changed"),unsearched=ratio("outside","n"),abs_unsearched=ratio("outside_abs","n"))


def evaluate(model,rows,detail=False):
    totals = defaultdict(Counter)
    games = defaultdict(Counter)
    for z,c in predictions(model,rows):
        totals["all"].update(c)
        if detail:
            games[z["seed"]].update(c)
            for key in ("deck","group","kind"):
                totals[f"{key}/{z[key]}"].update(c)
    result = {k:rates(v) for k,v in totals.items()}
    if detail:
        rng = np.random.default_rng(176)
        ix = rng.integers(len(games),size=(5000,len(games)))
        for x,y in (("absorbed","high"),("kept","agree"),("hit","n")):
            def sample(key):
                return np.array([v[key] for v in games.values()])[ix].sum(1)
            denom = sample(y)
            result["all"][x+"_ci"] = np.quantile(sample(x)[denom>0]/denom[denom>0],[.025,.975]).tolist()
        result["games"] = dict(games)
    return result


def score(m):
    return m["agreement"]+m["absorption"]-4*max(0.,.96-m["retention"])


def fit(parent,groups,train,dev,joint=False,strong=False):
    model = copy.deepcopy(parent)
    params = [p for g in groups for p in model.group_adapters[g].requires_grad_(True).parameters()]
    optim_groups = [dict(params=params,lr=CFG["lr"])]
    if joint:
        optim_groups.append(dict(params=list(model.fuse.requires_grad_(True).parameters()),lr=.1*CFG["lr"]))
    optimizer = torch.optim.AdamW(optim_groups,weight_decay=0.)
    rng = random.Random(CFG["seed"])
    params = [p for p in model.parameters() if p.requires_grad]
    history = [evaluate(parent,dev)["all"]]
    best = 0
    snapshot = copy.deepcopy(model.state_dict())
    for epoch in range(1,CFG["epochs"]+1):
        rng.shuffle(train)
        total = 0.
        for chunk in chunks(train):
            optimizer.zero_grad(set_to_none=True)
            obj = objective(model,chunk,strong)
            obj.backward()
            if total==0:
                assert any(p.grad is not None and p.grad.abs().sum()>0 for p in params)
                if joint:
                    assert model.fuse[0].weight.grad.abs().sum()>0
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            total += float(obj.detach())*len(chunk)
        dev_metrics = evaluate(model,dev)["all"]
        history.append(dict(dev_metrics,train_loss=total/len(train)))
        if score(dev_metrics)>score(history[best]):
            snapshot = copy.deepcopy(model.state_dict())
            best = epoch
        print(groups,epoch,round(dev_metrics["absorption"],4),round(dev_metrics["retention"],4),flush=True)
    if joint:
        # Archive the last iterate separately from the development-selected weights.
        ck = a.load_checkpoint(BASE)
        ck.update(model=model.state_dict(),parent_sha256=CFG["parent"],
                  parent_checkpoint_sha256=CFG["parent"],r176=dict(stage="B",diagnostic_only=True))
        with (OUT/"B_last.pt").open("xb") as f:
            torch.save(ck,f)
    model.load_state_dict(snapshot)
    return model.eval().requires_grad_(False),dict(best=best,history=history)


@torch.inference_mode()
def preserve(parent,model):
    probes = torch.load(OUT/"effects.pt",weights_only=False)
    counts = defaultdict(Counter)
    for kind,data in probes:
        lp,_,_,v = parent.policy_distribution(**data)
        other,_,_,w = model.policy_distribution(**data)
        assert torch.equal(v,w)
        counts[kind].update(n=1,kept=int(lp.argmax()==other.argmax()),
            max_change=float((lp.exp()-other.exp()).abs().max()))
    return {k:dict(n=c["n"],retention=c["kept"]/c["n"],
            mean_max_change=c["max_change"]/c["n"]) for k,c in counts.items()}


def run(stage):
    assert CFG["parent"]==r.digest(BASE)
    parent = load(BASE)
    strong = stage=="B"
    joint = False
    if strong:
        first = read(OUT/"A.json")
        assert not first["passed"]
        joint = first["test"]["all"]["absorption"]<.20
        assert joint or first["test"]["all"]["retention"]<.95
    train,dev = (data(split,parent) for split in ("train","dev"))
    groups = sorted({z["group"] for z in train})
    assert len(groups)==4
    history = {}
    if joint:
        merged,history["joint"] = fit(parent,groups,train,dev,True,True)
    else:
        merged = copy.deepcopy(parent)
        for g in groups:
            rows = [x for x in train if x["group"]==g]
            val = [x for x in dev if x["group"]==g]
            head,history[g] = fit(parent,[g],rows,val,strong=strong)
            merged.group_adapters[g].load_state_dict(head.group_adapters[g].state_dict())
            with torch.inference_mode():
                args = pack(val[:16])[0]
                assert torch.equal(merged.policy_distribution(**args)[0],head.policy_distribution(**args)[0])
    changed = [k for k,v in merged.state_dict().items() if not torch.equal(v,parent.state_dict()[k])]
    allowed = [f"group_adapters.{g}." for g in groups]+(["fuse."] if joint else [])
    assert all(k.startswith(tuple(allowed)) for k in changed)
    ckpt = a.load_checkpoint(BASE)
    ckpt.update(model=merged.state_dict(),parent_sha256=CFG["parent"],parent_checkpoint_sha256=CFG["parent"],
                r176=dict(stage=stage,joint=joint,plan=r.digest(OUT/"plan.json")))
    path = OUT/f"{stage}.pt"
    with path.open("xb") as f:
        torch.save(ckpt,f)
    model = load(path)
    assert all(torch.equal(v,merged.state_dict()[k]) for k,v in model.state_dict().items())
    effects = preserve(parent,model)
    # No acceptance labels enter selection. Candidate is immutable before this point.
    rows = data(stage,parent)
    test = evaluate(model,rows,True)
    overall = test["all"]
    protected = verify()["protected"]
    passed = (overall["absorption"]>=.20 and overall["retention"]>=.95
        and overall["agreement"]>=overall["parent"] and protected==85
        and all(test[f"group/{g}"]["retention"]>=.9 for g in groups)
        and all(effects[k]["retention"]>=.95 for k in ("yesno","choose")))
    result = dict(stage=stage,joint=joint,sha256=r.digest(path),changed=changed,protected=protected,
        history=history,development=evaluate(model,dev,True),effects=effects,test=test,passed=passed)
    write(OUT/f"{stage}.json",result)
    print(stage,passed,overall["absorption"],overall["retention"],overall["agreement"],overall["parent"],effects)


if __name__=="__main__":
    torch.manual_seed(CFG["seed"])
    if sys.argv[1]=="check":
        check()
    else:
        assert sys.argv[1] in ("A","B")
        run(sys.argv[1])
