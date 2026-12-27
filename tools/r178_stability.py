"""Four independent v4 draws vs a disjoint 24-world estimate."""
from itertools import combinations
import json
import numpy as np
from r178_roots import OUT, PLAN, winner, write, KINDS


def ranks(q):
    return np.array([(q<v).sum()+.5*(q==v).sum() for v in q])


def summarize(z):
    values = np.array(z["runs"])
    ids,p = z["ids"],z["prob"]
    base = ids.index(z["raw"]) if z["raw"] in ids else None
    chosen = ids.index(z["choice"])
    trials = values[:4]
    ref = np.concatenate(values[4:],axis=1)
    picks = [winner(ids,p,v) for v in trials]
    best = winner(ids,p,ref)
    q = trials.mean(2)
    corr = []
    for i,j in combinations(range(4),2):
        x,y = ranks(q[i]),ranks(q[j])
        if x.std() and y.std():
            corr.append(np.corrcoef(x,y)[0,1])
    row = dict(kind=z["kind"],deck=z["deck"],game=z["spec"][0],label=z["label"],
         weight=z["weight"],band=min(4,int(z["confidence"]*5)),
         repeat=float(np.mean([i==j for i,j in combinations(picks,2)])),
         reproduce=picks.count(chosen)/4,reference=picks.count(best)/4,
         original_ref=float(chosen==best),q_sd=float(q.std(0,ddof=1).mean()),
         near=float(np.mean(np.diff(np.sort(q)[:,-2:],axis=1)<PLAN["tie"])),
         rho=float(np.mean(corr)) if corr else None,
         direction=None,delta=None,se=None,stable=None)
    if base is not None and chosen!=base:
        diff = ref[chosen]-ref[base]
        se = diff.std(ddof=1)/np.sqrt(24)
        row.update(direction=float(np.mean(q[:,chosen]>q[:,base])),delta=float(diff.mean()),
                   se=float(se),stable=float(chosen==best and diff.mean()>=max(.015,2*se)))
    return row


def aggregate(rows):
    out = dict(n=len(rows),games=len({x["game"] for x in rows}))
    for k in ("repeat","reproduce","reference","original_ref","q_sd","near","rho","direction","delta","se","stable"):
        items = [x for x in rows if x[k] is not None]
        out[k] = float(np.average([x[k] for x in items],weights=[x["weight"] for x in items])) if items else None
    out["paired_n"] = sum(x["delta"] is not None for x in rows)
    if rows:
        _,idx = np.unique([x["game"] for x in rows],return_inverse=True)
        n = max(idx)+1
        weights = np.random.default_rng(178).multinomial(n,np.ones(n)/n,2000)
        mass = np.bincount(idx,weights=[x["weight"] for x in rows])
        hits = np.bincount(idx,weights=[x["weight"]*x["reproduce"] for x in rows])
        out["ci"] = np.quantile((weights@hits)/(weights@mass),[.025,.975]).tolist()
    return out


def grade(x):
    if x["n"]<20 or x["games"]<10 or x["ci"][1]-x["ci"][0]>.45 or x["paired_n"]<20:
        return "D"
    if x["reproduce"]>=.8 and x["direction"]>=.8:
        return "A"
    return "B" if x["reproduce"]>=.65 else "C"


def run():
    records = [json.loads(l) for l in (OUT/"roots.jsonl").read_text().splitlines()]
    assert sorted(z["index"] for z in records)==list(range(420))
    rows = [summarize(z) for z in records]
    result = {}
    for kind in KINDS+["all"]:
        items = [x for x in rows if kind=="all" or x["kind"]==kind]
        item = result[kind] = dict(natural=aggregate(items))
        for field in ("label","deck","band"):
            item[field] = {key:aggregate([x for x in items if x[field]==key])
                           for key in sorted({x[field] for x in items})}
        high = item["label"]["high"]
        item["grade"] = grade(high)
        print(kind,item["grade"],high["reproduce"],high["ci"],high["direction"],high["stable"])
    result["coverage"] = dict(games=len(set(x["game"] for x in rows)),
        matchups=len(set(tuple(z["spec"][1:3]) for z in records)),
        widths=sorted({z["width"] for z in records}),turns=sorted({z["turn"] for z in records}),
        stock=sorted({z["stock"] for z in records}),equivalents=len(rows)*8)
    write(OUT/"stability.json",result)


if __name__=="__main__":
    run()
