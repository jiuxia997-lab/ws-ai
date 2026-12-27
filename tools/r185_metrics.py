"""Score against independent expanded search. The incumbent for G2 is v4."""
from collections import Counter
from itertools import combinations
import numpy as np
import torch
from r185_roots import OUT,read,root,legal,write
from r184_search import kind
from r180_screen import count


def winner(ids,p,q,anchor):
    if len(ids)==1:
        return ids[0]
    best = max(ids,key=lambda i:q[i]+.001*p[i])
    return anchor if q[best]-q[anchor]<.015 else best


def grade(d):
    if d.mean()==0:
        return "tie"
    if abs(d.mean())<=.01:
        return "weak"
    if abs(d.mean())<=2*d.std(ddof=1)/np.sqrt(len(d)) or np.any(d.reshape(3,6).mean(1)*d.mean()<=0):
        return "uncertain"
    return "stable"


def score(z,ref,a,b,equal):
    f,p = z["frame"],z["prior"]["probabilities"]
    ids = ref["ids"]
    assert ids==legal(f) and a["id"]==b["id"]==ref["id"]==z["id"]
    assert a["seed"]==b["seed"] and min(ref["seeds"])>b["seed"]+6
    v = dict(zip(ids,ref["values"].transpose(1,0,2).reshape(len(ids),18)))
    q = {i:float(x.mean()) for i,x in v.items()}
    anchor = int(np.argmax(p))
    if anchor not in ids:
        anchor = a["ids"][0]
    assert anchor in a["ids"] and anchor in b["ids"]
    target = winner(ids,p,q,anchor)
    assert b["width"]==len(a["ids"])
    fine = b["ids"][:b["width"]] if equal else b["ids"]
    assert set(fine)<=set(ids)
    qs = {int(i):s for i,s in b["scores"].items()}
    pick = winner(fine,p,qs,anchor)
    if not equal:
        assert pick==b["pick"]
    original = a["pick"]
    assert original in ids
    def mech(i):
        action = f["actions"][i]
        return kind(action,f["me"]["stage"]) if f["t"]=="main_action" else action["kind"]
    outcome = ("kept" if pick==original else "lost") if original==target else (
        "gain" if pick==target else "stay" if pick==original else "third")
    reliable = bool(np.all((v[target]-v[anchor]).reshape(3,6).mean(1)>=.015))
    confidence = 0.
    if len(ids)>1:
        runner = max((i for i in ids if i!=target),key=q.get)
        diff = v[target]-v[runner]
        confidence = float(max(0,diff.mean())/(abs(diff.mean())+.015+diff.std(ddof=1)/np.sqrt(18)))
    quality = Counter()
    ok = stable = 0
    for i,j in combinations(fine,2):
        g = grade(v[i]-v[j])
        quality[g]+=1
        if g=="stable":
            stable+=1
            ok+=int((qs[i]-qs[j])*(q[i]-q[j])>0)
    return dict(seed=z["spec"][0],deck=z["spec"][z["p"]],turn=f["turn"],kind=f["t"],
        id=z["id"],out=outcome,high=original!=target and confidence>=.5,reachable=target in fine,
        categories=[z["prior"]["categories"][i] for i in (original,pick,target)],
        target=target,pick=pick,anchor=anchor,original=original,reliable=reliable,
        mechanism=mech(target),action=mech(pick),from_action=mech(original),
        regret=max(q.values())-q[pick],delta=q[pick]-q[original],
        quality=quality,correct=ok,stable=stable,branches=6*len(fine) if len(fine)>1 else 0,
        width=len(fine),ms=b["ms"],prior_change=b["changed_prior"])


def aggregate(rows):
    m = count(rows)
    positive = [x["delta"] for x in rows if x["delta"]>0]
    negative = [x["delta"] for x in rows if x["delta"]<0]
    n = sum(x["reliable"] for x in rows)
    miss = sum(x["reliable"] and not x["reachable"] for x in rows)
    branches = sum(x["branches"] for x in rows)
    quality = sum((Counter(x["quality"]) for x in rows),Counter())
    times = np.array([x["ms"] for x in rows])
    return dict(m,reliable=n,miss=miss,recall=(1-miss/n if n else None),
        regret=float(np.mean([x["regret"] for x in rows])),delta=float(sum(positive)+sum(negative)),
        gain_q=sum(positive),gain_n=len(positive),loss_q=sum(negative),loss_n=len(negative),
        quality=quality,direction=sum(x["correct"] for x in rows)/max(1,quality["stable"]),
        searches=sum(x["branches"]>0 for x in rows),branches=branches,candidates=sum(x["width"] for x in rows),
        ms=float(times.mean()),percentiles=np.percentile(times,[50,95,99]).tolist(),
        prior_changes=sum(x["prior_change"] for x in rows))


def summarize(rows):
    def by(key):
        return {k:aggregate([x for x in rows if x[key]==k]) for k in sorted({x[key] for x in rows})}
    decks = by("deck")
    gains = sorted(v["net"] for v in decks.values())
    non = [x for x in rows if x["kind"]!="main_action"]
    return dict(total=aggregate(rows),groups=by("kind"),decks=decks,mechanisms=by("mechanism"),
        turns=Counter(x["turn"] for x in rows),positive=sum(i>0 for i in gains),drop2=sum(gains[:-2]),
        non_target=1-sum(x["original"]!=x["pick"] for x in non)/max(1,len(non)))


def measure(tag,name):
    data = read(OUT/f"{tag}-{name}.json")
    base = read(OUT/f"{tag}-A.json")["rows"]
    seq = {"equal":[],"expanded":[]}
    for a,b in zip(base,data["rows"],strict=True):
        i = a["id"]
        ref = torch.load(OUT/tag/f"ref-{i}.pt",weights_only=False)
        assert ref["valid"] and a["valid"] and b["valid"],(i,b.get("error"))
        z = root(tag,i)
        for k in seq:
            seq[k].append(score(z,ref,a,b,k=="equal"))
    return dict(name=name,structure=data["structure"],single_rps=data["single_rps"],multi_rps=data["multi_rps"],
        **{k:summarize(v) for k,v in seq.items()}),seq


def choose(names):
    results = {k:measure("dev",k)[0] for k in "A"+names}
    main = lambda k:results[k]["expanded"]["groups"]["main_action"]
    def g1(k):
        x = main(k)
        return x["n"]>=12 and x["changes"]>=4 and x["net"]>0 and x["regret"]<main("A")["regret"] and x["keep"]>=.95
    selected = min(names,key=lambda k:(not g1(k),main(k)["regret"],main(k)["miss"],main(k)["ms"]))
    for k in names:
        a = main(k)
        print(k,g1(k),a["net"],a["keep"],a["regret"],a["miss"],a["ms"],flush=True)
    return dict(name=selected,structure=results[selected]["structure"],g1=g1(selected),dev=results)
