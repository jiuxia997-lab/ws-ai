"""Read the frozen games once. Validate pair identities and independently recount."""
import json
import math
import sys
from collections import Counter,defaultdict
import numpy as np
from step0_strength import OUT, BAD, read, write, hashes, old, r


def exact(w,l):
    n = w+l
    return min(1.,2*sum(math.comb(n,j) for j in range(min(w,l)+1))/2**n)


def interval(scores):
    x = np.asarray(scores,dtype=float)
    boot = np.random.default_rng(180700).choice(x,(20000,len(x))).mean(1)
    return np.percentile(boot,[2.5,97.5]).tolist()


def holm(raw):
    adj = {}
    floor = 0.
    for m in sorted(raw,key=raw.get):
        floor = max(floor,min(1.,raw[m]*(len(raw)-len(adj))))
        adj[m] = floor
    return adj


def won(g):
    return int(g["seat"]-1==g["winner"])


def split(g):
    a = g["seat"]
    s = g["spec"]
    return dict(deck=s[a],opponent=s[3-a],seat=a,first="first" if a==s[3] else "second",
                matchup=s[a]+"/"+s[3-a],physical=s[1]+"/"+s[2])


def independent(path,name,expected):
    table = defaultdict(dict)
    for line in path.read_text("utf8").splitlines():
        g = json.loads(line)
        if g["model"]==name and g["valid"]:
            key = tuple(g["spec"])
            assert g["seat"] not in table[key]
            table[key][g["seat"]] = g["winner"]+1
    assert set(table)==set(map(tuple,expected))
    # Physical winners (1,2) imply candidate sweep. (2,1) implies parent sweep.
    c = Counter((d[1],d[2]) for d in table.values())
    w,l = c[1,2],c[2,1]
    n = w+l
    tail = sum(math.exp(math.lgamma(n+1)-math.lgamma(j+1)-math.lgamma(n-j+1)-n*math.log(2))
               for j in range(min(w,l)+1))
    return dict(wins=2*w+c[1,1]+c[2,2],sweeps=w,loss_pairs=l,splits=c[1,1]+c[2,2],p=min(1.,2*tail))


def stats(rows):
    groups = defaultdict(lambda:defaultdict(Counter))
    calls = {k:dict(model=Counter(),forced=Counter()) for k in ("candidate","parent")}
    windows = defaultdict(Counter)
    counts = Counter()
    for g in rows:
        for field,value in split(g).items():
            groups[field][value].update(wins=won(g),losses=1-won(g))
        for side in calls:
            for source,c in g["calls"][side].items():
                calls[side][source].update(c)
        for k,c in g["by_kind"].items():
            windows[k].update(c)
        counts.update(g["meter"])
        assert sum(sum(v["model"].values()) for v in g["calls"].values())==g["sources"].get("model",0)
    scores = [won(a)+won(b) for a,b in zip(rows[::2],rows[1::2])]
    w,l = scores.count(2),scores.count(0)
    assert sum(x["changed"] for x in windows.values())==counts["change"]
    assert sum(x["calls"] for x in windows.values())==counts["target"]
    n = sum(calls["candidate"]["model"].values())
    overhead = counts["extra_ns"]/counts["target"]
    return dict(wins=sum(scores),losses=len(rows)-sum(scores),rate=sum(scores)/len(rows),
        pairs=len(scores),sweeps=w,splits=scores.count(1),loss_pairs=l,p=exact(w,l),
        ci=interval(np.array(scores)/2),vs_parent_ci=interval(np.array(scores)-1),
        vs_half_ci=interval(np.array(scores)/2-.5),scores=scores,groups=groups,
        counts=counts,calls=calls,windows=windows,extras_ns=overhead,overhead=counts["extra_ns"]/counts["base_ns"],
        per_model_ms={s:counts[s+"_model_ns"]/sum(v["model"].values())/1e6 for s,v in calls.items()},
        candidate_preserved=n-counts["change"],mean_seconds=np.mean([g["seconds"] for g in rows]))


def comparison(a,b):
    counts = Counter()
    groups = defaultdict(lambda:defaultdict(Counter))
    diffs = []
    for x,y in zip(a,b,strict=True):
        assert x["spec"]==y["spec"] and x["seat"]==y["seat"]
        result = ("same_win" if won(x) else "same_loss") if won(x)==won(y) else "R179" if won(x) else "R180"
        counts[result]+=1
        for k,v in split(x).items():
            groups[k][v][result]+=1
        diffs.append(won(x)-won(y))
    delta = [x+y for x,y in zip(diffs[::2],diffs[1::2])]
    return dict(counts=counts,groups=groups,pair_delta=delta,distribution=Counter(delta),
                difference=sum(diffs)/len(diffs),ci=interval(np.array(delta)/2))


def general(rows):
    result = {}
    for deck in old.NEW:
        diffs = []
        for g,h in zip(rows[::2],rows[1::2]):
            for side in (1,2):
                if g["spec"][side]==deck:
                    diffs.append(won(g)+won(h)-1)
        own = [g for g in rows if split(g)["deck"]==deck]
        parent = [g for g in rows if split(g)["opponent"]==deck]
        a,b = sum(map(won,own)),sum(1-won(g) for g in parent)
        assert len(own)==len(parent)==len(diffs) and a-b==sum(diffs)
        p = exact(diffs.count(1),diffs.count(-1))
        result[deck] = dict(candidate=a,parent=b,n=len(own),p=p,severe=(a-b)/len(own)<=-.15 and p<.025)
    return result


def evaluate(tag):
    plan = read(OUT/"plan.json")
    assert hashes()==plan["models"]
    path = OUT/f"{tag}-games.jsonl"
    data = [json.loads(x) for x in path.read_text("utf8").splitlines()]
    names = plan["family"] if tag=="formal" else [read(OUT/"formal.json")["winner"]]
    grid = plan["grid"][tag]
    assert len(data)==2*len(grid)*len(names)
    by,sets,raw = {},{},{}
    for name in names:
        rows = sets[name] = [x for x in data if x["model"]==name]
        assert [(g["spec"],g["seat"]) for g in rows]==[(s,i) for s in grid for i in (1,2)]
        if not all(x["valid"] and not any(x["meter"][k] for k in BAD) for x in rows):
            by[name] = dict(valid=False)
            raw[name] = 1.
            continue
        a = by[name] = stats(rows)
        check = independent(path,name,grid)
        assert all(abs(check[k]-a[k])<1e-10 for k in check)
        a.update(recount=check,valid=True)
        raw[name] = a["p"]
        if tag=="formal":
            assert len(a["groups"]["deck"])==8 and all(sum(c.values())==32 for c in a["groups"]["deck"].values())
            assert len(a["groups"]["matchup"])==64
            assert all(sum(c.values())==128 for key in ("seat","first") for c in a["groups"][key].values())
    out = dict(models=by,sha=r.digest(path),winner=None,protected=85)
    if tag=="formal":
        adj = holm(raw)
        ranks = []
        for name,a in by.items():
            a["adjusted"] = adj[name]
            a["qualified"] = a["valid"] and a["rate"]>.5 and adj[name]<.05
            if a["qualified"]:
                wins = [c["wins"] for c in a["groups"]["deck"].values()]
                ranks.append((a["wins"],sum(w>16 for w in wins),min(wins),-a["extras_ns"],name))
        if ranks:
            out["winner"] = max(ranks)[-1]
        if len(names)==2 and all(a["valid"] for a in by.values()):
            out["contrast"] = comparison(sets["R179"],sets["R180"])
        write(OUT/"formal.json",out)
        if out["winner"]:
            print("general",out["winner"])
            return
        summary = dict(plan=plan,formal=out,general=None,baseline="H_yn_all3")
    else:
        a = by[names[0]]
        if a["valid"]:
            out["held"] = general(data)
            if a["rate"]>=.5 and not any(v["severe"] for v in out["held"].values()):
                out["winner"] = names[0]
        summary = dict(plan=plan,formal=read(OUT/"formal.json"),general=out,baseline=out["winner"] or "H_yn_all3")
    write(OUT/"summary.json",summary)
    print(summary["baseline"])


if __name__=="__main__":
    evaluate(sys.argv[1])
