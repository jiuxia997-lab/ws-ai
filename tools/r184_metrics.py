"""Paired root diagnostics. Never choose a new challenger on the validation batches."""
from collections import Counter,defaultdict
import sys
import torch
import numpy as np
from r184_search import OUT,read,CFG


def records(tag):
    selected = read(OUT/f"{tag}-plan.json")["indices"]
    rows = [z for p in sorted((OUT/tag).glob("*.pt")) for z in torch.load(p,weights_only=False)]
    assert sorted(z["idx"] for z in rows)==sorted(selected)
    return rows


def gaps(z,extras):
    if not extras:
        return None
    q = dict(zip(z["pool"],z["values"].mean(2).T))
    best = max(extras,key=lambda i:q[i][0])
    old = np.max([q[i] for i in z["base"]],axis=0)
    return best,q[best]-old


def confirmed(z,extras):
    result = gaps(z,extras)
    return bool(result and (result[1]>=CFG["gap"]).all())


def analyze(tag):
    rows = records(tag)
    good = [z for z in rows if z["valid"]]
    games = defaultdict(set)
    info = dict(n=len(rows),valid=len(good),games=len({z["game"] for z in good}),
        candidate_batches=sum(3*len(z["pool"]) for z in good),base=sum(len(z["base"]) for z in good),
        evaluated=sum(len(z["pool"]) for z in good),confirmed_games={})
    for mode in (("full","prior","diverse") if tag=="natural" else ("diverse",)):
        stats = Counter()
        types = Counter()
        offered = Counter()
        val = []
        for z in good:
            extras = [j for j in z["pool"] if j not in z["base"]] if mode=="full" else z[mode]
            offered.update(z["kinds"][j] for j in extras)
            result = gaps(z,extras)
            if result is None:
                continue
            j,d = result
            stats["eligible"]+=1
            if d[0]<CFG["gap"]:
                continue
            stats["discovery"]+=1
            val.append(float(d[1:].mean()))
            stats["one_repeat"]+=int(d[1]>=CFG["gap"])
            stats["negative_mean"]+=int(d[1:].mean()<0)
            if (d[1:]>=CFG["gap"]).all():
                stats["confirmed"]+=1
                k = z["kinds"][j]
                types[k]+=1
                if mode=="full":
                    games[k].add(z["game"])
        info[mode] = dict(stats,types=types,offered=offered,validation_mean=float(np.mean(val)) if val else None)
    info["confirmed_games"] = {k:len(v) for k,v in games.items()}
    return info


if __name__=="__main__":
    print(analyze(sys.argv[1]))

def paired_coverage():
    """Resample entire games, keeping all three proposal comparisons paired."""
    rows = [z for z in records("natural") if z["valid"]]
    games = defaultdict(lambda:np.zeros(5))
    joint = Counter()
    for z in rows:
        full = [j for j in z["pool"] if j not in z["base"]]
        x,y,b = [confirmed(z,ids) for ids in (z["prior"],z["diverse"],full)]
        assert len(z["prior"])==len(z["diverse"])
        joint["both" if x and y else "prior_only" if x else "diverse_only" if y else "neither"]+=1
        a = gaps(z,full)
        games[z["game"]]+=np.array([1,b,int(y)-int(x),
            b and a[0] in z["prior"],b and a[0] in z["diverse"]])
    mat = np.stack(list(games.values()))
    draws = mat[np.random.default_rng(184).integers(len(mat),size=(2000,len(mat)))].sum(1)
    return dict(joint=joint,full_hit_ci=np.percentile(draws[:,1]/draws[:,0],[2.5,97.5]).tolist(),
        diverse_minus_prior_ci=np.percentile(draws[:,2]/draws[:,0],[2.5,97.5]).tolist(),
        exact_discovery_hits=dict(prior=int(mat[:,3].sum()),diverse=int(mat[:,4].sum())))
