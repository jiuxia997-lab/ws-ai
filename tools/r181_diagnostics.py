"""Read-only diagnostics. Position label uncertainty and indicative pair power."""
import json
from math import comb
import numpy as np
import torch
from r181_cache import OUT,read,verify


def positions(tag):
    stats = dict(opportunities=0,both=0,distinct=0,high=0,within_se=0,within_001=0)
    for z in torch.load(OUT/f"{tag}.pt",weights_only=False):
        i,j = z["raw"],z["choice"]
        a,b = (json.loads(z["keys"][k]) for k in (int(z["prior"].argmax()),z["ids"][j]))
        if not (a["kind"]==b["kind"]=="play_char" and a["instance"]==b["instance"] and a["slot"]!=b["slot"]):
            continue
        stats["opportunities"]+=1
        stats["high"]+=int(z["high"])
        if i>=0 and z["valid"][i] and z["valid"][j]:
            stats["both"]+=1
            stats["distinct"]+=int(not np.array_equal(z["space"][i],z["space"][j]))
            diff = z["values"][j]-z["values"][i]
            stats["within_se"]+=int(abs(diff.mean())<=diff.std(ddof=1)/np.sqrt(len(diff)))
            stats["within_001"]+=int(abs(diff.mean())<=.01)
    return stats


def power(pairs,delta,alpha):
    # Step 0 average sweep fraction. Per-pair score is 0, 1/2 or 1.
    rho = (49+53)/256
    rng = np.random.default_rng(181)
    n = rng.binomial(pairs,rho,size=50000)
    w = rng.binomial(n,.5+delta/rho)
    critical = {}
    for k in np.unique(n):
        k = int(k)
        tail = 0
        for j in range(k//2+1):
            tail+=comb(k,j)
            if 2*tail/2**k>=alpha:
                critical[k]=j-1
                break
    return float(np.mean(np.minimum(w,n-w)<=np.array([critical[k] for k in n])))


if __name__=="__main__":
    for tag in ("train","dev","g1","g2"):
        print(tag,positions(tag))
    for n in (128,256,384,512):
        print(n,[round(power(n,.05,a),4) for a in (.05,.025)])
    z = read(OUT/"summary.json")
    for m in ("A","B"):
        print(m,{k:sum(f[m]["unknown"][k] for f in z["folds"]) for k in ("n","gain","lost","third","net")})
    print(verify()["protected"])
