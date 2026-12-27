"""Development contrasts, paired by root and clustered by source game."""
from collections import Counter
import numpy as np
from r185_metrics import score, summarize
from r186_data import read, write, load, root
from r187_search import OUT, OLD
from r187_bench import NAMES


def contrast(a,b):
    assert [x["id"] for x in a]==[x["id"] for x in b]
    games = sorted({x["seed"] for x in a})
    d = np.array([[sum(x["regret"]-y["regret"] for x,y in zip(a,b) if x["seed"]==g),
                   sum(x["seed"]==g for x in a)] for g in games])
    draws = np.random.default_rng(187).integers(len(games),size=(10000,len(games)))
    sums = d[draws].sum(1)
    gain = float(d[:,0].sum())
    costs = {k:sum(y[k]-x[k] for x,y in zip(a,b)) for k in ("width","branches","ms")}
    return dict(games=len(games),reduction=gain/len(a),
                ci=np.percentile(sums[:,0]/sums[:,1],[2.5,97.5]).tolist(),costs=costs,
                efficiency={k:gain/v if v>0 else None for k,v in costs.items()})


def stats(rows):
    result = summarize(rows)
    for field,group in (("kind","groups"),("deck","decks"),("mechanism","mechanisms"),(None,None)):
        for key,m in (result[group] if group else {"all":result["total"]}).items():
            sub = [x for x in rows if not field or x[field]==key]
            lost = [x for x in sub if x["out"]=="lost"]
            m.update(proposal=sum(x["proposal"] for x in sub)/len(sub),
                     fine=sum(x["fine"] for x in sub)/len(sub),
                     included=sum(x["included"] for x in sub),
                     added=Counter(x["added"] for x in sub),
                     lost_q=[sum(np.sign(x["delta"]).item()==s for x in lost) for s in (1,0,-1)],
                     extra_ms=sum(x["extra"] for x in sub)/len(sub),
                     gate_ms=sum(x["gate"] for x in sub)/len(sub))
            assert abs(m["proposal"]+m["fine"]-m["regret"])<1e-10
    return result


def evaluate():
    runs = [read(OUT/f"{k}.json") for k in ("single","multi")]
    seq = {n:[] for n in NAMES}
    historical = [read(OLD/f"probe-dev-{n}.json")["rows"] for n in "AE"]
    for i,rows in enumerate(runs[0]["rows"]+runs[1]["rows"],4000):
        z = root("dev",i)
        ref = load(OLD/f"dev/ref-{i}.pt")
        a = rows["A"]
        assert ref["valid"] and ref["v4"]==a["ids"]
        for n,old in zip("AB",historical):
            assert all(rows[n][k]==old[i-4000][k] for k in ("ids","pick","scores"))
        q = dict(zip(ref["ids"],ref["values"].mean((0,2))))
        for n,x in rows.items():
            m = score(z,ref,a,x,False)
            assert m["branches"]==x["branches"]
            top = max(q[j] for j in x["ids"])
            m.update(proposal=float(max(q.values())-top),fine=float(top-q[x["pick"]]),
                     included=a["pick"] in x["ids"],added=len(set(x["ids"])-set(a["ids"])),
                     extra=x["extra"],gate=x["gate"])
            seq[n].append(m)
    assert len(seq["A"])==256
    write(OUT/"scores.json",seq)
    metrics = {k:stats(v) for k,v in seq.items()}
    main = {k:[x for x in v if x["kind"]=="main_action"] for k,v in seq.items()}
    pairs = ["A"+n for n in NAMES[1:]]+["FC","GE","CE","FG"]
    contrasts = {a+b:contrast(main[a],main[b]) for a,b in pairs}
    g = {k:v["groups"]["main_action"] for k,v in metrics.items()}
    checks = {}
    for k,c in ("CF","EG"):
        x = g[k]
        checks[k] = dict(net=x["net"]>max(0,g[c]["net"]),keep=x["keep"]>=.95,
            regret=x["regret"]<min(g["A"]["regret"],g[c]["regret"]),
            misses=x["miss"]<g["A"]["miss"],unchanged=metrics[k]["non_target"]==1,
            time=metrics[k]["total"]["ms"]<=1.5*metrics["A"]["total"]["ms"])
    best = min(checks,key=lambda k:(not all(checks[k].values()),g[k]["regret"],g[k]["ms"]))
    result = dict(metrics=metrics,contrasts=contrasts,checks=checks,diagnostic=best,
        candidate=best if all(checks[best].values()) else None,
        throughput=[len(x["rows"])*7/x["seconds"] for x in runs])
    write(OUT/"development.json",result)
    print(best,checks)
    for k,x in g.items():
        print(k,x["gain"],x["lost"],x["miss"],x["regret"],metrics[k]["total"]["ms"])


if __name__=="__main__":
    evaluate()
