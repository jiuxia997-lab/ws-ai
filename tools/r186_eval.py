"""Run each fixed-width and extended search independently, then score by whole game."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import sys
import time
import numpy as np
from r185_metrics import score, summarize
from r186_data import OUT, START, r, read, write, load, root, sample
from r186_net import legacy, prepare, create, train


def trial(job):
    tag,i,name,structure = job
    z = root(tag,i)
    search = create(z["spec"],z["p"],name,structure)
    f = z["frame"]
    t = time.perf_counter_ns()
    prior = r.wire.infer(r._MODEL,f,own_deck_ids=search.me_deck_ids)
    mid = time.perf_counter_ns()
    pick,info = legacy.checked(search,f,prior,z["view"])
    end = time.perf_counter_ns()
    assert prior==z["prior"]
    ids = search.proposed
    seed = int(f["decision"])*1009+int(f["turn"])*37
    for j in ids:
        if info["searched"]:
            assert [b["seed"] for b in search.branches if b["index"]==j]==list(range(seed+1,seed+7))
    return dict(id=i,ms=(end-t)/1e6,search_ms=(end-mid)/1e6,extra=getattr(search,"extra_ms",0),
        pick=pick,ids=ids,width=getattr(search,"width",len(ids)),seed=seed,
        branches=len(search.branches),scores=info.get("scores",{}),changed_prior=False,
        ranking=getattr(search,"ranking",{}))


def bench(tag,stage,names,structure=None):
    jobs = [(tag,i,name,structure or name) for i in range(START[tag],START[tag]+(256 if tag=="dev" else 512))
            for name in names]
    prepare(stage)
    with ProcessPoolExecutor(6,initializer=prepare,initargs=(stage,)) as pool:
        for name in names:
            part = [job for job in jobs if job[2]==name]
            start = time.monotonic()
            single = list(map(trial,part[:16]))
            mid = time.monotonic()
            multi = list(pool.map(trial,part[16:]))
            end = time.monotonic()
            record = dict(name=name,structure=structure or name,rows=single+multi,
                single_rps=16/(mid-start),multi_rps=len(multi)/(end-mid))
            write(OUT/f"{stage}-{tag}-{name}.json",record)
            print(stage,tag,name,len(record["rows"]),round(end-start,2),flush=True)


def detail(z,ref,a,b):
    assert ref["valid"] and ref["v4"]==a["ids"]
    item = score(z,ref,a,b,False)
    ids = ref["ids"]
    q = ref["values"].mean((0,2))
    fine = [ids.index(j) for j in b["ids"]]
    top = q[fine].max()
    gap = q.max()-top
    item.update(proposal=float(gap),fine=float(top-q[ids.index(item["pick"])]),
        optimal=bool(gap==0),low=z["prior"]["probabilities"][item["target"]]<.05,
        extra=b["extra"],search_ms=b["search_ms"],cross=0,correct_cross=0.)
    if z["view"] is not None:
        ranking = {int(i):v for i,v in b["ranking"].items()}
        # A/B expose lists, so all omitted candidates tie.
        if not ranking:
            ranking = {j:-b["ids"].index(j) if j in b["ids"] else -len(ids) for j in ids}
        v = ref["values"].mean(2)
        for i,j in combinations(range(len(ids)),2):
            if ref["kinds"][ids[i]]==ref["kinds"][ids[j]]:
                continue
            diff = v[:,i]-v[:,j]
            if diff.min()>=.015 or diff.max()<=-.015:
                item["cross"]+=1
                delta = (ranking[ids[i]]-ranking[ids[j]])*diff[0]
                item["correct_cross"]+=1. if delta>0 else .5 if delta==0 else 0.
    return item


def diagnostic(rows):
    games = sorted({x["seed"] for x in rows})
    keys = ("proposal","fine","regret")
    sums = np.array([[sum(x[k] for x in rows if x["seed"]==g) for k in keys]+
                     [sum(x["seed"]==g for x in rows)] for g in games])
    draws = np.random.default_rng(186).integers(len(games),size=(4000,len(games)))
    boot = sums[draws].sum(1)
    losses = {k:dict(mean=float(sums[:,i].sum()/len(rows)),
        ci=np.percentile(boot[:,i]/boot[:,3],[2.5,97.5]).tolist()) for i,k in enumerate(keys)}
    low = [x for x in rows if x["low"] and x["reliable"]]
    opt = [x["fine"] for x in rows if x["optimal"]]
    pairs = sum(x["cross"] for x in rows)
    return dict(losses=losses,when_optimal_in_list=[len(opt),float(np.mean(opt)) if opt else None],
        recall_at_k=sum(x["reachable"] for x in rows)/len(rows),
        low=[sum(x["reachable"] for x in low),len(low)],cross_pairs=pairs,
        cross_acc=sum(x["correct_cross"] for x in rows)/pairs if pairs else None,
        extra_ms=sum(x["extra"] for x in rows)/len(rows),search_ms=sum(x["search_ms"] for x in rows)/len(rows))


def measure(stage,tag,name):
    data = read(OUT/f"{stage}-{tag}-{name}.json")
    rows = []
    for a,b in zip(read(OUT/f"{stage}-{tag}-A.json")["rows"],data["rows"],strict=True):
        i = a["id"]
        rows.append(detail(root(tag,i),load(OUT/tag/f"ref-{i}.pt"),a,b))
    write(OUT/f"{stage}-{tag}-{name}-scores.json",rows)
    result = summarize(rows)
    result["total"].update(diagnostic(rows))
    for group,field in (("groups","kind"),("mechanisms","mechanism"),("decks","deck")):
        for key,v in result[group].items():
            v.update(diagnostic([x for x in rows if x[field]==key]))
    result.update(single_rps=data["single_rps"],multi_rps=data["multi_rps"])
    return result


def main(v):
    return v["groups"]["main_action"]


def gate(a,b):
    x,y = main(a),main(b)
    changes = [k for k,v in b["mechanisms"].items() if v["reliable"]>=5 and
               v["miss"]<a["mechanisms"][k]["miss"]]
    delta = (y["recall"] or 0)-(x["recall"] or 0)
    old,new = [m["losses"]["proposal"]["mean"] for m in (x,y)]
    return dict(sample=y["n"]>=128 and y["reliable"]>=20,
        improved=delta>=.05 or (old>0 and new<=.90*old),guard=delta>=-.02 and new<=1.05*old,
        breadth=len(changes)>=2,changes=y["changes"]>=4,net=y["net"]>0,
        regret=y["regret"]<x["regret"],keep=y["keep"]>=.95,non_target=b["non_target"]==1)


def develop(stage):
    n = 512 if stage=="probe" else len(read(OUT/"train/roots.json"))
    if not (OUT/f"{stage}-fit.json").exists():
        train(stage,n)
    assert read(OUT/f"{stage}-fit.json")["n"]==n
    bench("dev",stage,"ABCD")
    res = {k:measure(stage,"dev",k) for k in "ABCD"}
    checks = {k:gate(res["A"],res[k]) for k in "CD"}
    def order(k):
        m = main(res[k])
        return not all(checks[k].values()),m["regret"],m["losses"]["proposal"]["mean"],k
    best = min("CD",key=order)
    bench("dev",stage,"E",best)
    res["E"] = measure(stage,"dev","E")
    checks["E"] = gate(res["A"],res["E"])
    passed = all(checks[best].values())
    name = min((best,"E"),key=order) if passed else best
    outcome = dict(stage=stage,passed=passed,name=name,structure=best,checks=checks,results=res)
    write(OUT/f"{stage}.json",outcome)
    print(stage,name,checks,flush=True)
    return outcome


if __name__=="__main__":
    outcome = develop("probe")
    if outcome["passed"]:
        sample("expand")
        outcome = develop("full")
    write(OUT/"selected.json",{k:v for k,v in outcome.items() if k!="results"})
    if outcome["passed"]:
        sample("accept")
        names = "".join(dict.fromkeys(["A",outcome["structure"],outcome["name"]]))
        bench("accept","full",names,outcome["structure"])
        write(OUT/"acceptance.json",{k:measure("full","accept",k) for k in names})
