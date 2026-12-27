"""R175 paired selection, one frozen holdout and independent disk recount."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
import sys

import numpy as np
import torch
from r175_generalist import OUT, BASE, WORKERS, a, game, init, r, read, write, verify
from r175_fit import PLAN, batch, check_frozen, compare, dataset, load, save


@lru_cache(None)
def policy(path,sha):
    assert r.digest(path)==sha
    return load(path)


def run_pair(job):
    path, sha, tag, spec = job
    model = policy(r.Path(path),sha)
    pair = []
    for seat in (1,2):
        row,_ = game(spec,model,seat)
        row.update(tag=tag,sha256=sha)
        pair.append(row)
    return pair


def stats(rows,specs,sha):
    assert len(rows)==2*len(specs)
    pairs = []
    breakdown = defaultdict(Counter)
    for i,spec in enumerate(specs):
        wins = 0
        for seat in (1,2):
            z = rows[2*i+seat-1]
            assert z["seat"]==seat and z["spec"]==spec and z["sha256"]==sha
            assert z["valid"] and z["fb"]==z["roots"]==0 and z["winner"] in (0,1)
            assert set(z["sources"]) <= {"model","forced"}
            won = int(z["winner"]==seat-1)
            wins += won
            for key in ("deck/"+spec[seat], "opponent/"+spec[3-seat],
                        "pair/"+spec[seat]+"/"+spec[3-seat], "seat/"+str(seat),
                        "first" if seat==spec[3] else "second"):
                breakdown[key]["n"] += 1
                breakdown[key]["wins"] += won
        pairs.append(wins)
    w,d,l = (pairs.count(i) for i in (2,1,0))
    n = w+l
    p = min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n)
    samples = np.random.default_rng(175).choice(pairs,(20000,len(pairs))).mean(1)/2
    ci = np.quantile(samples,[.025,.975]).tolist()
    return dict(wins=sum(pairs),losses=len(rows)-sum(pairs),rate=sum(pairs)/len(rows),
                pairs=[w,d,l],p=p,ci=ci,breakdown=breakdown)


def evaluate(pool,tag,ckpt,sha,stage):
    specs = PLAN["schedule"][stage]
    path = OUT/f"{tag}.jsonl"
    rows = []
    with path.open("x",encoding="utf8") as f:
        for pair in pool.map(run_pair,[(str(ckpt),sha,tag,x) for x in specs]):
            for row in pair:
                f.write(json.dumps(row)+"\n")
                f.flush()
                rows.append(row)
    result = stats(rows,specs,sha)
    print(tag,result["wins"],result["pairs"],result["p"],flush=True)
    return result


def dev(pool):
    heads = read(OUT/"heads.json")
    parent,merged = load(BASE),load(BASE)
    selected,results = [],{}
    for k,info in heads.items():
        if "path" not in info:
            continue
        m = evaluate(pool,"dev"+k,info["path"],info["sha256"],"dev")
        results[k] = m
        if m["rate"]>=.45:
            g = int(k)
            head = load(r.Path(info["path"]))
            check_frozen(head,parent,[g])
            merged.group_adapters[g].load_state_dict(head.group_adapters[g].state_dict())
            selected.append(g)
    if not selected:
        write(OUT/"dev.json",dict(results=results,selected=[]))
        return
    path = OUT/"merged.pt"
    merged = save(merged,path)
    changed = check_frozen(merged,parent,selected)
    for g,rows in dataset("smoke").items():
        ref = load(r.Path(heads[str(g)]["path"])) if g in selected else parent
        compare(merged,ref,batch(rows[:32]))
    sha = r.digest(path)
    results["merged"] = evaluate(pool,"dev_merged",path,sha,"dev")
    write(OUT/"dev.json",dict(results=results,selected=selected,changed=changed,
          candidate=sha, parent=r.digest(BASE),plan=r.digest(OUT/"plan.json")))


def recount(stage,result,excluded=()):
    rows = [json.loads(l) for l in (OUT/f"{stage}.jsonl").read_text().splitlines()]
    by_seed = defaultdict(list)
    for z in rows:
        if z["spec"][0] not in excluded:
            by_seed[z["spec"][0]].append(z["winner"]+1==z["seat"])
    counts = Counter(sum(x) for x in by_seed.values())
    assert [counts[2],counts[1],counts[0]]==result["pairs"]
    assert sum(map(sum,by_seed.values()))==result["wins"]
    from fractions import Fraction
    n = counts[2]+counts[0]
    extreme = sum(math.comb(n,k) for k in range(n+1) if abs(2*k-n)>=abs(counts[2]-counts[0]))
    assert float(Fraction(extreme,2**n))==result["p"]


def sampling():
    result = {}
    for tag in ("smoke","sample"):
        data = read(OUT/tag/"stats.json")
        rows = data["games"]
        result[tag] = dict(games=len(rows),seconds=data["seconds"],
            roots=sum(x["roots"] for x in rows),
            labels=sum(x["labels"] for x in rows if x["valid"]),
            excluded=[x["spec"] for x in rows if not x["valid"]])
    return result


def formal(pool):
    devinfo = read(OUT/"dev.json")
    assert devinfo["selected"] and devinfo["results"]["merged"]["rate"]>=.45
    assert devinfo["plan"]==r.digest(OUT/"plan.json")
    assert devinfo["parent"]==PLAN["parent"]==r.digest(BASE)
    path = OUT/"merged.pt"
    assert r.digest(path)==devinfo["candidate"]
    write(OUT/"frozen.json",dict(dev=r.digest(OUT/"dev.json"),**devinfo))
    results = {}
    with (OUT/"games.jsonl").open("xb") as f:
        for stage in ("seen","unseen"):
            results[stage] = evaluate(pool,stage,path,devinfo["candidate"],stage)
            recount(stage,results[stage])
            f.write((OUT/f"{stage}.jsonl").read_bytes())
    write(OUT/"summary.json",dict(plan=PLAN,sampling=sampling(),heads=read(OUT/"heads.json"),dev=devinfo,
          formal=results,protected_after=verify()["protected"]))


def finish_incomplete():
    """Account for invalid games without restarting or replacing any game."""
    frozen = read(OUT/"frozen.json")
    assert frozen["plan"]==r.digest(OUT/"plan.json") and frozen["candidate"]==r.digest(OUT/"merged.pt")
    results = {}
    raw = b""
    for stage in ("seen","unseen"):
        path = OUT/f"{stage}.jsonl"
        raw += path.read_bytes()
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        specs = PLAN["schedule"][stage]
        assert len(rows)==2*len(specs)
        for i,z in enumerate(rows):
            assert z["spec"]==specs[i//2] and z["seat"]==1+i%2 and z["tag"]==stage
            assert z["sha256"]==frozen["candidate"] and z["roots"]==0
        bad = [z for z in rows if not z["valid"]]
        excluded = {z["spec"][0] for z in bad}
        pairs = [z for z in rows if z["spec"][0] not in excluded]
        valid = [z for z in rows if z["valid"]]
        metrics = stats(pairs,[s for s in specs if s[0] not in excluded],frozen["candidate"])
        recount(stage,metrics,excluded)
        results[stage] = dict(metrics,eligible=not bad,invalid=bad,played=len(rows),
            valid=len(valid),valid_wins=sum(z["winner"]==z["seat"]-1 for z in valid),
            sources=dict(sum((Counter(z["sources"]) for z in rows),Counter())))
    combined = OUT/"games.jsonl"
    prefix = combined.read_bytes()
    assert raw.startswith(prefix)
    with combined.open("ab") as f:
        f.write(raw[len(prefix):])
    assert combined.read_bytes()==raw
    write(OUT/"summary.json",dict(plan=PLAN,sampling=sampling(),heads=read(OUT/"heads.json"),
        dev=frozen,formal=results,protected_after=verify()["protected"],
        decision="retain H_yn_all3; incomplete holdout pairs descriptive only",
        tests=dict(engine=111,core=248,core_skip_resolved="test_native_sync 7/7 with pinned A2",
                   r175=4,discovery=dict(total=527,errors=8,failures=2,skipped=1))))


if __name__=="__main__":
    if sys.argv[1]=="recount":
        finish_incomplete()
        sys.exit(0)
    with ProcessPoolExecutor(WORKERS,initializer=init) as pool:
        {"dev":dev,"test":formal}[sys.argv[1]](pool)
