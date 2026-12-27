"""Independent-reference gate and conditional paired result."""
from collections import Counter,defaultdict
import json
import sys
import re
import torch
import numpy as np
from r185_roots import OUT,read,write,verify,r
from r185_metrics import measure
from step0_stats import exact,independent,split,won


def games(tag):
    rows = [json.loads(l) for l in (OUT/f"{tag}.jsonl").read_text("utf8").splitlines()]
    specs = read(OUT/"plan.json")["schedule"][tag]
    expected = [(s,p) for i,s in enumerate(specs) for p in ((1,2) if tag=="formal" else (1+(i//2)%2,))]
    assert [(x["spec"],x["seat"]) for x in rows]==expected
    return rows


def audit(rows):
    checks = sum((Counter(x["checks"]) for x in rows),Counter())
    costs = {k:sum((Counter(x["cost"][k]) for x in rows),Counter()) for k in ("candidate","v4")}
    return dict(games=len(rows),valid=sum(x["valid"] for x in rows),checks=checks,cost=costs,
        fb=sum(x["fb"] for x in rows),truncated=sum(x["truncated"] for x in rows),
        errors=sum(len(x["errors"]) for x in rows),sources=sum((Counter(x["sources"]) for x in rows),Counter()))


def gate():
    sel = read(OUT/"selected.json")
    plan = read(OUT/"plan.json")
    smoke = audit(games("smoke"))
    counts = (OUT/"core.log").read_text("utf8",errors="ignore")
    tests = re.search(r"Ran (\d+) tests",counts)
    engine = (OUT/"engine.log").read_text("utf8",errors="ignore")
    results = {}
    for name in ("A",sel["name"]):
        results[name],rows = measure("accept",name)
        write(OUT/f"scored-{name}.json",rows)
    a,b = [v["expanded"] for v in results.values()]
    old,new = [g["groups"]["main_action"] for g in (a,b)]
    x,y = a["total"],b["total"]
    ratio = y["ms"]/x["ms"]
    reduction = (old["miss"]-new["miss"])/max(1,old["miss"])
    protected = verify()["protected"]
    checks = dict(G1=sel["g1"],net=y["net"]>0,per1000=y["per1000"]>=8,
        per_change=y["net"]/max(1,y["changes"])>=.05,keep=y["keep"]>=.95,
        non_target=b["non_target"]>=.99,breadth=b["positive"]>=6,drop2=b["drop2"]>0,
        shift=all(g["unsupported"]<=.05 for g in b["groups"].values()),
        coverage=reduction>=.20,regret=y["regret"]<x["regret"] and new["regret"]<old["regret"],
        latency=ratio<=1.5,protected=protected==85,engine="111 tests passed, 0 skipped" in engine,
        core=bool(tests and re.search(r"^OK\s*$",counts,re.M)),
        smoke=smoke["valid"]==16 and not smoke["fb"] and not smoke["errors"] and not smoke["truncated"],
        isolation=all(smoke["checks"].get(k,0)>0 for k in ("candidate","v4","deck")),
        frozen=r.digest(r.REPO/"trainer/sim/live_search.py")==plan["v4"] and r.digest(r.CHAMP_CKPT)==plan["parent"],
        complete=y["n"]==256 and len(b["decks"])==8 and y["games"]==16)
    result = dict(plan=plan,development=sel,acceptance=results,smoke=smoke,checks=checks,
        timing="ms and percentiles always refer to measured expanded runs. Equal is a prefix replay, not independently timed. Acceptance A and C span sessions.",
        reference_branches={tag:18*sum(len(torch.load(f,weights_only=False)["ids"])
            for f in (OUT/tag).glob("ref-*.pt")) for tag in ("dev","accept")},
        tests=int(tests[1]) if tests else 0,protected=protected,candidate=sel["name"],
        passed=all(checks.values()),miss_reduction=reduction,latency_ratio=ratio,
        regret_saved_per_extra_branch=y["delta"]/max(1,y["branches"]-x["branches"]),
        p95_goal=y["percentiles"][1]<=800,formal_games=0)
    write(OUT/("accepted.json" if result["passed"] else "summary.json"),result)
    print(checks,flush=True)


def formal():
    result = read(OUT/"accepted.json")
    rows = games("formal")
    out = audit(rows)
    protected = verify()["protected"]
    out["qualified"] = False
    if out["valid"]==256 and not out["fb"] and protected==85:
        scores = [won(a)+won(b) for a,b in zip(rows[::2],rows[1::2])]
        w,l = scores.count(2),scores.count(0)
        p = exact(w,l)
        check = independent(OUT/"formal.jsonl",result["candidate"],result["plan"]["schedule"]["formal"])
        assert check["wins"]==sum(scores) and check["sweeps"]==w and check["loss_pairs"]==l and abs(check["p"]-p)<1e-10
        boot = np.random.default_rng(185).choice(scores,(20000,len(scores))).mean(1)/2
        by = defaultdict(lambda:defaultdict(Counter))
        for row in rows:
            for k,v in split(row).items():
                by[k][v].update(wins=won(row),losses=1-won(row))
        out.update(wins=sum(scores),rate=sum(scores)/256,pairs=len(scores),p=p,recount=check,
            ci=np.percentile(boot,[2.5,97.5]).tolist(),by=by,qualified=sum(scores)>128 and p<.05)
    result.update(formal_games=len(rows),formal=out,protected=protected)
    write(OUT/"summary.json",result)
    print(out.get("wins"),out.get("p"),out["qualified"])


if __name__=="__main__":
    (gate if sys.argv[1]=="gate" else formal)()
