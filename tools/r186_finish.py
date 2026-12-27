"""Engineering evidence, fail-closed G2, and optional paired evaluation."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import re
import time
import numpy as np
import r185_match as match
import r185_result as results
from r186_net import create, prepare
from r186_data import OUT, REF, load, read, write, r, verify
from r186_eval import main


def play(job):
    original = match.create
    try:
        match.create = create
        return match.play(job)
    finally:
        match.create = original


def dispatch(tag,sel):
    plan = read(OUT/"plan.json")
    assert verify()["protected"]==85 and r.digest(r.CHAMP_CKPT)==plan["parent"]
    assert read(REF/"plan.json")["v4"]==r.digest(r.REPO/"trainer/sim/live_search.py")
    if tag=="formal":
        assert sel["passed"] and read(OUT/"accepted.json")["passed"]
    else:
        assert tag=="smoke"
    jobs = [(s,p,sel["name"],sel["structure"],tag=="smoke")
        for i,s in enumerate(plan["schedule"][tag])
        for p in ((1,2) if tag=="formal" else (1+(i//2)%2,))]
    start = time.monotonic()
    with (OUT/f"{tag}.jsonl").open("x",encoding="utf8") as file, ProcessPoolExecutor(
            6,initializer=prepare,initargs=(sel["stage"],)) as pool:
        for n,g in enumerate(pool.map(play,jobs),1):
            file.write(json.dumps(g,ensure_ascii=False)+"\n")
            file.flush()
            print(tag,n,g["valid"],round(time.monotonic()-start,1),g.get("trace","")[-250:],flush=True)


def coverage(tag):
    kinds,menus,quality = Counter(),Counter(),Counter()
    branches = repeats = 0
    paths = list((OUT/tag).glob("ref-*.pt"))
    for path in paths:
        item = load(path)
        assert item["valid"]
        v = item["values"]
        branches+=int(np.isfinite(v).sum())
        repeats+=int(len(v)>1)
        keys = [item["kinds"][i] for i in item["ids"]]
        kinds.update(keys)
        menus.update(set(keys))
        delta = v.mean(2)-v[:,[item["ids"].index(item["v4"][0])]].mean(2)
        for k,avg in enumerate(item["adv"]):
            if avg==0:
                grade = "tie"
            elif abs(avg)<.015:
                grade = "weak"
            elif np.isfinite(delta[:,k]).sum()<2 or not np.all(delta[:,k]*np.sign(avg)>=.015):
                grade = "uncertain"
            else:
                grade = "stable_positive" if avg>0 else "stable_negative"
            quality[grade]+=1
    games = read(OUT/tag/"games.json")
    assert all(g["valid"] and g["fb"]==0 for g in games)
    return dict(games=len(games),roots=len(paths),candidates=kinds,menus=menus,branches=branches,
                repeated_roots=repeats,quality=quality)


def gate(a,b,plan):
    x,y = a["total"],b["total"]
    old,new = map(main,(a,b))
    return dict(net=y["net"]>0,per1000=y["per1000"]>=8,per_change=y["net"]/max(1,y["changes"])>=.05,
        keep=y["keep"]>=.95,non_target=b["non_target"]>=.99,breadth=b["positive"]>=6,drop2=b["drop2"]>0,
        shift=all(g["unsupported"]<=.05 for g in b["groups"].values()),
        coverage=old["miss"]>0 and new["miss"]<=.8*old["miss"],
        regret=y["regret"]<x["regret"] and new["regret"]<old["regret"],
        latency=y["ms"]<=1.5*x["ms"] and y["search_ms"]<=1.5*x["search_ms"],
        complete=y["n"]==512 and len(b["decks"])==8 and y["games"]==len(plan["schedule"]["accept"]))


def finish(sel):
    plan = read(OUT/"plan.json")
    smoke = results.audit(results.games("smoke"))
    counts = (OUT/"core.log").read_text("utf8",errors="ignore")
    tests = re.search(r"Ran (\d+) tests",counts)
    engine = (OUT/"engine.log").read_text("utf8",errors="ignore")
    protected = verify()["protected"]
    checks = dict(G1=sel["passed"],protected=protected==85,engine="111 tests passed, 0 skipped" in engine,
        core=bool(tests and re.search(r"^OK\s*$",counts,re.M)),
        smoke=smoke["valid"]==16 and not smoke["fb"] and not smoke["errors"] and not smoke["truncated"],
        isolation=all(smoke["checks"].get(k,0)>0 for k in ("candidate","v4","deck")),
        frozen=r.digest(r.REPO/"trainer/sim/live_search.py")==read(REF/"plan.json")["v4"]
            and r.digest(r.CHAMP_CKPT)==plan["parent"])
    acceptance = None
    if sel["passed"]:
        acceptance = read(OUT/"acceptance.json")
        checks.update(gate(acceptance["A"],acceptance[sel["name"]],plan))
    dev = read(OUT/(sel["stage"]+".json"))
    subset = acceptance or dev["results"]
    a,b = subset["A"],subset[sel["name"]]
    result = dict(plan=plan,development=dev,acceptance=acceptance,smoke=smoke,checks=checks,
        coverage={tag:coverage(tag) for tag in ("train","dev","accept") if (OUT/tag).exists()},
        fit=read(OUT/(sel["stage"]+"-fit.json")),tests=int(tests[1]) if tests else 0,
        protected=protected,candidate=sel["name"],passed=all(checks.values()),
        miss_reduction=(main(a)["miss"]-main(b)["miss"])/max(1,main(a)["miss"]),
        latency_ratio=b["total"]["ms"]/a["total"]["ms"],p95_goal=b["total"]["percentiles"][1]<=800,
        formal_games=0)
    write(OUT/("accepted.json" if result["passed"] else "summary.json"),result)
    print(checks,flush=True)
    return result["passed"]


if __name__=="__main__":
    results.OUT = OUT
    selected = read(OUT/"selected.json")
    if not (OUT/"smoke.jsonl").exists():
        dispatch("smoke",selected)
    if finish(selected):
        dispatch("formal",selected)
        results.formal()
