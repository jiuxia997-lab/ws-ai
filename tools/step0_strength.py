"""Frozen paired raw-policy evaluation. Run once per stage."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import random
import re
import subprocess
import sys
import time
import traceback

from r180_candidate import Candidate
from r180_data import OUT as LAST, PREV, old, r, read, write, verify
from r180_screen import Policy, attach, public, record, report
from r179_raw import play

OUT = LAST.parent/"r180-strength"
HASH = dict(parent="c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86",
    R179="aa8cb92394497776478b4f142637f2efbb913ecc662f2339c74243a8b1d74d5f",
    R180="9e26ac26a26752f76e2be1ab4bbd04e00f4b901a517873ab028145219dc31f4e")
ENV = dict(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1")
RULES = dict(paired="two-sided exact sign, sweep pairs only, p=1 if none",
    intervals="20000 percentile resamples of physical pairs, seed 180700, 95%, shared indices for differences",
    family="Holm monotone adjusted p < .05 for all admitted candidates, invalid p=1",
    qualify="all valid 256/128, no violations, independent recount, win rate >.50, Holm significant",
    rank="higher wins, more controlled decks >16/32, higher worst controlled deck wins, lower extra_ns/target, R180",
    general="only winner; all valid 128/64, independently verified, >=.50, no severe regression",
    severe="any held deck with candidate minus parent win rate controlling same deck <= -.15 and paired exact two-sided p<.025 on those assignments",
    stop="no winner or failed general => keep H_yn_all3; no replacements",
    inference="r179_raw.play, r179_value.Policy or r180_candidate.Candidate, projected V3 both seats, deterministic greedy, original Masks/Moves and public_view",
    rules="CH-0.7 StrictEngine deck_reorder, clock audit, slot enabled, both seats protected, current native_sync FP64 retry")
BAD = ("teacher","unrepresented_teacher","heuristic","forbidden_fallback","fb","illegal_actions",
       "unknown_decision_source","unknown_winner","truncated","unexplained_errors","online_search_calls")


def hashes():
    files = dict(parent=r.CHAMP_CKPT,R179=PREV/"candidate.pt",R180=LAST/"candidate.pt")
    result = {k:r.digest(p) for k,p in files.items()}
    assert result==HASH and verify()["protected"]==85
    return result


def policies():
    return dict(R179=Policy(PREV/"candidate.pt"),R180=Candidate())


def schedule():
    seen = old.SEEN
    common = [(a,b,f) for a in seen for b in seen for f in (1,2)]
    hold = [(a,b,f) for h in old.NEW for x in seen[:7] for a,b in ((h,x),(x,h)) for f in (1,2)]
    hold += [(a,b,f) for a in old.NEW for b in old.NEW for f in (1,2)]
    assert len(common)==128 and len(hold)==64
    rng = random.Random(180700)
    result = {}
    for tag,start,grid in (("formal",2013700000,common),("general",2013800000,hold)):
        rng.shuffle(grid)
        result[tag] = [[start+i,*scenario] for i,scenario in enumerate(grid)]
    return result


def overlap(grid):
    seeds = {x[0] for rows in grid.values() for x in rows}
    assert len(seeds)==192
    counts = Counter()
    for i in range(171,181):
        for f in (LAST.parent/f"r{i}").rglob("*"):
            if f.suffix.lower() not in (".json",".jsonl",".csv",".txt"):
                continue
            counts[i]+=1
            data = f.read_bytes()
            assert not any(int(n) in seeds for n in re.findall(rb"(?<!\d)2013[78]\d{5}(?!\d)",data)),f
    return counts


def admission():
    summary = read(LAST/"summary.json")
    assert r.digest(LAST/"g2-records.json")==summary["offline_sha"]
    assert summary["valid"]==32 and all(v for k,v in summary["checks"].items() if k!="absorption")
    rows = attach("g2")
    assert len(rows)==3862
    raw = read(LAST/"g2-records.json")
    out = {}
    for name,policy in policies().items():
        selected = policy.ck["selected"]
        records = raw[name]
        for z,a in zip(rows,records,strict=True):
            b = record(z,policy.decide(public(z))[0])
            assert all(a[k]==b[k] for k in ("seed","number","indices","out","high","categories","deck","kind"))
        m = report(records)
        nt = [a for a in records if a["kind"] not in selected]
        nt_keep = sum(a["indices"][0]==a["indices"][1] for a in nt)/len(nt)
        shift = max(report([a for a in records if a["kind"]==k])["unsupported"] for k in {a["kind"] for a in records})
        ratio = m["net"]/max(1,m["changes"])
        passed = (m["net"]>0 and m["per1000"]>=8 and ratio>=.05 and m["keep"]>=.95 and
                  nt_keep>=.99 and m["positive"]>=6 and m["drop2"]>0 and shift<=.05)
        cuts = policy.ck["cuts"] if name=="R180" else {k:policy.ck["record"]["groups"][k]["cut"] for k in selected}
        out[name] = dict(metrics=m,non_target=nt_keep,nt_n=len(nt),shift=shift,ratio=ratio,
            passed=passed,selected=selected,cuts=cuts)
        print(name,m["net"],m["changes"],nt_keep,shift,passed,flush=True)
    return out


def commit():
    return subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()


def freeze():
    assert not subprocess.check_output(["git","status","--porcelain"])
    fingerprints = hashes()
    old.init()
    grid = schedule()
    history = overlap(grid)
    gates = admission()
    family = [k for k,v in gates.items() if v["passed"]]
    assert family
    decks = {k:r.digest(r.REPO/"decks"/"ch07"/f"{k}.txt") for k in old.SEEN+old.NEW}
    OUT.mkdir()
    write(OUT/"plan.json",dict(code=commit(),models=fingerprints,decks=decks,gates=gates,
        protected=85,family=family,workers=4,env=ENV,python=sys.version,rules=RULES,
        grid=grid,seat_order=[1,2],history_checked=history,overlap=0,
        g2=r.digest(LAST/"g2-records.json"),torch=old.torch.__version__))


def deny(*args,**kwargs):
    meter["online_search_calls"]+=1
    raise RuntimeError("prohibited search")


def init():
    global models
    old.init()
    models = policies()
    traced = r.traced_answer
    def trace(driver,req):
        side = "candidate" if req["p"]==seat else "parent"
        start = time.perf_counter_ns()
        answer,source = traced(driver,req)
        elapsed = time.perf_counter_ns()-start
        if source not in ("model","forced"):
            meter["unknown_decision_source"]+=1
            meter[source]+=1
            raise ValueError(source)
        meter.sources[side][source][req["t"]]+=1
        meter[side+"_"+source+"_ns"]+=elapsed
        return answer,source
    r.traced_answer = trace
    r.make_search = deny
    for key in ("select_action","_rollout_candidate","__init__"):
        setattr(r.ls.LiveWithinTurnSearcher,key,deny)


def game(job):
    global meter,seat
    name,spec,seat = job
    start = time.monotonic()
    meter = Counter({k:0 for k in BAD})
    meter.sources = {s:dict(model=Counter(),forced=Counter()) for s in ("candidate","parent")}
    meter.by_kind = defaultdict(Counter)
    try:
        g = play(spec,seat,models[name],meter)
    except Exception:
        g = dict(valid=False,winner=None,error=traceback.format_exc(),spec=spec,seat=seat)
    meter["fb"] = g.get("fb",0)
    meter["unknown_winner"] = int(g["winner"] not in (0,1))
    meter["unexplained_errors"] = int(not g["valid"])
    meter["truncated"] = int(g["winner"] is None)
    if g["valid"]:
        g.pop("rules",None)
    g.update(model=name,seconds=time.monotonic()-start,meter=meter,by_kind=meter.by_kind,
        calls=meter.sources,valid=g["valid"] and not any(meter[k] for k in BAD))
    return g


def run(tag):
    plan = read(OUT/"plan.json")
    assert plan["code"]==commit() and hashes()==plan["models"]
    names = plan["family"]
    if tag=="general":
        result = read(OUT/"formal.json")
        assert result["winner"] in names
        names = [result["winner"]]
    jobs = [(name,spec,p) for spec in plan["grid"][tag] for name in names for p in (1,2)]
    start = time.monotonic()
    valid = pairs = 0
    with (OUT/f"{tag}-games.jsonl").open("x",encoding="utf8") as f, ProcessPoolExecutor(
            plan["workers"],initializer=init) as pool:
        for n,g in enumerate(pool.map(game,jobs),1):
            f.write(json.dumps(g,ensure_ascii=False)+"\n")
            f.flush()
            valid+=int(g["valid"])
            if n%2:
                first = g["valid"]
            else:
                pairs+=int(first and g["valid"])
            if n%16==0 or not g["valid"]:
                print(tag,n,pairs,valid,round(time.monotonic()-start,1),g.get("error","")[:250],flush=True)
    hashes()


if __name__=="__main__":
    assert __debug__ and all(os.environ[k]==v for k,v in ENV.items())
    if sys.argv[1]=="freeze":
        freeze()
    else:
        run(sys.argv[1])

