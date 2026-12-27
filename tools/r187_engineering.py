"""One engineering batch on the best development route, including on G1 stop."""
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import r185_match as match
from r185_result import audit
from r186_data import r, read, write, verify, load
from r187_search import OUT, OLD, prepare, create, SHA


def play(job):
    original = match.create
    try:
        match.create = create
        return match.play(job)
    finally:
        match.create = original


def smoke():
    name = read(OUT/"development.json")["diagnostic"]
    jobs = [(s,1+(i//2)%2,name,"D",True) for i,s in enumerate(read(OUT/"plan.json")["smoke"])]
    t = time.monotonic()
    with (OUT/"smoke.jsonl").open("x",encoding="utf8") as f, ProcessPoolExecutor(6,initializer=prepare) as pool:
        for i,row in enumerate(pool.map(play,jobs),1):
            print(name,i,row["valid"],round(time.monotonic()-t,1),row.get("trace","")[-300:],flush=True)
            print(json.dumps(row,ensure_ascii=False),file=f,flush=True)


def tests():
    modules = ("test_arena test_arenanet_v2 test_r147_arenanet_v3 test_r163_quest_features "
               "test_r172_live_search test_attack_risk test_effect_contracts test_effect_placement "
               "test_training_gate test_world_batch test_live_search_perf_equivalence").split()
    modules += sorted(p.stem for p in (r.REPO/"trainer/sim").glob("test_native_*.py"))
    modules += sorted(p.stem for p in (r.REPO/"tools").glob("test_r1[78]*.py") if p.name<="test_r187.py")
    for tag,args in (("engine",["trainer/sim/test_engine.py","--game-root","D:/CyberWS CH-0.7"]),
                     ("core",["-m","unittest","-v",*modules])):
        with (OUT/f"{tag}.log").open("xb") as f:
            code = subprocess.call([sys.executable,"-B",*args],stdout=f,stderr=f)
        print(tag,code,flush=True)


def natural():
    counts = Counter(load(p)["frame"]["t"] for p in (OLD/"dev").glob("186*.pt"))
    scores = read(OUT/"scores.json")
    result = {}
    for k,rows in scores.items():
        main = counts["main_action"]
        weights = [main/192 if x["kind"]=="main_action" else (sum(counts.values())-main)/64 for x in rows]
        def total(fn):
            return sum(w*fn(x) for w,x in zip(weights,rows))
        net = total(lambda x:(x["out"]=="gain")-(x["out"]=="lost"))
        result[k] = dict(per1000=net*1000/sum(weights),regret=total(lambda x:x["regret"])/sum(weights),
            keep=1-total(lambda x:x["out"]=="lost")/total(lambda x:x["out"] in ("kept","lost")))
    write(OUT/"natural.json",dict(population=counts,weighted=result))


def finish():
    dev = read(OUT/"development.json")
    plan = read(OUT/"plan.json")
    games = [json.loads(l) for l in (OUT/"smoke.jsonl").read_text("utf8").splitlines()]
    assert [(g["spec"],g["seat"],g["model"]) for g in games]==[
        (s,1+(i//2)%2,dev["diagnostic"]) for i,s in enumerate(plan["smoke"])]
    sm = audit(games)
    core = (OUT/"core.log").read_text("utf8",errors="replace")
    engine = (OUT/"engine.log").read_text("utf8",errors="replace")
    repair = OUT/"repair.log"
    rerun = repair.read_text("utf8") if repair.exists() else ""
    failed = re.findall(r"^(?:ERROR|FAIL): (.+)$",core,re.M)
    repaired = bool(failed and re.search(r"^OK\s*$",rerun,re.M)
                    and all(case+" ... ok" in rerun for case in failed)
                    and "skipped=" not in core)
    protected = verify()["protected"]
    checks = dict(engine="111 tests passed, 0 skipped" in engine,
        core=repaired or bool(re.search(r"^OK\s*$",core,re.M)),
        smoke=sm["valid"]==16 and not (sm["fb"] or sm["errors"] or sm["truncated"]),
        isolation=all(sm["checks"][k]==16 for k in ("candidate","v4")) and sm["checks"]["deck"]>0,
        assets=protected==85, frozen=r.digest(OLD/"probe-D.pt")==SHA and r.digest(r.CHAMP_CKPT)==plan["parent"])
    result = dict(plan=plan,development=dev,natural=read(OUT/"natural.json"),smoke=sm,
        protected=protected,initial_failures=failed,repaired=repaired,tests=int(re.search(r"Ran (\d+) tests",core)[1]),engineering=checks,
        G1=bool(dev["candidate"]),acceptance=None,formal_games=0,holdout_games=0)
    print(checks,sm["checks"],result["tests"])
    write(OUT/"summary.json",result)


if __name__=="__main__":
    for arg in sys.argv[1:]:
        {"smoke":smoke,"tests":tests,"natural":natural,"finish":finish}[arg]()
