"""C2 only. No replays in the production schedule."""
import gzip
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from collections import Counter

import torch
import r189 as run
import r189_report as report
import training_cert as cert
from r189 import r, put, read, r188

OLD = run.PREVIOUS.with_name("r189-ac2")
OUT = OLD.with_name("r189-ac3")
CONTROL = OUT/"frozen"
POOL = "tuizi xingta airen_v2 hyj mxd 8ytjll gay jukufll tdc dct".split()
run.OUT = report.OUT = OUT
run.CONTROL = report.CONTROL = CONTROL
run.DECKS = report.DECKS = POOL


def schedule():
    # Four full round robins and twelve distinct extras. Two matching
    # rounds per holdout split plus nine matches from two more rounds.
    rounds = []
    wheel = POOL.copy()
    for _ in range(9):
        rounds.append(list(zip(wheel[:5],reversed(wheel[5:]))))
        wheel = [wheel[0],wheel[-1],*wheel[1:-1]]
    pairs = [(a,b,"train") for row in rounds*4 for a,b in row]
    pairs += [(a,b,"train") for a,b in rounds[0]+rounds[1]+rounds[2][:2]]
    for offset,split in [(0,"dev"),(45,"diagnostic")]:
        for j in range(offset,offset+19):
            a,b,_ = pairs[j]
            pairs[j] = (a,b,split)
    rng = random.Random(18942)
    buckets = {s:[p for p in pairs if p[2]==s] for s in ("train","dev","diagnostic")}
    for values in buckets.values():
        rng.shuffle(values)
    games,splits = [],[]
    for k in range(12):
        block = []
        for s,n in (("dev",1+(k%2==0 or k==1)),("diagnostic",1+(k%2==1 or k==0))):
            block.extend(buckets[s].pop() for _ in range(n))
        block.extend(buckets["train"].pop() for _ in range(16-len(block)))
        rng.shuffle(block)
        for a,b,split in block:
            seed = cert.FIRST_SEED+len(splits)
            splits.append(split)
            games.extend([[seed,a,b,1,0,"v4"],[seed,b,a,1,0,"v4"]])
    assert len(games)==384 and not any(buckets.values())
    return games,splits


def original(i):
    return json.loads(gzip.decompress((OLD/f"C{i:04d}.audit.gz").read_bytes()))


def reproduce():
    OUT.mkdir(exist_ok=True)
    ids = (76,77,104,105)
    plan = dict(stage="R",workers=4,games=[original(i)["game"]["spec"] for i in ids],
                eligible=POOL,blocked={},rules=cert.RULES,version=cert.VERSION,freeze="diagnostic")
    run.collect(plan,0,4,OUT,run.game,run.init)
    compared = {}
    for pos,i in enumerate(ids):
        g,_,ys = report.inspect(plan,pos)
        now = json.loads(gzip.decompress((OUT/f"R{pos:04d}.audit.gz").read_bytes()))
        before = original(i)
        end = g["terminal"]["move"]
        compared[str(i)] = dict(old=before["game"]["errors"],new=g["data_status"],winner=g["winner"],
            terminal=g["terminal"],same_moves_to_terminal=before["moves"][:end]==now["moves"][:end],
            moves_removed=len(before["moves"])-len(now["moves"]),
            answers_removed=len(before["answers"])-len(now["answers"]),
            worlds=sum("terminal" in b for e in now["events"] for b in e.get("branches",[])))
        print(i,compared[str(i)],flush=True)
    put(OUT/"comparison.json",compared)


if __name__=="__main__" and sys.argv[1]=="reproduce":
    reproduce()

BASE_SHA = "160f8de8cd55c4f837e63593adc4127222b01d73424fe86ac886d44ce859b749"


def seed_check():
    import re
    files = set()
    for d in OLD.parent.iterdir():
        if not re.fullmatch(r"r(?:[0-9]{1,2}|1[0-8][0-9])(?:[-_].*)?|r189-ac2?",d.name):
            continue
        for pattern in ("*plan*.json","*schedule*.json*","*seed*.json*","*manifest*.json","summary.json"):
            files.update(d.glob(pattern))
            files.update(d.glob("*/"+pattern))
    files.update(p for p in CONTROL.parents[1].glob("r189-ac*/[AC]-plan.json") if p.parent in (OLD,run.PREVIOUS))
    files.update(p for p in Path("tools").glob("r1[0-8]*.py"))
    forbidden = set(range(cert.FIRST_SEED,cert.FIRST_SEED+192))
    for p in files:
        data = p.read_bytes().replace(b"_",b"")
        assert all(int(n) not in forbidden for n in re.findall(rb"1894200[0-9]{3}",data)),p
    assert OLD/"C-plan.json" in files
    return dict(files=len(files),first=min(forbidden),last=max(forbidden),overlap=0)


def freeze():
    games,splits = schedule()
    if (OUT/"C-plan.json").exists():
        plan = read(OUT/"C-plan.json")
        assert plan["games"]==games and plan["splits"]==splits and plan["rules"]==cert.RULES
        resume = OUT/"C-continuation.json"
        if resume.exists():
            revised = read(resume)
            assert revised["original_plan"]==cert.digest(OUT/"C-plan.json")
            assert revised["games"]==games and revised["splits"]==splits
            return revised
        head = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
        if head!=plan["freeze"]:
            assert len(list(OUT.glob("C????.start")))==64
            assert len(list(OUT.glob("C????.terminal.json")))==64
            assert r188.verify()["protected"]==85
            plan.update(previous_freeze=plan["freeze"],freeze=head,resume_index=64,
                        original_plan=cert.digest(OUT/"C-plan.json"),
                        change="Do not open a static sweep once reverse damage ends the game")
            put(resume,plan)
        return plan
    assert r188.verify()["protected"]==85
    assert cert.digest(OLD/"manifest.json")==BASE_SHA
    base = read(OLD/"manifest.json")["plan"]
    assert base["eligible"]==POOL and all(not base["blocked"][d] for d in POOL)
    assert base["parent"]==run.PARENT and base["policy"]==json.loads(json.dumps(r.POLICIES["v4"]))
    check = seed_check()
    CONTROL.mkdir(exist_ok=True)
    run.init()
    for kind in ("dictionary","controls"):
        p = OLD/"frozen"/(kind+".json")
        assert cert.digest(p)==base[kind]
        data = read(p)
        subset = {key:data[key] for key in POOL}
        if kind=="dictionary":
            for deck in subset.values():
                for cid,c in deck["cards"].items():
                    index = r._MODEL.card_lookup.get(cid,0)
                    c.update(model_id=index,model_known=bool(index))
        if (CONTROL/p.name).exists():
            assert read(CONTROL/p.name)==subset
        else:
            put(CONTROL/p.name,subset)
    plan = dict(schema=2,block_games=32,stage="C",games=games,splits=splits,
        parent=run.PARENT,policy=base["policy"],rules=cert.RULES,version=cert.VERSION,
        blocked={d:[] for d in POOL},eligible=POOL,seeds=check,
        freeze=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        dictionary=cert.digest(CONTROL/"dictionary.json"),controls=cert.digest(CONTROL/"controls.json"),
        workers=6,dataset="R189-C2-v1")
    put(OUT/"C-plan.json",plan)
    return plan


def validate(plan,i):
    gid = f"C{i:04d}"
    assert read(OUT/(gid+".start"))==plan["games"][i]
    g,xs,ys = report.inspect(plan,i)
    audit,source = [json.loads(gzip.decompress((OUT/(gid+"."+k+".gz")).read_bytes()))
                    for k in ("audit","source")]
    for key in ("moves","answers","events","programs"):
        assert source[key]==audit[key],(gid,key)
    if g["data_status"]=="REJECT":
        # Retain original failure, never reuse any sample or re-run this seed.
        failures = source["failures"]
        assert i<plan.get("resume_index",0) and failures and audit["failures"]==failures
        assert all("line 990, in perform_attack" in f["stack"] and
                   "ValueError: continuous: condition or path" in f["stack"] for f in failures)
        return g,0
    t = g["terminal"]
    assert cert.terminal_valid(t,g["winner"]) and t["answers"]==len(audit["answers"])
    assert t["tail"]==[m[1:] for m in audit["moves"][t["move"]:]]
    assert not g["violations"] and not g["branch_errors"] and not source["failures"],gid
    worlds = sum("terminal" in b for e in audit["events"] for b in e.get("branches",[]))
    return g,worlds


def generate():
    plan = freeze()
    isolated = {}
    for start in range(0,384,32):
        stop = start+32
        marker = OUT/f"block-{stop//32:02d}.json"
        if marker.exists():
            isolated.update(read(marker)["isolated"])
            continue
        pending = [i for i in range(start,stop) if not (OUT/f"C{i:04d}.terminal.json").exists()]
        assert not any((OUT/f"C{i:04d}.start").exists() for i in pending),"started task missing terminal"
        for _,group in itertools.groupby(enumerate(pending),lambda x:x[1]-x[0]):
            ids = [i for _,i in group]
            run.batch(plan,ids[0],ids[-1]+1)
        labels = {}
        worlds = 0
        for i in range(start,stop):
            g,w = validate(plan,i)
            worlds += w
            if g["data_status"]!=cert.READY:
                if g["data_status"]!="REJECT":
                    assert not g["errors"] and not g["failed_searches"],g["id"]
                for j in (i,i^1):
                    isolated[f"C{j:04d}"]=g["id"]+str(g["cert"]["reasons"])
            labels[g["id"]]=g["samples"]
        if start==0 and not (OUT/"pilot-stats.json").exists():
            report.publish(plan,32,"pilot",quarantine=isolated)
        block = dict(stop=stop,accepted=len(labels.keys()-isolated.keys()),worlds=worlds,
                     samples=sum(labels[k] for k in labels.keys()-isolated.keys()),
                     isolated=isolated,elapsed=time.time()-(OUT/"C-plan.json").stat().st_mtime)
        put(marker,block)
        print(block,flush=True)
    if not (OUT/"manifest-stats.json").exists():
        report.publish(plan,384,"manifest",quarantine=isolated)


if __name__=="__main__" and sys.argv[1]=="generate":
    generate()
