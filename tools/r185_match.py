"""Paired simulator match dispatcher. Search adapters are scoped to the worker game."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import copy
import json
import sys
import time
import traceback
from r185_policy import checked,prepare,create,V5
from r185_roots import OUT,r,read,write,project,verify


def play(job):
    spec,seat,name,structure,smoke = job
    sources,checks = Counter(),Counter()
    cost = {k:Counter() for k in ("candidate","v4")}
    made = []
    def factory(*args,**kwargs):
        p = len(made)+1
        search = create(spec,p,name if p==seat else "A",structure)
        made.append(search)
        return search

    def step(eng,req,acts,number,search,event,probe):
        v5 = isinstance(search,V5)
        role = "candidate" if v5 else "v4"
        assert v5==(req["p"]==seat)
        test = smoke and req["t"]=="main_action" and not checks[role]
        if test:
            gs = r.snapshot(eng.gs)
            replica = copy.copy(search)
            replica.reverse = True
        start = time.perf_counter_ns()
        frame,prior = r.project(eng,req,acts,number,search)
        view = project(frame,eng,acts) if v5 and req["t"]=="main_action" else None
        mid = time.perf_counter_ns()
        pick,info = checked(search,frame,prior,view)
        elapsed = time.perf_counter_ns()-mid
        assert 0<=pick<len(acts) and all(prior["mask"])
        event.update(index=pick,decision=number,source="searched" if info["searched"] else "prior")
        cost[role].update(calls=1,candidates=len(search.proposed),branches=len(search.branches),
            search_ns=elapsed,projection_ns=mid-start,changed=int(info["changed"]))
        if test:
            assert r.snapshot(eng.gs)==gs
            event["isolation_pending"] = True
            with r.perturb(eng,req,checks,include_faces=True):
                other = r.a.enumerate_actions(eng,req)
                alt,pred = r.project(eng,req,other,number,replica)
                visible = project(alt,eng,other) if v5 else None
                assert frame==alt and frame.stage_state==alt.stage_state and prior==pred and view==visible
                assert [a.answer for a in acts]==[a.answer for a in other]
                j,answer = checked(replica,alt,pred,visible)
                order = lambda b:(b["index"],b["seed"])
                assert j==pick and info.get("scores")==answer.get("scores")
                assert sorted(search.branches,key=order)==sorted(replica.branches,key=order)
            assert r.snapshot(eng.gs)==gs
            checks[role]+=1
            del event["isolation_pending"]
        return acts[pick].answer

    original = r.make_search,r.search_step
    r.make_search,r.search_step = factory,step
    try:
        row = r.play([*spec,seat,"v4"])
    except Exception:
        row = dict(events=[],winner=None,ended=False,truncated=True,errors=["exception"],trace=traceback.format_exc())
    finally:
        r.make_search,r.search_step = original
    sources.update(e.get("source","unknown") for e in row["events"])
    fb = sum(v for k,v in sources.items() if k not in ("model","forced","searched","prior"))
    valid = bool(row["ended"] and not row["truncated"] and row["winner"] in (0,1)
                 and not row["errors"] and not fb and len(made)==2)
    row.update(spec=spec,seat=seat,model=name,valid=valid,fb=fb,sources=sources,checks=checks,cost=cost)
    if valid:
        row.pop("events")
        row.pop("rules")
    return row


def run(tag):
    assert tag in ("smoke","formal")
    plan = read(OUT/"plan.json")
    sel = read(OUT/"selected.json")
    if tag=="formal":
        gate = read(OUT/"accepted.json")
        assert gate["passed"] and sel["g1"] and gate["candidate"]==sel["name"]
    assert verify()["protected"]==85 and plan["parent"]==r.digest(r.CHAMP_CKPT)
    assert plan["v4"]==r.digest(r.REPO/"trainer/sim/live_search.py")
    specs = plan["schedule"][tag]
    jobs = [(spec,p,sel["name"],sel["structure"],tag=="smoke") for i,spec in enumerate(specs)
            for p in ((1,2) if tag=="formal" else (1+(i//2)%2,))]
    start = time.monotonic()
    ok = 0
    with (OUT/f"{tag}.jsonl").open("x",encoding="utf8") as file, ProcessPoolExecutor(6,initializer=prepare) as pool:
        for n,g in enumerate(pool.map(play,jobs),1):
            file.write(json.dumps(g,ensure_ascii=False)+"\n")
            file.flush()
            ok+=g["valid"]
            if n%4==0 or not g["valid"]:
                print(tag,n,ok,round(time.monotonic()-start,1),g.get("trace","")[-300:],flush=True)


if __name__=="__main__":
    run(sys.argv[1])
