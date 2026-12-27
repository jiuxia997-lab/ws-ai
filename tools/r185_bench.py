"""Timed search on fixed public roots. Reference files never enter online workers."""
import sys
import time
import traceback
import torch
from concurrent.futures import ProcessPoolExecutor
from r185_roots import OUT,read,write,root,r
from r185_policy import create,checked,prepare


@torch.inference_mode()
def trial(job):
    tag,i,name,structure = job
    z = root(tag,i)
    search = create(z["spec"],z["p"],name,structure)
    frame = z["frame"]
    event = dict(id=i,valid=False)
    try:
        start = time.perf_counter_ns()
        pick,info = checked(search,frame,z["prior"],z["view"])
        elapsed = (time.perf_counter_ns()-start)/1e6
        ids = search.proposed
        width = getattr(search,"width",len(ids))
        base_seed = int(frame["decision"])*1009+int(frame["turn"])*37
        for j in ids:
            seeds = [b["seed"] for b in search.branches if b["index"]==j]
            if info["searched"]:
                assert seeds==list(range(base_seed+1,base_seed+7))
        event.update(valid=True,ms=elapsed,pick=pick,ids=ids,width=width,seed=base_seed,
            branches=len(search.branches),scores=info.get("scores",{}),
            changed_prior=getattr(search,"prior_changed",False))
    except Exception:
        event["error"] = traceback.format_exc()
    return event


def bench(tag,name,structure):
    jobs = [(tag,i,name,structure) for i in (range(128) if tag=="dev" else range(128,384))]
    prepare()
    start = time.monotonic()
    single = list(map(trial,jobs[:16]))
    single_s = time.monotonic()-start
    start = time.monotonic()
    with ProcessPoolExecutor(6,initializer=prepare) as pool:
        multi = list(pool.map(trial,jobs[16:]))
    multi_s = time.monotonic()-start
    rows = single+multi
    write(OUT/f"{tag}-{name}.json",dict(name=name,structure=structure,rows=rows,
        single_wall_s=single_s,multi_wall_s=multi_s,single_rps=16/single_s,multi_rps=len(multi)/multi_s))
    errors = [a["error"] for a in rows if not a["valid"]]
    print(tag,name,len(rows),len(errors),errors[0][-500:] if errors else "",flush=True)


if __name__=="__main__":
    tag = sys.argv[1]
    if tag=="initial":
        for name in "ABC":
            bench("dev",name,name)
    else:
        from r185_metrics import choose
        if tag=="D":
            best = choose("BC")
            bench("dev","D",best["name"])
            write(OUT/"selected.json",choose("BCD"))
        else:
            best = read(OUT/"selected.json")
            for name in ("A",best["name"]):
                bench("accept",name,best["structure"])
