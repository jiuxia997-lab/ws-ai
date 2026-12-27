"""Extract public features by deterministic teacher-free trajectory replay."""
from concurrent.futures import ProcessPoolExecutor
import sys
import time
import numpy as np
import torch
from r179_plan import OUT,HISTORY,read,old,r,write
from r178_roots import replay,a,Moves,shard
from r177_gate import menu
from action_relations import relations
from action_afterstate import afterstates,public_view


def group(act,frame):
    k = act["kind"]
    if k=="play_char" and frame["me"]["stage"][act["slot"]]:
        return "replace"
    return k


def extract(z,frame,guard):
    ids = z["proposed"]
    p = np.array(z["probabilities"],np.float32)
    base = np.column_stack((np.asarray(z["candidates"],np.float32),
        np.eye(len(a.ACTION_CATEGORIES),dtype=np.float32)[z["categories"]],p,np.log(p.clip(1e-30)),p==p.max()))
    valid = [True]*len(ids)
    if z["kind"]=="main_action":
        moves = guard.setdefault((z["turn"],z["seat"]),Moves())
        mask = moves.mask(z["order"])
        valid = [mask[i] for i in ids]
        assert mask[z["choice"]]
        moves.commit(z["order"][z["choice"]])
    start = time.perf_counter_ns()
    blocks = afterstates(frame,r._DB)
    elapsed = time.perf_counter_ns()-start
    details = []
    for i,item in enumerate(z["order"]):
        details.append((group(item,frame),item.get("slot"),(frame["cards"][i] or {}).get("id"),
                        item.get("instance"),z["categories"][i]))
    return dict(seed=z["spec"][0],deck=z["deck"],kind=z["kind"],number=z["decision"],
        raw=ids.index(z["raw"]) if z["raw"] in ids else -1,choice=ids.index(z["choice"]),
        high=z["changed"] and z["confidence"]>=.5,valid=valid,ids=ids,context=menu(z),
        base=base[ids],extra=relations(frame,r._DB)[ids],values=np.array([z["values"][i] for i in ids]),
        blocks={k:x[ids] for k,x in blocks.items()},ns=elapsed,
        bytes=sum(x.nbytes for x in blocks.values()),width=len(p),details=[details[i] for i in ids],
        original=details[z["raw"]],prior=p,allowed=mask if z["kind"]=="main_action" else [True]*len(p))


def build(job):
    part,spec = job
    dest = OUT/"features"/f"{spec[0]}.pt"
    if dest.exists():
        return len(torch.load(dest,weights_only=False))
    if part in ("train","dev"):
        labels = shard(spec)
    else:
        payload = torch.load(OUT/part/f"{spec[0]}.pt",weights_only=False)
        if not payload["game"]["valid"]:
            return 0
        labels = payload["rows"]
    guard,rows = {},[]
    def visit(z,frame,search):
        rows.append(extract(z,frame,guard))
    replay(spec,visit,records=labels,project_view=public_view)
    if part in ("train","dev"):
        archive = torch.load(HISTORY/"cache"/dest.name,weights_only=False)
        for x,y in zip(archive,rows,strict=True):
            for key in ("base","context","extra","values","ids","valid","raw","choice"):
                assert np.array_equal(x[key],y[key]),(spec,key)
    with dest.open("xb") as f:
        torch.save(rows,f)
    return len(rows)


def load(part):
    rows = []
    for spec in read(OUT/"plan.json")["parts"][part]:
        path = OUT/"features"/f"{spec[0]}.pt"
        if not path.exists():
            assert part in ("g1","g2") and not torch.load(OUT/part/path.name,weights_only=False)["game"]["valid"]
            continue
        rows.extend(torch.load(path,weights_only=False))
    return rows


if __name__=="__main__":
    (OUT/"features").mkdir(exist_ok=True)
    with ProcessPoolExecutor(6,initializer=old.init) as pool:
        for part in sys.argv[1:]:
            jobs = [(part,s) for s in read(OUT/"plan.json")["parts"][part]]
            print(part,sum(pool.map(build,jobs)),flush=True)
