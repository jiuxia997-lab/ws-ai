"""Rotating per-root CPU timing. Full searches, no replay truncation."""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from r186_data import r, root, read, write, verify, REF
from r187_search import prepare, create, legacy, OUT, OLD, SHA, MARGINS

NAMES = "ABCDEFG"


def run(z, name):
    s = create(z["spec"], z["p"], name)
    f = z["frame"]
    t = time.perf_counter_ns()
    prior = r.wire.infer(r._MODEL, f, own_deck_ids=s.me_deck_ids)
    pick, info = legacy.checked(s, f, prior, z["view"])
    ms = (time.perf_counter_ns()-t)/1e6
    assert prior == z["prior"]
    ids = s.proposed
    seed = int(f["decision"])*1009+int(f["turn"])*37
    if info["searched"]:
        for j in ids:
            assert [b["seed"] for b in s.branches if b["index"]==j] == list(range(seed+1, seed+7))
    return dict(id=z["id"], ms=ms, extra=getattr(s,"extra_ms",0), gate=getattr(s,"gate_ms",0),
                pick=pick, ids=ids, width=getattr(s,"width",len(ids)), seed=seed,
                branches=len(s.branches), scores=info.get("scores",{}), changed_prior=False)


def cycle(i):
    z = root("dev", i)
    k = (i-4000)%7
    rows = {n:run(z,n) for n in NAMES[k:]+NAMES[:k]}
    a = rows["A"]
    for n in "CDEFG":
        b = rows[n]
        assert b["ids"][:len(a["ids"])] == a["ids"]
        assert all(b["scores"][j]==v for j,v in a["scores"].items())
        if b["ids"]==a["ids"]:
            assert b["pick"]==a["pick"]
    for x,y in ("CF","EG"):
        assert len(rows[x]["ids"])==len(rows[y]["ids"])
    return rows


def warm():
    prepare()
    return cycle(4000)


def main():
    prev = read(OLD/"plan.json")
    assert verify()["protected"]==85 and prev["parent"]==r.digest(r.CHAMP_CKPT)
    assert read(REF/"plan.json")["v4"]==r.digest(r.REPO/"trainer/sim/live_search.py")
    assert prev["decks"]=={k:r.digest(r.REPO/"decks/ch07"/f"{k}.txt") for k in prev["decks"]}
    OUT.mkdir()
    write(OUT/"plan.json",dict(probe=SHA, margins=MARGINS, parent=prev["parent"], decks=prev["decks"],
        dev=prev["schedule"]["dev"], reference=prev["rules"]["worlds"], workers=6,
        python=sys.version, torch=torch.__version__, numpy=np.__version__,
        configs="A v4 B R186-E C/D learned +1/+2 E adaptive F/G prior +1/adaptive",
        G1="Main C/E lower final regret and higher net than A and F/G respectively, fewer reliable misses vs A, keep >=95%, unchanged others, global mean <=1.5x A. Choose lowest regret then time.",
        G2="R185 permanent G2 incl unsupported shift <=.05, both keep >=95%, beat control net, mean <=1.5x, P95 target 800. Natural frequency weighted, paired loss reduction vs A and control, game cluster percentile 10000 seed187 two-sided 95% lower>0 for both.",
        smoke=[[1871030000+i,*s[1:]] for i,s in enumerate(prev["schedule"]["smoke"])]))
    t = time.monotonic()
    write(OUT/"cold.json",warm())
    print("warm",time.monotonic()-t,flush=True)
    for mode,indices in (("single",range(4000,4016)),("multi",range(4016,4256))):
        start = time.monotonic()
        with ProcessPoolExecutor(6,initializer=warm) as pool:
            stream = map(cycle,indices) if mode=="single" else pool.map(cycle,indices)
            data = []
            for i,row in enumerate(stream,1):
                data.append(row)
                if i%16==0:
                    print(mode,i,round(time.monotonic()-start,2),flush=True)
        write(OUT/f"{mode}.json",dict(rows=data,seconds=time.monotonic()-start))


if __name__=="__main__":
    main()
