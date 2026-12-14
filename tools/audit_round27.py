"""R27 paired diagnostics, never a training CLI. REPO RUN_ROOT OUTPUT"""
import sys
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
import subprocess

repo, base, out = map(Path, sys.argv[1:])
sys.path.insert(0,str(repo/"trainer/sim"))
import torch
import native_arena
import training_gate as g
import arena

pool = ("bd2","xingta","tuizi","airen")
ck = base/"r19/r19-test-v2.pt"
root = base/"client"
cache = None


def inputs():
    global cache
    if cache is None:
        torch.set_num_threads(1)
        db = arena.cards.CardDB(root/"Weiss Schwarz_Data/StreamingAssets/Cards")
        decks = arena.load_decks(db,root,pool)
        policy = sha256(ck.read_bytes()).hexdigest()
        g.require(policy == "fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e","fixture")
        model = native_arena.load_policy(ck)
        g.require(len(model.card_vocab)==79,"vocabulary")
        meta = dict(policy=policy, weights=g.weights(model), vocab=g.digest(model.card_vocab),
                    encoding=model.action_encoding, engine=arena.engine_fingerprint(),
                    effects=arena.effect_fingerprint(db,decks), decks_sha=g.digest(decks),
                    gate=sha256(Path(g.__file__).read_bytes()).hexdigest(),
                    runner=sha256(Path(__file__).read_bytes()).hexdigest(),
                    torch=str(torch.__version__), decisions=sorted(arena.LIVE_DECISIONS),
                    teacher=["mulligan","end_discard"], policy_mode="CPU multinomial selfplay",
                    version=subprocess.check_output(["git","-C",repo,"rev-parse","HEAD"]).decode().strip())
        cache = (db,decks,model,meta)
    return cache


def worker(job):
    db,decks,model,meta = inputs()
    g.require(all(job[k] == v for k,v in meta.items()),"worker version")
    return g.pack(g.collect(job,db,decks,model))


def run():
    out.mkdir(exist_ok=False)
    db,decks,model,meta = inputs()
    jobs = [dict(meta,episode=f"R27-D{i}",seed=270001+i,seat=i%2+1,first=1,
                 decks=[name,pool[(i+1)%4]],frozen=False) for i,name in enumerate(pool)]
    (out/"plan.json").write_bytes(g.canonical(jobs))
    runs = []
    for workers in (1,2):
        tick = time.perf_counter()
        batch = []
        with ProcessPoolExecutor(max_workers=workers) if workers>1 else nullcontext() as executor:
            pending = [executor.submit(worker,j) for j in jobs] if executor else []
            for i,job in enumerate(jobs):
                try:
                    packet = pending[i].result() if executor else worker(job)
                    record = g.unpack(packet)
                    g.check_results([record],[job])
                except Exception as exc:
                    record = dict(job=job,training_eligible=False,status="rejected",
                                  exception=[type(exc).__name__,str(exc)],reasons={"worker failure":1})
                    record["seal"] = g.digest(record)
                (out/f"w{workers}-{i}.json").write_bytes(g.canonical(record))
                batch.append(record)
        g.check_results(batch,jobs)
        runs.append([r["seal"] for r in batch])
        print(workers,round(time.perf_counter()-tick,3),flush=True)
        for r in batch:
            print(r["job"]["episode"],r.get("winner"),r.get("exception"),len(r.get("rows",[])),
                  len(r.get("rules",{})),r["reasons"],flush=True)
    print("identical",runs[0]==runs[1],"parameters",g.weights(model),flush=True)
    g.require(g.weights(model)==meta["weights"] and runs[0]==runs[1],"run mismatch")


if __name__ == "__main__":
    run()
