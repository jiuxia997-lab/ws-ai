"""Replay PERF-01 fixed roots only. No games or new schedules."""
import sys
import json
import pickle
import time
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import torch
import benchmark_live_search_v4 as bench
import world_batch as wb

run = bench.run
OUT = bench.OUT.parent / "perf02"


class Search(wb.BatchSearchMixin, run.CheckedSearch):
    pass


class Check:
    def __init__(self):
        self.counts = Counter()
        self.errors = Counter()
        self.policies = []
        self.leaves = []
        self.answers = [[] for _ in range(6)]

    def compare(self, name, x, y):
        self.counts[name] += 1
        if not torch.equal(x,y):
            self.counts[name + "_different"] += 1
            d = torch.where(x == y, 0., (x-y).abs())
            self.errors[name] = max(self.errors[name], float(d.max()))

    def policy(self, req, out):
        self.policies.append(hashlib.sha256(b''.join(t.numpy().tobytes() for t in out[:3])).hexdigest())
        ref = run._MODEL.policy_distribution(**req)
        for name, x,y in zip(("action","category","within"), ref, out):
            self.compare(name,x,y)
        self.compare("index", ref[0].argmax(),out[0].argmax())

    def value(self, states, scores):
        for s,v in zip(states.split(1),scores):
            self.leaves.append(hashlib.sha256(s.numpy().tobytes()).hexdigest())
            self.compare("critic",run._MODEL.critic(run._MODEL.critic_encoder(s)).squeeze(),v)

    def answer(self, req, ans):
        self.answers[self.index].append([req["p"],req["t"],ans])


def init(mode, audit=False):
    global batch, check
    bench.init()
    check = Check() if audit else None
    model = run._MODEL if mode in ("native","serial") else wb.cpu_model(run._MODEL)
    batch = wb.WorldBatch(model, batch_values=mode != "A", check=check)


@torch.inference_mode()
def one(root, mode):
    spec, event, (frame, prior, legal) = root
    if mode == "serial":
        return bench.search(root)
    p = spec[4]
    obj = Search(run._MODEL, run._DB, run._DECK_IDS[spec[p]], run._DECK_IDS[spec[3-p]],
                 k_det=6,max_cands=5)
    obj.batch = batch
    if check:
        check.answers = [[] for _ in range(6)]
    start = time.perf_counter()
    idx, info = obj.select_action(frame,prior)
    elapsed = time.perf_counter()-start
    info.pop("elapsed_ms")
    ok = (json.loads(json.dumps(info)) == {k:v for k,v in event["info"].items() if k!="elapsed_ms"}
          and obj.branches == event["branches"] and idx == event["index"]
          and obj.proposed == event["proposed"])
    if not ok and mode != "native":
        raise AssertionError((spec,event["decision"],check and check.errors))
    return dict(ms=elapsed*1000,kind=event["kind"],n=len(obj.branches),exact=ok)


def audit(mode,limit):
    init(mode, True)
    roots = bench.roots()[:limit]
    orig = run.ls.reconstruct_game_state
    worlds = []
    def captured(*args):
        gs, eng, p = orig(*args)
        zones = [[[(c.uid, c.id, c.face_up) for c in z.cards]
                  for z in (*q.zones.values(), *q.stage.values())] for q in gs.players]
        worlds.append(hashlib.sha256(repr((zones,gs.rng.getstate(),eng.rng.getstate())).encode()).hexdigest())
        return gs,eng,p
    run.ls.reconstruct_game_state = captured
    refs = json.loads((bench.OUT/"auditB.json").read_text())
    results = []
    for root,ref in zip(roots,refs):
        worlds.clear()
        check.leaves.clear()
        check.policies.clear()
        result = one(root,mode)
        assert worlds == ref["worlds"]
        if mode != "native":
            assert Counter(check.policies) == Counter(ref["policies"])
        if mode == "AB":
            assert check.leaves == ref["critic"]
        ordered = [[] for _ in range(6)]
        for i,b in enumerate(root[1]["branches"]):
            pos = sum(prev["steps"] for prev in root[1]["branches"][:i])
            ordered[i%6].extend(ref["answers"][pos:pos+b["steps"]])
        assert json.loads(json.dumps(check.answers)) == ordered
        results.append(result)
    data = dict(counts=check.counts, errors=check.errors, exact=sum(r["exact"] for r in results),
                calls={str(k):v for k,v in batch.counts.items()})
    print(data,flush=True)
    bench.save(OUT/f"audit_{mode}_{limit}_pinned.json", data)
    if mode != "native":
        assert not check.errors and len(results) == limit and data["exact"] == limit


def chunk(task):
    mode,roots = task
    one(roots[0],mode)
    batch.counts.clear()
    start = time.perf_counter()
    rows = [one(x,mode) for x in roots]
    return dict(start=start,end=time.perf_counter(),rows=rows,
                calls={str(k):v for k,v in batch.counts.items()},**bench.resources())


if __name__ == "__main__":
    mode, action, number, *tags = sys.argv[1:]
    n = int(number)
    if not __debug__ or mode not in ("serial","native","A","AB"):
        raise ValueError("invalid mode or disabled assertions")
    if action == "time" and (mode == "native" or not tags[0].isalnum()):
        raise ValueError("timing requires strict mode and a fresh label")
    if mode == "serial":
        assert run.REPO.resolve() == (OUT/"reference").resolve()
    if action == "audit":
        audit(mode,n)
    elif action == "time":
        roots = bench.roots()
        with ProcessPoolExecutor(n,initializer=init,initargs=(mode,)) as pool:
            chunks = list(pool.map(chunk,[(mode,roots[i::n]) for i in range(n)]))
        bench.save(OUT/f"{mode}_{n}_{tags[0]}.json",chunks)
        print(mode,n,max(x["end"] for x in chunks)-min(x["start"] for x in chunks))
