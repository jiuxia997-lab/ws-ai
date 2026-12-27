"""CPU PERF-01. Run from the trainer root with trainer/sim;tools on PYTHONPATH."""
import cProfile
import hashlib
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import psutil
if os.environ.get("PERF_REFERENCE"):
    ref = Path(os.environ["PERF_REFERENCE"])
    sys.path[:0] = [str(ref/"trainer/sim"), str(ref/"tools")]
import r174_audit_livesearch_v4 as run
import r174_gate_r as gate

OUT = run.BASE / "perf01"
HISTORY = run.BASE / "r174"
SMOKE = HISTORY / "gate_r_a8_retest_8779d86/smoke"
clock = time.perf_counter


def save(path, obj):
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, allow_nan=False)


def verify(tag):
    files = [p for p in HISTORY.rglob("*") if p.is_file()]
    save(OUT / (tag + ".json"), dict(protected=gate.protected(),
         history={str(p.relative_to(HISTORY)): run.digest(p) for p in files}))


def init():
    global startup
    start = clock()
    run._init_worker(str(run.CHAMP_CKPT))
    assert run._MODEL.feature_schema_version == 3
    startup = clock() - start


def resources():
    mem = psutil.Process().memory_info()
    return dict(pid=os.getpid(), load=startup, peak=mem.peak_wset,
                cards=len(run.a.features._CARD_FEAT_CACHE),
                quests=len(getattr(run._DB, "_quest_index", {})))


def game(task):
    spec, folder = task
    frames, answers = {}, []
    project, answer = run.project, run.a.ArenaDriver.answer

    def capture(eng, req, acts, number, search):
        frame, prior = project(eng, req, acts, number, search)
        if not search.reverse:
            frames[number] = (frame, prior, [a.answer for a in acts])
        return frame, prior

    def trace(driver, req):
        result = answer(driver, req)
        answers.append((req["p"], req["t"], result))
        return result

    run.project, run.a.ArenaDriver.answer = capture, trace
    cpu = time.process_time()
    try:
        row = run.play(spec, backend="serial") if hasattr(run, "make_search") else run.play(spec)
    finally:
        run.project, run.a.ArenaDriver.answer = project, answer
    row["cpu"] = time.process_time() - cpu
    key = f"{spec[0]}-{spec[4]}"
    # Local trusted snapshots only, never load external pickle files.
    with (folder / (key + ".pkl")).open("xb") as stream:
        pickle.dump((frames, answers), stream)
    save(folder / (key + ".json"), row)
    assert not row["errors"] and row["ended"] and not row["truncated"], key
    return dict(key=key, seconds=row["seconds"], cpu=row["cpu"], **resources())


def games(tag):
    specs = json.loads((SMOKE / "plan.json").read_text())["games"]
    assert len(specs) == 16 and {(s[0], s[4]) for s in specs} == {
        (1749000000+i, seat) for i in range(8) for seat in (1, 2)}
    assert all(s[-1] == "raw" for s in specs)
    folder = OUT / tag
    folder.mkdir()
    start = clock()
    with ProcessPoolExecutor(4, initializer=init) as pool:
        rows = list(pool.map(game, [(spec, folder) for spec in specs]))
    save(folder / "summary.json", dict(wall=clock()-start, rows=rows))


def roots():
    groups = {k: [] for k in gate.WINDOWS}
    for f in sorted((OUT / "baseline").glob("17*.json")):
        row = json.loads(f.read_text())
        with f.with_suffix(".pkl").open("rb") as stream:
            frames, _ = pickle.load(stream)
        for e in row["events"]:
            if e["source"] == "searched":
                data = frames[e["decision"]]
                groups[e["kind"]].append((row["spec"], e, data))
    selected = []
    for group in groups.values():
        group.sort(key=lambda x: sum(b["steps"] for b in x[1]["branches"]))
        assert len(group) >= 20
        selected.append([group[round(i*(len(group)-1)/19)] for i in range(20)])
    return [x for block in zip(*selected) for x in block]


def search(root):
    spec, e, (frame, prior, legal) = root
    p = spec[4]
    obj = run.CheckedSearch(run._MODEL, run._DB, run._DECK_IDS[spec[p]],
                            run._DECK_IDS[spec[3-p]], k_det=6, max_cands=5)
    start = clock()
    idx, info = obj.select_action(frame, prior)
    elapsed = clock()-start
    info.pop("elapsed_ms")
    assert json.loads(json.dumps(info)) == {k:v for k,v in e["info"].items() if k != "elapsed_ms"}
    assert idx == e["index"] and obj.proposed == e["proposed"]
    assert obj.branches == e["branches"] and prior["probabilities"] == e["probabilities"]
    assert frame["actions"] and len(legal) == e["legal"]
    return dict(ms=elapsed*1000, kind=e["kind"], n=len(obj.branches))


def chunk(batch):
    search(batch[0])
    cpu = time.process_time()
    start = clock()
    rows = [search(x) for x in batch]
    return dict(rows=rows, start=start, end=clock(), wall=clock()-start, cpu=time.process_time()-cpu, **resources())


def timing(tag, workers):
    start = clock()
    data = roots()
    recovery = clock()-start
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        rows = list(pool.map(chunk, [data[i::workers] for i in range(workers)]))
    save(OUT / (tag+".json"), dict(recovery=recovery, workers=rows))


def profile(tag):
    init()
    data = roots()
    search(data[0])
    profiler = cProfile.Profile()
    profiler.enable()
    for x in data[25:30] + data[50:55] + data[85:90]:
        search(x)
    profiler.disable()
    profiler.dump_stats(str(OUT / (tag+".prof")))


def audit(tag):
    init()
    data = roots()
    restore = run.ls.reconstruct_game_state
    policy = run._MODEL.policy_distribution
    answer = run.a.ArenaDriver.answer
    worlds, decisions, policies, inputs = [], [], [], []

    def world(*args):
        gs, eng, p = restore(*args)
        zones = [[[(c.uid, c.id, c.face_up) for c in z.cards]
                  for z in (*q.zones.values(), *q.stage.values())] for q in gs.players]
        worlds.append(hashlib.sha256(repr((zones, gs.rng.getstate(), eng.rng.getstate())).encode()).hexdigest())
        return gs, eng, p

    in_policy = False
    calls = 0

    def logits(*args, **kw):
        nonlocal in_policy
        in_policy = True
        result = policy(*args, **kw)
        in_policy = False
        policies.append(hashlib.sha256(b"".join(t.numpy().tobytes() for t in result[:3])).hexdigest())
        return result

    def trace(driver, req):
        result = answer(driver, req)
        decisions.append([req["p"], req["t"], result])
        return result

    def critic(module, args):
        nonlocal calls
        calls += 1
        if in_policy:
            return
        inputs.append(hashlib.sha256(args[0].numpy().tobytes()).hexdigest())

    run.ls.reconstruct_game_state = world
    run._MODEL.policy_distribution = logits
    run.a.ArenaDriver.answer = trace
    run._MODEL.critic_encoder.register_forward_pre_hook(critic)
    rows = []
    for root in data:
        spec, event, (frame, prior, legal) = root
        search(root)
        rows.append(dict(spec=spec, decision=event["decision"], legal=legal,
                         root=hashlib.sha256(pickle.dumps(frame)).hexdigest(),
                         worlds=worlds[:], answers=decisions[:], policies=policies[:],
                         critic=inputs[:], cumulative_calls=calls))
        for seq in (worlds, decisions, policies, inputs):
            seq.clear()
    save(OUT / (tag+".json"), rows)


if __name__ == "__main__":
    mode, tag, *args = sys.argv[1:]
    if not __debug__ or not tag.isascii() or not tag.isalnum():
        raise SystemExit("Use normal Python and a fresh alphanumeric label")
    if mode == "games" and tag not in ("baseline", "optimized"):
        raise SystemExit("Only the paired development runs are supported")
    if (OUT/(tag+".json")).exists() or (OUT/(tag+".prof")).exists():
        raise SystemExit("Existing evidence is read-only")
    if mode == "verify":
        verify(tag)
    elif mode == "games":
        games(tag)
    elif mode == "time":
        timing(tag, int(args[0]))
    elif mode == "profile":
        profile(tag)
    elif mode == "audit":
        audit(tag)
    else:
        raise SystemExit("Expected verify, games, time, profile or audit")
