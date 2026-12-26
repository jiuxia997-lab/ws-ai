"""Paired component measurements on local PERF-01 development snapshots."""
import importlib.util
import json
import statistics
import sys
from time import perf_counter_ns

import benchmark_live_search_v4 as bench

run = bench.run
a = run.a


def reference_class():
    spec = importlib.util.spec_from_file_location(
        "perf_reference_arena", bench.OUT/"reference/trainer/sim/arena.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.ArenaNetV3


def measure(before, after, count):
    for op in (before, after):
        op()
    times = [[], []]
    for order in ((0, 1), (1, 0), (0, 1)):
        for i in order:
            op = (before, after)[i]
            start = perf_counter_ns()
            for _ in range(count):
                op()
            times[i].append((perf_counter_ns()-start)/count/1000)
    return times


@run.torch.inference_mode()
def main():
    bench.init()
    model = run._MODEL
    reference = reference_class()
    original = model.policy_distribution
    observe = a.observe
    samples, leaves = [], []
    calls = dict(hits=0, misses=0, maximum=0)
    digest = run.g.StrictEffects.program_digest

    def track(fx, body):
        cache = fx.program_digests
        calls["hits" if tuple(body) in cache else "misses"] += 1
        result = digest(fx, body)
        calls["maximum"] = max(calls["maximum"], len(cache))
        return result

    def capture(*args, **kw):
        if len(samples) < 12:
            samples.append((args, kw.copy()))
        return original(*args, **kw)

    def leaf(*args, **kw):
        if kw.get("state_only") and len(leaves) < 6:
            leaves.append((args, kw.copy()))
        return observe(*args, **kw)

    run.g.StrictEffects.program_digest = track
    model.policy_distribution = capture
    a.observe = leaf
    data = bench.roots()
    for root in data[50:55]:
        bench.search(root)
    run.g.StrictEffects.program_digest = digest
    model.policy_distribution = original
    a.observe = observe
    assert samples and leaves

    def actor(flag):
        return [original(*args, **dict(kw, actor_only=flag)) for args,kw in samples]

    for old,new in zip(actor(False), actor(True)):
        assert new[-1] is None and old[-1] is not None
        assert all(run.torch.equal(x,y) for x,y in zip(old[:3],new[:3]))

    def state(flag):
        return [observe(*args, **dict(kw, state_only=flag))[0] for args,kw in leaves]

    assert all(run.torch.equal(x,y) for x,y in zip(state(False),state(True)))
    timings = dict(actor=measure(lambda: actor(False),lambda: actor(True), 25),
                   leaf=measure(lambda: state(False),lambda: state(True), 150))

    args,kw = samples[0]
    states, candidates, ids = args
    x,ids,mask,cats,_ = model.canonical_menu(candidates,ids,kw["mask"],kw["categories"])
    inputs = (model, model.state_encoder(states), model.encode_candidates(x,ids), mask,cats)
    old = lambda: reference.interact(*inputs)
    new = lambda: a.ArenaNetV3.interact(*inputs)
    assert all(run.torch.equal(x,y) for x,y in zip(old(),new()))
    timings["adapter_interact"] = measure(old,new,500)
    fx = leaves[0][0][0].fx
    bodies = list(fx.program_digests)[:20]
    assert bodies
    timings["digest"] = measure(lambda: [run.g.digest(b) for b in bodies],
                                lambda: [fx.program_digest(b) for b in bodies],1000)
    def prior():
        spec, _, (frame, expected, _) = data[50]
        return run.wire.infer(model, frame, own_deck_ids=run._DECK_IDS[spec[spec[4]]])

    assert prior() == data[50][2][1]
    timings["wire_prior"] = measure(prior,prior,20)
    event = data[50][1]
    timings["json_event"] = measure(lambda: json.dumps(event, allow_nan=False),
                                    lambda: json.dumps(event, allow_nan=False),100)
    # Replay only the extra inverse search, without claiming full perturbation timing.
    spec, event, (frame, prediction, _) = data[50]
    p = spec[4]
    def probe(reverse):
        obj = run.CheckedSearch(model, run._DB, run._DECK_IDS[spec[p]],
                                run._DECK_IDS[spec[3-p]], k_det=6, max_cands=5)
        obj.reverse = reverse
        index, info = obj.select_action(frame, prediction)
        assert index == event["index"] and json.loads(json.dumps(info["scores"])) == event["info"]["scores"]
    timings["primary_reverse"] = measure(lambda: probe(False), lambda: probe(True), 1)
    bench.save(bench.OUT/"micro.json", dict(times_us=timings, cache=calls,
               samples=len(samples), leaves=len(leaves), bodies=len(bodies)))
    for k,(x,y) in timings.items():
        print(k,statistics.median(x),statistics.median(y))


if __name__ == "__main__":
    main()

