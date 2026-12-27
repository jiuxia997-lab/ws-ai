"""Targeted historical diagnostics, never counted in independent games."""
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import os
if os.getenv("R189_RECON"):
    sys.path.insert(0, os.environ["R189_RECON"])
    import effects  # preload isolated historical module before audit adds sim to sys.path
    import rules
    print(effects.__file__, rules.__file__)

import r188
from r188 import r

OUT = Path("D:/temp/ws-d11-native-9bfda18/r189-ac")


def zones(eng):
    return [{z: [(c.uid,c.id) for c in getattr(p, z).cards]
             for z in ("stock", "clock", "memory", "hand", "wr")} for p in eng.gs.players]


def reproduce(job):
    tag, spec = job
    step = r.search_step
    cls = r.ls.LiveWithinTurnSearcher
    branch = cls._branch_steps
    failures = []
    details = []
    pending = []
    fx = r.g.StrictEffects
    run = fx.run

    def observe(self, body, source, owner, *args, **kwargs):
        peek = any(x.strip().startswith("Peek ") for x in body)
        if peek:
            before = zones(self.eng)
        ctx = yield from run(self, body, source, owner, *args, **kwargs)
        if peek and self.gs.effect_zone.size and hasattr(self.eng, "episode") and str(self.eng.episode).startswith("r174-"):
            pending.append(dict(card=source.id, uid=source.uid, body=body, before=before,
                                after=zones(self.eng), floating=[c.uid for c in self.gs.effect_zone.cards]))
        return ctx
    fx.run = observe

    def watch(self, frame, idx, seed, audit, batch=None):
        gen = branch(self, frame, idx, seed, audit, batch)
        f = gen.gi_frame
        record = dict(candidate=idx, world_seed=seed, world=len(details)+1)
        try:
            value = yield from gen
            if value is not None and not audit.get("error"):
                return value
            return value
        except Exception as exc:
            record.update(exception=type(exc).__name__, stack=traceback.format_exc())
            raise
        finally:
            if "exception" in record or audit.get("error") or not audit.get("applied"):
                local = f.f_locals
                eng = local.get("eng")
                record.update(line=f.f_lineno, request=str(local.get("req"))[:800])
                if eng:
                    record.update(after=zones(eng), programs=str(getattr(eng, "programs", [])[-5:]),
                                  rules=dict(eng.rule_audit))
                details.append(record)

    def trace(eng, req, acts, number, search, event, probe):
        before = r.snapshot(eng.gs)
        details.clear()
        try:
            return step(eng, req, acts, number, search, event, probe)
        finally:
            if event.get("source") == "search_failure":
                failures.append(dict(decision=number, phase=req["t"], turn=eng.gs.turn_no,
                                     root_changed=before != r.snapshot(eng.gs), root=zones(eng),
                                     floating=[c.uid for c in eng.gs.effect_zone.cards], pending=pending[-1:],
                                     candidates=list(map(str, acts)), worlds=details.copy(),
                                     event=event, fallback="index" in event))

    r.search_step, cls._branch_steps = trace, watch
    try:
        row = r188.play(spec)
    finally:
        fx.run = run
        r.search_step, cls._branch_steps = step, branch
    row.pop("failed_searches", None)
    with (OUT / f"{tag}-{spec[0]}.json").open("x", encoding="utf8") as file:
        json.dump(dict(row=row, failures=failures), file, default=str)
    return spec, len(failures), row.get("trace"), row["seconds"]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    jobs = [(sys.argv[1], [1881000009+i, "tdc", dk, 1, 0, "v4"])
            for i, dk in enumerate(("wuyue", "dct"))]
    with ProcessPoolExecutor(2, initializer=r188.init) as pool:
        for result in pool.map(reproduce, jobs):
            print(result, flush=True)
