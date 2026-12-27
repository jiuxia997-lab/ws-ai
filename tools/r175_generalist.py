"""R175. Run freeze, smoke, sample, fit, dev and test in that order."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import random
import sys
import time
import traceback

import torch
import numpy as np
import r174_audit_livesearch_v4 as r
from r174_verify import verify

a = r.a
OUT = r.BASE / "r175"
BASE = r.CHAMP_CKPT
SEEN = tuple(r.DECKS)
NEW = ("bd2", "airen")
r.DECK_POOL = list(SEEN + NEW)
POL = r.POLICIES["v4"]
WORKERS = 8


def write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=1)


def read(path):
    return json.loads(path.read_text("utf8"))


def init():
    r._init_worker(BASE)
    assert r.wb.supports_v4(r._MODEL)
    assert all(torch.isfinite(x).all() for x in r._MODEL.state_dict().values())


def freeze():
    init()
    rng = random.Random(175)
    schedule = {}
    grid = [(x, y, first) for x in SEEN for y in SEEN for first in (1, 2)]
    unseen = [(x, y, first) for z in NEW for w in SEEN[:7]
              for x, y in ((z, w), (w, z)) for first in (1, 2)]
    unseen += [(x, y, first) for x in NEW for y in NEW for first in (1, 2)]
    # Rotate opponents so every seen deck faces held-out cards.
    unseen[0:4] = [(x, y, f) for x, y in ((NEW[0], SEEN[-1]), (SEEN[-1], NEW[0])) for f in (1, 2)]
    for i, (tag, rows) in enumerate([
            ("smoke", rng.sample(grid, 12)), ("sample", grid * 2),
            ("dev", [(x, SEEN[(j+k) % len(SEEN)], 1+(k+j)%2)
                     for k in (0, 1, 3) for j, x in enumerate(SEEN)]),
            ("seen", grid), ("unseen", unseen)]):
        rng.shuffle(rows)
        schedule[tag] = [[1759200000+i*10000+j, x, y, first]
                         for j, (x, y, first) in enumerate(rows)]
    data = a.load_checkpoint(BASE)
    assert data["network_version"] == data["feature_schema_version"] == 3
    assert all(r._DECK_IDS[k] == v for k, v in r._DECKS.items())
    write(OUT/"plan.json", dict(schedule=schedule, protected=verify()["protected"],
          parent=r.digest(BASE), policy=POL, engine=a.engine_fingerprint(),
          effects=a.effect_fingerprint(r._DB, r._DECKS), decks=r._DECKS,
          unknown={k: sorted(set(v)-set(r._MODEL.card_lookup)) for k,v in r._DECKS.items()},
          python=sys.version, torch=torch.__version__, numpy=np.__version__,
          config=dict(seed=175, lr=0.0005, epochs=8, patience=2, batch=64),
          primary="seen paired wins", secondary="unseen paired wins",
          test="two-sided exact sign; pair bootstrap 95%, seed 175",
          runtime="greedy ZERO_TEACHER_SCOPE, raw, swap controllers 1/2",
          select="validation CE improves, agreement retention >=90%, dev >= 45%"))


def route(model, row):
    c = torch.tensor([row["categories"]])
    m = torch.tensor([row["mask"]])
    groups = model._cat_to_group[c[m]].unique()
    if len(groups) == 1:
        return int(groups[0])
    # Mixed menus use the first valid category AFTER model canonicalization.
    _, _, valid, cats, _ = model.canonical_menu(torch.tensor([row["candidates"]]),
        torch.tensor([row["card_ids"]]), m, c)
    return int(model._cat_to_group[cats[valid][0]])


def label(prior, search, idx, info):
    scores = info["scores"]
    values = {i: {} for i in scores}
    for b in search.branches:
        assert b["applied"] and all(src in ("forced","model") for _,_,src in b["answers"])
        values[b["index"]][b["seed"]] = b["value"]
    seeds = sorted(values[idx])
    assert len(seeds) == 6 and set(scores) == set(search.proposed)
    v = {i: [z[k] for k in seeds] for i,z in values.items()}
    assert all(abs(sum(v[i])/6-q) < 1e-7 for i,q in scores.items())
    other = max((i for i in scores if i != idx), key=scores.get)
    delta = np.subtract(v[idx], v[other])
    gap, sd = float(delta.mean()), float(delta.std(ddof=1))
    raw = int(np.argmax(prior["probabilities"]))
    return dict(prior, group=route(r._MODEL, prior), raw=raw, choice=idx,
                changed=idx != raw, proposed=search.proposed, q=scores, worlds=seeds,
                values=v, gap=gap, sd=sd, confidence=max(0.,gap)/(abs(gap)+.015+sd/math.sqrt(6)),
                source="WorldChecked/v4", valid=True)


@torch.inference_mode()
def game(spec, model=None, seat=0, probe=False, driver_cls=a.ArenaDriver):
    seed, x, y, first = spec
    gs = r.ls.TrackedState(r._DB, [r._DECKS[x], r._DECKS[y]], seed=seed)
    gs.moves = []
    eng = r.g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = eng.slot_enabled = True
    eng.protected_seats = {1,2}
    eng.rule_audit = Counter()
    eng.episode = f"r175-{seed}-{seat}"
    eng.rows = [{"seq":0}]
    eng.attack_observer = lambda *_: None
    drivers, searches = {}, {}
    for p in (1,2):
        drivers[p] = driver_cls(eng, model if p == seat else r._MODEL,
            torch.Generator().manual_seed(seed+p), record=False, greedy=True,
            model_decisions=a.ZERO_TEACHER_SCOPE)
        if not seat:
            searches[p] = r.make_search(r._MODEL,r._DB,r._DECK_IDS[spec[p]],
                                        r._DECK_IDS[spec[3-p]],POL)
            assert isinstance(searches[p],r.WorldChecked)
    rows, checked, sources = [], set(), Counter()
    result = dict(spec=spec, seat=seat, valid=False, sources=sources, winner=None)
    gen = eng.play_game(first_player=first-1)
    number = 0
    req = next(gen)
    try:
        for step in range(2048):
            kind, p = req["t"], req["p"]
            acts = None
            if not seat and kind in POL["windows"] and gs.turn == p-1:
                acts = a.enumerate_actions(eng,req)
                assert acts
            if acts and len(acts)>1:
                number += 1
                search = searches[p]
                frame, prior = r.project(eng,req,acts,number,search)
                if probe and kind not in checked:
                    event = {}
                    r.search_step(eng,req,acts,number,search,event,True)
                    idx, info = event["index"], event["info"]
                    if "isolation" in event:
                        checked.add(kind)
                else:
                    idx, info = search.select_action(frame,prior)
                assert 0 <= idx < len(acts)
                if info["searched"]:
                    row = label(prior,search,idx,info)
                    row.update(spec=spec, turn=gs.turn_no, phase=r.ls.PHASE_FOR_DECISION[kind],
                               decision=number, deck=spec[p])
                    rows.append(row)
                    sources["searched"] += 1
                else:
                    assert not info.get("reason") and len(search.proposed)==1, info
                    sources["prior"] += 1
                answer = acts[idx].answer
            else:
                answer, src = r.traced_answer(drivers[p],req)
                sources[src] += 1
                assert src in ("model","forced")
            eng.rows.append({"seq":step})
            try:
                req = gen.send(answer)
            except StopIteration:
                assert gs.game_over and gs.winner in (0,1) and gs.turn_no <= 200
                assert not any("safety limit" in k for k in eng.rule_audit)
                result.update(valid=True,winner=gs.winner,fb=0)
                break
    except Exception:
        result["error"] = traceback.format_exc()
    result.update(roots=number, labels=len(rows), turns=gs.turn_no,
                  rules=dict(eng.rule_audit), isolation=sorted(checked))
    return result, rows


def sample(job):
    tag, spec = job
    path = OUT/tag/f"{spec[0]}.pt"
    if path.exists():
        old = torch.load(path, weights_only=False)
        assert old["game"]["spec"] == spec
        return old["game"]
    result, rows = game(spec,probe=tag=="smoke")
    tmp = path.with_suffix(".partial")
    torch.save(dict(game=result,rows=rows if result["valid"] else []), tmp)
    tmp.rename(path)
    return result


def collect(tag):
    plan = read(OUT/"plan.json")
    assert plan["parent"] == r.digest(BASE)
    specs = plan["schedule"][tag]
    (OUT/tag).mkdir(exist_ok=True)
    start = time.monotonic()
    with ProcessPoolExecutor(WORKERS,initializer=init) as pool:
        games = []
        for i,g in enumerate(pool.map(sample, [(tag,x) for x in specs]),1):
            games.append(g)
            if i%8==0 or i==len(specs):
                elapsed = time.monotonic()-start
                print(tag,i,sum(x["valid"] for x in games),sum(x["labels"] for x in games),
                      round(elapsed,2),round(elapsed*(len(specs)/i-1)),flush=True)
    write(OUT/tag/"stats.json",dict(seconds=elapsed,games=games))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "freeze":
        freeze()
    else:
        collect(cmd)
