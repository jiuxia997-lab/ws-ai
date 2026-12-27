"""R174 simulation only. One explicit group, formal runs locked."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse
import copy
import hashlib
import io
import pickle
import traceback
import json
import math
import os
from pathlib import Path
import sys
import time
import torch

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONUTF8"] = "1"
os.environ["WS_GAME_ROOT"] = r"D:\CyberWS CH-0.7"
torch.set_num_threads(1)

REPO = Path(__file__).resolve().parent.parent
BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
CHAMP_CKPT = BASE / "r171" / "decoupled_heads" / "r171c_v3_H_yn_all3.pt"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
from r174_protocol import DECKS
import arena as a  # noqa: E402
import cards  # noqa: E402
import world_batch as wb
import live_search as ls  # noqa: E402
import training_gate as g  # noqa: E402
import native_arena as wire
import r174_wire
import r172_validate_live_search_ab as r172  # noqa: E402

from r174_gate_r import RAW_OUT, check_execution, WORKERS, POLICIES, git, inputs, plan, require, save
from r174_verify import digest
from r174_observer_pairs import perturb

DECK_POOL = list(DECKS)

_DB = None
_DECKS = None
_DECK_IDS = None
_MODEL = None


def _init_worker(ckpt_path: str, *, engine_v2=False):
    global _DB, _DECKS, _DECK_IDS, _MODEL
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards", engine_v2=engine_v2)
    _DECKS = a.load_decks(_DB, root, DECK_POOL)
    _DECK_IDS = {dk: ls.load_deck_ids(REPO / "decks" / "ch07" / f"{dk}.txt") for dk in DECK_POOL}
    _MODEL = wire.load_policy(Path(ckpt_path), sync_a2=True,
        v2_sha256="c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86")


def traced_answer(driver, req):
    before = driver.decision_sources.copy()
    answer = driver.answer(req)
    delta = driver.decision_sources - before
    require(sum(delta.values()) == 1, "unaccounted answer")
    return answer, next(iter(delta))[1]


class CheckedSearch(ls.LiveWithinTurnSearcher):
    traced_answer = staticmethod(traced_answer)
    reverse = False

    def _propose_candidates(self, frame, probs):
        self.proposed = super()._propose_candidates(frame, probs)
        return self.proposed

    def _evaluation_order(self, cands):
        return reversed(cands) if self.reverse else cands

    def _rollout_candidate(self, frame, cand_idx, det_seed):
        rec = dict(index=cand_idx, seed=det_seed, answers=[], applied=False, prefix=False)
        self.branches.append(rec)
        self.branch_audit = rec
        try:
            value = super()._rollout_candidate(frame, cand_idx, det_seed)
            if value is None:
                rec.setdefault("error", "unmatched")
            elif not math.isfinite(value):
                raise ValueError("nonfinite branch")
            rec["value"] = value
            return value
        except Exception as exc:
            rec["error"] = ("candidate" if isinstance(exc, ls.CandidateMismatch) else
                            "illegal_frame" if isinstance(exc, ls.PublicFrameMismatch) else "branch_exception")
            raise
        finally:
            rec["steps"] = len(rec["answers"])
            self.branch_audit = None

    def select_action(self, frame, result):
        self.branches, self.proposed = [], []
        return super().select_action(frame, result)


class WorldChecked(wb.SixWorldSearcher, CheckedSearch):
    """Use the same checked selection and isolation probes as the serial runner."""


def make_search(model, db, own, opponent, policy, *, backend="auto"):
    """Select the execution path once per seat, never on a failed rollout."""
    if backend not in ("auto", "serial"):
        raise ValueError(f"unknown LiveSearch backend: {backend}")
    k, limit = policy["k"], policy["max_cands"]
    if (backend == "auto" and k == 6 and limit == 5
            and tuple(policy["windows"]) == tuple(POLICIES["v4"]["windows"])
            and wb.supports_v4(model)):
        return WorldChecked(model, db, own, opponent)
    return CheckedSearch(model, db, own, opponent, k_det=k, max_cands=limit)


def project(eng, req, acts, number, search):
    frame = r172._synth_lossy_ch07_frame(eng, req, acts, number, include_public_zones=True)
    r174_wire.project(frame, eng, acts)
    prior = wire.infer(_MODEL, frame, own_deck_ids=search.me_deck_ids)
    probs = prior["probabilities"]
    require(len(probs) == len(acts) and all(math.isfinite(x) for x in probs), "invalid prior")
    return frame, prior


def snapshot(gs):
    # Include nested mutable state and RNG, exclude the shared static database.
    buf = io.BytesIO()
    writer = pickle.Pickler(buf)
    writer.persistent_id = lambda obj: "db" if obj is gs.db else None
    writer.dump(gs)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def search_step(eng, req, acts, number, search, event, probe):
    frame, prior = project(eng, req, acts, number, search)
    if probe:
        root = snapshot(eng.gs)
        replica = copy.copy(search)
        replica.reverse = True
        original = copy.deepcopy(frame)
    search.branches, search.proposed = [], []
    try:
        idx, info = search.select_action(frame, prior)
    finally:
        event.update(branches=search.branches, proposed=search.proposed)
    require(type(idx) is int and 0 <= idx < len(acts), "illegal action index")
    event.update(index=idx, decision=number, info=info, probabilities=prior["probabilities"])
    if info["searched"]:
        event["source"] = "searched"
    elif info.get("reason") or len(search.proposed) != 1:
        event["source"] = "search_failure"
        event["error"] = (search.branches[-1].get("error") if search.branches else None) or "unexplained"
    else:
        event["source"] = "prior"
    if probe and info["searched"]:
        counts = Counter()
        event["isolation_pending"] = True
        require(snapshot(eng.gs) == root, "root changed")
        with perturb(eng, req, counts, include_faces=True):
            other = a.enumerate_actions(eng, req)
            alt, prediction = project(eng, req, other, number, replica)
            require(original == alt and original.stage_state == alt.stage_state
                    and original == frame and original.stage_state == frame.stage_state
                    and [x.answer for x in acts] == [x.answer for x in other]
                    and prediction == prior, "observer mismatch")
            chosen, check = replica.select_action(alt, prediction)
            key = lambda b: (b["index"], b["seed"])
            require(chosen == idx and check.get("scores") == info["scores"]
                    and sorted(search.branches, key=key) == sorted(replica.branches, key=key),
                    "order or determinization mismatch")
        require(snapshot(eng.gs) == root, "perturbation leaked")
        del event["isolation_pending"]
        event["isolation"] = dict(counts)
    return acts[idx].answer


@torch.inference_mode()
def play(spec, *, backend="auto"):
    start = time.monotonic()
    seed, d1, d2, first, v4, opp = spec
    gs = ls.TrackedState(_DB, [_DECKS[d1], _DECKS[d2]], seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = eng.slot_enabled = True
    eng.protected_seats = {1, 2}
    eng.rule_audit = Counter()
    eng.episode = f"r174-{seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *_: None
    drivers, searches = {}, {}
    decks = {1: d1, 2: d2}
    for p in (1, 2):
        drivers[p] = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(seed+p),
                                   record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)
        policy = POLICIES["v4" if p == v4 else opp]
        if policy["k"]:
            searches[p] = make_search(_MODEL, _DB, _DECK_IDS[decks[p]], _DECK_IDS[decks[3-p]],
                                      policy, backend=backend)
    events, checked = [], set()
    row = dict(spec=spec, events=events, winner=None, ended=False, truncated=False, errors=[])
    number = 0
    gen = eng.play_game(first_player=first-1)
    phase = "engine_exception"
    try:
        req = next(gen, None)
        while req is not None and len(events) < 2048:
            p, kind = req["p"], req["t"]
            policy = POLICIES["v4" if p == v4 else opp]
            event = dict(seat=p, kind=kind, active=gs.turn+1, turn=gs.turn_no)
            events.append(event)
            phase = "illegal_action"
            acts = None
            if kind in policy["windows"] and gs.turn == p-1:
                acts = a.enumerate_actions(eng, req)
                event["legal"] = len(acts)
                require(acts, "empty action menu")
            if acts and len(acts) >= 2:
                phase = "illegal_frame"
                number += 1
                event["source"] = "search_failure"
                answer = search_step(eng, req, acts, number, searches[p], event, kind not in checked)
                if "isolation" in event:
                    checked.add(kind)
            else:
                answer, event["source"] = traced_answer(drivers[p], req)
                if acts:
                    require(len(acts) == 1 and answer == acts[0].answer, "illegal forced action")
            eng.rows.append({"seq": len(events)-1})
            phase = "engine_exception"
            req = gen.send(answer)
        row["errors"].append("safety_limit" if req is not None else "unexpected_end")
    except StopIteration:
        if phase != "engine_exception":
            row["errors"].append(phase)
        row["ended"] = bool(gs.game_over)
        row["winner"] = gs.winner
    except Exception as exc:
        if events and events[-1].get("isolation_pending"):
            phase = "isolation_failure"
        elif phase == "illegal_frame" and str(exc) == "sync: policy":
            phase = "invalid_policy"
        elif events and events[-1].get("branches") and "error" in events[-1]["branches"][-1]:
            phase = events[-1]["branches"][-1]["error"]
        row["errors"].append(phase)
        row["trace"] = traceback.format_exc()
    if gs.turn_no > 200 or any("safety limit" in k for k in eng.rule_audit):
        row["errors"].append("safety_limit")
    row.update(truncated=not row["ended"] or "safety_limit" in row["errors"],
               steps=len(events), rules=dict(eng.rule_audit), seconds=time.monotonic()-start)
    return row


def summarize(rows):
    sources, totals, results = Counter(), Counter(), Counter()
    for row in rows:
        seed, _, _, _, seat, opp = row["spec"]
        results[seed] += int(row["winner"] == seat-1)
        totals["truncated"] += int(row["truncated"])
        totals["unknown_winner"] += int(row["winner"] not in (0, 1))
        totals["errors"] += len(row["errors"])
        for e in row["events"]:
            role = "v4" if e["seat"] == seat else opp
            sources[f'{role}/actual/{e.get("source", "unknown")}'] += 1
            if "info" in e:
                totals["windows"] += 1
                totals["changed"] += int(e["info"]["changed"])
                totals["searched"] += int(e["info"]["searched"])
                totals["candidates"] += len(e["proposed"])
            for b in e.get("branches", []):
                totals["branches"] += 1
                totals["errors"] += int("error" in b)
                for p, _, src in b["answers"]:
                    side = "v4" if p == seat else opp
                    sources[f"{side}/branch/{src}"] += 1
    if (totals["unknown_winner"] or totals["errors"] or totals["truncated"]
            or any(key.split("/")[-1] not in ("model", "forced", "prior", "searched") for key in sources)):
        return dict(games=len(rows), wins=None, win_rate=None, pairs=None, p=None, sources=sources, totals=totals)
    pairs = Counter(results.values())
    n = pairs[0] + pairs[2]
    p = min(1., 2*sum(math.comb(n, i) for i in range(min(pairs[0], pairs[2])+1))/2**n)
    return dict(games=len(rows), wins=sum(results.values()), win_rate=sum(results.values())/len(rows),
                pairs=[pairs[i] for i in (2, 1, 0)], p=p, sources=sources, totals=totals)


def run(plan_data, out):
    check_execution(plan_data, out)
    out.mkdir(exist_ok=False)
    save(out/"plan.json", plan_data)
    require(not git("status", "--porcelain"), "dirty checkout")
    save(out/"manifest.json", inputs(out, git("rev-parse", "HEAD")))
    start = time.monotonic()
    rows = []
    with (out/"games.jsonl").open("x", encoding="utf8") as log, ProcessPoolExecutor(
            max_workers=WORKERS, initializer=_init_worker, initargs=(str(CHAMP_CKPT),)) as pool:
        for row in pool.map(play, plan_data["games"]):
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            rows.append(row)
            print(len(rows), row["steps"], row["errors"], flush=True)
    summary = summarize(rows)
    save(out/"summary.json", dict(stats=summary, seconds=time.monotonic()-start,
                                  manifest=digest(out/"manifest.json"), games=digest(out/"games.jsonl")))
    print(json.dumps(summary), flush=True)
    if summary["win_rate"] is None:
        raise SystemExit(2)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True, choices=["smoke", "raw", "v3"])
    flag = parser.add_mutually_exclusive_group(required=True)
    flag.add_argument("--dry-run", action="store_true")
    flag.add_argument("--execute", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.dry_run:
        if args.out:
            parser.error("dry-run is read-only")
        print(json.dumps(plan(args.group)))
        return
    if args.group == "v3" or (args.group == "raw" and
                              (not args.out or args.out.resolve() != RAW_OUT.resolve())):
        parser.error("only the designated R174-A raw output is approved")
    if not args.out or not args.out.resolve().is_relative_to((BASE/"r174").resolve()) or args.out.exists():
        parser.error("use a fresh directory under r174")
    run(plan(args.group), args.out)


if __name__ == "__main__":
    main()
