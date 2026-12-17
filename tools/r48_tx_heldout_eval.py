"""WS-AI R48 Held-Out Paired Competitive Evaluation (Before vs After Controlled PPO Update).

Runs two strictly frozen, zero-update evaluation tracks under identical paired conditions:
  Track 1 (External Fixed Opponent):
    - Pre-update init model vs fixed Heuristic (128 paired conditions)
    - Post-update candidate vs fixed Heuristic (exact same 128 paired conditions & seeds)
  Track 2 (Direct Head-to-Head):
    - Post-update candidate vs frozen Pre-update init model (128 balanced conditions)

Explicitly labels policy sampling mode (stochastic_eps0, category_mix_eps=0.0).
Reports overall & per-deck win rates, seat/turn-order breakdowns, paired W/L flips,
95% paired bootstrap CIs, episode length, move/event/act ratios, repeated states,
and illegal/exception/truncated/fallback/L1 telemetry.

Strictly ZERO backward(), ZERO optimizer.step(), fail-closed overwrite protection.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = REPO_ROOT / "trainer" / "sim"
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(SIM_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import arena  # noqa: E402
import cards  # noqa: E402
import r47_c2_eval as c2e  # noqa: E402
import r47_c4_collect as c4c  # noqa: E402
import r47_cross_deck_init as cdi  # noqa: E402
import training_gate as gate  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_clean_eval_dir(out_dir: Path) -> None:
    existing = [
        str(out_dir / fn)
        for fn in ("eval-summary.json", "eval-games.json", "eval-report.md", "SHA256SUMS.txt")
        if (out_dir / fn).exists()
    ]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing eval outputs: {existing}")


def bootstrap_ci(values: list[float], *, n_boot: int = 10000, seed: int = 499901) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def build_paired_conditions(deck_names: list[str], n_conditions: int, base_seed: int) -> list[dict[str, Any]]:
    d0, d1 = deck_names
    strata = []
    for deck_pair in ([d0, d1], [d1, d0]):
        for seat in (1, 2):
            for first in (1, 2):
                strata.append((deck_pair, seat, first))
    assert n_conditions % len(strata) == 0, f"n_conditions={n_conditions} must be divisible by 8"
    per_stratum = n_conditions // len(strata)
    conds = []
    idx = 0
    for s_id, (deck_pair, seat, first) in enumerate(strata, start=1):
        learner_deck = deck_pair[seat - 1]
        for _ in range(per_stratum):
            idx += 1
            conds.append({
                "cond_id": idx,
                "stratum_id": s_id,
                "decks": list(deck_pair),
                "seat": seat,
                "first": first,
                "learner_deck": learner_deck,
                "turn_order": "first" if first == seat else "second",
                "seed": base_seed + idx - 1,
            })
    return conds


@torch.inference_mode()
def run_one_eval_game(
    db: Any,
    decks: Any,
    learner_model: arena.ArenaNet,
    opponent_model: arena.ArenaNet | None,
    cond: dict[str, Any],
    *,
    mix_eps: float = 0.0,
) -> dict[str, Any]:
    """Run one frozen natural evaluation game (vs Heuristic when opponent_model is None, else H2H)."""
    seed = int(cond["seed"])
    seat = int(cond["seat"])
    first = int(cond["first"])
    deck_pair = cond["decks"]

    gs = gate.ObservedState(db, [decks[k] for k in deck_pair], seed=seed)
    gs.moves = []
    eng = gate.StrictEngine(gs, seed, deck_reorder=True)
    rows: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    rules_audit: Counter[str] = Counter()
    eng.rule_audit = rules_audit
    eng.episode, eng.rows = f"EVAL-{cond['cond_id']:04d}", rows
    modes: list[list[Any]] = []
    eng.attack_observer = lambda *row: modes.append(list(row))

    rng_l = torch.Generator().manual_seed(seed)
    learner_drv = arena.ArenaDriver(
        eng, learner_model, rng_l, record=True, model_decisions=arena.LIVE_DECISIONS, category_mix_eps=mix_eps,
    )
    if opponent_model is None:
        opp_drv = arena.players.HeuristicDriver(eng)
    else:
        rng_o = torch.Generator().manual_seed(seed + 1_000_003)
        opp_drv = arena.ArenaDriver(
            eng, opponent_model, rng_o, record=True, model_decisions=arena.LIVE_DECISIONS, category_mix_eps=mix_eps,
        )
    aux_drv = arena.players.HeuristicDriver(eng)

    exc_str = None
    seen_snaps: set[str] = set()
    repeated_states = 0
    illegal_actions = 0
    unexpected_fallback_count = 0
    model_decisions = 0
    forced_decisions = 0
    aux_teacher_decisions = 0
    aux_teacher_by_type: Counter[str] = Counter()
    main_action_counts: Counter[str] = Counter()

    try:
        game = eng.play_game(first_player=first - 1)
        req = next(game)
        before = gate.snapshot(gs)
        seen_snaps.add(before)
        while req is not None:
            if len(rows) >= 2048:
                reasons["decision limit"] += 1
                break
            p_seat = req["p"]
            t = req["t"]
            r = dict(seq=len(rows), episode=eng.episode, seat=p_seat, t=t, before=before, turn=gs.turn_no, phase=gs.phase)
            rows.append(r)

            if p_seat != seat and opponent_model is None:
                ans = opp_drv.answer(req)
                r.update(source="opponent", answer=ans)
            elif t not in arena.LIVE_DECISIONS:
                ans = aux_drv.answer(req)
                r.update(source="aux_teacher", answer=ans)
                if p_seat == seat:
                    aux_teacher_decisions += 1
                    aux_teacher_by_type[str(t)] += 1
            else:
                active = learner_drv if p_seat == seat else opp_drv
                ans = gate.choose(active, req, r, reasons)
                r["answer"] = ans
                src_tag = r.get("source")
                if p_seat == seat:
                    if src_tag == "fallback":
                        unexpected_fallback_count += 1
                    elif src_tag == "model":
                        model_decisions += 1
                    elif src_tag == "forced":
                        forced_decisions += 1
                    if src_tag in ("model", "forced"):
                        idx = r.get("index")
                        mask = r.get("mask") or []
                        if not (isinstance(idx, int) and 0 <= idx < len(mask) and bool(mask[idx])):
                            illegal_actions += 1
                        if t == "main_action":
                            menu = r.get("menu") or []
                            if isinstance(idx, int) and 0 <= idx < len(menu):
                                main_action_counts[str(menu[idx][0])] += 1

            start_m = len(gs.moves)
            try:
                req = game.send(r["answer"])
            except StopIteration as stop:
                assert stop.value == gs.winner
                req = None
            before = gate.snapshot(gs)
            if before in seen_snaps:
                repeated_states += 1
            else:
                seen_snaps.add(before)
            r.update(after=before, moves=gs.moves[start_m:])
    except Exception as exc:
        exc_str = f"{type(exc).__name__}: {exc}"

    terminated = bool(exc_str is None and gs.game_over and gs.winner in (0, 1))
    truncated = (not terminated) or any(k.startswith("safety limit:") for k in rules_audit)
    l1_bad = gate.l1_violations(rules_audit, eng.programs, rows)
    win = 1 if (terminated and (gs.winner + 1) == seat) else 0
    total_main = sum(main_action_counts.values())
    learner_total_decisions = model_decisions + forced_decisions + aux_teacher_decisions + unexpected_fallback_count
    return {
        "cond_id": cond["cond_id"],
        "seed": seed,
        "decks": deck_pair,
        "seat": seat,
        "first": first,
        "learner_deck": cond["learner_deck"],
        "turn_order": cond["turn_order"],
        "terminated": terminated,
        "truncated": truncated,
        "exception": exc_str,
        "l1_violations": len(l1_bad),
        "illegal_actions": illegal_actions,
        "unexpected_fallback_count": unexpected_fallback_count,
        "fallback_count": unexpected_fallback_count,
        "win": win,
        "total_rows": len(rows),
        "turns": int(gs.turn_no),
        "learner_total_decisions": learner_total_decisions,
        "model_decisions": model_decisions,
        "forced_decisions": forced_decisions,
        "aux_teacher_decisions": aux_teacher_decisions,
        "aux_teacher_by_type": dict(aux_teacher_by_type),
        "learner_decisions": model_decisions + forced_decisions,
        "repeated_states": repeated_states,
        "main_total": total_main,
        "main_move": int(main_action_counts.get("move", 0)),
        "main_play_event": int(main_action_counts.get("play_event", 0)),
        "main_use_act": int(main_action_counts.get("use_act", 0)),
        "main_pass": int(main_action_counts.get("pass", 0)),
    }


_EW_DB = None
_EW_DECKS = None
_EW_BEFORE = None
_EW_AFTER = None
_EW_EPS = 0.0


def _init_eval_worker(game_root_str: str, deck_names: list[str], before_p: str, after_p: str, mix_eps: float) -> None:
    global _EW_DB, _EW_DECKS, _EW_BEFORE, _EW_AFTER, _EW_EPS
    torch.set_num_threads(1)
    _EW_EPS = float(mix_eps)
    gr = Path(game_root_str)
    _EW_DB = cards.CardDB(gr / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    _EW_DECKS = arena.load_decks(_EW_DB, gr, deck_names)
    sig = arena.effect_fingerprint(_EW_DB, _EW_DECKS)
    _EW_BEFORE, _ = c2e.strict_load_model(Path(before_p), sig)
    _EW_BEFORE.eval()
    _EW_AFTER, _ = c2e.strict_load_model(Path(after_p), sig)
    _EW_AFTER.eval()


def _eval_task(task: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    kind, cond = task
    if kind == "before_vs_heur":
        return kind, run_one_eval_game(_EW_DB, _EW_DECKS, _EW_BEFORE, None, cond, mix_eps=_EW_EPS)
    if kind == "after_vs_heur":
        return kind, run_one_eval_game(_EW_DB, _EW_DECKS, _EW_AFTER, None, cond, mix_eps=_EW_EPS)
    if kind == "after_vs_before":
        return kind, run_one_eval_game(_EW_DB, _EW_DECKS, _EW_AFTER, _EW_BEFORE, cond, mix_eps=_EW_EPS)
    raise ValueError(f"Unknown eval task kind: {kind}")


def summarize_track(games: list[dict[str, Any]], deck_names: list[str]) -> dict[str, Any]:
    valid = [g for g in games if g["terminated"] and not g["truncated"] and g["exception"] is None and g["l1_violations"] == 0]
    wins = [g["win"] for g in valid]
    wr = round(float(np.mean(wins)), 4) if wins else 0.0
    ci = bootstrap_ci(wins)
    main_tot = sum(g["main_total"] for g in valid)
    tot_learner = sum(g.get("learner_total_decisions", 0) for g in valid)
    tot_model = sum(g.get("model_decisions", 0) for g in valid)
    tot_forced = sum(g.get("forced_decisions", 0) for g in valid)
    tot_aux = sum(g.get("aux_teacher_decisions", 0) for g in valid)
    tot_unexp = sum(g.get("unexpected_fallback_count", g.get("fallback_count", 0)) for g in games)
    aux_types: Counter[str] = Counter()
    for g in valid:
        aux_types.update(g.get("aux_teacher_by_type") or {})
    out: dict[str, Any] = {
        "n_total": len(games),
        "n_valid": len(valid),
        "wins": int(sum(wins)),
        "win_rate": wr,
        "ci95": list(ci),
        "mean_rows": round(float(np.mean([g["total_rows"] for g in valid])), 2) if valid else 0.0,
        "mean_turns": round(float(np.mean([g["turns"] for g in valid])), 2) if valid else 0.0,
        "decision_breakdown": {
            "learner_total_decisions": tot_learner,
            "model_decisions": tot_model,
            "model_ratio": round(tot_model / tot_learner, 4) if tot_learner else 0.0,
            "forced_decisions": tot_forced,
            "forced_ratio": round(tot_forced / tot_learner, 4) if tot_learner else 0.0,
            "aux_teacher_decisions": tot_aux,
            "aux_teacher_ratio": round(tot_aux / tot_learner, 4) if tot_learner else 0.0,
            "aux_teacher_by_type": dict(sorted(aux_types.items())),
            "unexpected_fallback_count": tot_unexp,
            "unexpected_fallback_ratio": round(tot_unexp / tot_learner, 4) if tot_learner else 0.0,
        },
        "move_ratio": round(sum(g["main_move"] for g in valid) / main_tot, 4) if main_tot else 0.0,
        "event_ratio": round(sum(g["main_play_event"] for g in valid) / main_tot, 4) if main_tot else 0.0,
        "act_ratio": round(sum(g["main_use_act"] for g in valid) / main_tot, 4) if main_tot else 0.0,
        "pass_ratio": round(sum(g["main_pass"] for g in valid) / main_tot, 4) if main_tot else 0.0,
        "mean_repeated_states": round(float(np.mean([g["repeated_states"] for g in valid])), 2) if valid else 0.0,
        "illegal_actions": sum(g["illegal_actions"] for g in games),
        "exceptions": sum(1 for g in games if g["exception"] is not None),
        "truncated": sum(1 for g in games if g["truncated"]),
        "unexpected_fallback_count": tot_unexp,
        "fallback_count": tot_unexp,
        "l1_violations": sum(g["l1_violations"] for g in games),
        "strata": {},
    }
    d0, d1 = deck_names
    for label, fn in [
        (f"deck:{d0}", lambda g, _d=d0: g["learner_deck"] == _d),
        (f"deck:{d1}", lambda g, _d=d1: g["learner_deck"] == _d),
        ("seat:P1", lambda g: g["seat"] == 1),
        ("seat:P2", lambda g: g["seat"] == 2),
        ("turn:first", lambda g: g["turn_order"] == "first"),
        ("turn:second", lambda g: g["turn_order"] == "second"),
    ]:
        sub = [g for g in valid if fn(g)]
        sw = [g["win"] for g in sub]
        out["strata"][label] = {
            "n": len(sub),
            "wins": int(sum(sw)),
            "win_rate": round(float(np.mean(sw)), 4) if sw else 0.0,
            "ci95": list(bootstrap_ci(sw)),
        }
    return out


def summarize_paired_delta(before_games: list[dict[str, Any]], after_games: list[dict[str, Any]], deck_names: list[str]) -> dict[str, Any]:
    b_map = {g["cond_id"]: g for g in before_games}
    a_map = {g["cond_id"]: g for g in after_games}
    pairs = [(b_map[cid], a_map[cid]) for cid in sorted(b_map.keys()) if cid in a_map]

    def _calc(sub_pairs):
        diffs = [a["win"] - b["win"] for b, a in sub_pairs]
        return {
            "n_pairs": len(sub_pairs),
            "before_win_rate": round(float(np.mean([b["win"] for b, _ in sub_pairs])), 4) if sub_pairs else 0.0,
            "after_win_rate": round(float(np.mean([a["win"] for _, a in sub_pairs])), 4) if sub_pairs else 0.0,
            "delta_win_rate": round(float(np.mean(diffs)), 4) if diffs else 0.0,
            "delta_ci95": list(bootstrap_ci(diffs)),
            "both_win": sum(1 for b, a in sub_pairs if b["win"] == 1 and a["win"] == 1),
            "both_loss": sum(1 for b, a in sub_pairs if b["win"] == 0 and a["win"] == 0),
            "after_only_win": sum(1 for b, a in sub_pairs if b["win"] == 0 and a["win"] == 1),
            "before_only_win": sum(1 for b, a in sub_pairs if b["win"] == 1 and a["win"] == 0),
        }

    d0, d1 = deck_names
    res = {"overall": _calc(pairs), "strata": {}}
    for label, fn in [
        (f"deck:{d0}", lambda b, _d=d0: b["learner_deck"] == _d),
        (f"deck:{d1}", lambda b, _d=d1: b["learner_deck"] == _d),
        ("seat:P1", lambda b: b["seat"] == 1),
        ("seat:P2", lambda b: b["seat"] == 2),
        ("turn:first", lambda b: b["turn_order"] == "first"),
        ("turn:second", lambda b: b["turn_order"] == "second"),
    ]:
        res["strata"][label] = _calc([(b, a) for b, a in pairs if fn(b)])
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="WS-AI R48 Held-Out Paired Evaluation")
    ap.add_argument("--decks", default="tuizi,xingta")
    ap.add_argument("--model-before", required=True)
    ap.add_argument("--model-after", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--conditions", type=int, default=128)
    ap.add_argument("--heur-base-seed", type=int, default=4990001)
    ap.add_argument("--h2h-base-seed", type=int, default=4991001)
    ap.add_argument("--category-mix-eps", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
    ap.add_argument("--temp-root", default=r"D:\temp\ws-d11-native-9bfda18")
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(1)
    deck_names = cdi.parse_deck_pair(args.decks)
    out_dir = Path(args.out_dir).resolve()
    assert_clean_eval_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    before_p = Path(args.model_before).resolve()
    after_p = Path(args.model_after).resolve()
    before_sha = sha256_file(before_p)
    after_sha = sha256_file(after_p)
    temp_root = Path(args.temp_root).resolve()
    ckpt_before = c4c.verify_all_9_checkpoints(temp_root)
    assert ckpt_before["all_9_match"]

    heur_conds = build_paired_conditions(deck_names, args.conditions, args.heur_base_seed)
    h2h_conds = build_paired_conditions(deck_names, args.conditions, args.h2h_base_seed)

    tasks: list[tuple[str, dict[str, Any]]] = (
        [("before_vs_heur", c) for c in heur_conds]
        + [("after_vs_heur", c) for c in heur_conds]
        + [("after_vs_before", c) for c in h2h_conds]
    )
    results_by_kind: dict[str, list[dict[str, Any]]] = {"before_vs_heur": [], "after_vs_heur": [], "after_vs_before": []}
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_eval_worker,
        initargs=(str(Path(args.game_root).resolve()), deck_names, str(before_p), str(after_p), args.category_mix_eps),
    ) as ex:
        futs = [ex.submit(_eval_task, tk) for tk in tasks]
        for fut in as_completed(futs):
            k, g = fut.result()
            results_by_kind[k].append(g)

    for k in results_by_kind:
        results_by_kind[k].sort(key=lambda x: x["cond_id"])

    assert sha256_file(before_p) == before_sha and sha256_file(after_p) == after_sha
    assert c4c.verify_all_9_checkpoints(temp_root)["all_9_match"]

    s_before_h = summarize_track(results_by_kind["before_vs_heur"], deck_names)
    s_after_h = summarize_track(results_by_kind["after_vs_heur"], deck_names)
    s_paired_h = summarize_paired_delta(results_by_kind["before_vs_heur"], results_by_kind["after_vs_heur"], deck_names)
    s_h2h = summarize_track(results_by_kind["after_vs_before"], deck_names)

    summary = {
        "stage": "R48-TX-0001-Heldout-Eval",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "deck_pool": deck_names,
        "sampling_mode": "stochastic_eps0",
        "category_mix_eps": args.category_mix_eps,
        "conditions_per_track": args.conditions,
        "heur_seed_range": [args.heur_base_seed, args.heur_base_seed + args.conditions - 1],
        "h2h_seed_range": [args.h2h_base_seed, args.h2h_base_seed + args.conditions - 1],
        "model_before": {"path": str(before_p), "sha256": before_sha},
        "model_after": {"path": str(after_p), "sha256": after_sha},
        "before_vs_heuristic": s_before_h,
        "after_vs_heuristic": s_after_h,
        "paired_vs_heuristic": s_paired_h,
        "after_vs_before_h2h": s_h2h,
        "all_9_prior_checkpoints_unchanged": True,
    }
    (out_dir / "eval-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "eval-games.json").write_text(json.dumps(results_by_kind, indent=2), encoding="utf-8")

    md = (
        f"# WS-AI R48-TX-0001 Independent Held-Out Evaluation (`tuizi + xingta`, `stochastic_eps0`)\n\n"
        f"- **Conditions**: `{args.conditions}` paired vs Heuristic (`{args.heur_base_seed}..{args.heur_base_seed + args.conditions - 1}`), "
        f"`{args.conditions}` direct H2H (`{args.h2h_base_seed}..{args.h2h_base_seed + args.conditions - 1}`)\n"
        f"- **Before vs Heuristic**: `{s_before_h['wins']}/{s_before_h['n_valid']}` (`{s_before_h['win_rate']*100:.2f}%`, 95% CI `{s_before_h['ci95']}`)\n"
        f"- **After vs Heuristic**: `{s_after_h['wins']}/{s_after_h['n_valid']}` (`{s_after_h['win_rate']*100:.2f}%`, 95% CI `{s_after_h['ci95']}`)\n"
        f"- **Paired Delta vs Heuristic**: `{s_paired_h['overall']['delta_win_rate']*100:+.2f} pp` (95% CI `{s_paired_h['overall']['delta_ci95']}`, "
        f"flips +{s_paired_h['overall']['after_only_win']} / -{s_paired_h['overall']['before_only_win']})\n"
        f"- **Direct H2H (After vs Frozen Before)**: `{s_h2h['wins']}/{s_h2h['n_valid']}` (`{s_h2h['win_rate']*100:.2f}%`, 95% CI `{s_h2h['ci95']}`)\n"
    )
    (out_dir / "eval-report.md").write_text(md, encoding="utf-8")

    sums = [f"{sha256_file(out_dir / fn)}  {fn}" for fn in ("eval-summary.json", "eval-games.json", "eval-report.md")]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
