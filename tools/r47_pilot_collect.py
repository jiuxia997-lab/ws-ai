"""R47-1 / R47-A: Verifiable natural game collector with Layered-v2 replay & RLTransition dataset export.

Fixes P2-1 (explicit replay_success / max_prob_err / replay_error / replay_status without default True),
P2-2 (CLI args + WS_GAME_ROOT env var, zero hardcoded local paths), and
P2-3 (8-metric focus action coverage audit for main_move, main_use_act, main_play_event).

Strictly read-only with respect to model weights: NO parameter updates, NO Critic warm-up, NO PPO.
Preserves ALL raw trajectories (including any failures, truncations, or rejections).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = REPO_ROOT / "trainer" / "sim"
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(SIM_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import arena  # noqa: E402
import cards  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402
import verify_round44 as vr44  # noqa: E402

IDX_TO_CAT = {v: k for k, v in arena.CATEGORY_INDEX.items()}
FOCUS_CATS = ("main_move", "main_use_act", "main_play_event")

PILOT_8_SCHEDULE = [
    {"episode": "R47P-S1", "opponent_mode": "selfplay",  "seed": 470001, "seat": 1, "opponent_seat": 2, "first": 1, "decks": ["bd2", "xingta"], "split": "pilot"},
    {"episode": "R47P-S2", "opponent_mode": "selfplay",  "seed": 470002, "seat": 1, "opponent_seat": 2, "first": 2, "decks": ["bd2", "xingta"], "split": "pilot"},
    {"episode": "R47P-S3", "opponent_mode": "selfplay",  "seed": 470003, "seat": 2, "opponent_seat": 1, "first": 1, "decks": ["bd2", "xingta"], "split": "pilot"},
    {"episode": "R47P-S4", "opponent_mode": "selfplay",  "seed": 470004, "seat": 2, "opponent_seat": 1, "first": 2, "decks": ["bd2", "xingta"], "split": "pilot"},
    {"episode": "R47P-H1", "opponent_mode": "heuristic", "seed": 470005, "seat": 1, "opponent_seat": 2, "first": 1, "decks": ["bd2", "xingta"], "split": "pilot"},
    {"episode": "R47P-H2", "opponent_mode": "heuristic", "seed": 470006, "seat": 1, "opponent_seat": 2, "first": 2, "decks": ["bd2", "xingta"], "split": "pilot"},
    {"episode": "R47P-H3", "opponent_mode": "heuristic", "seed": 470007, "seat": 2, "opponent_seat": 1, "first": 1, "decks": ["bd2", "xingta"], "split": "pilot"},
    {"episode": "R47P-H4", "opponent_mode": "heuristic", "seed": 470008, "seat": 2, "opponent_seat": 1, "first": 2, "decks": ["bd2", "xingta"], "split": "pilot"},
]


def build_r47a_128_schedule(base_seed: int = 471001) -> list[dict[str, Any]]:
    """Build the frozen 128-game R47-A stratified schedule (8 cells x 16 games = 96 train + 32 val)."""
    cells = [
        ("selfplay",  1, 2, 1),
        ("selfplay",  1, 2, 2),
        ("selfplay",  2, 1, 1),
        ("selfplay",  2, 1, 2),
        ("heuristic", 1, 2, 1),
        ("heuristic", 1, 2, 2),
        ("heuristic", 2, 1, 1),
        ("heuristic", 2, 1, 2),
    ]
    schedule: list[dict[str, Any]] = []
    idx = 0
    for cell_id, (mode, seat, opp_seat, first) in enumerate(cells, start=1):
        for k in range(16):
            idx += 1
            split = "train" if k < 12 else "validation"
            schedule.append({
                "episode": f"R47A-{idx:03d}",
                "cell_id": cell_id,
                "opponent_mode": mode,
                "seed": base_seed + idx - 1,
                "seat": seat,
                "opponent_seat": opp_seat,
                "first": first,
                "decks": ["bd2", "xingta"],
                "split": split,
            })
    return schedule


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_paths(
    *,
    game_root: str | Path | None = None,
    checkpoint: str | Path | None = None,
    out_dir: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> tuple[Path, Path, Path]:
    """Resolve input/output paths from CLI args and WS_GAME_ROOT without hardcoded local paths."""
    env_map = os.environ if env is None else env
    raw_game = game_root if game_root is not None else env_map.get("WS_GAME_ROOT")
    if not raw_game:
        raise ValueError("game_root must be provided via --game-root or WS_GAME_ROOT environment variable")
    if not checkpoint:
        raise ValueError("checkpoint path must be provided via --checkpoint")
    if not out_dir:
        raise ValueError("output directory must be provided via --out-dir")
    return Path(raw_game).expanduser().resolve(), Path(checkpoint).expanduser().resolve(), Path(out_dir).expanduser().resolve()


def verify_episode_replay(
    rec: dict[str, Any],
    job: dict[str, Any],
    model: arena.ArenaNet,
    db: Any,
    decks: Any,
    *,
    verifier_fn=None,
) -> dict[str, Any]:
    """Explicitly run verify_layered_v2(..., replay=True) without implicit default-True masking (P2-1)."""
    fn = gate.verify_layered_v2 if verifier_fn is None else verifier_fn
    if not (rec.get("layered_v2") or {}).get("admitted"):
        return {
            "replay_success": False,
            "replay_status": "skipped_rejected",
            "max_logp_err": None,
            "max_prob_err": None,
            "replay_error": "episode rejected by layered_v2",
        }
    try:
        v_out = fn(rec, job, model, db, decks, replay=True)
    except Exception as exc:
        return {
            "replay_success": False,
            "replay_status": "failed",
            "max_logp_err": None,
            "max_prob_err": None,
            "replay_error": f"{type(exc).__name__}: {exc}",
        }
    if not isinstance(v_out, dict) or "max_logp_err" not in v_out or "max_prob_err" not in v_out:
        return {
            "replay_success": False,
            "replay_status": "failed",
            "max_logp_err": None,
            "max_prob_err": None,
            "replay_error": "verifier returned incomplete result (missing max_logp_err or max_prob_err)",
        }
    return {
        "replay_success": True,
        "replay_status": "passed",
        "max_logp_err": float(v_out["max_logp_err"]),
        "max_prob_err": float(v_out["max_prob_err"]),
        "replay_error": None,
    }


def _empty_focus_bucket() -> dict[str, int]:
    return {
        "frames_available": 0,
        "legal_candidates": 0,
        "category_sampled": 0,
        "executed": 0,
        "direct_state_change": 0,
        "pending_followup": 0,
        "legal_noop": 0,
        "execution_error": 0,
        "receipt_true_count": 0,
        "receipt_false_count": 0,
        "state_changed_count": 0,
        "state_unchanged_count": 0,
    }


def classify_focus_execution(rows: list[dict[str, Any]], idx: int) -> str:
    """Classify a sampled focus action into 4 semantics without misclassifying followups or legal noops."""
    r = rows[idx]
    act_idx = int(r["index"])
    executed_ok = bool(r["mask"][act_idx]) and (r.get("answer") is not None)
    receipt_ok = r.get("receipt") is True
    if not executed_ok or not receipt_ok:
        return "execution_error"
    if r.get("before") != r.get("after"):
        return "direct_state_change"
    nxt = rows[idx + 1] if idx + 1 < len(rows) else None
    if (
        nxt is not None
        and nxt.get("t") in ("yesno", "choose", "deck_reorder")
        and nxt.get("source") == "aux_teacher"
        and nxt.get("before") != nxt.get("after")
    ):
        return "pending_followup"
    return "legal_noop"


@torch.inference_mode()
def analyze_policy_and_execution(rec: dict[str, Any], model: arena.ArenaNet) -> dict[str, Any]:
    """Deep per-episode audit of sampled actions, category exploration probabilities,
    8-metric P2-3 focus action coverage (separating learner vs opponent_model),
    seat distributions, and sampling-vs-execution settlement consistency.
    """
    rows = rec["rows"]
    actor_set = set(rec.get("actor_rows") or [])
    mix_eps = float(rec["job"].get("category_mix_eps", 0.0))

    decision_counts = Counter()
    chosen_cat_counts = Counter()
    seat_decision_counts = {1: Counter(), 2: Counter()}
    seat_cat_counts = {1: Counter(), 2: Counter()}

    cat_frames_available = Counter()
    cat_total_candidates = Counter()
    cat_executed = Counter()
    cat_probs_when_avail: dict[str, list[float]] = defaultdict(list)
    chosen_action_probs: dict[str, list[float]] = defaultdict(list)

    focus_learner = {c: _empty_focus_bucket() for c in FOCUS_CATS}
    focus_opponent_model = {c: _empty_focus_bucket() for c in FOCUS_CATS}
    focus_executions_learner = []
    focus_executions_opponent = []
    exec_consistency_errors = []

    for idx, r in enumerate(rows):
        seat = r.get("seat")
        src = r.get("source")
        role = r.get("seat_role")
        dtype = str(r.get("t"))
        if seat in (1, 2) and src == "model":
            seat_decision_counts[seat][dtype] += 1
            if "categories" in r and "index" in r:
                act_idx_m = int(r["index"])
                c_name_m = IDX_TO_CAT.get(int(r["categories"][act_idx_m]), "unknown")
                seat_cat_counts[seat][c_name_m] += 1

                # Track P2-3 focus coverage for opponent_model separately (never mixed into learner!)
                if idx not in actor_set and role == "opponent_model":
                    avail_m = Counter()
                    for ok, cid in zip(r["mask"], r["categories"]):
                        if ok:
                            cn = IDX_TO_CAT.get(int(cid), "")
                            if cn in FOCUS_CATS:
                                avail_m[cn] += 1
                    for cn, cnt in avail_m.items():
                        focus_opponent_model[cn]["frames_available"] += 1
                        focus_opponent_model[cn]["legal_candidates"] += cnt
                    if c_name_m in FOCUS_CATS:
                        b = focus_opponent_model[c_name_m]
                        b["category_sampled"] += 1
                        executed_ok = bool(r["mask"][act_idx_m]) and (r.get("answer") is not None)
                        receipt_ok = r.get("receipt") is True
                        changed_ok = r.get("before") != r.get("after")
                        sem_cls = classify_focus_execution(rows, idx)
                        if executed_ok:
                            b["executed"] += 1
                        if receipt_ok:
                            b["receipt_true_count"] += 1
                        else:
                            b["receipt_false_count"] += 1
                        if changed_ok:
                            b["state_changed_count"] += 1
                        else:
                            b["state_unchanged_count"] += 1
                        b[sem_cls] += 1
                        menu_item = r["menu"][act_idx_m] if act_idx_m < len(r.get("menu", ())) else None
                        focus_executions_opponent.append({
                            "seq": idx,
                            "seat": seat,
                            "seat_role": role,
                            "category": c_name_m,
                            "semantic_class": sem_cls,
                            "action_index": act_idx_m,
                            "menu_item": menu_item,
                            "answer": r.get("answer"),
                            "receipt": r.get("receipt"),
                            "before_hash": r.get("before"),
                            "after_hash": r.get("after"),
                            "state_changed": changed_ok,
                        })

        if idx not in actor_set:
            continue

        decision_counts[dtype] += 1
        s_t = torch.tensor([r["state"]], dtype=torch.float32)
        c_t = torch.tensor([r["candidates"]], dtype=torch.float32)
        ids_t = torch.tensor([r["ids"]], dtype=torch.long)
        mask_t = torch.tensor([r["mask"]], dtype=torch.bool)
        cats_t = torch.tensor([r["categories"]], dtype=torch.long)

        act_lp, cat_lp, _, _ = model.policy_distribution(
            s_t, c_t, ids_t, categories=cats_t, mask=mask_t, category_mix_eps=mix_eps,
        )
        act_idx = int(r["index"])
        act_prob = float(act_lp[0, act_idx].exp().item())
        chosen_cat_id = int(r["categories"][act_idx])
        chosen_cat_name = IDX_TO_CAT.get(chosen_cat_id, f"cat_{chosen_cat_id}")
        chosen_cat_counts[chosen_cat_name] += 1
        chosen_action_probs[dtype].append(act_prob)

        if not bool(r["mask"][act_idx]):
            exec_consistency_errors.append(f"seq={idx}: sampled masked-out action {act_idx}")
        if r.get("before") is None or r.get("after") is None:
            exec_consistency_errors.append(f"seq={idx}: missing before/after state hash")
        if r.get("receipt") is not True:
            exec_consistency_errors.append(f"seq={idx}: execution receipt={r.get('receipt')!r}")
        if r.get("answer") is None:
            exec_consistency_errors.append(f"seq={idx}: missing executed answer payload")

        avail_by_cat = Counter()
        for ok, cid in zip(r["mask"], r["categories"]):
            if ok:
                avail_by_cat[IDX_TO_CAT.get(int(cid), f"cat_{int(cid)}")] += 1

        for cname, cnt in avail_by_cat.items():
            cat_frames_available[cname] += 1
            cat_total_candidates[cname] += cnt
            cid = arena.CATEGORY_INDEX[cname]
            c_prob = float(cat_lp[0, cid].exp().item())
            cat_probs_when_avail[cname].append(c_prob)
            if cname in FOCUS_CATS:
                focus_learner[cname]["frames_available"] += 1
                focus_learner[cname]["legal_candidates"] += cnt

        cat_executed[chosen_cat_name] += 1

        if chosen_cat_name in FOCUS_CATS:
            b = focus_learner[chosen_cat_name]
            b["category_sampled"] += 1
            executed_ok = bool(r["mask"][act_idx]) and (r.get("answer") is not None)
            receipt_ok = r.get("receipt") is True
            changed_ok = r.get("before") != r.get("after")
            sem_cls = classify_focus_execution(rows, idx)
            if executed_ok:
                b["executed"] += 1
            if receipt_ok:
                b["receipt_true_count"] += 1
            else:
                b["receipt_false_count"] += 1
            if changed_ok:
                b["state_changed_count"] += 1
            else:
                b["state_unchanged_count"] += 1
            b[sem_cls] += 1

            menu_item = r["menu"][act_idx] if act_idx < len(r.get("menu", ())) else None
            focus_executions_learner.append({
                "seq": idx,
                "seat": seat,
                "seat_role": role,
                "category": chosen_cat_name,
                "semantic_class": sem_cls,
                "action_index": act_idx,
                "menu_item": menu_item,
                "answer": r.get("answer"),
                "action_prob": round(act_prob, 6),
                "cat_prob": round(float(cat_lp[0, chosen_cat_id].exp().item()), 6),
                "log_prob": round(float(r["log_prob"]), 6),
                "before_hash": r.get("before"),
                "after_hash": r.get("after"),
                "state_changed": changed_ok,
                "receipt": r.get("receipt"),
            })

    cat_summary = {}
    for cname in sorted(cat_frames_available.keys()):
        ps = cat_probs_when_avail[cname]
        cat_summary[cname] = {
            "frames_available": cat_frames_available[cname],
            "legal_candidates": cat_total_candidates[cname],
            "executed": cat_executed[cname],
            "exec_rate_when_avail": round(cat_executed[cname] / max(1, cat_frames_available[cname]), 4),
            "mean_cat_prob": round(sum(ps) / len(ps), 6),
            "min_cat_prob": round(min(ps), 6),
            "max_cat_prob": round(max(ps), 6),
        }

    return {
        "learner_actor_rows": len(actor_set),
        "decision_counts": dict(decision_counts),
        "chosen_cat_counts": dict(chosen_cat_counts),
        "seat_decision_counts": {str(k): dict(v) for k, v in seat_decision_counts.items()},
        "seat_cat_counts": {str(k): dict(v) for k, v in seat_cat_counts.items()},
        "category_stats": cat_summary,
        "cat_probs_raw": {k: v for k, v in cat_probs_when_avail.items()},
        "focus_coverage_learner": focus_learner,
        "focus_coverage_opponent_model": focus_opponent_model,
        "focus_executions": focus_executions_learner,
        "focus_executions_opponent": focus_executions_opponent,
        "exec_consistency_errors": exec_consistency_errors,
        "mean_chosen_action_prob": {
            k: round(sum(v) / len(v), 6) for k, v in chosen_action_probs.items()
        },
    }


def _merge_focus_bucket(dst: dict[str, dict[str, int]], src: dict[str, dict[str, int]]) -> None:
    for c in FOCUS_CATS:
        for k, v in src[c].items():
            dst[c][k] += v


def run_collection(
    *,
    mode: str,
    game_root: Path,
    checkpoint_path: Path,
    out_dir: Path,
    category_mix_eps: float = 0.10,
    baseline_git_sha: str = "f94b5721c10f71a88023b91902ed77c4fd287028",
    branch: str = "feat/first-real-ppo-r47",
) -> dict[str, Any]:
    """Run full verified natural collection (pilot8 or r47a128) with zero parameter updates."""
    schedule = PILOT_8_SCHEDULE if mode == "pilot8" else build_r47a_128_schedule()
    stage_label = "R47-1-pilot" if mode == "pilot8" else "R47-A-128"

    raw_dir = out_dir / "raw"
    train_dir = out_dir / "dataset" / "train"
    val_dir = out_dir / "dataset" / "validation"
    for d in (out_dir, raw_dir, train_dir, val_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    torch.set_num_threads(1)

    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(db, decks)

    ckpt_sha_before = sha256_file(checkpoint_path)
    ckpt = arena.load_checkpoint(checkpoint_path, deck_signature=deck_sig)
    model = arena.build_model_from_checkpoint(ckpt).eval()
    weights_before = gate.weights(model)
    policy_ver = rlc.policy_version_tag(model.policy_arch_version, weights_before, category_mix_eps)

    episode_summaries = []
    manifest_entries = []
    train_manifest_entries = []
    val_manifest_entries = []

    agg_cat_frames = Counter()
    agg_cat_cands = Counter()
    agg_cat_exec = Counter()
    agg_cat_probs: dict[str, list[float]] = defaultdict(list)
    agg_decision_counts = Counter()
    agg_seat_cats = {"1": Counter(), "2": Counter()}
    agg_seat_decisions = {"1": Counter(), "2": Counter()}
    agg_focus_learner = {c: _empty_focus_bucket() for c in FOCUS_CATS}
    agg_focus_opponent = {c: _empty_focus_bucket() for c in FOCUS_CATS}
    all_focus_learner = []
    all_focus_opponent = []

    for i, spec in enumerate(schedule, start=1):
        ep_t0 = time.time()
        ep_name = spec["episode"]
        opp_mode = spec["opponent_mode"]
        seed = spec["seed"]
        seat = spec["seat"]
        first = spec["first"]
        pair = spec["decks"]
        split = spec["split"]

        job = gate.layered_v2_job(
            ep_name, decks, pair, seed=seed, seat=seat, first=first,
            opponent_mode=opp_mode, model=model, db=db,
            checkpoint_sha=ckpt_sha_before, category_mix_eps=category_mix_eps,
        )
        rec = gate.collect_layered_v2(job, db, decks, model, capture=False)

        # P2-1: explicit replay verification without default-True masking
        ver = verify_episode_replay(rec, job, model, db, decks)

        # Independent RLTransition build, round-trip, & recomputation check
        rl_check = {
            "ok": False, "transitions": 0, "roundtrip_ok": 0,
            "max_lp_err": None, "max_val_err": None, "error": None,
        }
        traj_export_path = None
        traj_export_sha = None
        if rec["layered_v2"]["admitted"] and ver["replay_success"]:
            try:
                traj = rlc.build_learner_trajectory(rec)
                max_lp = 0.0
                max_v = 0.0
                rt_ok = 0
                exported_rows = []
                for tr in traj.transitions:
                    rlc.validate_transition(tr, traj.meta)
                    d_row = tr.to_dict(traj.meta)
                    tr_rt = rlc.RLTransition.from_dict(d_row)
                    if tr_rt != tr:
                        raise ValueError("RLTransition from_dict round-trip mismatch")
                    rt_ok += 1
                    re_lp, re_v = rlc.recompute_transition_log_prob(model, tr)
                    max_lp = max(max_lp, abs(re_lp - tr.behavior_log_prob))
                    max_v = max(max_v, abs(re_v - tr.value))
                    exported_rows.append(d_row)
                ok_flag = (max_lp <= 1e-5 and max_v <= 1e-5)
                rl_check = {
                    "ok": ok_flag,
                    "transitions": len(traj.transitions),
                    "roundtrip_ok": rt_ok,
                    "max_lp_err": max_lp,
                    "max_val_err": max_v,
                    "error": None if ok_flag else f"tolerance exceeded lp={max_lp} v={max_v}",
                }
                if ok_flag and split in ("train", "validation"):
                    target_ds_dir = train_dir if split == "train" else val_dir
                    traj_export_path = target_ds_dir / f"{ep_name}.json"
                    traj_export_path.write_text(
                        json.dumps({
                            "meta": {
                                "episode_id": traj.meta.episode_id,
                                "seat": traj.meta.seat,
                                "opponent_seat": spec["opponent_seat"],
                                "first": first,
                                "opponent_mode": opp_mode,
                                "decks": pair,
                                "split": split,
                                "model_sha256": traj.meta.model_sha256,
                                "policy_version": policy_ver,
                                "policy_arch_version": traj.meta.policy_arch_version,
                                "feature_schema_version": traj.meta.feature_schema_version,
                                "category_mix_eps": traj.meta.category_mix_eps,
                                "seed": traj.meta.seed,
                                "opponent_id": traj.meta.opponent_id,
                                "game_result": traj.meta.game_result,
                                "gamma": traj.gamma,
                                "lam": traj.lam,
                                "use_env_step_discount": traj.use_env_step_discount,
                            },
                            "transitions": exported_rows,
                        }, indent=2),
                        encoding="utf-8",
                    )
                    traj_export_sha = sha256_file(traj_export_path)
            except Exception as exc:
                rl_check["error"] = f"{type(exc).__name__}: {exc}"

        # Unconditionally save raw JSON (never filter failures!)
        raw_path = raw_dir / f"{ep_name}.json"
        raw_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        raw_sha = sha256_file(raw_path)

        m_loop = vr44.analyze_episode_metrics(rec, seat)
        m_pol = analyze_policy_and_execution(rec, model)

        for k, v in m_pol["decision_counts"].items():
            agg_decision_counts[k] += v
        for s_key in ("1", "2"):
            for k, v in m_pol["seat_cat_counts"][s_key].items():
                agg_seat_cats[s_key][k] += v
            for k, v in m_pol["seat_decision_counts"][s_key].items():
                agg_seat_decisions[s_key][k] += v
        for cname, st in m_pol["category_stats"].items():
            agg_cat_frames[cname] += st["frames_available"]
            agg_cat_cands[cname] += st["legal_candidates"]
            agg_cat_exec[cname] += st["executed"]
        for cname, plist in m_pol["cat_probs_raw"].items():
            agg_cat_probs[cname].extend(plist)
        _merge_focus_bucket(agg_focus_learner, m_pol["focus_coverage_learner"])
        _merge_focus_bucket(agg_focus_opponent, m_pol["focus_coverage_opponent_model"])
        for ex in m_pol["focus_executions"]:
            all_focus_learner.append({"episode": ep_name, "mode": opp_mode, "split": split, **ex})
        for ex in m_pol["focus_executions_opponent"]:
            all_focus_opponent.append({"episode": ep_name, "mode": opp_mode, "split": split, **ex})

        lv2 = rec["layered_v2"]
        ep_sec = round(time.time() - ep_t0, 2)
        ep_summary = {
            "episode": ep_name,
            "cell_id": spec.get("cell_id"),
            "split": split,
            "opponent_mode": opp_mode,
            "seed": seed,
            "seat": seat,
            "opponent_seat": spec["opponent_seat"],
            "first": first,
            "decks": pair,
            "elapsed_sec": ep_sec,
            "terminated": rec["terminated"],
            "truncated": rec["truncated"],
            "winner": rec["winner"],
            "reward": rec["reward"],
            "exception": rec.get("exception"),
            "admitted": lv2["admitted"],
            "l0_ok": lv2["l0_passed"],
            "l1_ok": lv2["l1_passed"],
            "l2_ok": lv2["l2_passed"],
            "l0_failures": lv2.get("l0_failures", []),
            "l1_violations": lv2.get("l1_failures", {}),
            "l2_failures": lv2.get("l2_failures", []),
            "rejection_reasons": rec.get("reasons", {}),
            "aux_teacher_count": lv2.get("aux_teacher_count", 0),
            "replay_success": ver["replay_success"],
            "replay_status": ver["replay_status"],
            "verify_max_logp_err": ver["max_logp_err"],
            "verify_max_prob_err": ver["max_prob_err"],
            "replay_error": ver["replay_error"],
            "rl_contract_check": rl_check,
            "raw_file": f"raw/{raw_path.name}",
            "raw_sha256": raw_sha,
            "raw_bytes": raw_path.stat().st_size,
            "dataset_file": f"dataset/{split}/{traj_export_path.name}" if traj_export_path else None,
            "dataset_sha256": traj_export_sha,
            **m_loop,
            "learner_actor_rows": m_pol["learner_actor_rows"],
            "exec_consistency_errors": m_pol["exec_consistency_errors"],
            "focus_coverage_learner": m_pol["focus_coverage_learner"],
            "focus_coverage_opponent_model": m_pol["focus_coverage_opponent_model"],
        }
        episode_summaries.append(ep_summary)

        m_entry = {
            "episode": ep_name,
            "cell_id": spec.get("cell_id"),
            "split": split,
            "raw_path": f"raw/{raw_path.name}",
            "raw_bytes": raw_path.stat().st_size,
            "raw_sha256": raw_sha,
            "dataset_path": f"dataset/{split}/{traj_export_path.name}" if traj_export_path else None,
            "dataset_sha256": traj_export_sha,
            "opponent_mode": opp_mode,
            "seed": seed,
            "seat": seat,
            "opponent_seat": spec["opponent_seat"],
            "first": first,
            "decks": pair,
            "admitted": lv2["admitted"],
            "replay_success": ver["replay_success"],
            "replay_status": ver["replay_status"],
            "rl_contract_ok": rl_check["ok"],
            "terminated": rec["terminated"],
            "truncated": rec["truncated"],
            "winner": rec["winner"],
            "reward": rec["reward"],
            "actor_rows": m_pol["learner_actor_rows"],
            "policy_version": policy_ver,
            "checkpoint_sha256": ckpt_sha_before,
        }
        manifest_entries.append(m_entry)
        if traj_export_path is not None:
            if split == "train":
                train_manifest_entries.append(m_entry)
            elif split == "validation":
                val_manifest_entries.append(m_entry)

        if i % 16 == 0 or not lv2["admitted"] or not ver["replay_success"] or len(schedule) <= 16:
            print(
                f"[{i:03d}/{len(schedule):03d} {ep_name}] mode={opp_mode} split={split} "
                f"seat={seat} first={first} seed={seed} term={rec['terminated']} trunc={rec['truncated']} "
                f"adm={lv2['admitted']} replay={ver['replay_status']} rl={rl_check['ok']} "
                f"win={rec['winner']} rew={rec['reward']} actor={m_pol['learner_actor_rows']} "
                f"moves={m_loop['learner_moves']}/{m_loop['learner_main']} ({ep_sec}s)",
                flush=True,
            )

    # Strictly verify model weights & checkpoint file untouched
    weights_after = gate.weights(model)
    ckpt_sha_after = sha256_file(checkpoint_path)
    assert weights_after == weights_before, "CRITICAL: in-memory model weights mutated!"
    assert ckpt_sha_after == ckpt_sha_before, "CRITICAL: checkpoint file SHA256 mutated!"

    pooled_category_stats = {}
    for cname in sorted(agg_cat_frames.keys()):
        ps = agg_cat_probs[cname]
        pooled_category_stats[cname] = {
            "frames_available": agg_cat_frames[cname],
            "legal_candidates": agg_cat_cands[cname],
            "executed": agg_cat_exec[cname],
            "exec_rate_when_avail": round(agg_cat_exec[cname] / max(1, agg_cat_frames[cname]), 4),
            "mean_cat_prob": round(sum(ps) / len(ps), 6) if ps else None,
            "min_cat_prob": round(min(ps), 6) if ps else None,
            "max_cat_prob": round(max(ps), 6) if ps else None,
        }

    heur_eps = [e for e in episode_summaries if e["opponent_mode"] == "heuristic"]
    sp_eps = [e for e in episode_summaries if e["opponent_mode"] == "selfplay"]
    train_eps = [e for e in episode_summaries if e["split"] == "train"]
    val_eps = [e for e in episode_summaries if e["split"] == "validation"]
    train_ids = {e["episode"] for e in train_eps}
    val_ids = {e["episode"] for e in val_eps}
    assert not (train_ids & val_ids), "CRITICAL: train/validation episode overlap!"

    total_main = sum(e["learner_main"] for e in episode_summaries)
    total_moves = sum(e["learner_moves"] for e in episode_summaries)

    summary = {
        "stage": stage_label,
        "baseline_git_sha": baseline_git_sha,
        "branch": branch,
        "checkpoint_sha256_before": ckpt_sha_before,
        "checkpoint_sha256_after": ckpt_sha_after,
        "weights_sha_before": weights_before,
        "weights_sha_after": weights_after,
        "policy_version": policy_ver,
        "policy_arch_version": model.policy_arch_version,
        "feature_schema_version": model.feature_schema_version,
        "category_mix_eps": category_mix_eps,
        "deck_signature": deck_sig,
        "total_games": len(episode_summaries),
        "unique_seeds": len({e["seed"] for e in episode_summaries}),
        "train_games": len(train_eps),
        "train_admitted_games": sum(1 for e in train_eps if e["admitted"] and e["replay_success"] and e["rl_contract_check"]["ok"]),
        "val_games": len(val_eps),
        "val_admitted_games": sum(1 for e in val_eps if e["admitted"] and e["replay_success"] and e["rl_contract_check"]["ok"]),
        "train_val_overlap": len(train_ids & val_ids),
        "terminated_games": sum(1 for e in episode_summaries if e["terminated"]),
        "truncated_games": sum(1 for e in episode_summaries if e["truncated"]),
        "admitted_games": sum(1 for e in episode_summaries if e["admitted"]),
        "replay_verified_games": sum(1 for e in episode_summaries if e["replay_success"]),
        "rl_contract_verified_games": sum(1 for e in episode_summaries if e["rl_contract_check"]["ok"]),
        "l0_violation_games": sum(1 for e in episode_summaries if not e["l0_ok"]),
        "l1_violation_games": sum(1 for e in episode_summaries if not e["l1_ok"]),
        "l2_violation_games": sum(1 for e in episode_summaries if not e["l2_ok"]),
        "exception_games": sum(1 for e in episode_summaries if e["exception"] is not None),
        "exec_consistency_error_count": sum(len(e["exec_consistency_errors"]) for e in episode_summaries),
        "total_learner_actor_rows": sum(e["learner_actor_rows"] for e in episode_summaries),
        "train_learner_actor_rows": sum(e["learner_actor_rows"] for e in train_eps if e["rl_contract_check"]["ok"]),
        "val_learner_actor_rows": sum(e["learner_actor_rows"] for e in val_eps if e["rl_contract_check"]["ok"]),
        "max_verify_logp_err": max((e["verify_max_logp_err"] for e in episode_summaries if e["verify_max_logp_err"] is not None), default=None),
        "max_verify_prob_err": max((e["verify_max_prob_err"] for e in episode_summaries if e["verify_max_prob_err"] is not None), default=None),
        "max_rl_contract_lp_err": max((e["rl_contract_check"]["max_lp_err"] for e in episode_summaries if e["rl_contract_check"]["max_lp_err"] is not None), default=None),
        "max_rl_contract_val_err": max((e["rl_contract_check"]["max_val_err"] for e in episode_summaries if e["rl_contract_check"]["max_val_err"] is not None), default=None),
        "heuristic_wins": sum(1 for e in heur_eps if e["reward"] == 1),
        "heuristic_games": len(heur_eps),
        "selfplay_learner_wins": sum(1 for e in sp_eps if e["reward"] == 1),
        "selfplay_games": len(sp_eps),
        "total_main_actions": total_main,
        "total_moves": total_moves,
        "move_ratio": round(total_moves / max(1, total_main), 4),
        "total_adj_2step_loops": sum(e["adj_2step_loops"] for e in episode_summaries),
        "total_multi3_cycles": sum(e["multi3_cycles"] for e in episode_summaries),
        "total_repeat_state_moves": sum(e["repeat_state_moves"] for e in episode_summaries),
        "decision_counts": dict(agg_decision_counts),
        "pooled_category_stats": pooled_category_stats,
        "focus_coverage_learner": agg_focus_learner,
        "focus_coverage_opponent_model": agg_focus_opponent,
        "seat_decision_counts": {k: dict(v) for k, v in agg_seat_decisions.items()},
        "seat_cat_counts": {k: dict(v) for k, v in agg_seat_cats.items()},
        "focus_executions_learner": all_focus_learner,
        "focus_executions_opponent": all_focus_opponent,
        "total_elapsed_sec": round(time.time() - t0, 2),
        "episodes": episode_summaries,
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    (train_dir / "train_manifest.json").write_text(
        json.dumps({"split": "train", "count": len(train_manifest_entries), "episodes": train_manifest_entries}, indent=2),
        encoding="utf-8",
    )
    (val_dir / "val_manifest.json").write_text(
        json.dumps({"split": "validation", "count": len(val_manifest_entries), "episodes": val_manifest_entries}, indent=2),
        encoding="utf-8",
    )

    manifest = {
        "stage": stage_label,
        "baseline_git_sha": baseline_git_sha,
        "branch": branch,
        "policy_version": policy_ver,
        "checkpoint_sha256": ckpt_sha_before,
        "category_mix_eps": category_mix_eps,
        "summary_sha256": sha256_file(summary_path),
        "train_manifest_sha256": sha256_file(train_dir / "train_manifest.json"),
        "val_manifest_sha256": sha256_file(val_dir / "val_manifest.json"),
        "episodes": manifest_entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="WS-AI R47 natural trajectory collector & Layered-v2 verifier")
    ap.add_argument("--mode", choices=("pilot8", "r47a128"), default="r47a128")
    ap.add_argument("--game-root", default=None, help="CH-0.7 client root (or WS_GAME_ROOT env var)")
    ap.add_argument("--checkpoint", required=True, help="Path to frozen ArenaNet checkpoint (.pt)")
    ap.add_argument("--out-dir", required=True, help="Output directory for raw/dataset/manifest/summary")
    ap.add_argument("--category-mix-eps", type=float, default=0.10)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    game_root, ckpt_path, out_dir = resolve_paths(
        game_root=args.game_root, checkpoint=args.checkpoint, out_dir=args.out_dir,
    )
    summary = run_collection(
        mode=args.mode,
        game_root=game_root,
        checkpoint_path=ckpt_path,
        out_dir=out_dir,
        category_mix_eps=args.category_mix_eps,
    )
    print("\n=== COLLECTION AGGREGATE SUMMARY ===")
    print(json.dumps({
        k: v for k, v in summary.items()
        if k not in ("episodes", "focus_executions_learner", "focus_executions_opponent")
    }, indent=2))


if __name__ == "__main__":
    main()
