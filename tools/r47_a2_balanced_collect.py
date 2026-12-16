"""R47-A2: 512-game 4-factor balanced natural collection, full Layered-v2 replay,
RLTransition contract audit, and independent MC Return generation.

Uses ProcessPoolExecutor for parallel deterministic CPU collection (zero weight updates).
Pre-registers all 512 episodes and development(416)/final-test(96) split BEFORE collection.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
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
import r47_pilot_collect as r47c  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402
import verify_round44 as vr44  # noqa: E402

EXPECTED_R45_SHA = "2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe"
EXPECTED_WEIGHTS_SHA = "25660495e173a384734e2ee72b5c9822f660b18bc0dfac0f192d784ef8eb979e"


def build_512_balanced_schedule(base_seed: int = 4720001) -> list[dict[str, Any]]:
    """Build 2x2x2x2 = 16 balanced cells x 32 games = 512 games (416 development + 96 final-test)."""
    cells = []
    for opp_mode in ("selfplay", "heuristic"):
        for deck_pair in (["bd2", "xingta"], ["xingta", "bd2"]):
            for seat in (1, 2):
                for first in (1, 2):
                    cells.append((opp_mode, deck_pair, seat, 3 - seat, first))
    assert len(cells) == 16

    schedule: list[dict[str, Any]] = []
    idx = 0
    for cell_id, (opp_mode, deck_pair, seat, opp_seat, first) in enumerate(cells, start=1):
        learner_deck = deck_pair[seat - 1]
        for k in range(32):
            idx += 1
            split = "development" if k < 26 else "final-test"
            schedule.append({
                "episode": f"R47A2-{idx:03d}",
                "cell_id": cell_id,
                "deck_assignment": "A_bd2_xingta" if deck_pair == ["bd2", "xingta"] else "B_xingta_bd2",
                "decks": list(deck_pair),
                "seat": seat,
                "opponent_seat": opp_seat,
                "learner_deck": learner_deck,
                "first": first,
                "turn_order": "first" if first == seat else "second",
                "opponent_mode": opp_mode,
                "seed": base_seed + idx - 1,
                "split": split,
            })
    assert len(schedule) == 512
    assert len({s["seed"] for s in schedule}) == 512
    assert sum(1 for s in schedule if s["split"] == "development") == 416
    assert sum(1 for s in schedule if s["split"] == "final-test") == 96
    return schedule


# Worker-local globals initialized once per worker process
_W_DB = None
_W_DECKS = None
_W_MODEL = None
_W_CKPT_SHA = None
_W_POLICY_VER = None
_W_OUT_DIR = None
_W_MIX_EPS = None


def _init_worker(game_root_str: str, ckpt_path_str: str, out_dir_str: str, mix_eps: float) -> None:
    global _W_DB, _W_DECKS, _W_MODEL, _W_CKPT_SHA, _W_POLICY_VER, _W_OUT_DIR, _W_MIX_EPS
    torch.set_num_threads(1)
    game_root = Path(game_root_str)
    ckpt_path = Path(ckpt_path_str)
    _W_OUT_DIR = Path(out_dir_str)
    _W_MIX_EPS = float(mix_eps)
    _W_DB = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    _W_DECKS = arena.load_decks(_W_DB, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(_W_DB, _W_DECKS)
    _W_CKPT_SHA = r47c.sha256_file(ckpt_path)
    ckpt = arena.load_checkpoint(ckpt_path, deck_signature=deck_sig)
    _W_MODEL = arena.build_model_from_checkpoint(ckpt).eval()
    _W_POLICY_VER = rlc.policy_version_tag(_W_MODEL.policy_arch_version, gate.weights(_W_MODEL), _W_MIX_EPS)


def _run_one_episode(spec: dict[str, Any]) -> dict[str, Any]:
    ep_t0 = time.time()
    ep_name = spec["episode"]
    split = spec["split"]
    seat = spec["seat"]
    first = spec["first"]
    pair = spec["decks"]
    opp_mode = spec["opponent_mode"]
    seed = spec["seed"]

    job = gate.layered_v2_job(
        ep_name, _W_DECKS, pair, seed=seed, seat=seat, first=first,
        opponent_mode=opp_mode, model=_W_MODEL, db=_W_DB,
        checkpoint_sha=_W_CKPT_SHA, category_mix_eps=_W_MIX_EPS,
    )
    rec = gate.collect_layered_v2(job, _W_DB, _W_DECKS, _W_MODEL, capture=False)
    ver = r47c.verify_episode_replay(rec, job, _W_MODEL, _W_DB, _W_DECKS)

    raw_path = _W_OUT_DIR / "raw" / f"{ep_name}.json"
    raw_path.write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
    raw_sha = r47c.sha256_file(raw_path)

    rl_check = {
        "ok": False, "transitions": 0, "roundtrip_ok": 0,
        "max_lp_err": None, "max_val_err": None, "error": None,
    }
    ds_rel = None
    ds_sha = None
    mc_rows = []
    if rec["layered_v2"]["admitted"] and ver["replay_success"]:
        try:
            traj = rlc.build_learner_trajectory(rec)
            max_lp = 0.0
            max_v = 0.0
            rt_ok = 0
            exported_rows = []
            t_len = len(traj.transitions)
            r_t = float(traj.meta.game_result)
            for t_idx, tr in enumerate(traj.transitions):
                rlc.validate_transition(tr, traj.meta)
                d_row = tr.to_dict(traj.meta)
                tr_rt = rlc.RLTransition.from_dict(d_row)
                if tr_rt != tr:
                    raise ValueError("RLTransition round-trip mismatch")
                rt_ok += 1
                re_lp, re_v = rlc.recompute_transition_log_prob(_W_MODEL, tr)
                max_lp = max(max_lp, abs(re_lp - tr.behavior_log_prob))
                max_v = max(max_v, abs(re_v - tr.value))
                exported_rows.append(d_row)
                mc_rows.append({
                    "episode_id": ep_name,
                    "cell_id": spec["cell_id"],
                    "split": split,
                    "raw_seq": tr.raw_seq,
                    "step_index": t_idx,
                    "T": t_len,
                    "deck_assignment": spec["deck_assignment"],
                    "seat": seat,
                    "learner_deck": spec["learner_deck"],
                    "first": first,
                    "turn_order": spec["turn_order"],
                    "opponent_mode": opp_mode,
                    "terminal_reward": r_t,
                    "mc_return": (0.99 ** (t_len - 1 - t_idx)) * r_t,
                })
            ok_flag = (max_lp <= 1e-5 and max_v <= 1e-5)
            rl_check = {
                "ok": ok_flag,
                "transitions": t_len,
                "roundtrip_ok": rt_ok,
                "max_lp_err": max_lp,
                "max_val_err": max_v,
                "error": None if ok_flag else f"tolerance exceeded lp={max_lp} v={max_v}",
            }
            if ok_flag:
                ds_path = _W_OUT_DIR / "dataset" / split / f"{ep_name}.json"
                ds_path.write_text(
                    json.dumps({
                        "meta": {
                            "episode_id": ep_name,
                            "cell_id": spec["cell_id"],
                            "deck_assignment": spec["deck_assignment"],
                            "decks": pair,
                            "seat": seat,
                            "opponent_seat": spec["opponent_seat"],
                            "learner_deck": spec["learner_deck"],
                            "first": first,
                            "turn_order": spec["turn_order"],
                            "opponent_mode": opp_mode,
                            "split": split,
                            "model_sha256": traj.meta.model_sha256,
                            "policy_version": _W_POLICY_VER,
                            "policy_arch_version": traj.meta.policy_arch_version,
                            "feature_schema_version": traj.meta.feature_schema_version,
                            "category_mix_eps": traj.meta.category_mix_eps,
                            "seed": seed,
                            "opponent_id": traj.meta.opponent_id,
                            "game_result": traj.meta.game_result,
                            "gamma": traj.gamma,
                            "lam": traj.lam,
                            "use_env_step_discount": traj.use_env_step_discount,
                        },
                        "transitions": exported_rows,
                    }, separators=(",", ":")),
                    encoding="utf-8",
                )
                ds_rel = f"dataset/{split}/{ep_name}.json"
                ds_sha = r47c.sha256_file(ds_path)
        except Exception as exc:
            rl_check["error"] = f"{type(exc).__name__}: {exc}"

    m_loop = vr44.analyze_episode_metrics(rec, seat)
    lv2 = rec["layered_v2"]
    rows = rec["rows"]
    actor_set = set(rec.get("actor_rows") or [])
    exec_errs = 0
    for idx in actor_set:
        r = rows[idx]
        if not bool(r["mask"][int(r["index"])]) or r.get("receipt") is not True or r.get("answer") is None:
            exec_errs += 1

    return {
        "spec": spec,
        "elapsed_sec": round(time.time() - ep_t0, 2),
        "terminated": rec["terminated"],
        "truncated": rec["truncated"],
        "winner": rec["winner"],
        "reward": rec["reward"],
        "exception": rec.get("exception"),
        "admitted": lv2["admitted"],
        "l0_ok": lv2["l0_passed"],
        "l1_ok": lv2["l1_passed"],
        "l2_ok": lv2["l2_passed"],
        "l1_violations": lv2.get("l1_failures", {}),
        "rejection_reasons": rec.get("reasons", {}),
        "replay_success": ver["replay_success"],
        "replay_status": ver["replay_status"],
        "verify_max_logp_err": ver["max_logp_err"],
        "verify_max_prob_err": ver["max_prob_err"],
        "replay_error": ver["replay_error"],
        "rl_contract_check": rl_check,
        "raw_path": f"raw/{ep_name}.json",
        "raw_sha256": raw_sha,
        "raw_bytes": raw_path.stat().st_size,
        "dataset_path": ds_rel,
        "dataset_sha256": ds_sha,
        "actor_rows": len(actor_set),
        "exec_consistency_errors": exec_errs,
        "mc_rows": mc_rows,
        **m_loop,
    }


def main():
    ap = argparse.ArgumentParser(description="R47-A2 512-game balanced collector & full verifier")
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT"))
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--category-mix-eps", type=float, default=0.10)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    game_root, ckpt_path, out_dir = r47c.resolve_paths(
        game_root=args.game_root, checkpoint=args.checkpoint, out_dir=args.out_dir,
    )
    for sub in ("raw", "dataset/development", "dataset/final-test", "mc-returns", "cross-validation", "reports"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    # Copy frozen experiment plan
    plan_src = REPO_ROOT / "reports" / "native-parity-issue30" / "round47-a2-experiment-plan.md"
    if plan_src.exists():
        shutil.copy2(plan_src, out_dir / "experiment-plan.md")

    ckpt_sha_before = r47c.sha256_file(ckpt_path)
    assert ckpt_sha_before == EXPECTED_R45_SHA, f"unexpected checkpoint SHA256: {ckpt_sha_before}"

    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(db, decks)
    ckpt = arena.load_checkpoint(ckpt_path, deck_signature=deck_sig)
    model = arena.build_model_from_checkpoint(ckpt).eval()
    w_sha_before = gate.weights(model)
    assert w_sha_before == EXPECTED_WEIGHTS_SHA, f"unexpected weights fingerprint: {w_sha_before}"
    policy_ver = rlc.policy_version_tag(model.policy_arch_version, w_sha_before, args.category_mix_eps)

    # PRE-REGISTER all 512 episodes BEFORE collecting a single game
    schedule = build_512_balanced_schedule(base_seed=4720001)
    prereg_manifest = {
        "stage": "R47-A2-512-preregistered",
        "frozen_model_sha256": ckpt_sha_before,
        "weights_sha256": w_sha_before,
        "policy_version": policy_ver,
        "category_mix_eps": args.category_mix_eps,
        "total_games": len(schedule),
        "development_games": 416,
        "final_test_games": 96,
        "episodes": schedule,
    }
    (out_dir / "round47-a2-manifest.json").write_text(json.dumps(prereg_manifest, indent=2), encoding="utf-8")

    # Parallel deterministic collection + full replay + RLTransition verification
    results_by_ep: dict[str, dict[str, Any]] = {}
    done = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(game_root), str(ckpt_path), str(out_dir), args.category_mix_eps),
    ) as ex:
        futs = [ex.submit(_run_one_episode, spec) for spec in schedule]
        for fut in as_completed(futs):
            res = fut.result()
            results_by_ep[res["spec"]["episode"]] = res
            done += 1
            if done % 64 == 0 or not res["admitted"] or not res["replay_success"]:
                print(
                    f"[{done:03d}/512 {res['spec']['episode']}] adm={res['admitted']} replay={res['replay_status']} "
                    f"rl={res['rl_contract_check']['ok']} term={res['terminated']} trunc={res['truncated']} "
                    f"actor={res['actor_rows']} elapsed_total={time.time()-t0:.1f}s",
                    flush=True,
                )

    ordered = [results_by_ep[s["episode"]] for s in schedule]
    assert r47c.sha256_file(ckpt_path) == ckpt_sha_before

    # Write independent MC returns separately for development and final-test
    mc_dev = [row for r in ordered if r["spec"]["split"] == "development" for row in r["mc_rows"]]
    mc_test = [row for r in ordered if r["spec"]["split"] == "final-test" for row in r["mc_rows"]]
    mc_dev_p = out_dir / "mc-returns" / "mc_returns_development.json"
    mc_test_p = out_dir / "mc-returns" / "mc_returns_final_test.json"
    mc_dev_p.write_text(json.dumps(mc_dev, separators=(",", ":")), encoding="utf-8")
    mc_test_p.write_text(json.dumps(mc_test, separators=(",", ":")), encoding="utf-8")
    mc_manifest = {
        "gamma": 0.99,
        "use_env_step_discount": False,
        "development_count": len(mc_dev),
        "development_sha256": r47c.sha256_file(mc_dev_p),
        "final_test_count": len(mc_test),
        "final_test_sha256": r47c.sha256_file(mc_test_p),
        "total_count": len(mc_dev) + len(mc_test),
    }
    (out_dir / "mc-returns" / "mc_returns_manifest.json").write_text(json.dumps(mc_manifest, indent=2), encoding="utf-8")

    # Build final manifest & summary (strip mc_rows from summary JSON)
    ep_summaries = []
    manifest_eps = []
    win_by_factor = defaultdict(lambda: {"games": 0, "wins": 0})
    for r in ordered:
        sp = r["spec"]
        w = 1 if r["reward"] == 1 else 0
        for fk in (
            f"split:{sp['split']}",
            f"mode:{sp['opponent_mode']}",
            f"deck_assign:{sp['deck_assignment']}",
            f"seat:P{sp['seat']}",
            f"learner_deck:{sp['learner_deck']}",
            f"first:P{sp['first']}",
            f"turn_order:{sp['turn_order']}",
        ):
            win_by_factor[fk]["games"] += 1
            win_by_factor[fk]["wins"] += w

        ep_rec = {k: v for k, v in r.items() if k not in ("mc_rows", "spec")}
        ep_rec.update(sp)
        ep_summaries.append(ep_rec)
        manifest_eps.append({
            **sp,
            "raw_path": r["raw_path"],
            "raw_sha256": r["raw_sha256"],
            "raw_bytes": r["raw_bytes"],
            "dataset_path": r["dataset_path"],
            "dataset_sha256": r["dataset_sha256"],
            "admitted": r["admitted"],
            "replay_success": r["replay_success"],
            "rl_contract_ok": r["rl_contract_check"]["ok"],
            "terminated": r["terminated"],
            "truncated": r["truncated"],
            "winner": r["winner"],
            "reward": r["reward"],
            "actor_rows": r["actor_rows"],
            "policy_version": policy_ver,
            "checkpoint_sha256": ckpt_sha_before,
        })

    summary = {
        "stage": "R47-A2-512",
        "elapsed_sec": round(time.time() - t0, 2),
        "checkpoint_sha256": ckpt_sha_before,
        "weights_sha256": w_sha_before,
        "policy_version": policy_ver,
        "category_mix_eps": args.category_mix_eps,
        "total_games": len(ordered),
        "development_games": sum(1 for r in ordered if r["spec"]["split"] == "development"),
        "final_test_games": sum(1 for r in ordered if r["spec"]["split"] == "final-test"),
        "terminated_games": sum(1 for r in ordered if r["terminated"]),
        "truncated_games": sum(1 for r in ordered if r["truncated"]),
        "exception_games": sum(1 for r in ordered if r["exception"] is not None),
        "admitted_games": sum(1 for r in ordered if r["admitted"]),
        "replay_verified_games": sum(1 for r in ordered if r["replay_success"]),
        "rl_contract_verified_games": sum(1 for r in ordered if r["rl_contract_check"]["ok"]),
        "l0_violation_games": sum(1 for r in ordered if not r["l0_ok"]),
        "l1_violation_games": sum(1 for r in ordered if not r["l1_ok"]),
        "l2_violation_games": sum(1 for r in ordered if not r["l2_ok"]),
        "exec_consistency_errors": sum(r["exec_consistency_errors"] for r in ordered),
        "total_actor_rows": sum(r["actor_rows"] for r in ordered),
        "dev_actor_rows": len(mc_dev),
        "final_test_actor_rows": len(mc_test),
        "max_verify_logp_err": max((r["verify_max_logp_err"] for r in ordered if r["verify_max_logp_err"] is not None), default=None),
        "max_verify_prob_err": max((r["verify_max_prob_err"] for r in ordered if r["verify_max_prob_err"] is not None), default=None),
        "max_rl_lp_err": max((r["rl_contract_check"]["max_lp_err"] for r in ordered if r["rl_contract_check"]["max_lp_err"] is not None), default=None),
        "max_rl_val_err": max((r["rl_contract_check"]["max_val_err"] for r in ordered if r["rl_contract_check"]["max_val_err"] is not None), default=None),
        "total_adj_2step_loops": sum(r["adj_2step_loops"] for r in ordered),
        "total_multi3_cycles": sum(r["multi3_cycles"] for r in ordered),
        "total_repeat_state_moves": sum(r["repeat_state_moves"] for r in ordered),
        "win_by_factor": dict(sorted(win_by_factor.items())),
        "mc_manifest": mc_manifest,
        "episodes": ep_summaries,
    }
    summary_p = out_dir / "summary.json"
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    final_manifest = {
        "stage": "R47-A2-512",
        "policy_version": policy_ver,
        "checkpoint_sha256": ckpt_sha_before,
        "summary_sha256": r47c.sha256_file(summary_p),
        "mc_manifest_sha256": r47c.sha256_file(out_dir / "mc-returns" / "mc_returns_manifest.json"),
        "episodes": manifest_eps,
    }
    (out_dir / "manifest.json").write_text(json.dumps(final_manifest, indent=2), encoding="utf-8")

    print("\n=== R47-A2 512-GAME COLLECTION SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
