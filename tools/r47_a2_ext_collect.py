"""R47-A2-EXT: 512-game expansion collector with monotonic timing benchmarks,
full Layered-v2 replay, 10-point RLTransition audit, and sealed 192-game final test set.

Merges prior 512 R47-A2 episodes (all reclassified into development) with 320 new dev + 192 new final-test
episodes to form the 1,024-game balanced dataset (832 dev + 192 final-test).
Strictly seals final-test outcome/MC statistics during collection.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import platform
import shutil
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
import r47_pilot_collect as r47c  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402

EXPECTED_R45_SHA = "2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe"
EXPECTED_WEIGHTS_SHA = "25660495e173a384734e2ee72b5c9822f660b18bc0dfac0f192d784ef8eb979e"


def build_ext_512_schedule(base_seed: int = 4730001) -> list[dict[str, Any]]:
    """Build 16 balanced cells x 32 games = 512 new games (20 dev + 12 final-test per cell)."""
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
            split = "development" if k < 20 else "final-test"
            schedule.append({
                "episode": f"R47A2X-{idx:03d}",
                "batch": "R47-A2-EXT",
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
    assert sum(1 for s in schedule if s["split"] == "development") == 320
    assert sum(1 for s in schedule if s["split"] == "final-test") == 192
    return schedule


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


def _run_one_episode_benchmarked(spec: dict[str, Any]) -> dict[str, Any]:
    ep_start_wall = time.time()
    t_ep0 = time.perf_counter()

    ep_name = spec["episode"]
    split = spec["split"]
    seat = spec["seat"]
    first = spec["first"]
    pair = spec["decks"]
    opp_mode = spec["opponent_mode"]
    seed = spec["seed"]

    # 1. Init timing
    t_init0 = time.perf_counter()
    job = gate.layered_v2_job(
        ep_name, _W_DECKS, pair, seed=seed, seat=seat, first=first,
        opponent_mode=opp_mode, model=_W_MODEL, db=_W_DB,
        checkpoint_sha=_W_CKPT_SHA, category_mix_eps=_W_MIX_EPS,
    )
    init_sec = time.perf_counter() - t_init0

    # 2. Natural game execution timing
    t_game0 = time.perf_counter()
    rec = gate.collect_layered_v2(job, _W_DB, _W_DECKS, _W_MODEL, capture=False)
    game_sec = time.perf_counter() - t_game0

    # 3. Raw JSON save timing
    t_save0 = time.perf_counter()
    raw_path = _W_OUT_DIR / "raw" / f"{ep_name}.json"
    raw_path.write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
    raw_sha = r47c.sha256_file(raw_path)
    raw_save_sec = time.perf_counter() - t_save0

    # 4. Full Layered-v2 deterministic replay timing
    t_rep0 = time.perf_counter()
    ver = r47c.verify_episode_replay(rec, job, _W_MODEL, _W_DB, _W_DECKS)
    replay_sec = time.perf_counter() - t_rep0

    # 5. 10-point RLTransition build + round-trip + recomputation + state chain audit timing
    t_rl0 = time.perf_counter()
    rows = rec["rows"]
    chain_ok = (
        len(rows) > 0
        and rows[0].get("before") == rec.get("initial")
        and rows[-1].get("after") == rec.get("final")
        and all(rows[i].get("after") == rows[i + 1].get("before") for i in range(len(rows) - 1))
    )

    rl_check = {
        "ok": False, "transitions": 0, "roundtrip_ok": 0,
        "max_lp_err": None, "max_val_err": None, "dim_errors": 0,
        "ownership_errors": 0, "receipt_errors": 0, "chain_ok": chain_ok, "error": None,
    }
    rl_build_sec = 0.0
    rl_recompute_sec = 0.0
    ds_rel = None
    ds_sha = None
    mc_rows = []

    if rec["layered_v2"]["admitted"] and ver["replay_success"]:
        try:
            t_b0 = time.perf_counter()
            traj = rlc.build_learner_trajectory(rec)
            t_len = len(traj.transitions)
            r_t = float(traj.meta.game_result)
            exported_rows = []
            rt_ok = 0
            dim_errs = 0
            own_errs = 0
            rec_errs = 0
            for t_idx, (tr, raw_seq) in enumerate(zip(traj.transitions, rec["actor_rows"], strict=True)):
                rlc.validate_transition(tr, traj.meta)
                d_row = tr.to_dict(traj.meta)
                if rlc.RLTransition.from_dict(d_row) != tr:
                    raise ValueError("from_dict round-trip mismatch")
                rt_ok += 1
                if len(tr.state) != _W_MODEL.state_dim or any(len(c) != _W_MODEL.action_dim for c in tr.candidates):
                    dim_errs += 1
                r = rows[raw_seq]
                if r.get("source") != "model" or r.get("seat") != seat or r.get("seat_role") != "learner":
                    own_errs += 1
                if r.get("receipt") is not True or not bool(r["mask"][int(r["index"])]):
                    rec_errs += 1
                exported_rows.append(d_row)
                mc_rows.append({
                    "episode_id": ep_name,
                    "batch": "R47-A2-EXT",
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
            rl_build_sec = time.perf_counter() - t_b0

            t_rc0 = time.perf_counter()
            max_lp = 0.0
            max_v = 0.0
            for tr in traj.transitions:
                re_lp, re_v = rlc.recompute_transition_log_prob(_W_MODEL, tr)
                max_lp = max(max_lp, abs(re_lp - tr.behavior_log_prob))
                max_v = max(max_v, abs(re_v - tr.value))
            rl_recompute_sec = time.perf_counter() - t_rc0

            ok_flag = (
                max_lp <= 1e-5 and max_v <= 1e-5
                and dim_errs == 0 and own_errs == 0 and rec_errs == 0 and chain_ok
            )
            rl_check = {
                "ok": ok_flag, "transitions": t_len, "roundtrip_ok": rt_ok,
                "max_lp_err": max_lp, "max_val_err": max_v,
                "dim_errors": dim_errs, "ownership_errors": own_errs,
                "receipt_errors": rec_errs, "chain_ok": chain_ok,
                "error": None if ok_flag else "audit invariant failure",
            }
            if ok_flag:
                ds_path = _W_OUT_DIR / "dataset" / split / f"{ep_name}.json"
                ds_path.write_text(
                    json.dumps({
                        "meta": {
                            "episode_id": ep_name,
                            "batch": "R47-A2-EXT",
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

    rl_total_audit_sec = time.perf_counter() - t_rl0
    ep_total_sec = time.perf_counter() - t_ep0
    ep_end_wall = time.time()
    lv2 = rec["layered_v2"]

    return {
        "spec": spec,
        "timing": {
            "episode_start_time": round(ep_start_wall, 3),
            "episode_end_time": round(ep_end_wall, 3),
            "init_sec": round(init_sec, 6),
            "game_elapsed_sec": round(game_sec, 6),
            "raw_save_sec": round(raw_save_sec, 6),
            "replay_sec": round(replay_sec, 6),
            "rl_build_sec": round(rl_build_sec, 6),
            "rl_recompute_sec": round(rl_recompute_sec, 6),
            "rl_total_audit_sec": round(rl_total_audit_sec, 6),
            "episode_total_sec": round(ep_total_sec, 6),
        },
        "terminated": rec["terminated"],
        "truncated": rec["truncated"],
        "exception": rec.get("exception"),
        "admitted": lv2["admitted"],
        "l0_ok": lv2["l0_passed"],
        "l1_ok": lv2["l1_passed"],
        "l2_ok": lv2["l2_passed"],
        "replay_success": ver["replay_success"],
        "replay_status": ver["replay_status"],
        "verify_max_logp_err": ver["max_logp_err"],
        "verify_max_prob_err": ver["max_prob_err"],
        "rl_contract_check": rl_check,
        "raw_path": f"raw/{ep_name}.json",
        "raw_sha256": raw_sha,
        "raw_bytes": raw_path.stat().st_size,
        "dataset_path": ds_rel,
        "dataset_sha256": ds_sha,
        "actor_rows": len(rec.get("actor_rows") or []),
        "mc_rows": mc_rows,
    }


def _time_stats(vals: list[float]) -> dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "sum_cpu_worker_sec": round(float(np.sum(arr)), 3),
        "mean_sec": round(float(np.mean(arr)), 4),
        "p50_sec": round(float(np.percentile(arr, 50)), 4),
        "p95_sec": round(float(np.percentile(arr, 95)), 4),
        "min_sec": round(float(np.min(arr)), 4),
        "max_sec": round(float(np.max(arr)), 4),
    }


def main():
    ap = argparse.ArgumentParser(description="R47-A2-EXT 512-game benchmarked collector (sealed final test)")
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT"))
    ap.add_argument("--r47a2-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--category-mix-eps", type=float, default=0.10)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t_wall0 = time.perf_counter()
    game_root, ckpt_path, out_dir = r47c.resolve_paths(
        game_root=args.game_root, checkpoint=args.checkpoint, out_dir=args.out_dir,
    )
    r47a2_dir = Path(args.r47a2_dir).resolve()
    for sub in ("raw", "dataset/development", "dataset/final-test", "mc-returns", "cross-validation", "candidate", "final-test", "reports"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    plan_src = REPO_ROOT / "reports" / "native-parity-issue30" / "round47-a2-ext-plan.md"
    if plan_src.exists():
        shutil.copy2(plan_src, out_dir / "experiment-plan.md")

    ckpt_sha = r47c.sha256_file(ckpt_path)
    assert ckpt_sha == EXPECTED_R45_SHA
    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(db, decks)
    ckpt = arena.load_checkpoint(ckpt_path, deck_signature=deck_sig)
    model = arena.build_model_from_checkpoint(ckpt).eval()
    w_sha = gate.weights(model)
    assert w_sha == EXPECTED_WEIGHTS_SHA
    policy_ver = rlc.policy_version_tag(model.policy_arch_version, w_sha, args.category_mix_eps)

    # PRE-REGISTER new 512 episodes BEFORE collecting a single game
    new_schedule = build_ext_512_schedule(base_seed=4730001)
    prior_manifest = json.loads((r47a2_dir / "manifest.json").read_text(encoding="utf-8"))
    prior_seeds = {e["seed"] for e in prior_manifest["episodes"]}
    new_seeds = {s["seed"] for s in new_schedule}
    assert len(prior_seeds & new_seeds) == 0, "seed collision with R47-A2!"

    (out_dir / "round47-a2-ext-manifest.json").write_text(
        json.dumps({
            "stage": "R47-A2-EXT-preregistered",
            "frozen_model_sha256": ckpt_sha,
            "weights_sha256": w_sha,
            "policy_version": policy_ver,
            "category_mix_eps": args.category_mix_eps,
            "prior_r47a2_dev_games": 512,
            "new_dev_games": 320,
            "new_final_test_games": 192,
            "total_merged_games": 1024,
            "new_episodes": new_schedule,
        }, indent=2),
        encoding="utf-8",
    )

    # Run benchmarked parallel collection + replay + 10-point RL audit
    results_by_ep: dict[str, dict[str, Any]] = {}
    done = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(game_root), str(ckpt_path), str(out_dir), args.category_mix_eps),
    ) as ex:
        futs = [ex.submit(_run_one_episode_benchmarked, spec) for spec in new_schedule]
        for fut in as_completed(futs):
            res = fut.result()
            results_by_ep[res["spec"]["episode"]] = res
            done += 1
            if done % 64 == 0 or not res["admitted"] or not res["replay_success"]:
                print(
                    f"[{done:03d}/512 {res['spec']['episode']}] split={res['spec']['split']} "
                    f"adm={res['admitted']} replay={res['replay_status']} rl={res['rl_contract_check']['ok']} "
                    f"game={res['timing']['game_elapsed_sec']:.2f}s replay={res['timing']['replay_sec']:.2f}s "
                    f"wall={time.perf_counter()-t_wall0:.1f}s",
                    flush=True,
                )

    total_wall_sec = time.perf_counter() - t_wall0
    ordered = [results_by_ep[s["episode"]] for s in new_schedule]
    assert r47c.sha256_file(ckpt_path) == ckpt_sha

    # Save MC returns: merge prior 512 (dev) + new 320 (dev) = 832 dev; seal new 192 final-test separately!
    prior_mc_dev = json.loads((r47a2_dir / "mc-returns" / "mc_returns_development.json").read_text(encoding="utf-8"))
    prior_mc_old_test = json.loads((r47a2_dir / "mc-returns" / "mc_returns_final_test.json").read_text(encoding="utf-8"))
    prior_mc_all_as_dev = [dict(r, split="development", batch="R47-A2") for r in (prior_mc_dev + prior_mc_old_test)]
    new_mc_dev = [row for r in ordered if r["spec"]["split"] == "development" for row in r["mc_rows"]]
    new_mc_test = [row for r in ordered if r["spec"]["split"] == "final-test" for row in r["mc_rows"]]
    merged_mc_dev = prior_mc_all_as_dev + new_mc_dev

    mc_dev_p = out_dir / "mc-returns" / "mc_returns_development_832.json"
    mc_test_p = out_dir / "mc-returns" / "mc_returns_final_test_192_sealed.json"
    mc_dev_p.write_text(json.dumps(merged_mc_dev, separators=(",", ":")), encoding="utf-8")
    mc_test_p.write_text(json.dumps(new_mc_test, separators=(",", ":")), encoding="utf-8")
    mc_manifest = {
        "gamma": 0.99,
        "use_env_step_discount": False,
        "development_episodes": 832,
        "development_count": len(merged_mc_dev),
        "development_sha256": r47c.sha256_file(mc_dev_p),
        "final_test_episodes": 192,
        "final_test_count": len(new_mc_test),
        "final_test_sha256": r47c.sha256_file(mc_test_p),
        "total_count": len(merged_mc_dev) + len(new_mc_test),
        "final_test_sealed": True,
    }
    (out_dir / "mc-returns" / "mc_returns_manifest.json").write_text(json.dumps(mc_manifest, indent=2), encoding="utf-8")

    # Build merged 1,024-game manifest (512 prior R47-A2 refs + 512 new R47-A2-EXT)
    merged_manifest_eps = []
    for pe in prior_manifest["episodes"]:
        merged_manifest_eps.append({
            **pe,
            "batch": "R47-A2",
            "split": "development",  # All 512 prior episodes reclassified into development!
            "prior_r47a2_dataset_abs": str((r47a2_dir / pe["dataset_path"]).resolve()),
        })
    for r in ordered:
        merged_manifest_eps.append({
            **r["spec"],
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
            "actor_rows": r["actor_rows"],
            "policy_version": policy_ver,
            "checkpoint_sha256": ckpt_sha,
        })

    # Performance benchmark summary (strictly separated by phase!)
    perf = {
        "workers": args.workers,
        "total_wall_sec": round(total_wall_sec, 3),
        "games_per_min_wall_full_pipeline": round(512.0 / (total_wall_sec / 60.0), 2),
        "init_timing": _time_stats([r["timing"]["init_sec"] for r in ordered]),
        "game_collection_timing": _time_stats([r["timing"]["game_elapsed_sec"] for r in ordered]),
        "raw_save_timing": _time_stats([r["timing"]["raw_save_sec"] for r in ordered]),
        "replay_timing": _time_stats([r["timing"]["replay_sec"] for r in ordered]),
        "rl_build_timing": _time_stats([r["timing"]["rl_build_sec"] for r in ordered]),
        "rl_recompute_timing": _time_stats([r["timing"]["rl_recompute_sec"] for r in ordered]),
        "rl_total_audit_timing": _time_stats([r["timing"]["rl_total_audit_sec"] for r in ordered]),
        "episode_total_timing": _time_stats([r["timing"]["episode_total_sec"] for r in ordered]),
        "effective_game_only_games_per_min": round(512.0 / ((sum(r["timing"]["game_elapsed_sec"] for r in ordered) / args.workers) / 60.0), 2),
        "effective_replay_only_games_per_min": round(512.0 / ((sum(r["timing"]["replay_sec"] for r in ordered) / args.workers) / 60.0), 2),
        "env": {
            "os": f"{platform.system()} {platform.release()} ({platform.version()})",
            "python": sys.version.split()[0],
            "pytorch": torch.__version__,
            "numpy": np.__version__,
            "engine_fingerprint": arena.engine_fingerprint(),
            "logical_cpus": os.cpu_count(),
        },
    }

    # Note: summary intentionally omits final-test win/loss & MC return stats to preserve sealing!
    summary = {
        "stage": "R47-A2-EXT-512-new-1024-total",
        "checkpoint_sha256": ckpt_sha,
        "weights_sha256": w_sha,
        "policy_version": policy_ver,
        "new_games": 512,
        "new_terminated": sum(1 for r in ordered if r["terminated"]),
        "new_truncated": sum(1 for r in ordered if r["truncated"]),
        "new_exceptions": sum(1 for r in ordered if r["exception"] is not None),
        "new_admitted": sum(1 for r in ordered if r["admitted"]),
        "new_replay_passed": sum(1 for r in ordered if r["replay_success"]),
        "new_rl_contract_passed": sum(1 for r in ordered if r["rl_contract_check"]["ok"]),
        "new_l0_violations": sum(1 for r in ordered if not r["l0_ok"]),
        "new_l1_violations": sum(1 for r in ordered if not r["l1_ok"]),
        "new_l2_violations": sum(1 for r in ordered if not r["l2_ok"]),
        "new_chain_errors": sum(1 for r in ordered if not r["rl_contract_check"]["chain_ok"]),
        "new_dim_errors": sum(r["rl_contract_check"]["dim_errors"] for r in ordered),
        "new_ownership_errors": sum(r["rl_contract_check"]["ownership_errors"] for r in ordered),
        "new_receipt_errors": sum(r["rl_contract_check"]["receipt_errors"] for r in ordered),
        "new_max_verify_logp_err": max((r["verify_max_logp_err"] for r in ordered if r["verify_max_logp_err"] is not None), default=None),
        "new_max_verify_prob_err": max((r["verify_max_prob_err"] for r in ordered if r["verify_max_prob_err"] is not None), default=None),
        "new_max_rl_lp_err": max((r["rl_contract_check"]["max_lp_err"] for r in ordered if r["rl_contract_check"]["max_lp_err"] is not None), default=None),
        "new_max_rl_val_err": max((r["rl_contract_check"]["max_val_err"] for r in ordered if r["rl_contract_check"]["max_val_err"] is not None), default=None),
        "new_dev_actor_rows": len(new_mc_dev),
        "new_final_test_actor_rows": len(new_mc_test),
        "merged_dev_episodes": 832,
        "merged_dev_actor_rows": len(merged_mc_dev),
        "merged_final_test_episodes": 192,
        "merged_final_test_actor_rows": len(new_mc_test),
        "final_test_outcomes_sealed": True,
        "performance_benchmark": perf,
        "mc_manifest": mc_manifest,
    }
    summary_p = out_dir / "summary.json"
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    (out_dir / "manifest.json").write_text(
        json.dumps({
            "stage": "R47-A2-EXT-1024",
            "policy_version": policy_ver,
            "checkpoint_sha256": ckpt_sha,
            "prior_r47a2_manifest_sha256": r47c.sha256_file(r47a2_dir / "manifest.json"),
            "summary_sha256": r47c.sha256_file(summary_p),
            "mc_manifest_sha256": r47c.sha256_file(out_dir / "mc-returns" / "mc_returns_manifest.json"),
            "episodes": merged_manifest_eps,
        }, indent=2),
        encoding="utf-8",
    )

    print("\n=== R47-A2-EXT 512-GAME COLLECTION & BENCHMARK SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
