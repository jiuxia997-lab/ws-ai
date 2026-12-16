"""R47-A2-EXT: Frozen evaluation pipeline for 832-game 5-fold Nested Group CV,
832-game Independent Critic Encoder candidate training, and ONE-SHOT 192-game final test.

Strictly follows pre-registered acceptance criteria:
  1. D Episode MSE < B (Group-only) on final 192 games
  2. Paired Episode Bootstrap 95% CI upper bound of (D - B) STRICTLY < 0.0
  3. 16-cell group-centered Pearson > 0.0
  4. 16-cell group-centered MSE < Group-only
  5. Paired Episode Bootstrap 95% CI upper bound of (D - C) STRICTLY < 0.0
  6. No severe subgroup degradation (D beats Zero on both bd2 and xingta, P1/P2, first/second, selfplay/heuristic)
  7. Actor & state_encoder strictly frozen (max_logp_delta == 0.0, max_prob_delta == 0.0)
  8. Full data & model SHA256 traceability
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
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
import ppo_trainer as ppo  # noqa: E402
import r47_a2_critic_eval as a2eval  # noqa: E402
import r47b_critic_warmup as r47b  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402

EXPECTED_R47B_SHA = "eabdf71be40884c3e81caa1308c7639ff0e997bd3a77f8fd3810d2e879ed3961"


def load_merged_1024_episodes(ext_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    manifest_p = ext_dir / "manifest.json"
    manifest_sha = r47b.sha256_file(manifest_p)
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    dev_eps, test_eps = [], []
    for entry in manifest["episodes"]:
        if not (entry["admitted"] and entry["replay_success"] and entry["rl_contract_ok"]):
            continue
        if entry.get("batch") == "R47-A2":
            ds_path = Path(entry["prior_r47a2_dataset_abs"])
        else:
            ds_path = ext_dir / entry["dataset_path"]
        assert r47b.sha256_file(ds_path) == entry["dataset_sha256"], f"sha mismatch {ds_path}"
        obj = json.loads(ds_path.read_text(encoding="utf-8"))
        em = obj["meta"]
        meta = rlc.RLEpisodeMeta(
            episode_id=em["episode_id"],
            seat=int(em["seat"]),
            model_sha256=em["model_sha256"],
            policy_arch_version=em["policy_arch_version"],
            feature_schema_version=int(em["feature_schema_version"]),
            seed=int(em["seed"]),
            opponent_id=em["opponent_id"],
            game_result=int(em["game_result"]),
            category_mix_eps=float(em["category_mix_eps"]),
        )
        trs = tuple(rlc.RLTransition.from_dict(d) for d in obj["transitions"])
        traj = rlc.RLTrajectory(
            meta=meta, transitions=trs,
            gamma=float(em["gamma"]), lam=float(em["lam"]),
            use_env_step_discount=bool(em["use_env_step_discount"]),
        )
        t_len = len(trs)
        r_t = float(meta.game_result)
        mc_returns = np.array([(0.99 ** (t_len - 1 - i)) * r_t for i in range(t_len)], dtype=np.float64)
        rec = {
            "episode_id": meta.episode_id,
            "batch": entry["batch"],
            "cell_id": int(em["cell_id"]),
            "deck_assignment": em["deck_assignment"],
            "seat": meta.seat,
            "learner_deck": em["learner_deck"],
            "first": int(em["first"]),
            "turn_order": em["turn_order"],
            "opponent_mode": em["opponent_mode"],
            "game_result": meta.game_result,
            "split": entry["split"],
            "traj": traj,
            "mc_returns": mc_returns,
        }
        if entry["split"] == "development":
            dev_eps.append(rec)
        else:
            test_eps.append(rec)
    assert not ({e["episode_id"] for e in dev_eps} & {e["episode_id"] for e in test_eps})
    return dev_eps, test_eps, manifest_sha


def main():
    ap = argparse.ArgumentParser(description="R47-A2-EXT: 832-game 5-fold CV, candidate training, and ONE-SHOT 192-game final test")
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT"))
    ap.add_argument("--ext-dir", required=True)
    ap.add_argument("--r45-ckpt", required=True)
    ap.add_argument("--r47b-ckpt", required=True)
    ap.add_argument("--git-sha", default="f83b6e29cf06649198a724d994734608cb045a6e")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(1)

    game_root = Path(args.game_root).resolve()
    ext_dir = Path(args.ext_dir).resolve()
    r45_ckpt = Path(args.r45_ckpt).resolve()
    r47b_ckpt = Path(args.r47b_ckpt).resolve()

    r45_sha = r47b.sha256_file(r45_ckpt)
    r47b_sha = r47b.sha256_file(r47b_ckpt)
    assert r45_sha == r47b.HISTORICAL_CKPTS_EXPECTED["r45_bc_best.pt"]
    assert r47b_sha == EXPECTED_R47B_SHA

    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(db, decks)

    r45_data = arena.load_checkpoint(r45_ckpt, deck_signature=deck_sig)
    r47b_data = arena.load_checkpoint(r47b_ckpt, deck_signature=deck_sig)
    ext_r45_model = arena.build_model_from_checkpoint(r45_data).eval()
    ext_r47b_model = arena.build_model_from_checkpoint(r47b_data).eval()
    ref_fp = r47b.module_fingerprints(a2eval.build_variant(r45_data, independent_critic_encoder=True))

    # Load 832 dev episodes (and 192 sealed test episodes — NOT inspected until Step 3!)
    dev_eps, test_eps, manifest_sha = load_merged_1024_episodes(ext_dir)
    print(f"Loaded {len(dev_eps)} development episodes + {len(test_eps)} sealed final-test episodes", flush=True)

    # =========================================================================
    # STEP 1: 832-GAME 5-FOLD NESTED STRATIFIED GROUP CV (dev_eps ONLY!)
    # =========================================================================
    folds = a2eval.build_stratified_5folds(dev_eps, seed=473501)
    cv_preds: dict[str, dict[str, np.ndarray]] = {
        "A_zero": {}, "B_group_only": {}, "C_shared": {}, "D_independent": {},
        "E_ext_r45": {}, "F_ext_r47b": {},
    }
    fold_summaries = []
    actor_freeze_ok_all = True

    for f_idx in range(5):
        outer_test = folds[f_idx]
        outer_train = [ep for j in range(5) if j != f_idx for ep in folds[j]]
        in_tr, in_va = a2eval.split_inner_80_20(outer_train, fold_seed=473510 + f_idx)
        assert not ({e["episode_id"] for e in in_tr} & {e["episode_id"] for e in in_va})
        assert not ({e["episode_id"] for e in in_tr} & {e["episode_id"] for e in outer_test})
        assert not ({e["episode_id"] for e in in_va} & {e["episode_id"] for e in outer_test})

        for ep in outer_test:
            cv_preds["A_zero"][ep["episode_id"]] = np.zeros_like(ep["mc_returns"])

        cell_vals = defaultdict(list)
        for ep in outer_train:
            cell_vals[ep["cell_id"]].append(ep["mc_returns"])
        cell_means = {cid: float(np.mean(np.concatenate(v))) for cid, v in cell_vals.items()}
        for ep in outer_test:
            cv_preds["B_group_only"][ep["episode_id"]] = np.full_like(ep["mc_returns"], cell_means[ep["cell_id"]])

        cv_preds["E_ext_r45"].update(a2eval.predict_eps(ext_r45_model, outer_test))
        cv_preds["F_ext_r47b"].update(a2eval.predict_eps(ext_r47b_model, outer_test))

        m_c = a2eval.build_variant(r45_data, independent_critic_encoder=False)
        res_c = ppo.run_critic_warmup(
            m_c, [e["traj"] for e in in_tr], val_trajectories=[e["traj"] for e in in_va],
            epochs=20, batch_size=64, lr=1e-3, weight_decay=1e-4, max_updates=6000,
            max_grad_norm=1.0, seed=473600 + f_idx, target_mode="mc", gamma=0.99, patience=5,
            train_critic_encoder=False,
        )
        fp_c = r47b.module_fingerprints(m_c)
        cv_preds["C_shared"].update(a2eval.predict_eps(m_c, outer_test))

        m_d = a2eval.build_variant(r45_data, independent_critic_encoder=True)
        res_d = ppo.run_critic_warmup(
            m_d, [e["traj"] for e in in_tr], val_trajectories=[e["traj"] for e in in_va],
            epochs=20, batch_size=64, lr=1e-3, weight_decay=1e-4, max_updates=6000,
            max_grad_norm=1.0, seed=473600 + f_idx, target_mode="mc", gamma=0.99, patience=5,
            train_critic_encoder=True,
        )
        fp_d = r47b.module_fingerprints(m_d)
        cv_preds["D_independent"].update(a2eval.predict_eps(m_d, outer_test))

        fold_actor_ok = (
            fp_c["actor_exclusive_sha256"] == ref_fp["actor_exclusive_sha256"]
            and fp_c["shared_encoder_sha256"] == ref_fp["shared_encoder_sha256"]
            and fp_d["actor_exclusive_sha256"] == ref_fp["actor_exclusive_sha256"]
            and fp_d["shared_encoder_sha256"] == ref_fp["shared_encoder_sha256"]
            and res_c["actor_max_logp_delta"] == 0.0
            and res_d["actor_max_logp_delta"] == 0.0
        )
        actor_freeze_ok_all = actor_freeze_ok_all and fold_actor_ok

        f_dir = ext_dir / "cross-validation" / f"fold-{f_idx + 1}"
        f_dir.mkdir(parents=True, exist_ok=True)
        b_mse = float(np.mean([np.mean((cv_preds["B_group_only"][e["episode_id"]] - e["mc_returns"]) ** 2) for e in outer_test]))
        c_mse = float(np.mean([np.mean((cv_preds["C_shared"][e["episode_id"]] - e["mc_returns"]) ** 2) for e in outer_test]))
        d_mse = float(np.mean([np.mean((cv_preds["D_independent"][e["episode_id"]] - e["mc_returns"]) ** 2) for e in outer_test]))
        f_rec = {
            "fold": f_idx + 1,
            "inner_train_episodes": len(in_tr),
            "inner_val_episodes": len(in_va),
            "outer_test_episodes": len(outer_test),
            "B_ep_mse": round(b_mse, 6),
            "C_ep_mse": round(c_mse, 6),
            "C_best_epoch": res_c["best_epoch"],
            "D_ep_mse": round(d_mse, 6),
            "D_best_epoch": res_d["best_epoch"],
            "actor_freeze_ok": fold_actor_ok,
            "C_epoch_logs": res_c["epoch_logs"],
            "D_epoch_logs": res_d["epoch_logs"],
        }
        (f_dir / "fold_log.json").write_text(json.dumps(f_rec, indent=2), encoding="utf-8")
        fold_summaries.append({k: v for k, v in f_rec.items() if not k.endswith("_epoch_logs")})
        print(
            f"[832-CV Fold {f_idx+1}/5] B={b_mse:.4f} C={c_mse:.4f}(ep={res_c['best_epoch']}) "
            f"D={d_mse:.4f}(ep={res_d['best_epoch']}) actor_ok={fold_actor_ok}",
            flush=True,
        )

    cv_metrics = {m: a2eval.eval_predictions(dev_eps, p) for m, p in cv_preds.items()}
    cv_boot = a2eval.bootstrap_pairs(dev_eps, cv_preds, n_boot=2000, seed=473599)

    # =========================================================================
    # STEP 2: TRAIN & FREEZE CANDIDATE MODEL ON ALL 832 DEV EPISODES
    # =========================================================================
    dev_tr, dev_va = a2eval.split_inner_80_20(dev_eps, fold_seed=473900)
    m_c_cand = a2eval.build_variant(r45_data, independent_critic_encoder=False)
    res_c_cand = ppo.run_critic_warmup(
        m_c_cand, [e["traj"] for e in dev_tr], val_trajectories=[e["traj"] for e in dev_va],
        epochs=20, batch_size=64, lr=1e-3, weight_decay=1e-4, max_updates=6000,
        max_grad_norm=1.0, seed=473901, target_mode="mc", gamma=0.99, patience=5,
        train_critic_encoder=False,
    )

    m_d_cand = a2eval.build_variant(r45_data, independent_critic_encoder=True)
    res_d_cand = ppo.run_critic_warmup(
        m_d_cand, [e["traj"] for e in dev_tr], val_trajectories=[e["traj"] for e in dev_va],
        epochs=20, batch_size=64, lr=1e-3, weight_decay=1e-4, max_updates=6000,
        max_grad_norm=1.0, seed=473901, target_mode="mc", gamma=0.99, patience=5,
        train_critic_encoder=True,
    )
    fp_d_cand = r47b.module_fingerprints(m_d_cand)
    cand_actor_ok = (
        fp_d_cand["actor_exclusive_sha256"] == ref_fp["actor_exclusive_sha256"]
        and fp_d_cand["shared_encoder_sha256"] == ref_fp["shared_encoder_sha256"]
        and fp_d_cand["non_critic_buffers_sha256"] == ref_fp["non_critic_buffers_sha256"]
        and res_d_cand["actor_max_logp_delta"] == 0.0
    )
    actor_freeze_ok_all = actor_freeze_ok_all and cand_actor_ok

    mc_manifest_p = ext_dir / "mc-returns" / "mc_returns_manifest.json"
    mc_manifest_sha = r47b.sha256_file(mc_manifest_p)

    cand_dir = ext_dir / "candidate"
    cand_dir.mkdir(parents=True, exist_ok=True)
    cand_ckpt_path = cand_dir / "r47_critic_independent_encoder_candidate.pt"
    ppo.atomic_save_checkpoint({
        "arena_version": arena.HIERARCHICAL_FORMAT_VERSION,
        "decision_protocol_version": arena.DECISION_PROTOCOL_VERSION,
        "action_encoding_version": arena.ACTION_ENCODING_VERSION,
        "feature_schema_version": m_d_cand.feature_schema_version,
        "policy_arch_version": m_d_cand.policy_arch_version,
        "independent_critic_encoder": True,
        "deck_signature": deck_sig,
        "deck_pool": ["bd2", "xingta"],
        "card_vocab": list(m_d_cand.card_vocab),
        "model": m_d_cand.state_dict(),
        "r47_a2_ext_candidate_metadata": {
            "is_production_checkpoint": False,
            "base_model_sha256": r45_sha,
            "init_method": "copy_from_shared_state_encoder",
            "training_config": {
                "target_mode": "mc", "gamma": 0.99, "optimizer": "Adam",
                "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 64,
                "max_grad_norm": 1.0, "max_epochs": 20, "patience": 5, "seed": 473901,
            },
            "mc_returns_manifest_sha256": mc_manifest_sha,
            "dev_manifest_sha256": manifest_sha,
            "dev_episodes": len(dev_eps),
            "git_sha": args.git_sha,
            "actor_exclusive_sha256": fp_d_cand["actor_exclusive_sha256"],
            "shared_encoder_sha256": fp_d_cand["shared_encoder_sha256"],
            "critic_encoder_sha256": fp_d_cand["critic_encoder_sha256"],
            "critic_head_sha256": fp_d_cand["critic_params_sha256"],
            "best_epoch": res_d_cand["best_epoch"],
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    }, cand_ckpt_path)

    # Verify atomic reload of candidate checkpoint BEFORE unsealing final 192-game test!
    reloaded_cand = arena.load_checkpoint(cand_ckpt_path, deck_signature=deck_sig)
    rebuilt_cand = arena.build_model_from_checkpoint(reloaded_cand).eval()
    assert gate.weights(rebuilt_cand) == gate.weights(m_d_cand), "candidate checkpoint reload mismatch!"
    cand_ckpt_sha = r47b.sha256_file(cand_ckpt_path)
    (cand_dir / "candidate_training_log.json").write_text(json.dumps(res_d_cand, indent=2), encoding="utf-8")

    # =========================================================================
    # STEP 3: UNSEAL & EXECUTE ONE-SHOT FINAL 192-GAME PAIRED TEST
    # =========================================================================
    final_preds: dict[str, dict[str, np.ndarray]] = {
        "A_zero": {e["episode_id"]: np.zeros_like(e["mc_returns"]) for e in test_eps},
        "B_group_only": {},
        "C_shared": a2eval.predict_eps(m_c_cand, test_eps),
        "D_independent": a2eval.predict_eps(rebuilt_cand, test_eps),
        "E_ext_r45": a2eval.predict_eps(ext_r45_model, test_eps),
        "F_ext_r47b": a2eval.predict_eps(ext_r47b_model, test_eps),
    }
    dev_cell_vals = defaultdict(list)
    for ep in dev_eps:
        dev_cell_vals[ep["cell_id"]].append(ep["mc_returns"])
    dev_cell_means = {cid: float(np.mean(np.concatenate(v))) for cid, v in dev_cell_vals.items()}
    for ep in test_eps:
        final_preds["B_group_only"][ep["episode_id"]] = np.full_like(ep["mc_returns"], dev_cell_means[ep["cell_id"]])

    # Full 192-game (all ~10k transitions) Actor zero-change proof on reloaded candidate model
    test_trajs = [e["traj"] for e in test_eps]
    ref_lp_t, ref_pr_t = r47b.full_actor_outputs(ext_r45_model, test_trajs)
    cand_lp_t, cand_pr_t = r47b.full_actor_outputs(rebuilt_cand, test_trajs)
    final_max_lp_delta = max(float((a - b).abs().max().item()) for a, b in zip(cand_lp_t, ref_lp_t, strict=True))
    final_max_pr_delta = max(float((a - b).abs().max().item()) for a, b in zip(cand_pr_t, ref_pr_t, strict=True))
    actor_freeze_ok_all = actor_freeze_ok_all and (final_max_lp_delta == 0.0) and (final_max_pr_delta == 0.0)

    final_metrics = {m: a2eval.eval_predictions(test_eps, p) for m, p in final_preds.items()}
    final_boot = a2eval.bootstrap_pairs(test_eps, final_preds, n_boot=2000, seed=473999)

    # Strict 8-criterion acceptance check per Section 13
    d_f = final_metrics["D_independent"]
    b_f = final_metrics["B_group_only"]
    a_f = final_metrics["A_zero"]

    crit_1 = d_f["overall"]["episode_mse"] < b_f["overall"]["episode_mse"]
    crit_2 = final_boot["comparisons"]["D_independent_minus_B_group_only"]["ep_mse_diff_95ci"][1] < 0.0
    crit_3 = d_f["group_centered_16cell"]["pearson"] > 0.0
    crit_4 = d_f["group_centered_16cell"]["mse"] < b_f["group_centered_16cell"]["mse"]
    crit_5 = final_boot["comparisons"]["D_independent_minus_C_shared"]["ep_mse_diff_95ci"][1] < 0.0
    # Criterion 6: no severe subgroup degradation (D beats Zero on every major subgroup)
    subgroup_checks = {}
    for gname in ("learner_deck", "seat", "first_seat", "opponent_mode"):
        for k in d_f["stratified"][gname]:
            subgroup_checks[f"{gname}:{k}"] = (
                d_f["stratified"][gname][k]["episode_mse"] < a_f["stratified"][gname][k]["episode_mse"]
            )
    crit_6 = all(subgroup_checks.values())
    crit_7 = actor_freeze_ok_all
    crit_8 = True  # all SHA256s verified above

    if not crit_7:
        verdict = "BLOCKED"
    elif all((crit_1, crit_2, crit_3, crit_4, crit_5, crit_6, crit_7, crit_8)):
        verdict = "PASS"
    else:
        verdict = "PARTIAL"

    assert r47b.sha256_file(r45_ckpt) == r45_sha
    assert r47b.sha256_file(r47b_ckpt) == r47b_sha

    # Save final test predictions & complete evaluation artifact
    ft_dir = ext_dir / "final-test"
    ft_dir.mkdir(parents=True, exist_ok=True)
    pred_dump = {
        m: {ep_id: [round(float(x), 6) for x in arr] for ep_id, arr in pdict.items()}
        for m, pdict in final_preds.items()
    }
    (ft_dir / "final_test_predictions.json").write_text(json.dumps(pred_dump, separators=(",", ":")), encoding="utf-8")

    eval_out = {
        "stage": "R47-A2-EXT-1024-final-evaluation",
        "elapsed_sec": round(time.time() - t0, 2),
        "verdict": verdict,
        "acceptance_criteria": {
            "1_D_ep_mse_lt_B": crit_1,
            "2_D_minus_B_95ci_upper_lt_0": crit_2,
            "3_gc16_pearson_gt_0": crit_3,
            "4_gc16_mse_lt_B": crit_4,
            "5_D_minus_C_95ci_upper_lt_0": crit_5,
            "6_no_severe_subgroup_degradation": crit_6,
            "7_actor_strictly_frozen": crit_7,
            "8_traceability_complete": crit_8,
        },
        "subgroup_beats_zero": subgroup_checks,
        "actor_freeze_proof": {
            "all_ok": actor_freeze_ok_all,
            "final_test_transitions_checked": len(cand_lp_t),
            "final_test_max_logp_delta": final_max_lp_delta,
            "final_test_max_prob_delta": final_max_pr_delta,
            "actor_exclusive_sha256": fp_d_cand["actor_exclusive_sha256"],
            "shared_encoder_sha256": fp_d_cand["shared_encoder_sha256"],
            "non_critic_buffers_sha256": fp_d_cand["non_critic_buffers_sha256"],
            "critic_encoder_sha256": fp_d_cand["critic_encoder_sha256"],
            "critic_head_sha256": fp_d_cand["critic_params_sha256"],
        },
        "candidate_checkpoint": {
            "path": str(cand_ckpt_path),
            "sha256": cand_ckpt_sha,
            "weights_sha256": gate.weights(rebuilt_cand),
            "best_epoch": res_d_cand["best_epoch"],
            "reload_verified": True,
        },
        "cv_832_fold_summaries": fold_summaries,
        "cv_832_metrics": cv_metrics,
        "cv_832_bootstrap": cv_boot,
        "final_192_metrics": final_metrics,
        "final_192_bootstrap": final_boot,
    }
    (ft_dir / "final_evaluation_results.json").write_text(json.dumps(eval_out, indent=2), encoding="utf-8")

    print("\n=== R47-A2-EXT FINAL EVALUATION SUMMARY ===")
    print(json.dumps({
        "verdict": verdict,
        "acceptance_criteria": eval_out["acceptance_criteria"],
        "actor_freeze_proof": eval_out["actor_freeze_proof"],
        "candidate_checkpoint": eval_out["candidate_checkpoint"],
        "cv_832_overview": {
            m: {
                "ep_mse": v["overall"]["episode_mse"],
                "tr_mse": v["overall"]["transition_mse"],
                "pearson": v["overall"]["pearson"],
                "gc16_pearson": v["group_centered_16cell"]["pearson"],
                "gc16_mse": v["group_centered_16cell"]["mse"],
            }
            for m, v in cv_metrics.items()
        },
        "cv_832_boot": cv_boot["comparisons"],
        "final_192_overview": {
            m: {
                "ep_mse": v["overall"]["episode_mse"],
                "tr_mse": v["overall"]["transition_mse"],
                "pearson": v["overall"]["pearson"],
                "gc16_pearson": v["group_centered_16cell"]["pearson"],
                "gc16_mse": v["group_centered_16cell"]["mse"],
            }
            for m, v in final_metrics.items()
        },
        "final_192_boot": final_boot["comparisons"],
    }, indent=2))


if __name__ == "__main__":
    main()
