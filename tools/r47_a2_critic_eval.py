"""R47-A2: 416-game 5-Fold Nested Stratified Group CV + One-Shot 96-game Final Held-Out Test.

Compares 6 models on identical episode-level splits using independent MC Return (gamma=0.99):
  A. Constant Zero
  B. Group-only Baseline (16-cell mean from train fold only)
  C. Shared-Encoder Critic (critic.* only)
  D. Independent-Encoder Critic (critic_encoder.* + critic.*)
  E. External Frozen R45 Critic (r45_bc_best.pt)
  F. External Frozen R47-B Critic (r47_critic_warmed.pt)

Does NOT publish any formal production checkpoint; strictly freezes Actor & state_encoder.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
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
import r47b_critic_warmup as r47b  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402

EXPECTED_R47B_SHA = "eabdf71be40884c3e81caa1308c7639ff0e997bd3a77f8fd3810d2e879ed3961"


def load_r47a2_episodes(r47a2_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifest = json.loads((r47a2_dir / "manifest.json").read_text(encoding="utf-8"))
    dev_eps, test_eps = [], []
    for entry in manifest["episodes"]:
        if not (entry["admitted"] and entry["replay_success"] and entry["rl_contract_ok"]):
            continue
        ds_path = r47a2_dir / entry["dataset_path"]
        assert r47b.sha256_file(ds_path) == entry["dataset_sha256"], f"dataset sha mismatch {ds_path}"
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
            "cell_id": int(em["cell_id"]),
            "deck_assignment": em["deck_assignment"],
            "seat": meta.seat,
            "learner_deck": em["learner_deck"],
            "first": int(em["first"]),
            "turn_order": em["turn_order"],
            "opponent_mode": em["opponent_mode"],
            "game_result": meta.game_result,
            "split": em["split"],
            "traj": traj,
            "mc_returns": mc_returns,
        }
        if em["split"] == "development":
            dev_eps.append(rec)
        else:
            test_eps.append(rec)
    assert not ({e["episode_id"] for e in dev_eps} & {e["episode_id"] for e in test_eps})
    return dev_eps, test_eps


def build_stratified_5folds(episodes: list[dict[str, Any]], seed: int = 472501) -> list[list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_stratum: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        by_stratum[(ep["cell_id"], ep["game_result"])].append(ep)
    folds: list[list[dict[str, Any]]] = [[] for _ in range(5)]
    cursor = 0
    for key in sorted(by_stratum.keys()):
        grp = list(by_stratum[key])
        rng.shuffle(grp)
        for ep in grp:
            folds[cursor % 5].append(ep)
            cursor += 1
    ids = [ep["episode_id"] for f in folds for ep in f]
    assert len(ids) == len(episodes) and len(set(ids)) == len(episodes)
    return folds


def split_inner_80_20(outer_train: list[dict[str, Any]], fold_seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(fold_seed)
    by_cell: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ep in outer_train:
        by_cell[ep["cell_id"]].append(ep)
    in_tr, in_va = [], []
    for cid in sorted(by_cell.keys()):
        grp = list(by_cell[cid])
        rng.shuffle(grp)
        n_val = max(2, round(len(grp) * 0.2))
        in_va.extend(grp[:n_val])
        in_tr.extend(grp[n_val:])
    assert not ({e["episode_id"] for e in in_tr} & {e["episode_id"] for e in in_va})
    return in_tr, in_va


def build_variant(ckpt_data: dict[str, Any], *, independent_critic_encoder: bool) -> arena.ArenaNet:
    base = arena.build_model_from_checkpoint(ckpt_data).eval()
    if not independent_critic_encoder:
        return base
    indep = arena.ArenaNet(
        card_vocab=base.card_vocab,
        action_encoding=base.action_encoding,
        feature_schema_version=base.feature_schema_version,
        policy_arch_version=base.policy_arch_version,
        independent_critic_encoder=True,
    ).eval()
    indep.load_state_dict(base.state_dict(), strict=False)
    indep.init_critic_encoder_from_shared()
    return indep


@torch.inference_mode()
def predict_eps(model: arena.ArenaNet, eps: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    model.eval()
    out: dict[str, np.ndarray] = {}
    for ep in eps:
        states = torch.tensor([t.state for t in ep["traj"].transitions], dtype=torch.float32)
        vals = model.critic(model.encode_critic_state(states)).squeeze(-1).numpy().astype(np.float64)
        out[ep["episode_id"]] = vals
    return out


def eval_predictions(episodes: list[dict[str, Any]], preds: dict[str, np.ndarray]) -> dict[str, Any]:
    def _sub(ep_list: list[dict[str, Any]]) -> dict[str, Any]:
        ep_mses = [float(np.mean((preds[e["episode_id"]] - e["mc_returns"]) ** 2)) for e in ep_list]
        p = np.concatenate([preds[e["episode_id"]] for e in ep_list])
        y = np.concatenate([e["mc_returns"] for e in ep_list])
        t_mse = float(np.mean((p - y) ** 2))
        e_mse = float(np.mean(ep_mses))
        mae = float(np.mean(np.abs(p - y)))
        corr = float(np.corrcoef(p, y)[0, 1]) if (np.std(p) > 1e-8 and np.std(y) > 1e-8) else 0.0
        return {
            "episodes": len(ep_list),
            "transitions": int(len(y)),
            "episode_mse": round(e_mse, 6),
            "transition_mse": round(t_mse, 6),
            "mae": round(mae, 6),
            "rmse": round(math.sqrt(t_mse), 6),
            "pearson": round(corr, 6),
            "pred_mean": round(float(np.mean(p)), 6),
            "pred_std": round(float(np.std(p)), 6),
            "target_mean": round(float(np.mean(y)), 6),
            "target_std": round(float(np.std(y)), 6),
        }

    overall = _sub(episodes)

    # All 8 required stratified groups
    strat_defs = {
        "learner_deck": lambda e: e["learner_deck"],
        "seat": lambda e: f"P{e['seat']}",
        "first_seat": lambda e: f"first_P{e['first']}",
        "turn_order": lambda e: e["turn_order"],
        "opponent_mode": lambda e: e["opponent_mode"],
    }
    stratified = {}
    for sname, fn in strat_defs.items():
        buckets = defaultdict(list)
        for e in episodes:
            buckets[fn(e)].append(e)
        stratified[sname] = {k: _sub(v) for k, v in sorted(buckets.items())}

    # 16-cell group-centered analysis
    by_cell = defaultdict(list)
    for e in episodes:
        by_cell[e["cell_id"]].append(e)
    pc_list, yc_list = [], []
    for cid in sorted(by_cell.keys()):
        ceps = by_cell[cid]
        p_c = np.concatenate([preds[e["episode_id"]] for e in ceps])
        y_c = np.concatenate([e["mc_returns"] for e in ceps])
        pc_list.append(p_c - np.mean(p_c))
        yc_list.append(y_c - np.mean(y_c))
    pc = np.concatenate(pc_list)
    yc = np.concatenate(yc_list)
    gc_pearson = float(np.corrcoef(pc, yc)[0, 1]) if (np.std(pc) > 1e-8 and np.std(yc) > 1e-8) else 0.0
    gc_mse = float(np.mean((pc - yc) ** 2))

    return {
        "overall": overall,
        "group_centered_16cell": {
            "pearson": round(gc_pearson, 6),
            "mse": round(gc_mse, 6),
            "within_pred_var": round(float(np.var(pc)), 6),
            "within_target_var": round(float(np.var(yc)), 6),
        },
        "stratified": stratified,
    }


def bootstrap_pairs(
    episodes: list[dict[str, Any]],
    preds_map: dict[str, dict[str, np.ndarray]],
    *,
    n_boot: int = 2000,
    seed: int = 472599,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_ep = len(episodes)
    ep_lens = np.array([len(e["mc_returns"]) for e in episodes], dtype=np.float64)
    ep_mse = {
        m: np.array([float(np.mean((p[e["episode_id"]] - e["mc_returns"]) ** 2)) for e in episodes])
        for m, p in preds_map.items()
    }
    ep_sse = {
        m: np.array([float(np.sum((p[e["episode_id"]] - e["mc_returns"]) ** 2)) for e in episodes])
        for m, p in preds_map.items()
    }
    idx = rng.integers(0, n_ep, size=(n_boot, n_ep))
    pairs = [
        ("C_shared", "B_group_only"),
        ("D_independent", "B_group_only"),
        ("D_independent", "C_shared"),
        ("C_shared", "A_zero"),
        ("D_independent", "A_zero"),
    ]
    out = {"n_boot": n_boot, "episodes": n_ep, "comparisons": {}}
    for m1, m2 in pairs:
        de = (ep_mse[m1] - ep_mse[m2])[idx].mean(axis=1)
        dt = (ep_sse[m1][idx].sum(axis=1) - ep_sse[m2][idx].sum(axis=1)) / ep_lens[idx].sum(axis=1)
        out["comparisons"][f"{m1}_minus_{m2}"] = {
            "ep_mse_diff_mean": round(float(np.mean(de)), 6),
            "ep_mse_diff_95ci": [round(float(np.percentile(de, 2.5)), 6), round(float(np.percentile(de, 97.5)), 6)],
            "tr_mse_diff_mean": round(float(np.mean(dt)), 6),
            "tr_mse_diff_95ci": [round(float(np.percentile(dt, 2.5)), 6), round(float(np.percentile(dt, 97.5)), 6)],
            "m1_sig_better_ep95": bool(np.percentile(de, 97.5) < 0.0),
            "m1_sig_better_tr95": bool(np.percentile(dt, 97.5) < 0.0),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description="R47-A2 416-game 5-fold CV + 96-game final test")
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT"))
    ap.add_argument("--r47a2-dir", required=True)
    ap.add_argument("--r45-ckpt", required=True)
    ap.add_argument("--r47b-ckpt", required=True)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(1)

    game_root = Path(args.game_root).resolve()
    r47a2_dir = Path(args.r47a2_dir).resolve()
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

    dev_eps, test_eps = load_r47a2_episodes(r47a2_dir)
    print(f"Loaded {len(dev_eps)} development episodes + {len(test_eps)} final-test episodes", flush=True)

    # Reference frozen actor fingerprints
    ref_fp = r47b.module_fingerprints(build_variant(r45_data, independent_critic_encoder=True))

    # --- PART 1: 416-game 5-fold Nested Stratified Group CV ---
    folds = build_stratified_5folds(dev_eps, seed=472501)
    cv_preds: dict[str, dict[str, np.ndarray]] = {
        "A_zero": {}, "B_group_only": {}, "C_shared": {}, "D_independent": {},
        "E_ext_r45": {}, "F_ext_r47b": {},
    }
    fold_summaries = []
    actor_freeze_ok_all = True

    for f_idx in range(5):
        outer_test = folds[f_idx]
        outer_train = [ep for j in range(5) if j != f_idx for ep in folds[j]]
        in_tr, in_va = split_inner_80_20(outer_train, fold_seed=472510 + f_idx)

        tr_ids = {e["episode_id"] for e in in_tr}
        va_ids = {e["episode_id"] for e in in_va}
        te_ids = {e["episode_id"] for e in outer_test}
        assert not (tr_ids & va_ids) and not (tr_ids & te_ids) and not (va_ids & te_ids)

        # A. Zero
        for ep in outer_test:
            cv_preds["A_zero"][ep["episode_id"]] = np.zeros_like(ep["mc_returns"])

        # B. Group-only (16-cell mean from outer_train ONLY)
        cell_vals = defaultdict(list)
        for ep in outer_train:
            cell_vals[ep["cell_id"]].append(ep["mc_returns"])
        cell_means = {cid: float(np.mean(np.concatenate(v))) for cid, v in cell_vals.items()}
        for ep in outer_test:
            cv_preds["B_group_only"][ep["episode_id"]] = np.full_like(ep["mc_returns"], cell_means[ep["cell_id"]])

        # E & F. External frozen baselines
        cv_preds["E_ext_r45"].update(predict_eps(ext_r45_model, outer_test))
        cv_preds["F_ext_r47b"].update(predict_eps(ext_r47b_model, outer_test))

        # C. Shared-Encoder Critic
        m_c = build_variant(r45_data, independent_critic_encoder=False)
        res_c = ppo.run_critic_warmup(
            m_c, [e["traj"] for e in in_tr], val_trajectories=[e["traj"] for e in in_va],
            epochs=20, batch_size=64, lr=1e-3, weight_decay=1e-4, max_updates=3000,
            max_grad_norm=1.0, seed=472600 + f_idx, target_mode="mc", gamma=0.99, patience=5,
            train_critic_encoder=False,
        )
        fp_c = r47b.module_fingerprints(m_c)
        cv_preds["C_shared"].update(predict_eps(m_c, outer_test))

        # D. Independent-Encoder Critic
        m_d = build_variant(r45_data, independent_critic_encoder=True)
        res_d = ppo.run_critic_warmup(
            m_d, [e["traj"] for e in in_tr], val_trajectories=[e["traj"] for e in in_va],
            epochs=20, batch_size=64, lr=1e-3, weight_decay=1e-4, max_updates=3000,
            max_grad_norm=1.0, seed=472600 + f_idx, target_mode="mc", gamma=0.99, patience=5,
            train_critic_encoder=True,
        )
        fp_d = r47b.module_fingerprints(m_d)
        cv_preds["D_independent"].update(predict_eps(m_d, outer_test))

        fold_actor_ok = (
            fp_c["actor_exclusive_sha256"] == ref_fp["actor_exclusive_sha256"]
            and fp_c["shared_encoder_sha256"] == ref_fp["shared_encoder_sha256"]
            and fp_d["actor_exclusive_sha256"] == ref_fp["actor_exclusive_sha256"]
            and fp_d["shared_encoder_sha256"] == ref_fp["shared_encoder_sha256"]
            and res_c["actor_max_logp_delta"] == 0.0
            and res_d["actor_max_logp_delta"] == 0.0
        )
        actor_freeze_ok_all = actor_freeze_ok_all and fold_actor_ok

        f_dir = r47a2_dir / "cross-validation" / f"fold-{f_idx + 1}"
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
            f"[CV Fold {f_idx+1}/5] B={b_mse:.4f} C={c_mse:.4f}(ep={res_c['best_epoch']}) "
            f"D={d_mse:.4f}(ep={res_d['best_epoch']}) actor_ok={fold_actor_ok}",
            flush=True,
        )

    cv_metrics = {m: eval_predictions(dev_eps, p) for m, p in cv_preds.items()}
    cv_boot = bootstrap_pairs(dev_eps, cv_preds, n_boot=2000, seed=472599)

    # --- PART 2: ONE-SHOT FINAL 96-GAME HELD-OUT TEST ---
    dev_tr, dev_va = split_inner_80_20(dev_eps, fold_seed=472900)
    final_preds: dict[str, dict[str, np.ndarray]] = {
        "A_zero": {e["episode_id"]: np.zeros_like(e["mc_returns"]) for e in test_eps},
        "B_group_only": {},
        "E_ext_r45": predict_eps(ext_r45_model, test_eps),
        "F_ext_r47b": predict_eps(ext_r47b_model, test_eps),
    }
    dev_cell_vals = defaultdict(list)
    for ep in dev_eps:
        dev_cell_vals[ep["cell_id"]].append(ep["mc_returns"])
    dev_cell_means = {cid: float(np.mean(np.concatenate(v))) for cid, v in dev_cell_vals.items()}
    for ep in test_eps:
        final_preds["B_group_only"][ep["episode_id"]] = np.full_like(ep["mc_returns"], dev_cell_means[ep["cell_id"]])

    m_c_final = build_variant(r45_data, independent_critic_encoder=False)
    res_c_final = ppo.run_critic_warmup(
        m_c_final, [e["traj"] for e in dev_tr], val_trajectories=[e["traj"] for e in dev_va],
        epochs=20, batch_size=64, lr=1e-3, weight_decay=1e-4, max_updates=3000,
        max_grad_norm=1.0, seed=472901, target_mode="mc", gamma=0.99, patience=5,
        train_critic_encoder=False,
    )
    final_preds["C_shared"] = predict_eps(m_c_final, test_eps)

    m_d_final = build_variant(r45_data, independent_critic_encoder=True)
    res_d_final = ppo.run_critic_warmup(
        m_d_final, [e["traj"] for e in dev_tr], val_trajectories=[e["traj"] for e in dev_va],
        epochs=20, batch_size=64, lr=1e-3, weight_decay=1e-4, max_updates=3000,
        max_grad_norm=1.0, seed=472901, target_mode="mc", gamma=0.99, patience=5,
        train_critic_encoder=True,
    )
    final_preds["D_independent"] = predict_eps(m_d_final, test_eps)

    # Full 96-game final-test Actor zero-change proof on both C_final and D_final
    test_trajs = [e["traj"] for e in test_eps]
    ref_lp_t, ref_pr_t = r47b.full_actor_outputs(ext_r45_model, test_trajs)
    c_lp_t, c_pr_t = r47b.full_actor_outputs(m_c_final, test_trajs)
    d_lp_t, d_pr_t = r47b.full_actor_outputs(m_d_final, test_trajs)
    final_actor_max_lp = max(
        max(float((a - b).abs().max().item()) for a, b in zip(c_lp_t, ref_lp_t, strict=True)),
        max(float((a - b).abs().max().item()) for a, b in zip(d_lp_t, ref_lp_t, strict=True)),
    )
    final_actor_max_pr = max(
        max(float((a - b).abs().max().item()) for a, b in zip(c_pr_t, ref_pr_t, strict=True)),
        max(float((a - b).abs().max().item()) for a, b in zip(d_pr_t, ref_pr_t, strict=True)),
    )
    actor_freeze_ok_all = actor_freeze_ok_all and (final_actor_max_lp == 0.0) and (final_actor_max_pr == 0.0)

    final_metrics = {m: eval_predictions(test_eps, p) for m, p in final_preds.items()}
    final_boot = bootstrap_pairs(test_eps, final_preds, n_boot=2000, seed=472999)

    # Strict verdict per Section 13 & 17
    c_sig_final = final_boot["comparisons"]["C_shared_minus_B_group_only"]["m1_sig_better_ep95"]
    d_sig_final = final_boot["comparisons"]["D_independent_minus_B_group_only"]["m1_sig_better_ep95"]
    c_gc_pos = final_metrics["C_shared"]["group_centered_16cell"]["pearson"] > 0.0
    d_gc_pos = final_metrics["D_independent"]["group_centered_16cell"]["pearson"] > 0.0

    if not actor_freeze_ok_all:
        verdict = "BLOCKED"
    elif (c_sig_final and c_gc_pos) or (d_sig_final and d_gc_pos):
        verdict = "PASS"
    else:
        verdict = "PARTIAL"

    assert r47b.sha256_file(r45_ckpt) == r45_sha
    assert r47b.sha256_file(r47b_ckpt) == r47b_sha

    out = {
        "stage": "R47-A2-critic-evaluation",
        "elapsed_sec": round(time.time() - t0, 2),
        "verdict": verdict,
        "dev_episodes": len(dev_eps),
        "final_test_episodes": len(test_eps),
        "actor_freeze_ok_all": actor_freeze_ok_all,
        "final_test_actor_max_logp_delta": final_actor_max_lp,
        "final_test_actor_max_prob_delta": final_actor_max_pr,
        "cv_fold_summaries": fold_summaries,
        "cv_416_metrics": cv_metrics,
        "cv_416_bootstrap": cv_boot,
        "final_96_train_epochs": {"C_best_epoch": res_c_final["best_epoch"], "D_best_epoch": res_d_final["best_epoch"]},
        "final_96_metrics": final_metrics,
        "final_96_bootstrap": final_boot,
    }
    (r47a2_dir / "cross-validation" / "critic_evaluation_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== R47-A2 CRITIC EVALUATION SUMMARY ===")
    print(json.dumps({
        "verdict": verdict,
        "actor_freeze_ok_all": actor_freeze_ok_all,
        "cv_416_overview": {
            m: {
                "ep_mse": v["overall"]["episode_mse"],
                "tr_mse": v["overall"]["transition_mse"],
                "pearson": v["overall"]["pearson"],
                "gc16_pearson": v["group_centered_16cell"]["pearson"],
                "gc16_mse": v["group_centered_16cell"]["mse"],
            }
            for m, v in cv_metrics.items()
        },
        "cv_416_boot": cv_boot["comparisons"],
        "final_96_overview": {
            m: {
                "ep_mse": v["overall"]["episode_mse"],
                "tr_mse": v["overall"]["transition_mse"],
                "pearson": v["overall"]["pearson"],
                "gc16_pearson": v["group_centered_16cell"]["pearson"],
                "gc16_mse": v["group_centered_16cell"]["mse"],
            }
            for m, v in final_metrics.items()
        },
        "final_96_boot": final_boot["comparisons"],
    }, indent=2))


if __name__ == "__main__":
    main()
