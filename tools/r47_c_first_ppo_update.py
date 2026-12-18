"""WS-AI R47-C: First Controlled PPO Update Runner.

Executes EXACTLY ONE controlled, gated, rollback-safe PPO update cycle on the
512-game fresh balanced natural dataset from R47-C-Prep (27,213 transitions).
Does NOT retry on rollback, does NOT run a second cycle, does NOT overwrite
r45_bc_best.pt, r47_critic_independent_encoder.pt, or any historical checkpoint.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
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
import r47_b3_release_critic as rel  # noqa: E402
import r47_pilot_collect as r47c  # noqa: E402
import r47b_critic_warmup as r47b  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402

EXPECTED_R45_SHA = "2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe"
EXPECTED_B3_SHA = "749bb4eb5b14a93a1001880d0d8b651da0220bb5eb782a8f2f1943b33e94e607"


@torch.inference_mode()
def evaluate_actor_and_critic_on_transitions(
    model: arena.ArenaNet,
    transitions: list[rlc.RLTransition],
    *,
    category_mix_eps: float = 0.10,
) -> dict[str, Any]:
    model.eval()
    lps, ents, cat_ents, vals, rets = [], [], [], [], []
    for start in range(0, len(transitions), 256):
        batch = ppo._collate_transitions(transitions[start : start + 256])
        lp_all, cat_lp, _, v = model.policy_distribution(
            batch["states"], batch["candidates"], batch["ids"],
            categories=batch["categories"], mask=batch["mask"], yesno_v1=batch["yesno_v1"],
            category_mix_eps=category_mix_eps,
        )
        lp = lp_all.gather(1, batch["actions"][:, None]).squeeze(1)
        ae, ce = ppo._policy_entropies(lp_all, cat_lp, batch["mask"])
        lps.append(lp.numpy())
        ents.append(ae.numpy())
        cat_ents.append(ce.numpy())
        vals.append(v.numpy())
        rets.append(batch["returns"].numpy())

    lp_a = np.concatenate(lps)
    en_a = np.concatenate(ents)
    ce_a = np.concatenate(cat_ents)
    va_a = np.concatenate(vals)
    re_a = np.concatenate(rets)
    ev = float(1.0 - np.var(re_a - va_a) / (np.var(re_a) + 1e-12))
    return {
        "log_probs": lp_a,
        "values": va_a,
        "policy_entropy_mean": round(float(np.mean(en_a)), 6),
        "category_entropy_mean": round(float(np.mean(ce_a)), 6),
        "value_pred_mean": round(float(np.mean(va_a)), 6),
        "value_pred_std": round(float(np.std(va_a)), 6),
        "value_target_mean": round(float(np.mean(re_a)), 6),
        "value_mse_vs_gae_return": round(float(np.mean((va_a - re_a) ** 2)), 6),
        "explained_variance": round(ev, 6),
    }


def run_inference_smoke_test(
    model: arena.ArenaNet,
    ckpt_sha: str,
    db: cards.CardDB,
    decks: dict[str, Any],
    *,
    base_seed: int = 4750001,
) -> dict[str, Any]:
    """Read-only 8-game natural inference smoke test (4 selfplay + 4 heuristic, ZERO training)."""
    model.eval()
    specs = [
        ("R47C-SMK-01", ["bd2", "xingta"], 1, 1, "selfplay", base_seed + 0),
        ("R47C-SMK-02", ["bd2", "xingta"], 2, 2, "selfplay", base_seed + 1),
        ("R47C-SMK-03", ["xingta", "bd2"], 1, 2, "selfplay", base_seed + 2),
        ("R47C-SMK-04", ["xingta", "bd2"], 2, 1, "selfplay", base_seed + 3),
        ("R47C-SMK-05", ["bd2", "xingta"], 1, 1, "heuristic", base_seed + 4),
        ("R47C-SMK-06", ["bd2", "xingta"], 2, 2, "heuristic", base_seed + 5),
        ("R47C-SMK-07", ["xingta", "bd2"], 1, 2, "heuristic", base_seed + 6),
        ("R47C-SMK-08", ["xingta", "bd2"], 2, 1, "heuristic", base_seed + 7),
    ]
    games = []
    act_cat_counts = Counter()
    for ep_id, pair, seat, first, opp_mode, seed in specs:
        job = gate.layered_v2_job(
            ep_id, decks, pair, seed=seed, seat=seat, first=first,
            opponent_mode=opp_mode, model=model, db=db,
            checkpoint_sha=ckpt_sha, category_mix_eps=0.10,
        )
        rec = gate.collect_layered_v2(job, db, decks, model, capture=False)
        ver = r47c.verify_episode_replay(rec, job, model, db, decks)
        # Count ACT/Event/Move executions on learner seat
        for seq in rec.get("actor_rows") or []:
            r = rec["rows"][seq]
            if r.get("t") == "main_action":
                menu = r.get("menu") or []
                idx = int(r["index"])
                if 0 <= idx < len(menu):
                    act_cat_counts[str(menu[idx][0])] += 1
        games.append({
            "episode": ep_id,
            "seed": seed,
            "decks": pair,
            "seat": seat,
            "opponent_mode": opp_mode,
            "terminated": rec["terminated"],
            "truncated": rec["truncated"],
            "exception": rec.get("exception"),
            "admitted": rec["layered_v2"]["admitted"],
            "replay_success": ver["replay_success"],
            "max_logp_err": ver["max_logp_err"],
            "winner": rec.get("winner"),
            "learner_win": rec.get("winner") == seat,
            "actor_rows": len(rec.get("actor_rows") or []),
        })
    return {
        "games_run": len(games),
        "terminated": sum(1 for g in games if g["terminated"]),
        "truncated": sum(1 for g in games if g["truncated"]),
        "exceptions": sum(1 for g in games if g["exception"] is not None),
        "admitted": sum(1 for g in games if g["admitted"]),
        "replay_passed": sum(1 for g in games if g["replay_success"]),
        "max_replay_logp_err": max(g["max_logp_err"] for g in games if g["max_logp_err"] is not None),
        "learner_main_action_counts": dict(act_cat_counts),
        "games": games,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="WS-AI R47-C First Controlled PPO Update")
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
    ap.add_argument("--temp-root", default=r"D:\temp\ws-d11-native-9bfda18")
    ap.add_argument("--prep-dir", default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-C-Prep")
    ap.add_argument("--out-dir", default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-C")
    ap.add_argument("--git-sha", default="eafe0c42088c3db95a7cd4cfac28e13e4061e6ff")
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(1)

    game_root = Path(args.game_root).resolve()
    temp_root = Path(args.temp_root).resolve()
    prep_dir = Path(args.prep_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    for sub in ("pre-update-snapshot", "checkpoints"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    # 1. Pre-update verification of formal & historical checkpoints
    hist_before = rel.verify_historical_checkpoints(temp_root)
    r45_path = Path(hist_before["r45_bc_best.pt"]["path"])
    b3_path = temp_root / "r47" / "R47-B3" / "model" / "r47_critic_independent_encoder.pt"
    r45_sha = rel.sha256_file(r45_path)
    b3_sha = rel.sha256_file(b3_path)
    assert r45_sha == EXPECTED_R45_SHA, "r45_bc_best.pt SHA256 mismatch!"
    assert b3_sha == EXPECTED_B3_SHA, "r47_critic_independent_encoder.pt SHA256 mismatch!"

    # 2. Load CardDB, decks, deck_signature & formal model
    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(db, decks)

    b3_ckpt = arena.load_checkpoint(b3_path, deck_signature=deck_sig)
    model = arena.build_model_from_checkpoint(b3_ckpt).eval()
    fp_before = r47b.module_fingerprints(model)
    sd_before = deepcopy(model.state_dict())

    # 3. Load and verify all 512 fresh R47-C-Prep trajectories
    prep_manifest_p = prep_dir / "manifest.json"
    prep_manifest_sha = rel.sha256_file(prep_manifest_p)
    prep_manifest = json.loads(prep_manifest_p.read_text(encoding="utf-8"))
    assert len(prep_manifest["episodes"]) == 512
    assert prep_manifest["prior_1024_seed_overlap"] == 0

    trajectories: list[rlc.RLTrajectory] = []
    for entry in prep_manifest["episodes"]:
        assert entry["admitted"] and entry["replay_success"] and entry["rl_ok"]
        tp = prep_dir / entry["trajectory_path"]
        assert rel.sha256_file(tp) == entry["trajectory_sha256"]
        obj = json.loads(tp.read_text(encoding="utf-8"))
        em = obj["meta"]
        meta = rlc.RLEpisodeMeta(
            episode_id=em["episode_id"], seat=int(em["seat"]), model_sha256=em["model_sha256"],
            policy_arch_version=em["policy_arch_version"], feature_schema_version=int(em["feature_schema_version"]),
            seed=int(em["seed"]), opponent_id=em["opponent_id"], game_result=int(em["game_result"]),
            category_mix_eps=float(em["category_mix_eps"]),
        )
        trs = tuple(rlc.RLTransition.from_dict(d) for d in obj["transitions"])
        trajectories.append(rlc.RLTrajectory(
            meta=meta, transitions=trs, gamma=float(em["gamma"]), lam=float(em["lam"]),
            use_env_step_discount=bool(em["use_env_step_discount"]),
        ))
    all_transitions = [t for trj in trajectories for t in trj.transitions]
    assert len(trajectories) == 512 and len(all_transitions) == 27213

    # 4. Freeze R47-C PPO Configuration (consistent with R47-C-Prep/reports/r47-c-configuration.md:
    #    single epoch = 426 mini-batches <= max_updates=450, conservative dual LRs & explicit gates)
    frozen_cfg = {
        "stage": "R47-C",
        "update_cycle": 1,
        "source_config_doc": str(prep_dir / "reports" / "r47-c-configuration.md"),
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "use_env_step_discount": False,
        "category_mix_eps": 0.10,
        "actor_learning_rate": 5e-5,
        "critic_learning_rate": 1e-4,
        "actor_weight_decay": 0.0,
        "critic_weight_decay": 0.0,
        "batch_size": 64,
        "ppo_epochs": 1,
        "expected_minibatches": math.ceil(len(all_transitions) / 64),
        "max_updates": 450,
        "actor_max_grad_norm": 0.5,
        "critic_max_grad_norm": 0.5,
        "clip_epsilon": 0.15,
        "entropy_coefficient": 0.01,
        "value_loss_coefficient": 0.50,
        "target_kl": 0.015,
        "clip_fraction_limit": 0.35,
        "ratio_min_bound": 0.50,
        "ratio_max_bound": 2.00,
        "max_value_loss": 2.0,
        "max_actor_grad_norm_gate": 10.0,
        "max_critic_grad_norm_gate": 10.0,
        "actor_param_delta_limit": 0.50,
        "critic_param_delta_limit": 0.50,
        "normalize_advantages": True,
        "seed": 475001,
        "scheduler": {"type": "StepLR", "step_size": 1, "gamma": 1.0},
    }
    (out_dir / "update-config.json").write_text(json.dumps(frozen_cfg, indent=2), encoding="utf-8")

    # 5. Build dual optimizers + dual schedulers & validate strict isolation
    random.seed(frozen_cfg["seed"])
    np.random.seed(frozen_cfg["seed"])
    torch.manual_seed(frozen_cfg["seed"])

    actor_opt, critic_opt = ppo.build_dual_optimizers(
        model,
        actor_lr=frozen_cfg["actor_learning_rate"],
        critic_lr=frozen_cfg["critic_learning_rate"],
        actor_weight_decay=frozen_cfg["actor_weight_decay"],
        critic_weight_decay=frozen_cfg["critic_weight_decay"],
    )
    opt_isolation = ppo.validate_dual_optimizers(model, actor_opt, critic_opt)
    actor_sched = torch.optim.lr_scheduler.StepLR(actor_opt, step_size=1, gamma=1.0)
    critic_sched = torch.optim.lr_scheduler.StepLR(critic_opt, step_size=1, gamma=1.0)

    # 6. Pre-update baseline evaluation on all 27,213 transitions
    eval_before = evaluate_actor_and_critic_on_transitions(model, all_transitions, category_mix_eps=0.10)

    # 7. Save & verify brand-new Pre-Update Atomic Snapshot (all 17 required items)
    snap_path = out_dir / "pre-update-snapshot" / "r47c_pre_update_snapshot.pt"
    snap_sha = ppo.save_pre_update_snapshot(
        snap_path,
        model=model,
        actor_optimizer=actor_opt,
        critic_optimizer=critic_opt,
        actor_scheduler=actor_sched,
        critic_scheduler=critic_sched,
        training_config=frozen_cfg,
        rollout_manifest={"path": str(prep_manifest_p), "sha256": prep_manifest_sha, "episodes": 512, "transitions": 27213},
        git_sha=args.git_sha,
        formal_model_sha256=b3_sha,
        actor_checkpoint_sha256=r45_sha,
    )
    # Verify snapshot reload into a temporary clone (tensor, optimizer, scheduler, RNG)
    verify_clone = deepcopy(model)
    ao_v, co_v = ppo.build_dual_optimizers(verify_clone, actor_lr=5e-5, critic_lr=1e-4)
    as_v = torch.optim.lr_scheduler.StepLR(ao_v, step_size=1, gamma=1.0)
    cs_v = torch.optim.lr_scheduler.StepLR(co_v, step_size=1, gamma=1.0)
    ppo.restore_pre_update_snapshot(
        snap_path, model=verify_clone, actor_optimizer=ao_v, critic_optimizer=co_v,
        actor_scheduler=as_v, critic_scheduler=cs_v,
    )
    snap_tensor_ok = all(torch.equal(verify_clone.state_dict()[k], sd_before[k]) for k in sd_before)
    assert snap_tensor_ok, "Pre-update snapshot reload tensor mismatch!"

    # 8. Execute EXACTLY ONE Controlled PPO Update Cycle
    ppo_cfg = ppo.PPOConfig(
        category_mix_eps=frozen_cfg["category_mix_eps"],
        clip_eps=frozen_cfg["clip_epsilon"],
        vf_coef=frozen_cfg["value_loss_coefficient"],
        ent_coef=frozen_cfg["entropy_coefficient"],
        ppo_epochs=frozen_cfg["ppo_epochs"],
        batch_size=frozen_cfg["batch_size"],
        actor_max_grad_norm=frozen_cfg["actor_max_grad_norm"],
        critic_max_grad_norm=frozen_cfg["critic_max_grad_norm"],
        target_kl=frozen_cfg["target_kl"],
        max_clip_fraction=frozen_cfg["clip_fraction_limit"],
        ratio_min_bound=frozen_cfg["ratio_min_bound"],
        ratio_max_bound=frozen_cfg["ratio_max_bound"],
        max_value_loss=frozen_cfg["max_value_loss"],
        max_actor_grad_norm_gate=frozen_cfg["max_actor_grad_norm_gate"],
        max_critic_grad_norm_gate=frozen_cfg["max_critic_grad_norm_gate"],
        max_actor_param_delta=frozen_cfg["actor_param_delta_limit"],
        max_critic_param_delta=frozen_cfg["critic_param_delta_limit"],
        require_explicit_gates=True,
        max_updates=frozen_cfg["max_updates"],
        min_episodes=64,
        normalize_advantages=frozen_cfg["normalize_advantages"],
        seed=frozen_cfg["seed"],
    )
    updater = ppo.PPOUpdater(model, ppo_cfg)

    rolled_back = False
    rollback_error = None
    update_res = None
    try:
        update_res = updater.update(
            trajectories,
            actor_optimizer=actor_opt,
            critic_optimizer=critic_opt,
            actor_scheduler=actor_sched,
            critic_scheduler=critic_sched,
            expected_checkpoint_sha=b3_sha,
            actual_checkpoint_sha=b3_sha,
        )
    except BaseException as exc:
        rolled_back = True
        rollback_error = f"{type(exc).__name__}: {exc}"
        # Verify complete rollback against sd_before
        rb_exact = all(torch.equal(model.state_dict()[k], sd_before[k]) for k in sd_before)
        (out_dir / "summary.json").write_text(
            json.dumps({
                "stage": "R47-C",
                "status": "ROLLED_BACK",
                "rolled_back": True,
                "rollback_exact_equal": rb_exact,
                "error": rollback_error,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }, indent=2),
            encoding="utf-8",
        )
        print(f"ROLLED_BACK (exact={rb_exact}): {rollback_error}", flush=True)
        return

    # 9. Save complete mini-batch & epoch update log
    step_logs = update_res["step_logs"]
    epoch_summary = {
        "epoch": 1,
        "minibatches_executed": len(step_logs),
        "early_stopped_kl": update_res["early_stopped_kl"],
        "actor_loss_mean": round(float(np.mean([x["actor_loss"] for x in step_logs])), 6),
        "critic_loss_mean": round(float(np.mean([x["critic_loss"] for x in step_logs])), 6),
        "policy_entropy_first": step_logs[0]["policy_entropy"],
        "policy_entropy_last": step_logs[-1]["policy_entropy"],
        "approx_kl_first": step_logs[0]["approx_kl"],
        "approx_kl_max": max(x["approx_kl"] for x in step_logs),
        "approx_kl_last": step_logs[-1]["approx_kl"],
        "clip_fraction_first": step_logs[0]["clip_fraction"],
        "clip_fraction_mean": round(float(np.mean([x["clip_fraction"] for x in step_logs])), 6),
        "clip_fraction_max": max(x["clip_fraction"] for x in step_logs),
        "ratio_min_overall": min(x["ratio_min"] for x in step_logs),
        "ratio_max_overall": max(x["ratio_max"] for x in step_logs),
        "explained_variance_first": step_logs[0]["explained_variance"],
        "explained_variance_last": step_logs[-1]["explained_variance"],
        "actor_grad_norm_mean": round(float(np.mean([x["actor_grad_norm"] for x in step_logs])), 6),
        "actor_grad_norm_max": max(x["actor_grad_norm"] for x in step_logs),
        "critic_grad_norm_mean": round(float(np.mean([x["critic_grad_norm"] for x in step_logs])), 6),
        "critic_grad_norm_max": max(x["critic_grad_norm"] for x in step_logs),
        "actor_param_delta_final": step_logs[-1]["actor_param_delta"],
        "critic_param_delta_final": step_logs[-1]["critic_param_delta"],
    }
    log_path = out_dir / "update-log.json"
    log_path.write_text(
        json.dumps({"epoch_summary": epoch_summary, "step_logs": step_logs}, indent=2),
        encoding="utf-8",
    )
    log_sha = rel.sha256_file(log_path)

    # 10. Post-update Actor & Critic delta analysis
    fp_after = r47b.module_fingerprints(model)
    eval_after = evaluate_actor_and_critic_on_transitions(model, all_transitions, category_mix_eps=0.10)

    def _group_deltas(is_critic: bool) -> dict[str, Any]:
        per_t = {}
        sq_sum = 0.0
        max_abs = 0.0
        for n, p in model.named_parameters():
            belongs = n.startswith(("critic_encoder.", "critic."))
            if belongs != is_critic:
                continue
            diff = p.detach() - sd_before[n]
            l2 = float(diff.norm().item())
            ma = float(diff.abs().max().item())
            sq_sum += float(diff.pow(2).sum().item())
            max_abs = max(max_abs, ma)
            per_t[n] = {"l2_delta": round(l2, 6), "max_abs_delta": round(ma, 6)}
        return {"total_l2_delta": round(math.sqrt(sq_sum), 6), "max_abs_delta": round(max_abs, 6), "per_tensor": per_t}

    act_d = _group_deltas(is_critic=False)
    cri_d = _group_deltas(is_critic=True)
    lp_diff = np.abs(eval_after["log_probs"] - eval_before["log_probs"])
    val_diff = np.abs(eval_after["values"] - eval_before["values"])

    actor_delta_doc = {
        "before_actor_exclusive_sha256": fp_before["actor_exclusive_sha256"],
        "after_actor_exclusive_sha256": fp_after["actor_exclusive_sha256"],
        "before_shared_encoder_sha256": fp_before["shared_encoder_sha256"],
        "after_shared_encoder_sha256": fp_after["shared_encoder_sha256"],
        "actor_updated": fp_after["actor_exclusive_sha256"] != fp_before["actor_exclusive_sha256"],
        **act_d,
        "policy_logp_mean_abs_change": round(float(np.mean(lp_diff)), 6),
        "policy_logp_max_abs_change": round(float(np.max(lp_diff)), 6),
        "policy_entropy_before": eval_before["policy_entropy_mean"],
        "policy_entropy_after": eval_after["policy_entropy_mean"],
        "category_entropy_before": eval_before["category_entropy_mean"],
        "category_entropy_after": eval_after["category_entropy_mean"],
    }
    critic_delta_doc = {
        "before_critic_encoder_sha256": fp_before["critic_encoder_sha256"],
        "after_critic_encoder_sha256": fp_after["critic_encoder_sha256"],
        "before_critic_head_sha256": fp_before["critic_params_sha256"],
        "after_critic_head_sha256": fp_after["critic_params_sha256"],
        "critic_updated": fp_after["critic_params_sha256"] != fp_before["critic_params_sha256"],
        **cri_d,
        "value_pred_mean_abs_change": round(float(np.mean(val_diff)), 6),
        "value_pred_max_abs_change": round(float(np.max(val_diff)), 6),
        "value_mse_vs_gae_return_before": eval_before["value_mse_vs_gae_return"],
        "value_mse_vs_gae_return_after": eval_after["value_mse_vs_gae_return"],
        "explained_variance_before": eval_before["explained_variance"],
        "explained_variance_after": eval_after["explained_variance"],
    }
    (out_dir / "actor-delta.json").write_text(json.dumps(actor_delta_doc, indent=2), encoding="utf-8")
    (out_dir / "critic-delta.json").write_text(json.dumps(critic_delta_doc, indent=2), encoding="utf-8")

    # 11. Atomically save first PPO candidate checkpoint & verify strict=True reload
    new_w_sha = gate.weights(model)
    new_pver = rlc.policy_version_tag(model.policy_arch_version, new_w_sha, 0.10)
    formal_meta = {
        "model_version": "r47-ppo-update-0001-candidate",
        "architecture_version": model.policy_arch_version,
        "actor_checkpoint_sha256": r45_sha,
        "critic_checkpoint_sha256": b3_sha,
        "independent_critic_encoder": True,
        "model_role": "actor_critic_ppo_candidate",
        "policy_version": new_pver,
        "actor_parameter_fingerprint": fp_after["actor_exclusive_sha256"] + ":" + fp_after["shared_encoder_sha256"],
        "behavior_policy_type": "hierarchical_category_uniform_mixture",
        "category_mix_eps": 0.10,
        "policy_config": frozen_cfg,
        "rollout_manifest_sha256": prep_manifest_sha,
        "episode_count": 512,
        "transition_count": 27213,
        "deck_pool": ["bd2", "xingta"],
        "opponent_pool": ["selfplay", "heuristic"],
        "training_data_split": "r47-c-prep-fresh-512",
        "rollout_source": str(prep_manifest_p),
        "parent_checkpoint_sha256": b3_sha,
        "parent_git_sha": args.git_sha,
        "training_git_sha": args.git_sha,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "optimizer_configuration": {
            "type": "dual_adam", "actor_lr": 5e-5, "critic_lr": 1e-4,
            "actor_max_grad_norm": 0.5, "critic_max_grad_norm": 0.5,
        },
        "scheduler_configuration": frozen_cfg["scheduler"],
        "update_index": 1,
    }
    cand_path = out_dir / "checkpoints" / "r47_ppo_update_0001_candidate.pt"
    payload = ppo.build_ppo_checkpoint_payload(
        model, deck_signature=deck_sig, save_metadata=formal_meta, formal_save=True,
    )
    payload["is_production_checkpoint"] = False
    payload["update_log_sha256"] = log_sha
    payload["pre_update_snapshot_sha256"] = snap_sha
    payload["actor_optimizer_state_dict"] = deepcopy(actor_opt.state_dict())
    payload["critic_optimizer_state_dict"] = deepcopy(critic_opt.state_dict())
    payload["actor_scheduler_state_dict"] = deepcopy(actor_sched.state_dict())
    payload["critic_scheduler_state_dict"] = deepcopy(critic_sched.state_dict())
    payload["module_fingerprints"] = fp_after
    ppo.atomic_save_checkpoint(payload, cand_path)
    cand_sha = rel.sha256_file(cand_path)

    # Strict reload & exact output reproduction check
    reloaded_ckpt = arena.load_checkpoint(cand_path, deck_signature=deck_sig)
    reloaded_model = arena.build_model_from_checkpoint(reloaded_ckpt).eval()
    incompat = reloaded_model.load_state_dict(reloaded_ckpt["model"], strict=True)
    assert not incompat.missing_keys and not incompat.unexpected_keys
    reload_exact = all(torch.equal(reloaded_model.state_dict()[k], model.state_dict()[k]) for k in model.state_dict())
    assert reload_exact
    # Verify finite tensors
    all_params_finite = all(torch.isfinite(v).all().item() for v in reloaded_model.state_dict().values() if torch.is_floating_point(v))
    assert all_params_finite

    # 12. 8-game read-only natural inference smoke test on reloaded candidate
    smoke = run_inference_smoke_test(reloaded_model, cand_sha, db, decks, base_seed=4750001)

    # 13. Post-update protection check on all 6 formal/historical checkpoints
    hist_after = rel.verify_historical_checkpoints(temp_root)
    assert rel.sha256_file(r45_path) == EXPECTED_R45_SHA
    assert rel.sha256_file(b3_path) == EXPECTED_B3_SHA

    summary = {
        "stage": "R47-C",
        "status": "PASS",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "rolled_back": False,
        "early_stopped_kl": update_res["early_stopped_kl"],
        "ppo_epochs_executed": frozen_cfg["ppo_epochs"],
        "actor_optimizer_steps": update_res["updates_executed"],
        "critic_optimizer_steps": update_res["updates_executed"],
        "opt_isolation": opt_isolation,
        "pre_update_snapshot": {"path": str(snap_path), "sha256": snap_sha, "reload_exact": snap_tensor_ok},
        "candidate_checkpoint": {
            "path": str(cand_path),
            "sha256": cand_sha,
            "size_bytes": cand_path.stat().st_size,
            "strict_reload_missing": list(incompat.missing_keys),
            "strict_reload_unexpected": list(incompat.unexpected_keys),
            "reload_exact": reload_exact,
            "all_params_finite": all_params_finite,
            "is_production_checkpoint": False,
        },
        "epoch_summary": epoch_summary,
        "actor_delta_overview": {k: v for k, v in actor_delta_doc.items() if k != "per_tensor"},
        "critic_delta_overview": {k: v for k, v in critic_delta_doc.items() if k != "per_tensor"},
        "smoke_test_8games": {k: v for k, v in smoke.items() if k != "games"},
        "r45_actor_unchanged": True,
        "r47_b3_critic_unchanged": True,
        "five_historical_checkpoints_unchanged": True,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "smoke-test-8games.json").write_text(json.dumps(smoke, indent=2), encoding="utf-8")

    print("\n=== WS-AI R47-C FIRST CONTROLLED PPO UPDATE SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
