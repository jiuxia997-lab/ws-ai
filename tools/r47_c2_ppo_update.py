"""WS-AI R47-C-2: Second Controlled PPO Update Runner.

Initializes strictly from `r47_ppo_update_0001_candidate.pt` (preserving all 50,743 weights),
re-initializes dual Adam optimizers & schedulers (Scheme B), runs EXACTLY ONE PPO Epoch
on the independently audited 512-game R47-C-2-Data rollout (26,757 transitions),
and atomically saves `r47_ppo_update_0002_candidate.pt` with strict=True reload verification.

Does NOT retry on rollback, does NOT run a 2nd epoch, does NOT run R47-C-2-Eval,
and NEVER overwrites R47-0001, R47-B3, R45, or any historical checkpoint.
"""
from __future__ import annotations

import argparse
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
import yesno_policy as yn  # noqa: E402
import cards  # noqa: E402
import ppo_trainer as ppo  # noqa: E402
import r47_b3_release_critic as rel  # noqa: E402
import r47_c2_collect as c2c  # noqa: E402
import r47_c_first_ppo_update as c1u  # noqa: E402
import r47b_critic_warmup as r47b  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402

EXPECTED_R47_0001_SHA = "8e36d1445857b3957d4245d809384910f295a69791b65e95ab14629855b89552"
EXPECTED_R47_0001_POLICY_VER = "hierarchical_v1:eps=0.1000:b91f5196ee1f9e7f"
EXPECTED_R45_SHA = "2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe"
EXPECTED_B3_SHA = "749bb4eb5b14a93a1001880d0d8b651da0220bb5eb782a8f2f1943b33e94e607"


def build_frozen_c2_config(n_transitions: int, seed: int = 477501) -> dict[str, Any]:
    return {
        "stage": "R47-C-2",
        "update_cycle": 2,
        "optimizer_init_scheme": "Scheme_B_reinit_dual_adam_preserve_all_R47_0001_weights",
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
        "expected_minibatches": math.ceil(n_transitions / 64),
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
        "seed": seed,
        "scheduler": {"type": "StepLR", "step_size": 1, "gamma": 1.0},
    }


def validate_epoch_limit(cfg: dict[str, Any]) -> None:
    if int(cfg.get("ppo_epochs", 0)) != 1:
        raise ValueError(f"R47-C-2 hard constraint violated: ppo_epochs must be 1, got {cfg.get('ppo_epochs')}")


@torch.inference_mode()
def verify_reloaded_forward_contract(
    model: arena.ArenaNet,
    probe_transitions: list[rlc.RLTransition],
    *,
    category_mix_eps: float = 0.10,
) -> dict[str, Any]:
    model.eval()
    max_prob_sum_err = 0.0
    max_illegal_prob = 0.0
    all_finite = True
    for tr in probe_transitions:
        s = torch.tensor([tr.state], dtype=torch.float32)
        c = torch.tensor([tr.candidates], dtype=torch.float32)
        ci = torch.tensor([tr.card_ids], dtype=torch.long)
        ca = torch.tensor([tr.categories], dtype=torch.long)
        mk = torch.tensor([tr.action_mask], dtype=torch.bool)
        lp_all, _, _, v = model.policy_distribution(
            s, c, ci, categories=ca, mask=mk, category_mix_eps=category_mix_eps,
            yesno_v1=yn.batch([tr.yesno_v1]),
        )
        probs = torch.where(mk, lp_all.exp(), torch.zeros_like(lp_all))
        if not (torch.isfinite(lp_all[mk]).all().item() and torch.isfinite(probs).all().item() and torch.isfinite(v).all().item()):
            all_finite = False
        max_prob_sum_err = max(max_prob_sum_err, abs(float(probs.sum().item()) - 1.0))
        if (~mk).any().item():
            max_illegal_prob = max(max_illegal_prob, float(probs[~mk].abs().max().item()))
    return {
        "probes_checked": len(probe_transitions),
        "all_finite": all_finite,
        "max_prob_sum_err": max_prob_sum_err,
        "max_illegal_prob": max_illegal_prob,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="WS-AI R47-C-2 Second Controlled PPO Update")
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
    ap.add_argument("--temp-root", default=r"D:\temp\ws-d11-native-9bfda18")
    ap.add_argument("--data-dir", default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-C-2-Data")
    ap.add_argument("--audit-dir", default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-C-2-Independent-Audit")
    ap.add_argument("--out-dir", default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-C-2")
    ap.add_argument("--git-sha", default="b90aa217ab889b05bd33a380d780b469ba05fe12")
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(1)

    game_root = Path(args.game_root).resolve()
    temp_root = Path(args.temp_root).resolve()
    data_dir = Path(args.data_dir).resolve()
    audit_dir = Path(args.audit_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    for sub in ("checkpoints", "reports"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    # 1. Verify ALL 7 prior checkpoints BEFORE update
    hist_before = rel.verify_historical_checkpoints(temp_root)
    r45_p = Path(hist_before["r45_bc_best.pt"]["path"])
    b3_p = temp_root / "r47" / "R47-B3" / "model" / "r47_critic_independent_encoder.pt"
    c1_p = temp_root / "r47" / "R47-C" / "checkpoints" / "r47_ppo_update_0001_candidate.pt"
    assert rel.sha256_file(r45_p) == EXPECTED_R45_SHA
    assert rel.sha256_file(b3_p) == EXPECTED_B3_SHA

    audit_sha_p = audit_dir / "SHA256SUMS.txt"
    assert audit_sha_p.exists() and (audit_dir / "independent-review.md").exists()
    independent_audit_sha = rel.sha256_file(audit_sha_p)

    # 2. Load CardDB, decks, deck_signature & strictly verify R47-0001 starting model
    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(db, decks)

    model, c1_sha, fp_before, pver_before = c2c.verify_r47_0001_identity(
        c1_p, deck_sig, r47c_dir=temp_root / "r47" / "R47-C",
    )
    sd_before = deepcopy(model.state_dict())

    # 3. Load and verify all 512 independently audited R47-C-2-Data trajectories
    data_man_p = data_dir / "manifest.json"
    data_man_sha = rel.sha256_file(data_man_p)
    data_man = json.loads(data_man_p.read_text(encoding="utf-8"))
    assert len(data_man["episodes"]) == 512
    assert data_man["historical_seed_overlap"] == 0

    trajectories: list[rlc.RLTrajectory] = []
    for entry in data_man["episodes"]:
        assert entry["admitted"] and entry["replay_success"] and entry["rl_ok"]
        dp = data_dir / entry["dataset_path"]
        assert rel.sha256_file(dp) == entry["dataset_sha256"]
        obj = json.loads(dp.read_text(encoding="utf-8"))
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
    assert len(trajectories) == 512 and len(all_transitions) == 26757

    # 4. Freeze R47-C-2 PPO config (strictly ppo_epochs = 1)
    frozen_cfg = build_frozen_c2_config(len(all_transitions), seed=477501)
    validate_epoch_limit(frozen_cfg)
    cfg_p = out_dir / "update-config.json"
    cfg_p.write_text(json.dumps(frozen_cfg, indent=2), encoding="utf-8")
    cfg_sha = rel.sha256_file(cfg_p)

    # 5. Scheme B: Re-initialize fresh dual Adam optimizers & schedulers (NEVER re-init model weights!)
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
    assert opt_isolation["actor_param_count"] == 32662 and opt_isolation["critic_param_count"] == 18081
    # Verify optimizer init did NOT mutate any R47-0001 model weight
    assert all(torch.equal(model.state_dict()[k], sd_before[k]) for k in sd_before)

    actor_sched = torch.optim.lr_scheduler.StepLR(actor_opt, step_size=1, gamma=1.0)
    critic_sched = torch.optim.lr_scheduler.StepLR(critic_opt, step_size=1, gamma=1.0)

    # 6. Pre-update evaluation across all 26,757 transitions
    eval_before = c1u.evaluate_actor_and_critic_on_transitions(model, all_transitions, category_mix_eps=0.10)

    # 7. Save & verify pre-update atomic snapshot (`r47c2_pre_update_snapshot.pt`)
    snap_path = out_dir / "r47c2_pre_update_snapshot.pt"
    snap_sha = ppo.save_pre_update_snapshot(
        snap_path,
        model=model,
        actor_optimizer=actor_opt,
        critic_optimizer=critic_opt,
        actor_scheduler=actor_sched,
        critic_scheduler=critic_sched,
        training_config={**frozen_cfg, "config_sha256": cfg_sha},
        rollout_manifest={"path": str(data_man_p), "sha256": data_man_sha, "episodes": 512, "transitions": 26757},
        git_sha=args.git_sha,
        formal_model_sha256=c1_sha,
        actor_checkpoint_sha256=c1_sha,
    )
    verify_clone = deepcopy(model)
    ao_v, co_v = ppo.build_dual_optimizers(verify_clone, actor_lr=5e-5, critic_lr=1e-4)
    as_v = torch.optim.lr_scheduler.StepLR(ao_v, step_size=1, gamma=1.0)
    cs_v = torch.optim.lr_scheduler.StepLR(co_v, step_size=1, gamma=1.0)
    ppo.restore_pre_update_snapshot(
        snap_path, model=verify_clone, actor_optimizer=ao_v, critic_optimizer=co_v,
        actor_scheduler=as_v, critic_scheduler=cs_v,
    )
    snap_exact = all(torch.equal(verify_clone.state_dict()[k], sd_before[k]) for k in sd_before)
    assert snap_exact, "Pre-update snapshot reload mismatch!"

    # 8. Execute EXACTLY ONE Controlled PPO Epoch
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

    try:
        update_res = updater.update(
            trajectories,
            actor_optimizer=actor_opt,
            critic_optimizer=critic_opt,
            actor_scheduler=actor_sched,
            critic_scheduler=critic_sched,
            expected_checkpoint_sha=c1_sha,
            actual_checkpoint_sha=c1_sha,
        )
    except BaseException as exc:
        rb_exact = all(torch.equal(model.state_dict()[k], sd_before[k]) for k in sd_before)
        (out_dir / "summary.json").write_text(
            json.dumps({
                "stage": "R47-C-2", "status": "ROLLED_BACK", "rolled_back": True,
                "rollback_exact_equal": rb_exact, "error": f"{type(exc).__name__}: {exc}",
            }, indent=2),
            encoding="utf-8",
        )
        print(f"ROLLED_BACK (exact={rb_exact}): {exc}", flush=True)
        return

    # 9. Save complete mini-batch & epoch log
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
    log_path.write_text(json.dumps({"epoch_summary": epoch_summary, "step_logs": step_logs}, indent=2), encoding="utf-8")
    log_sha = rel.sha256_file(log_path)

    # 10. Post-update Actor & Critic deltas
    fp_after = r47b.module_fingerprints(model)
    eval_after = c1u.evaluate_actor_and_critic_on_transitions(model, all_transitions, category_mix_eps=0.10)

    def _group_deltas(is_critic: bool) -> dict[str, Any]:
        per_t = {}
        sq_sum = 0.0
        max_abs = 0.0
        for n, p in model.named_parameters():
            if n.startswith(("critic_encoder.", "critic.")) != is_critic:
                continue
            diff = p.detach() - sd_before[n]
            sq_sum += float(diff.pow(2).sum().item())
            ma = float(diff.abs().max().item())
            max_abs = max(max_abs, ma)
            per_t[n] = {"l2_delta": round(float(diff.norm().item()), 6), "max_abs_delta": round(ma, 6)}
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

    # 11. Atomically save `r47_ppo_update_0002_candidate.pt` & verify strict=True reload
    new_w_sha = gate.weights(model)
    new_pver = rlc.policy_version_tag(model.policy_arch_version, new_w_sha, 0.10)
    assert new_pver != pver_before, "R47-0002 policy_version must differ from R47-0001!"

    formal_meta = {
        "model_version": "r47-ppo-update-0002-candidate",
        "architecture_version": model.policy_arch_version,
        "actor_checkpoint_sha256": c1_sha,
        "critic_checkpoint_sha256": c1_sha,
        "independent_critic_encoder": True,
        "model_role": "actor_critic_ppo_candidate",
        "policy_version": new_pver,
        "actor_parameter_fingerprint": fp_after["actor_exclusive_sha256"] + ":" + fp_after["shared_encoder_sha256"],
        "behavior_policy_type": "hierarchical_category_uniform_mixture",
        "category_mix_eps": 0.10,
        "policy_config": frozen_cfg,
        "rollout_manifest_sha256": data_man_sha,
        "episode_count": 512,
        "transition_count": 26757,
        "deck_pool": ["bd2", "xingta"],
        "opponent_pool": ["selfplay", "heuristic"],
        "training_data_split": "r47-c2-data-on-policy-512",
        "rollout_source": str(data_man_p),
        "parent_checkpoint_sha256": c1_sha,
        "parent_git_sha": args.git_sha,
        "training_git_sha": args.git_sha,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "optimizer_configuration": {
            "scheme": "Scheme_B_reinit_dual_adam", "actor_lr": 5e-5, "critic_lr": 1e-4,
            "actor_max_grad_norm": 0.5, "critic_max_grad_norm": 0.5,
        },
        "scheduler_configuration": frozen_cfg["scheduler"],
        "update_index": 2,
        # Extra R47-C-2 provenance fields
        "parent_policy_version": pver_before,
        "independent_audit_sha256": independent_audit_sha,
        "ppo_config_sha256": cfg_sha,
        "critic_parameter_fingerprint": fp_after["critic_encoder_sha256"] + ":" + fp_after["critic_params_sha256"],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_result_summary": epoch_summary,
    }
    cand_path = out_dir / "checkpoints" / "r47_ppo_update_0002_candidate.pt"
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

    # Strict reload & forward contract verification
    reloaded_ckpt = arena.load_checkpoint(cand_path, deck_signature=deck_sig)
    reloaded_model = arena.build_model_from_checkpoint(reloaded_ckpt).eval()
    incompat = reloaded_model.load_state_dict(reloaded_ckpt["model"], strict=True)
    assert not incompat.missing_keys and not incompat.unexpected_keys
    reload_exact = all(torch.equal(reloaded_model.state_dict()[k], model.state_dict()[k]) for k in model.state_dict())
    assert reload_exact
    fwd_check = verify_reloaded_forward_contract(reloaded_model, all_transitions[:64], category_mix_eps=0.10)
    assert fwd_check["all_finite"] and fwd_check["max_illegal_prob"] == 0.0 and fwd_check["max_prob_sum_err"] <= 1e-5

    # 12. Verify ALL 7 prior checkpoints AFTER update
    hist_after = rel.verify_historical_checkpoints(temp_root)
    assert rel.sha256_file(r45_p) == EXPECTED_R45_SHA
    assert rel.sha256_file(b3_p) == EXPECTED_B3_SHA
    assert rel.sha256_file(c1_p) == EXPECTED_R47_0001_SHA

    summary = {
        "stage": "R47-C-2",
        "status": "PASS",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "rolled_back": False,
        "early_stopped_kl": update_res["early_stopped_kl"],
        "ppo_epochs_executed": frozen_cfg["ppo_epochs"],
        "actor_optimizer_steps": update_res["updates_executed"],
        "critic_optimizer_steps": update_res["updates_executed"],
        "optimizer_init_scheme": frozen_cfg["optimizer_init_scheme"],
        "opt_isolation": opt_isolation,
        "config_sha256": cfg_sha,
        "data_manifest_sha256": data_man_sha,
        "independent_audit_sha256": independent_audit_sha,
        "pre_update_snapshot": {"path": str(snap_path), "sha256": snap_sha, "reload_exact_equal": snap_exact},
        "candidate_checkpoint": {
            "path": str(cand_path),
            "sha256": cand_sha,
            "size_bytes": cand_path.stat().st_size,
            "policy_version": new_pver,
            "policy_version_changed_from_r47_0001": new_pver != pver_before,
            "strict_reload_missing": list(incompat.missing_keys),
            "strict_reload_unexpected": list(incompat.unexpected_keys),
            "reload_exact_equal": reload_exact,
            "forward_contract_check": fwd_check,
            "is_production_checkpoint": False,
        },
        "epoch_summary": epoch_summary,
        "actor_delta_overview": {k: v for k, v in actor_delta_doc.items() if k != "per_tensor"},
        "critic_delta_overview": {k: v for k, v in critic_delta_doc.items() if k != "per_tensor"},
        "r47_0001_unchanged": True,
        "all_7_prior_checkpoints_unchanged": True,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== WS-AI R47-C-2 SECOND CONTROLLED PPO UPDATE SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
