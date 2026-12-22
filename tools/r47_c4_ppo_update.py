"""WS-AI R47-C-4: Fourth Controlled PPO Update Runner (2 Epochs, batch_size=128, eps=0.0).

Initializes strictly from `r47_ppo_update_0003_candidate.pt` (preserving all 50,743 weights),
re-initializes fresh dual Adam optimizers & StepLR schedulers (Scheme B, actor_lr=7.5e-5, critic_lr=7.5e-5),
runs at most 2 PPO Epochs (`batch_size=128`, `max_updates=900`, `target_kl=0.015`, `ent_coef=0.01`,
`category_mix_eps=0.0`, strict `0.50` delta gates) on the independently audited 1,024-game R47-C-4-Data
rollout (52,896 transitions), atomically saves `r47_ppo_update_0004_candidate.pt`, verifies `strict=True`
reload + 8-game natural smoke test (seeds 4819001..4819008, eps=0.0), verifies all 9 historical checkpoints,
and builds all required audit deliverables and `R47-C-4-audit.zip`.

NEVER relaxes safety gates, NEVER runs a 3rd epoch, NEVER starts R47-C-4-Eval, NEVER overwrites historical checkpoints.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any
import zipfile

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
import r47_c2_eval as c2e  # noqa: E402
import r47_c2_ppo_update as c2u  # noqa: E402
import r47_c4_collect as c4c  # noqa: E402
import r47_c_first_ppo_update as c1u  # noqa: E402
import r47_cross_deck_init as cdi  # noqa: E402
import r47_pilot_collect as r47c  # noqa: E402
import r47b_critic_warmup as r47b  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402

EXPECTED_R47_0003_SHA = "9432d6f0f335ed8172a1e26e81f628f6a89315e6b08da2325772ba279ea8b7f0"
EXPECTED_R47_0003_PVER_EPS000 = "hierarchical_v1:eps=0.0000:6beff4a88ed27850"


def _assert_optimizer_state_equal(actual_sd: dict[str, Any], expected_sd: dict[str, Any], label: str) -> None:
    """Strictly compare optimizer param_groups and every state tensor/value (not just keys)."""
    assert actual_sd["param_groups"] == expected_sd["param_groups"], f"{label} param_groups mismatch"
    act_state = actual_sd["state"]
    exp_state = expected_sd["state"]
    assert set(act_state.keys()) == set(exp_state.keys()), f"{label} state keys mismatch"
    for pid in exp_state:
        a_entry = act_state[pid]
        e_entry = exp_state[pid]
        assert set(a_entry.keys()) == set(e_entry.keys()), f"{label} state[{pid}] keys mismatch"
        for k in e_entry:
            av, ev = a_entry[k], e_entry[k]
            if isinstance(ev, torch.Tensor):
                assert isinstance(av, torch.Tensor) and av.dtype == ev.dtype and av.shape == ev.shape, (
                    f"{label} state[{pid}][{k}] tensor metadata mismatch"
                )
                assert torch.equal(av, ev), f"{label} state[{pid}][{k}] tensor value mismatch"
            else:
                assert av == ev, f"{label} state[{pid}][{k}] value mismatch: {av!r} != {ev!r}"


def resolve_expected_audit_manifest_sha256(
    audit_dir: Path,
    *,
    expected_audit_sha256: str | None = None,
    expected_audit_sums_sha256: str | None = None,
) -> tuple[Path, str, str | None]:
    """Resolve expected SHA256 of independent_audit_manifest.json strictly from an external trusted hash."""
    audit_man_p = audit_dir / "independent_audit_manifest.json"
    if not audit_man_p.is_file():
        raise FileNotFoundError(f"Missing independent_audit_manifest.json in {audit_dir}")
    sums_p = audit_dir / "SHA256SUMS.txt"
    resolved_from_sums = None
    if expected_audit_sums_sha256 is not None:
        if not sums_p.is_file():
            raise FileNotFoundError(f"Missing SHA256SUMS.txt in {audit_dir}")
        actual_sums_sha = sha256_file(sums_p)
        if actual_sums_sha != expected_audit_sums_sha256.lower():
            raise ValueError(
                f"Audit SHA256SUMS.txt mismatch: expected {expected_audit_sums_sha256}, got {actual_sums_sha}"
            )
        sums_map: dict[str, str] = {}
        for line in sums_p.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                sums_map[Path(parts[1]).name] = parts[0].lower()
        resolved_from_sums = sums_map.get("independent_audit_manifest.json")
        if not resolved_from_sums:
            raise ValueError("independent_audit_manifest.json missing from SHA256SUMS.txt")
    if expected_audit_sha256 is not None:
        expected_audit_sha256 = expected_audit_sha256.lower()
        if resolved_from_sums is not None and resolved_from_sums != expected_audit_sha256:
            raise ValueError(
                f"Conflicting expected audit manifest sha256: arg={expected_audit_sha256} vs sums={resolved_from_sums}"
            )
        return audit_man_p, expected_audit_sha256, expected_audit_sums_sha256
    if resolved_from_sums is not None:
        return audit_man_p, resolved_from_sums, expected_audit_sums_sha256
    raise ValueError(
        "Trusted independent audit hash required: pass --expected-audit-sha256 or --expected-audit-sums-sha256"
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_provenance() -> dict[str, Any]:
    sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True).strip()
    return {
        "runner_git_branch": branch,
        "runner_git_sha": sha,
        "git_dirty": bool(status),
        "runner_script_path": str(Path(__file__).resolve()),
        "runner_script_sha256": sha256_file(Path(__file__).resolve()),
    }


def assert_clean_update_out_dir(out_dir: Path, *, candidate_name: str, snapshot_name: str, preflight_only: bool = False) -> None:
    """Fail closed if update/preflight output directory already contains existing deliverables."""
    check_files = [
        out_dir / "preflight-summary.json",
        out_dir / "summary.json",
        out_dir / "update-config.json",
        out_dir / "update-log.json",
        out_dir / "manifest.json",
        out_dir / "SHA256SUMS.txt",
        out_dir / snapshot_name,
        out_dir / "checkpoints" / candidate_name,
    ]
    if preflight_only:
        check_files = [out_dir / "preflight-summary.json", out_dir / "update-config.json", out_dir / snapshot_name]
    existing = [str(p) for p in check_files if p.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing PPO update outputs: {existing}")


def compute_per_deck_embedding_delta(
    model: arena.ArenaNet,
    sd_before: dict[str, torch.Tensor],
    decks: dict[str, list[str]],
    deck_names: list[str],
) -> dict[str, Any]:
    """Measure per-deck card_embedding.weight parameter deltas to verify new-deck gradient flow."""
    vocab = tuple(model.card_vocab)
    emb_before = sd_before["card_embedding.weight"].detach().cpu()
    emb_after = model.state_dict()["card_embedding.weight"].detach().cpu()
    diff = emb_after - emb_before
    out: dict[str, Any] = {
        "embedding_shape": list(emb_after.shape),
        "pad0_l2_delta": round(float(diff[0].norm().item()), 8),
        "per_deck": {},
    }
    for dname in deck_names:
        uniq = sorted(set(decks[dname]))
        idxs = [vocab.index(cid) + 1 for cid in uniq if cid in vocab]
        row_deltas = [float(diff[i].norm().item()) for i in idxs]
        norms_before = [float(emb_before[i].norm().item()) for i in idxs]
        norms_after = [float(emb_after[i].norm().item()) for i in idxs]
        distinct_before = len(set(tuple(emb_before[i].tolist()) for i in idxs))
        distinct_after = len(set(tuple(emb_after[i].tolist()) for i in idxs))
        sub_diff = diff[idxs]
        out["per_deck"][dname] = {
            "unique_cards": len(uniq),
            "in_vocab": len(idxs),
            "rows_updated_nonzero": sum(1 for d in row_deltas if d > 0.0),
            "total_l2_delta": round(float(sub_diff.norm().item()), 8),
            "max_abs_delta": round(float(sub_diff.abs().max().item()), 8),
            "row_l2_delta_min": round(min(row_deltas), 8),
            "row_l2_delta_max": round(max(row_deltas), 8),
            "norm_before_min_max": [round(min(norms_before), 6), round(max(norms_before), 6)],
            "norm_after_min_max": [round(min(norms_after), 6), round(max(norms_after), 6)],
            "distinct_vectors_before": distinct_before,
            "distinct_vectors_after": distinct_after,
        }
    return out


def extract_parent_checkpoint_provenance(parent_ckpt_path: Path, deck_sig: str) -> dict[str, Any]:
    """Extract verified parent model provenance directly from the parent checkpoint (never from rollout manifest)."""
    raw = arena.load_checkpoint(parent_ckpt_path, deck_signature=deck_sig)
    ppo_meta = raw.get("ppo_checkpoint_metadata") or {}
    mig = raw.get("cross_deck_migration") or {}
    if ppo_meta.get("training_git_sha"):
        parent_git_sha = str(ppo_meta["training_git_sha"])
        source_kind = "ppo_checkpoint_metadata.training_git_sha"
    elif raw.get("risk_init"):
        init = raw["risk_init"]
        return dict(parent_git_sha=init["git_sha"], parent_git_sha_source="risk_init.git_sha",
                    parent_model_version="R70-risk" + ("+attack_v1_zero" if raw.get("attack_risk_version") else ""),
                    parent_update_index=init["source_update_index"],
                    parent_origin_checkpoint_sha256=init["source_checkpoint_sha256"])
    elif raw.get("choose_init"):
        init = raw["choose_init"]
        return dict(parent_git_sha=init["git_sha"], parent_git_sha_source="choose_init.git_sha",
                    parent_model_version="R55_choose_init",
                    parent_update_index=init["source_update_index"],
                    parent_origin_checkpoint_sha256=init["source_checkpoint_sha256"])
    elif raw.get("yesno_init"):
        init = raw["yesno_init"]
        return dict(parent_git_sha=init["git_sha"], parent_git_sha_source="yesno_init.git_sha",
                    parent_model_version="M3+R53_yesno_prior",
                    parent_update_index=init["source_update_index"],
                    parent_origin_checkpoint_sha256=init["source_checkpoint_sha256"])
    elif raw.get("candidate_residual_version") == 1 and raw.get("residual_init"):
        init = raw["residual_init"]
        return dict(parent_git_sha=init["git_sha"], parent_git_sha_source="residual_init.git_sha",
                    parent_model_version="M3+candidate_residual_v1_zero",
                    parent_update_index=init["source_update_index"],
                    parent_origin_checkpoint_sha256=init["source_checkpoint_sha256"])
    elif (mig.get("provenance") or {}).get("git_sha"):
        parent_git_sha = str(mig["provenance"]["git_sha"])
        source_kind = "cross_deck_migration.provenance.git_sha"
    else:
        raise ValueError(
            f"Parent checkpoint {parent_ckpt_path} lacks trusted parent_git_sha in "
            "ppo_checkpoint_metadata or cross_deck_migration"
        )
    return {
        "parent_git_sha": parent_git_sha,
        "parent_git_sha_source": source_kind,
        "parent_model_version": ppo_meta.get("model_version") or mig.get("experiment_mode") or parent_ckpt_path.stem,
        "parent_update_index": ppo_meta.get("update_index", 0),
        "parent_origin_checkpoint_sha256": (
            ppo_meta.get("parent_checkpoint_sha256")
            or mig.get("source_checkpoint_sha256")
        ),
    }


def build_frozen_c4_config(
    n_transitions: int,
    seed: int = 481501,
    *,
    stage: str = "R47-C-4",
    update_cycle: int = 4,
    source_label: str = "R47_0003",
    category_mix_eps: float = 0.0,
) -> dict[str, Any]:
    if category_mix_eps not in (0.0, 0.05):
        raise ValueError("Unapproved exploration setting")
    mb_per_ep = math.ceil(n_transitions / 128)
    total_mb = mb_per_ep * 2
    return {
        "stage": stage,
        "update_cycle": update_cycle,
        "optimizer_init_scheme": f"Scheme_B_reinit_dual_adam_preserve_all_{source_label}_weights",
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "use_env_step_discount": False,
        "category_mix_eps": category_mix_eps,
        "temperature_enabled": False,
        "actor_learning_rate": 7.5e-5,
        "critic_learning_rate": 7.5e-5,
        "actor_weight_decay": 0.0,
        "critic_weight_decay": 0.0,
        "batch_size": 128,
        "ppo_epochs": 2,
        "expected_minibatches_per_epoch": mb_per_ep,
        "expected_total_minibatches": total_mb,
        "max_updates": max(total_mb, 64),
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


@torch.inference_mode()
def evaluate_category_probs(model: arena.ArenaNet, transitions: list[rlc.RLTransition], mix_eps: float = 0.0) -> dict[str, dict[str, Any]]:
    model.eval()
    cat_names = {i: name for i, name in enumerate(arena.ACTION_CATEGORIES)}
    stats = defaultdict(lambda: {"n": 0, "sum_p": 0.0})
    bs = 512
    for start in range(0, len(transitions), bs):
        b = ppo._collate_transitions(transitions[start : start + bs])
        _, cat_lp, _, _ = model.policy_distribution(
            b["states"], b["candidates"], b["ids"],
            categories=b["categories"], mask=b["mask"], yesno_v1=b["yesno_v1"], category_mix_eps=mix_eps,
        )
        valid = torch.isfinite(cat_lp)
        probs = torch.where(valid, cat_lp.exp(), torch.zeros_like(cat_lp))
        for cid in range(cat_lp.shape[1]):
            cm = valid[:, cid]
            cnt = int(cm.sum().item())
            if cnt > 0:
                nm = cat_names.get(cid, str(cid))
                stats[nm]["n"] += cnt
                stats[nm]["sum_p"] += float(probs[cm, cid].sum().item())
    return {
        k: {"legal_opportunities": v["n"], "mean_prob": round(v["sum_p"] / v["n"], 6)}
        for k, v in sorted(stats.items())
    }


@torch.inference_mode()
def run_step0_dry_run(model: arena.ArenaNet, transitions: list[rlc.RLTransition], cfg: dict[str, Any]) -> dict[str, Any]:
    model.eval()
    sd_before = deepcopy(model.state_dict())
    b = ppo._collate_transitions(transitions[: cfg["batch_size"]])
    adv = b["advantages"]
    if cfg["normalize_advantages"] and adv.numel() > 1:
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    lp_all, cat_lp, _, vals = model.policy_distribution(
        b["states"], b["candidates"], b["ids"],
        categories=b["categories"], mask=b["mask"], yesno_v1=b["yesno_v1"], category_mix_eps=cfg["category_mix_eps"],
    )
    new_lp = lp_all.gather(1, b["actions"][:, None]).squeeze(1)
    a_ent, c_ent = ppo._policy_entropies(lp_all, cat_lp, b["mask"])
    out = rlc.ppo_clip_loss(
        new_lp, b["old_log_probs"], adv, vals, b["returns"],
        clip_eps=cfg["clip_epsilon"], vf_coef=cfg["value_loss_coefficient"],
        ent_coef=cfg["entropy_coefficient"], entropy=a_ent,
    )
    unchanged = all(torch.equal(model.state_dict()[k], sd_before[k]) for k in sd_before)
    assert unchanged
    kl0 = float(out["approx_kl"].item())
    r_mean = float(out["ratio_mean"].item())
    assert abs(kl0) < 1e-5 and abs(r_mean - 1.0) < 1e-4 and torch.isfinite(out["total_loss"]).item()
    return {
        "batch_size": cfg["batch_size"],
        "step0_total_loss": round(float(out["total_loss"].item()), 6),
        "step0_approx_kl": round(kl0, 8),
        "step0_ratio_mean": round(r_mean, 6),
        "step0_action_entropy": round(float(a_ent.mean().item()), 6),
        "step0_category_entropy": round(float(c_ent.mean().item()), 6),
        "weights_unchanged": unchanged,
    }


def verify_isolated_rollback_on_clone(
    model: arena.ArenaNet,
    sample_trajs: list[rlc.RLTrajectory],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Verify full BaseException rollback on a deep-copied clone (NEVER mutates the real model)."""
    clone = deepcopy(model)
    sd_init = deepcopy(clone.state_dict())
    ao, co = ppo.build_dual_optimizers(clone, actor_lr=cfg["actor_learning_rate"], critic_lr=cfg["critic_learning_rate"])
    asched = torch.optim.lr_scheduler.StepLR(ao, step_size=1, gamma=1.0)
    csched = torch.optim.lr_scheduler.StepLR(co, step_size=1, gamma=1.0)
    pcfg = ppo.PPOConfig(
        placement_mode=cfg.get("placement_mode", 0),
        model_choose=cfg.get("model_choose", False),
        model_yesno=cfg.get("model_yesno", False),
        category_mix_eps=cfg["category_mix_eps"],
        clip_eps=cfg["clip_epsilon"],
        vf_coef=cfg["value_loss_coefficient"],
        ent_coef=cfg["entropy_coefficient"],
        ppo_epochs=1,
        batch_size=32,
        actor_max_grad_norm=cfg["actor_max_grad_norm"],
        critic_max_grad_norm=cfg["critic_max_grad_norm"],
        target_kl=cfg["target_kl"],
        max_clip_fraction=cfg["clip_fraction_limit"],
        ratio_min_bound=cfg["ratio_min_bound"],
        ratio_max_bound=cfg["ratio_max_bound"],
        max_value_loss=cfg["max_value_loss"],
        max_actor_grad_norm_gate=cfg["max_actor_grad_norm_gate"],
        max_critic_grad_norm_gate=cfg["max_critic_grad_norm_gate"],
        max_actor_param_delta=cfg["actor_param_delta_limit"],
        max_critic_param_delta=cfg["critic_param_delta_limit"],
        require_explicit_gates=True,
        max_updates=20,
        min_episodes=2,
        normalize_advantages=True,
        seed=999004,
    )
    up = ppo.PPOUpdater(clone, pcfg)
    import tempfile
    ao_init = deepcopy(ao.state_dict())
    co_init = deepcopy(co.state_dict())
    asched_init = deepcopy(asched.state_dict())
    csched_init = deepcopy(csched.state_dict())

    # 1. Separate check: missing rollout manifest must fail BEFORE any optimizer step
    missing_err = ""
    try:
        up.update(
            sample_trajs[:2],
            actor_optimizer=ao, critic_optimizer=co,
            actor_scheduler=asched, critic_scheduler=csched,
            _inject_nan_after_step=1,
        )
    except ppo.PPOUpdateGateError as exc:
        missing_err = str(exc)
    assert "rollout manifest_path required" in missing_err, f"Unexpected error on missing manifest: {missing_err}"
    assert up.total_updates_executed == 0

    # 2. Isolated NaN rollback check using a valid temporary test manifest + independent audit manifest
    orig_ao_step = ao.step
    ao_steps_executed = 0

    def _counted_ao_step(*args, **kwargs):
        nonlocal ao_steps_executed
        ao_steps_executed += 1
        return orig_ao_step(*args, **kwargs)

    ao.step = _counted_ao_step
    nan_err = ""
    raised = False
    try:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            afp = gate.admission_fingerprint()
            n_tr_sample = sum(len(t.transitions) for t in sample_trajs[:2])
            man_p = td_p / "manifest.json"
            man_raw = json.dumps({
                "model_choose": pcfg.model_choose,
                "model_yesno": pcfg.model_yesno,
                "ppo_admissible": True,
                "gate_version": gate.LAYERED_V2_VERSION,
                "audit_fingerprint": afp,
                "total_episodes": 2,
                "total_transitions": n_tr_sample,
            }).encode("utf-8")
            man_p.write_bytes(man_raw)
            man_sha = hashlib.sha256(man_raw).hexdigest()
            aud_p = td_p / "independent_audit_manifest.json"
            aud_raw = json.dumps({
                "model_choose": pcfg.model_choose,
                "model_yesno": pcfg.model_yesno,
                "admitted": True,
                "replay_verified": True,
                "gate_version": gate.LAYERED_V2_VERSION,
                "audit_fingerprint": afp,
                "manifest_sha256": man_sha,
                "trajectories_digest": gate.trajectories_digest(sample_trajs[:2]),
                "episodes": 2,
                "transitions": n_tr_sample,
            }).encode("utf-8")
            aud_p.write_bytes(aud_raw)
            aud_sha = hashlib.sha256(aud_raw).hexdigest()
            up.update(
                sample_trajs[:2],
                actor_optimizer=ao, critic_optimizer=co,
                actor_scheduler=asched, critic_scheduler=csched,
                rollout_manifest_path=man_p,
                audit_manifest_path=aud_p,
                expected_audit_sha256=aud_sha,
                expected_audit_fingerprint=afp,
                require_admission_binding=True,
                _inject_nan_after_step=1,
            )
    except ppo.PPOUpdateGateError as exc:
        raised = True
        nan_err = str(exc)
    finally:
        ao.step = orig_ao_step

    exact_restored = (
        set(clone.state_dict().keys()) == set(sd_init.keys())
        and all(torch.equal(clone.state_dict()[k], sd_init[k]) for k in sd_init)
    )
    assert raised and "non-finite" in nan_err.lower(), f"Expected NaN gate error, got: {nan_err!r}"
    assert ao_steps_executed >= 1, "NaN injection step was never reached!"
    assert exact_restored and up.total_updates_executed == 0
    _assert_optimizer_state_equal(ao.state_dict(), ao_init, "actor_optimizer")
    _assert_optimizer_state_equal(co.state_dict(), co_init, "critic_optimizer")
    assert asched.state_dict() == asched_init and csched.state_dict() == csched_init
    return {
        "missing_manifest_rejected": missing_err,
        "nan_injected_step": 1,
        "ao_steps_before_rollback": ao_steps_executed,
        "gate_error_raised": raised,
        "nan_error": nan_err,
        "clone_exact_restored": exact_restored,
        "optimizer_states_exact_restored": True,
        "schedulers_exact_restored": True,
        "update_counter_restored": up.total_updates_executed == 0,
    }


@torch.inference_mode()
def run_8game_natural_smoke_test(
    model: arena.ArenaNet,
    ckpt_sha: str,
    db: Any,
    decks: Any,
    *,
    deck_names: list[str] | None = None,
    mix_eps: float = 0.0,
    base_seed: int = 4819001,
    model_yesno: bool = False,
    model_choose: bool = False,
) -> dict[str, Any]:
    """8-game frozen natural inference smoke test (4 selfplay + 4 heuristic, eps=0.0) with 100% deterministic replay."""
    model.eval()
    d0, d1 = list(deck_names) if deck_names is not None else ["bd2", "xingta"]
    specs = [
        ("selfplay", [d0, d1], 1, 1),
        ("selfplay", [d0, d1], 2, 2),
        ("selfplay", [d1, d0], 1, 2),
        ("selfplay", [d1, d0], 2, 1),
        ("heuristic", [d0, d1], 1, 1),
        ("heuristic", [d0, d1], 2, 2),
        ("heuristic", [d1, d0], 1, 2),
        ("heuristic", [d1, d0], 2, 1),
    ]
    games = []
    for idx, (opp_mode, deck_pair, seat, first) in enumerate(specs, start=1):
        seed = base_seed + idx - 1
        ep_id = f"R47C4-SMK-{idx:02d}"
        job = gate.layered_v2_job(
            ep_id, decks, deck_pair, seed=seed, seat=seat, first=first,
            opponent_mode=opp_mode, model=model, db=db,
            checkpoint_sha=ckpt_sha, category_mix_eps=mix_eps, model_yesno=model_yesno, model_choose=model_choose,
        )
        rec = gate.collect_layered_v2(job, db, decks, model, capture=False)
        ver = r47c.verify_episode_replay(rec, job, model, db, decks)
        lv2 = rec["layered_v2"]
        games.append({
            "episode_id": ep_id,
            "seed": seed,
            "opponent_mode": opp_mode,
            "decks": deck_pair,
            "seat": seat,
            "first": first,
            "winner": rec.get("winner"),
            "terminated": bool(rec["terminated"]),
            "truncated": bool(rec["truncated"]),
            "exception": rec.get("exception"),
            "admitted": bool(lv2["admitted"]),
            "unknown_effects": len(lv2.get("unknown_effects") or []),
            "replay_success": bool(ver["replay_success"]),
            "max_logp_err": ver["max_logp_err"],
            "actor_rows": len(rec.get("actor_rows") or []),
        })
    passed = all(
        g["terminated"] and not g["truncated"] and g["exception"] is None
        and g["admitted"] and g["unknown_effects"] == 0 and g["replay_success"]
        for g in games
    )
    assert passed, f"8-game natural smoke test failed: {games}"
    return {"passed": passed, "games_count": len(games), "games": games}


def restore_cycle_state(opt, sched, parent, role):
    """Resume only the existing constant-LR, two-Adam C4 recipe."""
    saved = parent[role + "_optimizer_state_dict"]
    clock = parent[role + "_scheduler_state_dict"]
    if saved["param_groups"] != opt.state_dict()["param_groups"]:
        raise ValueError("optimizer configuration mismatch")
    for key in ("step_size", "gamma", "base_lrs", "_last_lr"):
        if clock[key] != sched.state_dict()[key]:
            raise ValueError("scheduler configuration mismatch")
    if clock["last_epoch"] <= 0 or clock["_step_count"] != clock["last_epoch"] + 1:
        raise ValueError("invalid scheduler epoch")
    for sg, group in zip(saved["param_groups"], opt.param_groups, strict=True):
        for idx, param in zip(sg["params"], group["params"], strict=True):
            entry = saved["state"][idx]
            step = float(entry["step"])
            if not step.is_integer() or step < 1:
                raise ValueError("invalid Adam step")
            for key in ("exp_avg", "exp_avg_sq"):
                m = entry[key]
                if m.shape != param.shape or m.dtype != param.dtype or not torch.isfinite(m).all():
                    raise ValueError("invalid Adam moment")
            if (entry["exp_avg_sq"] < 0).any():
                raise ValueError("negative Adam variance")
    sched.load_state_dict(deepcopy(clock))
    opt.load_state_dict(deepcopy(saved))
    _assert_optimizer_state_equal(opt.state_dict(), saved, role)
    assert sched.state_dict() == clock


def main() -> None:
    ap = argparse.ArgumentParser(description="WS-AI R47-C-4 Fourth Controlled PPO Update (eps=0.0)")
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
    ap.add_argument("--temp-root", default=r"D:\temp\ws-d11-native-9bfda18")
    ap.add_argument("--data-dir", default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-C-4-Data")
    ap.add_argument("--audit-dir", default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-C-4-Data-Independent-Audit")
    ap.add_argument("--out-dir", default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-C-4")
    ap.add_argument("--decks", default="bd2,xingta", help="Comma-separated 2-deck pair, e.g. bd2,xingta or tuizi,xingta")
    ap.add_argument("--checkpoint", default=None, help="Explicit starting checkpoint path (defaults to R47-0003)")
    ap.add_argument("--expected-checkpoint-sha", default=None, help="Expected SHA256 of starting checkpoint")
    ap.add_argument("--expected-audit-sha256", default=None, help="Trusted SHA256 of independent_audit_manifest.json")
    ap.add_argument("--expected-audit-sums-sha256", default=None, help="Trusted SHA256 of audit_dir/SHA256SUMS.txt")
    ap.add_argument("--experiment-id", default="R47-C-4", help="Unique experiment/stage identifier")
    ap.add_argument("--candidate-name", default="r47_ppo_update_0004_candidate.pt", help="Unique output candidate checkpoint filename")
    ap.add_argument("--update-index", type=int, default=4, help="Update index recorded in checkpoint metadata")
    ap.add_argument("--smoke-base-seed", type=int, default=4819001, help="Base seed for post-update 8-game natural smoke test")
    ap.add_argument("--train-seed", type=int, default=481501, help="Seed for PPO minibatch shuffling")
    ap.add_argument("--min-episodes", type=int, default=64)
    ap.add_argument("--no-repo-report", action="store_true", help="Do not write into repo reports/ directory")
    ap.add_argument("--preflight-only", action="store_true", help="Run all admission & rollback pre-checks with ZERO real parameter updates")
    ap.add_argument("--model-choose", action="store_true", help="Model owns verified single choices only")
    ap.add_argument("--model-yesno", action="store_true", help="Opt in to model-owned binary prompts")
    ap.add_argument("--actor-gae-lambda", type=float, choices=(0.95, 0.97), default=0.95)
    ap.add_argument("--actor-mc-advantage", action="store_true")
    ap.add_argument("--placement-mode", type=int, choices=(0, 1, 2), default=0)
    ap.add_argument("--isolate-mirror-main", action="store_true")
    ap.add_argument("--early-main-coef", type=float, choices=(1.0, 1.5), default=1.0)
    ap.add_argument("--continue-dual-adam", action="store_true",
                    help="Restore named dual Adam and scheduler states from the pinned preceding cycle")
    ap.add_argument("--freeze-candidate-encoder", action="store_true")
    ap.add_argument("--category-mix-eps", type=float, choices=(0.0, 0.05), default=0.0)
    args = ap.parse_args()
    eps = args.category_mix_eps
    if eps and not (args.checkpoint and args.expected_checkpoint_sha):
        ap.error("Exploration requires a pinned checkpoint")

    t0 = time.perf_counter()
    torch.set_num_threads(1)

    deck_names = cdi.parse_deck_pair(args.decks)
    stage_slug = args.experiment_id.lower().replace(" ", "_")
    snap_name = f"{stage_slug}_pre_update_snapshot.pt"
    game_root = Path(args.game_root).resolve()
    temp_root = Path(args.temp_root).resolve()
    data_dir = Path(args.data_dir).resolve()
    audit_dir = Path(args.audit_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    assert_clean_update_out_dir(
        out_dir, candidate_name=args.candidate_name, snapshot_name=snap_name, preflight_only=args.preflight_only,
    )
    if not args.preflight_only and not args.no_repo_report:
        repo_rep_p = REPO_ROOT / "reports" / "native-parity-issue30" / f"{stage_slug}-ppo-update-report.md"
        if repo_rep_p.exists():
            raise FileExistsError(f"Refusing to overwrite existing historical repo report: {repo_rep_p}")
    for sub in ("checkpoints", "reports"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    prov = git_provenance()

    # Pre-check 1: Verify ALL 9 historical checkpoints BEFORE update + resolve trusted independent audit hash
    ckpt_before = c4c.verify_all_9_checkpoints(temp_root)
    assert ckpt_before["all_9_match"], "Pre-update 9-checkpoint check FAILED!"
    audit_man_p, expected_audit_man_sha, independent_audit_sums_sha = resolve_expected_audit_manifest_sha256(
        audit_dir,
        expected_audit_sha256=args.expected_audit_sha256,
        expected_audit_sums_sha256=args.expected_audit_sums_sha256,
    )
    independent_audit_sha = independent_audit_sums_sha or expected_audit_man_sha

    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, game_root, deck_names)
    deck_sig = arena.effect_fingerprint(db, decks)

    using_default_c3 = args.checkpoint is None
    c3_ckpt_path = (
        (temp_root / "r47" / "R47-C-3" / "checkpoints" / "r47_ppo_update_0003_candidate.pt")
        if using_default_c3
        else Path(args.checkpoint).resolve()
    )
    if using_default_c3:
        model, c3_sha, fp_before, pver_before = c4c.verify_r47_0003_identity(
            c3_ckpt_path, deck_sig, mix_eps=eps,
        )
    else:
        model, c3_sha, fp_before, pver_before = c4c.verify_checkpoint_identity(
            c3_ckpt_path, deck_sig, expected_sha=args.expected_checkpoint_sha, mix_eps=eps,
        )
    parent_prov = extract_parent_checkpoint_provenance(c3_ckpt_path, deck_sig)
    sd_before = deepcopy(model.state_dict())

    # Pre-check 2 & 3: Bind rollout manifest strictly to independent audit manifest & verify all episodes on disk
    data_man_p = data_dir / "manifest.json"
    binding = gate.validate_ppo_admission_binding(
        manifest_path=data_man_p, model_yesno=args.model_yesno, model_choose=args.model_choose,
        audit_manifest_path=audit_man_p,
        expected_audit_sha256=expected_audit_man_sha,
        expected_gate_version=gate.LAYERED_V2_VERSION,
        expected_audit_fingerprint=gate.admission_fingerprint(),
        expected_policy_version=pver_before,
        expected_checkpoint_sha256=c3_sha,
    )
    data_man = binding["manifest"]
    audit_man = binding["audit_manifest"]
    if data_man.get("history_sha") != audit_man.get("history_sha"):
        raise ValueError("historical opponent audit mismatch")
    data_man_sha = binding["manifest_sha256"]
    assert data_man["historical_seed_overlap"] == 0
    assert data_man["policy_version"] == pver_before
    if "deck_pool" in data_man:
        assert list(data_man["deck_pool"]) == deck_names
    if "deck_signature" in data_man:
        assert data_man["deck_signature"] == deck_sig
    if "deck_pool" in audit_man:
        assert list(audit_man["deck_pool"]) == deck_names
    if "deck_signature" in audit_man:
        assert audit_man["deck_signature"] == deck_sig
    for source in (data_man, audit_man):
        if source.get("category_mix_eps") != eps:
            raise ValueError("Rollout/audit exploration mismatch")
    assert len(data_man["episodes"]) == int(data_man["total_episodes"]) == int(audit_man["episodes"])
    assert len(data_man["episodes"]) >= args.min_episodes, (
        f"Episode count {len(data_man['episodes'])} < min_episodes {args.min_episodes}"
    )

    trajectories: list[rlc.RLTrajectory] = []
    seen_eids, seen_seeds, seen_ds_paths, seen_ds_shas = set(), set(), set(), set()
    for entry in data_man["episodes"]:
        assert entry["admitted"] and entry["replay_success"] and entry["rl_ok"]
        eid = entry["episode_id"]
        seed = int(entry["seed"])
        seat = int(entry["seat"])
        assert eid not in seen_eids and seed not in seen_seeds
        seen_eids.add(eid)
        seen_seeds.add(seed)
        dp = (data_dir / entry["dataset_path"]).resolve()
        dp_key = str(dp).lower()
        assert dp_key not in seen_ds_paths, f"Duplicate dataset_path: {dp}"
        seen_ds_paths.add(dp_key)
        ds_sha = sha256_file(dp)
        assert ds_sha == entry["dataset_sha256"] and ds_sha not in seen_ds_shas
        seen_ds_shas.add(ds_sha)
        obj = json.loads(dp.read_text(encoding="utf-8"))
        em = obj["meta"]
        assert em["episode_id"] == eid and int(em["seed"]) == seed and int(em["seat"]) == seat
        assert em["model_sha256"] == c3_sha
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
    assert len(trajectories) == int(data_man["total_episodes"]) == int(audit_man["episodes"])
    assert len(all_transitions) == int(data_man["total_transitions"]) == int(audit_man["transitions"]) > 0
    assert gate.trajectories_digest(trajectories) == audit_man["trajectories_digest"]

    # Pre-check 4 & 5: Freeze config, Scheme B dual optimizers & schedulers
    frozen_cfg = build_frozen_c4_config(
        len(all_transitions),
        seed=args.train_seed,
        stage=args.experiment_id,
        update_cycle=args.update_index,
        source_label=c3_ckpt_path.stem,
        category_mix_eps=eps,
    )
    if args.placement_mode != getattr(model, "placement_mode", 0):
        raise ValueError("placement mode mismatch")
    frozen_cfg["placement_mode"] = args.placement_mode
    frozen_cfg["model_choose"] = args.model_choose
    frozen_cfg["actor_gae_lambda"] = args.actor_gae_lambda
    frozen_cfg["actor_mc_advantage"] = args.actor_mc_advantage
    frozen_cfg["isolate_mirror_main"] = args.isolate_mirror_main
    frozen_cfg["early_main_coef"] = args.early_main_coef
    frozen_cfg["model_yesno"] = args.model_yesno
    if args.continue_dual_adam:
        if not args.expected_checkpoint_sha or args.update_index != parent_prov["parent_update_index"] + 1:
            raise ValueError("continuous PPO requires a pinned consecutive parent")
        frozen_cfg["optimizer_init_scheme"] = "resume_dual_adam_and_step_lr"
    assert frozen_cfg["ppo_epochs"] == 2
    assert frozen_cfg["expected_total_minibatches"] == frozen_cfg["expected_minibatches_per_epoch"] * 2
    assert frozen_cfg["max_updates"] >= frozen_cfg["expected_total_minibatches"]
    assert frozen_cfg["actor_param_delta_limit"] == 0.50 and frozen_cfg["critic_param_delta_limit"] == 0.50
    cfg_p = out_dir / "update-config.json"
    cfg_p.write_text(json.dumps(frozen_cfg, indent=2), encoding="utf-8")
    cfg_sha = sha256_file(cfg_p)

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
    expected_actor = 32662 + 192 * model.candidate_residual_version
    expected_actor += arena.ATTACK_RISK_PARAMS * model.attack_risk_version
    if model.yesno_mode == "learned_v1":
        expected_actor += yn.PARAMS
    assert opt_isolation["actor_param_count"] == expected_actor and opt_isolation["critic_param_count"] == 18081
    assert all(torch.equal(model.state_dict()[k], sd_before[k]) for k in sd_before)

    actor_sched = torch.optim.lr_scheduler.StepLR(actor_opt, step_size=1, gamma=1.0)
    critic_sched = torch.optim.lr_scheduler.StepLR(critic_opt, step_size=1, gamma=1.0)

    named = {id(param): name for name, param in model.named_parameters()}
    pairs = (("actor", actor_opt, actor_sched), ("critic", critic_opt, critic_sched))
    param_names = {role: [[named[id(p)] for p in g["params"]] for g in opt.param_groups]
                   for role, opt, sched in pairs}
    if args.continue_dual_adam:
        parent = arena.load_checkpoint(c3_ckpt_path, deck_signature=deck_sig)
        if sha256_file(c3_ckpt_path) != c3_sha or parent.get("optimizer_parameter_names") != param_names:
            raise ValueError("continuous PPO parent or parameter order mismatch")
        for role, opt, sched in pairs:
            restore_cycle_state(opt, sched, parent, role)

    # Pre-check 6, 7, 8: Step-0 Dry-Run, Isolated Clone Rollback Verification, Atomic Pre-Update Snapshot
    dry_run_res = run_step0_dry_run(model, all_transitions, frozen_cfg)
    rollback_precheck = verify_isolated_rollback_on_clone(model, trajectories, frozen_cfg)

    snap_path = out_dir / snap_name
    snap_sha = ppo.save_pre_update_snapshot(
        snap_path,
        model=model, actor_optimizer=actor_opt, critic_optimizer=critic_opt,
        actor_scheduler=actor_sched, critic_scheduler=critic_sched,
        training_config={**frozen_cfg, "config_sha256": cfg_sha},
        rollout_manifest={"path": str(data_man_p), "sha256": data_man_sha, "episodes": len(trajectories), "transitions": len(all_transitions)},
        git_sha=prov["runner_git_sha"],
        formal_model_sha256=c3_sha,
        actor_checkpoint_sha256=c3_sha,
    )
    vclone = deepcopy(model)
    ao_v, co_v = ppo.build_dual_optimizers(vclone, actor_lr=7.5e-5, critic_lr=7.5e-5)
    as_v = torch.optim.lr_scheduler.StepLR(ao_v, step_size=1, gamma=1.0)
    cs_v = torch.optim.lr_scheduler.StepLR(co_v, step_size=1, gamma=1.0)
    ppo.restore_pre_update_snapshot(
        snap_path, model=vclone, actor_optimizer=ao_v, critic_optimizer=co_v,
        actor_scheduler=as_v, critic_scheduler=cs_v,
    )
    snap_exact = all(torch.equal(vclone.state_dict()[k], sd_before[k]) for k in sd_before)
    assert snap_exact
    if args.continue_dual_adam:
        for role, opt, sched in (("actor", ao_v, as_v), ("critic", co_v, cs_v)):
            _assert_optimizer_state_equal(opt.state_dict(), parent[role + "_optimizer_state_dict"], role)
            assert sched.state_dict() == parent[role + "_scheduler_state_dict"]

    # Pre-update evaluation across all 52,896 transitions (including category/rare-action probabilities)
    eval_before = c1u.evaluate_actor_and_critic_on_transitions(model, all_transitions, category_mix_eps=eps)
    cats_before = evaluate_category_probs(model, all_transitions, mix_eps=eps)

    # Execute R47-C-4 Controlled PPO Update (max 2 epochs, strict 0.50 delta gates, eps=0.0)
    whitelist = None
    if args.freeze_candidate_encoder:
        names = tuple(name for name, _ in model.named_parameters())
        whitelist = tuple(n for n in names if not n.startswith(("action_encoder.", "card_embedding.")))
        if len(whitelist) == len(names) or not any(n.startswith("action_encoder.") for n in names):
            raise RuntimeError("no candidate encoder parameters to freeze")
    ppo_cfg = ppo.PPOConfig(
        param_whitelist=whitelist,
        actor_mc_advantage=args.actor_mc_advantage,
        actor_gae_lambda=args.actor_gae_lambda,
        isolate_mirror_main=args.isolate_mirror_main,
        early_main_coef=args.early_main_coef,
        placement_mode=args.placement_mode,
        model_choose=args.model_choose,
        model_yesno=args.model_yesno,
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
        min_episodes=args.min_episodes,
        normalize_advantages=frozen_cfg["normalize_advantages"],
        seed=frozen_cfg["seed"],
    )
    updater = ppo.PPOUpdater(model, ppo_cfg)

    if args.preflight_only:
        val_diag = updater.validate_update_inputs(
            trajectories,
            rollout_manifest_path=data_man_p,
            audit_manifest_path=audit_man_p,
            expected_audit_sha256=expected_audit_man_sha,
            expected_audit_fingerprint=gate.admission_fingerprint(),
            expected_checkpoint_sha=c3_sha,
            require_admission_binding=True,
        )
        assert all(torch.equal(model.state_dict()[k], sd_before[k]) for k in sd_before)
        assert updater.total_updates_executed == 0
        ckpt_after_pre = c4c.verify_all_9_checkpoints(temp_root)
        assert ckpt_after_pre["all_9_match"]
        preflight_doc = {
            "stage": "R47-C-4-Preflight-Only",
            "status": "PASS",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "episodes": len(trajectories),
            "transitions": len(all_transitions),
            "deck_pool": list(deck_names),
            "deck_signature": deck_sig,
            "checkpoint_path": str(c3_ckpt_path),
            "checkpoint_sha256": c3_sha,
            "policy_version": pver_before,
            "data_manifest_sha256": data_man_sha,
            "independent_audit_manifest_sha256": expected_audit_man_sha,
            "trajectories_digest": audit_man["trajectories_digest"],
            "audit_fingerprint": gate.admission_fingerprint(),
            "gate_version": gate.LAYERED_V2_VERSION,
            "validation_diag": val_diag,
            "dry_run_step0": dry_run_res,
            "rollback_precheck": rollback_precheck,
            "real_weights_unchanged": True,
            "real_updates_executed": 0,
            "all_9_prior_checkpoints_unchanged": True,
            "provenance": prov,
        }
        (out_dir / "preflight-summary.json").write_text(json.dumps(preflight_doc, indent=2), encoding="utf-8")
        print(json.dumps(preflight_doc, indent=2))
        return

    try:
        update_res = updater.update(
            trajectories,
            actor_optimizer=actor_opt,
            critic_optimizer=critic_opt,
            actor_scheduler=actor_sched,
            critic_scheduler=critic_sched,
            expected_checkpoint_sha=c3_sha,
            actual_checkpoint_sha=c3_sha,
            rollout_manifest_path=data_man_p,
            audit_manifest_path=audit_man_p,
            expected_audit_sha256=expected_audit_man_sha,
            expected_audit_fingerprint=gate.admission_fingerprint(),
            require_admission_binding=True,
        )
    except BaseException as exc:
        rb_exact = all(torch.equal(model.state_dict()[k], sd_before[k]) for k in sd_before)
        (out_dir / "summary.json").write_text(
            json.dumps({
                "stage": "R47-C-4", "status": "ROLLED_BACK", "rolled_back": True,
                "rollback_exact_equal": rb_exact, "error": f"{type(exc).__name__}: {exc}",
                "provenance": prov,
            }, indent=2),
            encoding="utf-8",
        )
        print(f"ROLLED_BACK (exact={rb_exact}): {exc}", flush=True)
        return

    step_logs = update_res["step_logs"]
    epochs_executed = sorted(set(x["epoch"] for x in step_logs))
    per_epoch = []
    for ep_num in epochs_executed:
        el = [x for x in step_logs if x["epoch"] == ep_num]
        per_epoch.append({
            "epoch": ep_num,
            "minibatches": len(el),
            "actor_loss_mean": round(float(np.mean([x["actor_loss"] for x in el])), 6),
            "critic_loss_mean": round(float(np.mean([x["critic_loss"] for x in el])), 6),
            "approx_kl_mean": round(float(np.mean([x["approx_kl"] for x in el])), 6),
            "approx_kl_max": max(x["approx_kl"] for x in el),
            "clip_fraction_mean": round(float(np.mean([x["clip_fraction"] for x in el])), 6),
            "clip_fraction_max": max(x["clip_fraction"] for x in el),
            "policy_entropy_mean": round(float(np.mean([x["policy_entropy"] for x in el])), 6),
            "explained_variance_mean": round(float(np.mean([x["explained_variance"] for x in el])), 6),
            "actor_grad_norm_mean": round(float(np.mean([x["actor_grad_norm"] for x in el])), 6),
            "critic_grad_norm_mean": round(float(np.mean([x["critic_grad_norm"] for x in el])), 6),
            "actor_param_delta_end": el[-1]["actor_param_delta"],
            "critic_param_delta_end": el[-1]["critic_param_delta"],
        })

    epoch_summary = {
        "epochs_executed": len(epochs_executed),
        "epoch_numbers": epochs_executed,
        "minibatches_executed": len(step_logs),
        "early_stopped_kl": update_res["early_stopped_kl"],
        "actor_loss_mean": round(float(np.mean([x["actor_loss"] for x in step_logs])), 6),
        "critic_loss_mean": round(float(np.mean([x["critic_loss"] for x in step_logs])), 6),
        "policy_entropy_first": step_logs[0]["policy_entropy"],
        "policy_entropy_last": step_logs[-1]["policy_entropy"],
        "approx_kl_first": step_logs[0]["approx_kl"],
        "approx_kl_mean": round(float(np.mean([x["approx_kl"] for x in step_logs])), 6),
        "approx_kl_max": max(x["approx_kl"] for x in step_logs),
        "approx_kl_last": step_logs[-1]["approx_kl"],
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
        "per_epoch": per_epoch,
    }
    log_path = out_dir / "update-log.json"
    log_path.write_text(json.dumps({"epoch_summary": epoch_summary, "step_logs": step_logs}, indent=2), encoding="utf-8")
    log_sha = sha256_file(log_path)

    # Post-update Actor & Critic deltas + rare-action probability monitoring
    fp_after = r47b.module_fingerprints(model)
    eval_after = c1u.evaluate_actor_and_critic_on_transitions(model, all_transitions, category_mix_eps=eps)
    cats_after = evaluate_category_probs(model, all_transitions, mix_eps=eps)

    cat_delta_mon = {}
    for k in sorted(cats_before.keys()):
        pb = cats_before[k]["mean_prob"]
        pa = cats_after[k]["mean_prob"]
        cat_delta_mon[k] = {
            "legal_opportunities": cats_before[k]["legal_opportunities"],
            "mean_prob_before": pb,
            "mean_prob_after": pa,
            "abs_delta": round(pa - pb, 6),
        }
    (out_dir / "rare-action-monitoring.json").write_text(json.dumps(cat_delta_mon, indent=2), encoding="utf-8")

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
    emb_delta_doc = compute_per_deck_embedding_delta(model, sd_before, decks, deck_names)
    (out_dir / "embedding-delta.json").write_text(json.dumps(emb_delta_doc, indent=2), encoding="utf-8")

    # Atomically save candidate checkpoint & strict=True reload + forward contract + 8-game smoke test
    all_finite_params = all(torch.isfinite(p).all().item() for p in model.parameters())
    assert all_finite_params
    new_w_sha = gate.weights(model)
    new_pver = rlc.policy_version_tag(model.policy_arch_version, new_w_sha, eps)
    assert new_pver != pver_before

    d0, d1 = deck_names
    parent_git_sha = parent_prov["parent_git_sha"]
    data_collection_git_sha = str((data_man.get("provenance") or {}).get("runner_git_sha") or "")
    cand_path = (out_dir / "checkpoints" / args.candidate_name).resolve()
    if cand_path == c3_ckpt_path.resolve() or cand_path.exists():
        raise FileExistsError(f"Refusing to overwrite starting or existing checkpoint: {cand_path}")
    protected_paths = {Path(v["path"]).resolve() for v in ckpt_before["checkpoints"].values()}
    if cand_path in protected_paths:
        raise FileExistsError(f"Refusing to overwrite protected historical checkpoint: {cand_path}")

    formal_meta = {
        "model_version": Path(args.candidate_name).stem,
        "architecture_version": model.policy_arch_version,
        "freeze_candidate_encoder": args.freeze_candidate_encoder,
        "actor_mc_advantage": args.actor_mc_advantage,
        "actor_gae_lambda": args.actor_gae_lambda,
        "isolate_mirror_main": args.isolate_mirror_main,
        "early_main_coef": args.early_main_coef,
        "model_choose": args.model_choose,
        "model_yesno": args.model_yesno,
        "actor_checkpoint_sha256": c3_sha,
        "critic_checkpoint_sha256": c3_sha,
        "independent_critic_encoder": True,
        "model_role": "actor_critic_ppo_candidate",
        "policy_version": new_pver,
        "actor_parameter_fingerprint": fp_after["actor_exclusive_sha256"] + ":" + fp_after["shared_encoder_sha256"],
        "behavior_policy_type": "hierarchical_category_mix" if eps else "hierarchical_pure_policy_eps0",
        "category_mix_eps": eps,
        "policy_config": frozen_cfg,
        "rollout_manifest_sha256": data_man_sha,
        "episode_count": len(trajectories),
        "transition_count": len(all_transitions),
        "deck_pool": list(deck_names),
        "deck_signature": deck_sig,
        "opponent_pool": ["selfplay", "heuristic"] + (
            ["history:" + data_man["history_sha"]] if data_man.get("history_sha") else []),
        "training_data_split": f"{data_man.get('stage', args.experiment_id)}-{d0}-{d1}-on-policy-{len(trajectories)}-eps{eps:g}",
        "rollout_source": str(data_man_p),
        "parent_checkpoint_sha256": c3_sha,
        "parent_git_sha": parent_git_sha,
        "parent_git_sha_source": parent_prov["parent_git_sha_source"],
        "parent_model_version": parent_prov["parent_model_version"],
        "parent_update_index": parent_prov["parent_update_index"],
        "parent_origin_checkpoint_sha256": parent_prov["parent_origin_checkpoint_sha256"],
        "data_collection_git_sha": data_collection_git_sha,
        "training_git_sha": prov["runner_git_sha"],
        "training_git_dirty": prov["git_dirty"],
        "runner_script_sha256": prov["runner_script_sha256"],
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "optimizer_configuration": {
            "scheme": "resume_dual_adam_and_step_lr" if args.continue_dual_adam else "Scheme_B_reinit_dual_adam",
            "actor_lr": 7.5e-5, "critic_lr": 7.5e-5,
            "actor_max_grad_norm": 0.5, "critic_max_grad_norm": 0.5,
        },
        "scheduler_configuration": frozen_cfg["scheduler"],
        "update_index": args.update_index,
        "parent_policy_version": pver_before,
        "independent_audit_sha256": independent_audit_sha,
        "trajectories_digest": audit_man["trajectories_digest"],
        "ppo_config_sha256": cfg_sha,
        "critic_parameter_fingerprint": fp_after["critic_encoder_sha256"] + ":" + fp_after["critic_params_sha256"],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_result_summary": epoch_summary,
    }
    payload = ppo.build_ppo_checkpoint_payload(
        model, deck_signature=deck_sig, deck_pool=list(deck_names), save_metadata=formal_meta, formal_save=True,
    )
    payload["is_production_checkpoint"] = False
    payload["update_log_sha256"] = log_sha
    payload["pre_update_snapshot_sha256"] = snap_sha
    payload["actor_optimizer_state_dict"] = deepcopy(actor_opt.state_dict())
    payload["optimizer_parameter_names"] = param_names
    payload["critic_optimizer_state_dict"] = deepcopy(critic_opt.state_dict())
    payload["actor_scheduler_state_dict"] = deepcopy(actor_sched.state_dict())
    payload["critic_scheduler_state_dict"] = deepcopy(critic_sched.state_dict())
    payload["module_fingerprints"] = fp_after
    payload["embedding_delta"] = emb_delta_doc
    ppo.atomic_save_checkpoint(payload, cand_path)
    cand_sha = sha256_file(cand_path)

    # Strict reload + forward contract + 8-game natural smoke test
    reloaded_model, _ = c2e.strict_load_model(cand_path, deck_sig)
    reload_exact = all(torch.equal(reloaded_model.state_dict()[k], model.state_dict()[k]) for k in model.state_dict())
    assert reload_exact
    fwd_check = c2u.verify_reloaded_forward_contract(reloaded_model, all_transitions[:64], category_mix_eps=eps)
    assert fwd_check["all_finite"] and fwd_check["max_illegal_prob"] == 0.0 and fwd_check["max_prob_sum_err"] <= 1e-5

    smoke_res = run_8game_natural_smoke_test(
        reloaded_model, cand_sha, db, decks, deck_names=deck_names, mix_eps=eps, base_seed=args.smoke_base_seed, model_yesno=args.model_yesno, model_choose=args.model_choose,
    )
    (out_dir / "smoke-test-8games.json").write_text(json.dumps(smoke_res, indent=2), encoding="utf-8")

    # Verify ALL 9 historical checkpoints + source starting checkpoint AFTER update
    ckpt_after = c4c.verify_all_9_checkpoints(temp_root)
    assert ckpt_after["all_9_match"], "Post-update 9-checkpoint check FAILED!"
    assert sha256_file(c3_ckpt_path) == c3_sha, "Starting checkpoint SHA256 changed during update!"

    now_utc = datetime.now(timezone.utc).isoformat()
    elapsed_sec = round(time.perf_counter() - t0, 2)

    summary = {
        "stage": args.experiment_id,
        "status": "PASS",
        "completed_at_utc": now_utc,
        "elapsed_sec": elapsed_sec,
        "deck_pool": list(deck_names),
        "deck_signature": deck_sig,
        "starting_checkpoint_path": str(c3_ckpt_path),
        "starting_checkpoint_sha256": c3_sha,
        "parent_provenance": parent_prov,
        "data_collection_git_sha": data_collection_git_sha,
        "episodes": len(trajectories),
        "transitions": len(all_transitions),
        "provenance": prov,
        "rolled_back": False,
        "early_stopped_kl": update_res["early_stopped_kl"],
        "ppo_epochs_executed": len(epochs_executed),
        "actor_optimizer_steps": update_res["updates_executed"],
        "critic_optimizer_steps": update_res["updates_executed"],
        "optimizer_init_scheme": frozen_cfg["optimizer_init_scheme"],
        "opt_isolation": opt_isolation,
        "dry_run_step0": dry_run_res,
        "rollback_precheck": rollback_precheck,
        "config_sha256": cfg_sha,
        "data_manifest_sha256": data_man_sha,
        "independent_audit_sha256": independent_audit_sha,
        "trajectories_digest": audit_man["trajectories_digest"],
        "pre_update_snapshot": {"path": str(snap_path), "sha256": snap_sha, "reload_exact_equal": snap_exact},
        "candidate_checkpoint": {
            "path": str(cand_path),
            "sha256": cand_sha,
            "size_bytes": cand_path.stat().st_size,
            "policy_version": new_pver,
            "policy_version_changed_from_parent": True,
            "strict_reload_missing": [],
            "strict_reload_unexpected": [],
            "reload_exact_equal": reload_exact,
            "all_params_finite": all_finite_params,
            "forward_contract_check": fwd_check,
            "is_production_checkpoint": False,
        },
        "smoke_test_8games": {"passed": smoke_res["passed"], "games_count": smoke_res["games_count"], "base_seed": args.smoke_base_seed},
        "epoch_summary": epoch_summary,
        "actor_delta_overview": {k: v for k, v in actor_delta_doc.items() if k != "per_tensor"},
        "critic_delta_overview": {k: v for k, v in critic_delta_doc.items() if k != "per_tensor"},
        "embedding_delta": emb_delta_doc,
        "all_9_prior_checkpoints_unchanged": True,
        "starting_checkpoint_unchanged": True,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write all required Markdown reports
    (out_dir / "optimizer-audit.md").write_text(
        f"# WS-AI R47-C-4 Optimizer & Scheduler Audit\n\n"
        f"- **Scheme**: `{frozen_cfg['optimizer_init_scheme']}`\n"
        f"- **Actor Optimizer**: `32,662` params (`lr=7.5e-5`), steps = `{update_res['updates_executed']}`, L2 delta = `{actor_delta_doc['total_l2_delta']:.6f}` (`<= 0.50`)\n"
        f"- **Critic Optimizer**: `18,081` params (`lr=7.5e-5`), steps = `{update_res['updates_executed']}`, L2 delta = `{critic_delta_doc['total_l2_delta']:.6f}` (`<= 0.50`)\n"
        f"- **Overlap / Uncovered**: `0 / 0`\n"
        f"- **Dual Schedulers**: `StepLR(step_size=1, gamma=1.0)`, `last_epoch = {actor_sched.last_epoch}`\n",
        encoding="utf-8",
    )
    cat_mon_rows = "\n".join(
        f"| `{k}` | `{v['legal_opportunities']}` | `{v['mean_prob_before']:.6f}` | `{v['mean_prob_after']:.6f}` | `{v['abs_delta']:+.6f}` |"
        for k, v in cat_delta_mon.items()
    )
    (out_dir / "kl-and-entropy-report.md").write_text(
        f"# WS-AI R47-C-4 KL、熵变化与稀有动作概率监控报告\n\n"
        f"- **Approx KL (first / mean / max / last)**: `{epoch_summary['approx_kl_first']:.6f}` / `{epoch_summary['approx_kl_mean']:.6f}` / `{epoch_summary['approx_kl_max']:.6f}` / `{epoch_summary['approx_kl_last']:.6f}` (limit `<= 0.015`)\n"
        f"- **KL Early Stop Triggered**: `{update_res['early_stopped_kl']}`\n"
        f"- **Policy Entropy (before -> after)**: `{actor_delta_doc['policy_entropy_before']:.6f}` -> `{actor_delta_doc['policy_entropy_after']:.6f}`\n"
        f"- **Category Entropy (before -> after)**: `{actor_delta_doc['category_entropy_before']:.6f}` -> `{actor_delta_doc['category_entropy_after']:.6f}`\n\n"
        f"> **注意**：低频稀有动作（`main_play_event` 19 次、`main_use_act` 19 次、`main_move` 64 次）的概率微小变动不得解释为竞技能力提升。\n\n"
        f"| 类别 | 合法机会 | 更新前均值概率 | 更新后均值概率 | 变化 |\n|---|---:|---:|---:|---:|\n{cat_mon_rows}\n",
        encoding="utf-8",
    )
    (out_dir / "critic-generalization-report.md").write_text(
        f"# WS-AI R47-C-4 Critic 指标变化报告\n\n"
        f"- **Value MSE vs GAE Return (before -> after)**: `{critic_delta_doc['value_mse_vs_gae_return_before']:.6f}` -> `{critic_delta_doc['value_mse_vs_gae_return_after']:.6f}`\n"
        f"- **Explained Variance (before -> after)**: `{critic_delta_doc['explained_variance_before']:.6f}` -> `{critic_delta_doc['explained_variance_after']:.6f}`\n"
        f"- **Critic L2 Delta**: `{critic_delta_doc['total_l2_delta']:.6f}` (limit `<= 0.50`)\n"
        f"- **Value Pred Mean / Max Abs Change**: `{critic_delta_doc['value_pred_mean_abs_change']:.6f}` / `{critic_delta_doc['value_pred_max_abs_change']:.6f}`\n",
        encoding="utf-8",
    )
    (out_dir / "rollback-audit.md").write_text(
        f"# WS-AI R47-C-4 Rollback & Transaction Safety Audit\n\n"
        f"- **Pre-Update Snapshot**: `{snap_path}` (`SHA256: {snap_sha}`, `reload_exact_equal=True`)\n"
        f"- **Step-0 Dry-Run**: `{dry_run_res}`\n"
        f"- **Isolated Clone Rollback Precheck**: `{rollback_precheck}`\n"
        f"- **Runtime Rollback**: `False` (all gates passed across `{len(step_logs)}` steps)\n",
        encoding="utf-8",
    )
    ckpt_rows = "\n".join(
        f"| `{k}` | `{v['size_bytes']}` | `{v['actual_sha256']}` | {'PASS' if v['match'] else 'FAIL'} |"
        for k, v in ckpt_after["checkpoints"].items()
    )
    (out_dir / "checkpoint-protection-report.md").write_text(
        f"# WS-AI R47-C-4 历史 Checkpoint SHA256 保护报告\n\n"
        f"- **All 9 Historical Checkpoints Unchanged (Before & After)**: `True`\n\n"
        f"| Checkpoint | Size (bytes) | SHA256 | Status |\n|---|---:|---|---|\n{ckpt_rows}\n",
        encoding="utf-8",
    )
    (out_dir / "checkpoint-audit.md").write_text(
        f"# WS-AI R47-C-4 Candidate Checkpoint Audit\n\n"
        f"- **Path**: `{cand_path}` (`{cand_path.stat().st_size}` bytes)\n"
        f"- **SHA256**: `{cand_sha}`\n"
        f"- **Policy Version**: `{new_pver}`\n"
        f"- **Strict Reload**: `missing=0`, `unexpected=0`, `reload_exact_equal=True`, `all_params_finite=True`\n"
        f"- **Forward Contract (64 probes, eps={eps})**: `{fwd_check}`\n"
        f"- **8-Game Natural Smoke Test (seeds {args.smoke_base_seed}..{args.smoke_base_seed + 7}, eps={eps})**: `8/8 PASS`\n"
        f"- **Production Flag**: `is_production_checkpoint = False`\n",
        encoding="utf-8",
    )

    ep_rows = "\n".join(
        f"| Epoch `{e['epoch']}` | `{e['minibatches']}` | `{e['actor_loss_mean']:.6f}` | `{e['critic_loss_mean']:.6f}` | `{e['approx_kl_mean']:.6f}` / `{e['approx_kl_max']:.6f}` | `{e['clip_fraction_mean']:.6f}` | `{e['actor_param_delta_end']:.6f}` | `{e['critic_param_delta_end']:.6f}` |"
        for e in per_epoch
    )
    rep_md = (
        f"# WS-AI {args.experiment_id} Controlled PPO Update Report (`eps={eps}`)\n\n"
        f"- **Completed At (UTC)**: `{now_utc}` | **Elapsed**: `{elapsed_sec} s` | **Status**: **PASS**\n"
        f"- **Provenance**: `{prov['runner_git_branch']}` @ `{prov['runner_git_sha']}` (`git_dirty={prov['git_dirty']}`), script SHA256 `{prov['runner_script_sha256']}`\n"
        f"- **Candidate Checkpoint**: `{args.candidate_name}` (`SHA256: {cand_sha}`, policy version `{new_pver}`, `is_production_checkpoint=False`)\n\n"
        f"## Training Metrics (`{len(epochs_executed)}` Epochs / `{len(step_logs)}` Mini-batches, `bs=128`, `eps={eps}`, `ent_coef=0.01`)\n\n"
        f"| Metric | Value | Gate |\n|---|---:|---|\n"
        f"| Epochs / Steps / KL Early-Stop | `{len(epochs_executed)}` / `{len(step_logs)}` / `{update_res['early_stopped_kl']}` | `<= 2` / `<= 900` |\n"
        f"| Actor Loss / Critic Loss (mean) | `{epoch_summary['actor_loss_mean']:.6f}` / `{epoch_summary['critic_loss_mean']:.6f}` | `value <= 2.0` |\n"
        f"| Approx KL (mean / max / last) | `{epoch_summary['approx_kl_mean']:.6f}` / `{epoch_summary['approx_kl_max']:.6f}` / `{epoch_summary['approx_kl_last']:.6f}` | `<= 0.015` |\n"
        f"| Clip Fraction (mean / max) | `{epoch_summary['clip_fraction_mean']:.6f}` / `{epoch_summary['clip_fraction_max']:.6f}` | `<= 0.35` |\n"
        f"| Ratio Range (min / max) | `{epoch_summary['ratio_min_overall']:.6f}` / `{epoch_summary['ratio_max_overall']:.6f}` | `[0.50, 2.00]` |\n"
        f"| Actor / Critic Param L2 Delta | `{actor_delta_doc['total_l2_delta']:.6f}` / `{critic_delta_doc['total_l2_delta']:.6f}` | `<= 0.50` / `<= 0.50` |\n"
        f"| Policy Entropy (before -> after) | `{actor_delta_doc['policy_entropy_before']:.6f}` -> `{actor_delta_doc['policy_entropy_after']:.6f}` | no collapse |\n"
        f"| Category Entropy (before -> after) | `{actor_delta_doc['category_entropy_before']:.6f}` -> `{actor_delta_doc['category_entropy_after']:.6f}` | no collapse |\n"
        f"| Value MSE vs GAE Return (before -> after) | `{critic_delta_doc['value_mse_vs_gae_return_before']:.6f}` -> `{critic_delta_doc['value_mse_vs_gae_return_after']:.6f}` | improved |\n"
        f"| Explained Variance (before -> after) | `{critic_delta_doc['explained_variance_before']:.6f}` -> `{critic_delta_doc['explained_variance_after']:.6f}` | improved |\n"
        f"| 8-Game Natural Smoke Test (`eps={eps}`) | `8/8 PASS` | `8/8` |\n"
        f"| All 9 Historical Checkpoints Unchanged | `True` | `True` |\n\n"
        f"## Per-Epoch Breakdown\n\n"
        f"| Epoch | Steps | Actor Loss | Critic Loss | Approx KL (mean/max) | Clip Frac | Actor L2 Delta | Critic L2 Delta |\n"
        f"|---|---:|---:|---:|---:|---:|---:|---:|\n"
        f"{ep_rows}\n"
    )
    rep_rel = f"reports/{stage_slug}-ppo-update-report.md"
    (out_dir / rep_rel).write_text(rep_md, encoding="utf-8")
    if not args.no_repo_report:
        (REPO_ROOT / "reports" / "native-parity-issue30" / f"{stage_slug}-ppo-update-report.md").write_text(rep_md, encoding="utf-8")

    # Manifest, SHA256SUMS.txt, and audit zip
    tracked = [
        "optimizer-audit.md",
        "kl-and-entropy-report.md",
        "critic-generalization-report.md",
        "rollback-audit.md",
        "checkpoint-protection-report.md",
        "checkpoint-audit.md",
        "update-config.json",
        "update-log.json",
        "actor-delta.json",
        "critic-delta.json",
        "embedding-delta.json",
        "rare-action-monitoring.json",
        "smoke-test-8games.json",
        "summary.json",
        rep_rel,
        snap_name,
        f"checkpoints/{args.candidate_name}",
    ]
    files_meta = []
    sha_lines = []
    for rel_f in tracked:
        p = out_dir / rel_f
        h = sha256_file(p)
        files_meta.append({"path": rel_f, "sha256": h, "size_bytes": p.stat().st_size})
        sha_lines.append(f"{h}  {rel_f}")

    manifest = {
        "stage": args.experiment_id,
        "generated_at_utc": now_utc,
        "status": "PASS",
        "deck_pool": list(deck_names),
        "deck_signature": deck_sig,
        "provenance": prov,
        "starting_checkpoint_sha256": c3_sha,
        "candidate_checkpoint_sha256": cand_sha,
        "candidate_policy_version": new_pver,
        "data_manifest_sha256": data_man_sha,
        "independent_audit_sha256": independent_audit_sha,
        "trajectories_digest": audit_man["trajectories_digest"],
        "minibatches_logged": len(step_logs),
        "epochs_executed": len(epochs_executed),
        "files": files_meta,
    }
    man_p = out_dir / "manifest.json"
    man_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    sha_lines.append(f"{sha256_file(man_p)}  manifest.json")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    zip_p = out_dir / f"{args.experiment_id}-audit.zip"
    with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel_f in tracked + ["manifest.json", "SHA256SUMS.txt"]:
            zf.write(out_dir / rel_f, arcname=rel_f)
    with zipfile.ZipFile(zip_p, "r") as zf:
        assert zf.testzip() is None
        z_cnt = len(zf.namelist())

    print("\n=== WS-AI R47-C-4 FOURTH CONTROLLED PPO UPDATE SUMMARY ===")
    print(json.dumps({
        "status": "PASS",
        "elapsed_sec": elapsed_sec,
        "epochs_executed": len(epochs_executed),
        "minibatches_logged": len(step_logs),
        "early_stopped_kl": update_res["early_stopped_kl"],
        "actor_l2_delta": actor_delta_doc["total_l2_delta"],
        "critic_l2_delta": critic_delta_doc["total_l2_delta"],
        "approx_kl_mean": epoch_summary["approx_kl_mean"],
        "approx_kl_max": epoch_summary["approx_kl_max"],
        "clip_fraction_mean": epoch_summary["clip_fraction_mean"],
        "policy_entropy": [actor_delta_doc["policy_entropy_before"], actor_delta_doc["policy_entropy_after"]],
        "value_mse": [critic_delta_doc["value_mse_vs_gae_return_before"], critic_delta_doc["value_mse_vs_gae_return_after"]],
        "explained_variance": [critic_delta_doc["explained_variance_before"], critic_delta_doc["explained_variance_after"]],
        "candidate_sha256": cand_sha,
        "candidate_policy_version": new_pver,
        "smoke_test_8games_passed": smoke_res["passed"],
        "zip_sha256": sha256_file(zip_p),
        "zip_size_bytes": zip_p.stat().st_size,
        "zip_members": z_cnt,
        "all_9_prior_checkpoints_unchanged": True,
    }, indent=2))


if __name__ == "__main__":
    main()
