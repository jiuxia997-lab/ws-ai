"""R46: Isolated Critic Warm-up & PPO-Clip + GAE Updater with full safety gates and rollback.

NOTE: `arena.update()` remains permanently disabled (PermissionError).
This module provides verified, gated pipeline primitives tested on isolated synthetic models in R46.
Formal RL updates on real project checkpoints require explicit separate authorization.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import math
import os
from pathlib import Path
import random
import stat
import tempfile
from typing import Any

import numpy as np
import torch
import yesno_policy as yn
from torch import nn
import torch.nn.functional as F

import arena
import rl_contract as rlc
import training_gate as gate


class PPOUpdateGateError(ValueError):
    """Raised when any PPO safety gate fails (triggers automatic parameter rollback)."""


def atomic_save_checkpoint(payload: dict[str, Any], target_path: Path | str) -> None:
    """Atomically write a PyTorch checkpoint via same-directory temp file + fsync + os.replace.

    Closes the file handle before os.replace() for Windows compatibility, preserves
    existing target permissions where possible, and guarantees cleanup of the temp
    file on any BaseException without mutating an existing target or leaving a
    partial file when the target does not exist.
    """
    target = Path(target_path)
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)

    orig_mode: int | None = None
    try:
        orig_mode = stat.S_IMODE(os.stat(target).st_mode)
    except FileNotFoundError:
        orig_mode = None

    tmp_path: str | None = None
    tmp_file = None
    try:
        tmp_file = tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        )
        tmp_path = tmp_file.name
        torch.save(payload, tmp_file)
        tmp_file.flush()
        os.fsync(tmp_file.fileno())
        tmp_file.close()
        tmp_file = None

        if orig_mode is not None:
            try:
                os.chmod(tmp_path, orig_mode)
            except OSError:
                pass

        os.replace(tmp_path, str(target))
        tmp_path = None
    except BaseException:
        if tmp_file is not None:
            try:
                tmp_file.close()
            except BaseException:
                pass
        if tmp_path is not None:
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except OSError:
                pass
        raise


REQUIRED_FORMAL_CHECKPOINT_METADATA_FIELDS: tuple[str, ...] = (
    # Model identity
    "model_version",
    "architecture_version",
    "actor_checkpoint_sha256",
    "critic_checkpoint_sha256",
    "independent_critic_encoder",
    "model_role",
    # Policy identity
    "policy_version",
    "actor_parameter_fingerprint",
    "behavior_policy_type",
    "category_mix_eps",
    "policy_config",
    # Data identity
    "rollout_manifest_sha256",
    "episode_count",
    "transition_count",
    "deck_pool",
    "opponent_pool",
    "training_data_split",
    "rollout_source",
    # Training identity
    "parent_checkpoint_sha256",
    "parent_git_sha",
    "training_git_sha",
    "gamma",
    "gae_lambda",
    "optimizer_configuration",
    "scheduler_configuration",
    "update_index",
)


def validate_formal_checkpoint_metadata(meta: dict[str, Any] | None) -> dict[str, Any]:
    """Strictly validate all required formal PPO checkpoint provenance metadata (P1-1)."""
    if not isinstance(meta, dict):
        raise PPOUpdateGateError("formal checkpoint save requires non-empty save_metadata dict")
    missing = [k for k in REQUIRED_FORMAL_CHECKPOINT_METADATA_FIELDS if k not in meta or meta[k] is None]
    if missing:
        raise PPOUpdateGateError(f"formal checkpoint metadata missing required fields: {missing}")
    deck_pool = meta["deck_pool"]
    if not isinstance(deck_pool, (list, tuple)) or not deck_pool or any(
        not isinstance(x, str) or not x for x in deck_pool
    ):
        raise PPOUpdateGateError("formal checkpoint metadata requires non-empty list[str] deck_pool")
    if list(deck_pool) == ["synthetic"]:
        raise PPOUpdateGateError("formal checkpoint metadata forbids hardcoded ['synthetic'] deck_pool")
    opp_pool = meta["opponent_pool"]
    if not isinstance(opp_pool, (list, tuple)) or not opp_pool:
        raise PPOUpdateGateError("formal checkpoint metadata requires non-empty opponent_pool")
    if type(meta["independent_critic_encoder"]) is not bool:
        raise PPOUpdateGateError("independent_critic_encoder metadata must be bool")
    return dict(meta)


def build_ppo_checkpoint_payload(
    model: arena.ArenaNet,
    *,
    deck_signature: str,
    deck_pool: list[str] | None = None,
    save_metadata: dict[str, Any] | None = None,
    formal_save: bool = False,
) -> dict[str, Any]:
    """Construct PPO checkpoint payload with dynamic provenance (P1-1)."""
    if not deck_signature:
        raise PPOUpdateGateError("deck_signature required when saving checkpoint")
    indep_flag = bool(getattr(model, "independent_critic_encoder", False))
    validated_meta = None
    if formal_save or save_metadata is not None:
        validated_meta = validate_formal_checkpoint_metadata(save_metadata)
        if validated_meta["independent_critic_encoder"] != indep_flag:
            raise PPOUpdateGateError("save_metadata independent_critic_encoder does not match model")
        resolved_deck_pool = list(validated_meta["deck_pool"])
    else:
        resolved_deck_pool = list(deck_pool) if deck_pool else ["synthetic"]
    payload: dict[str, Any] = {
        "arena_version": arena.HIERARCHICAL_FORMAT_VERSION,
        "decision_protocol_version": arena.DECISION_PROTOCOL_VERSION,
        "action_encoding_version": arena.ACTION_ENCODING_VERSION,
        "feature_schema_version": model.feature_schema_version,
        "policy_arch_version": model.policy_arch_version,
        "independent_critic_encoder": indep_flag,
        "deck_signature": deck_signature,
        "deck_pool": resolved_deck_pool,
        "card_vocab": list(model.card_vocab),
        "model": model.state_dict(),
    }
    if model.network_version >= 2:
        payload.update(network_version=model.network_version, d_model=model.width)
    if model.candidate_residual_version:
        payload["candidate_residual_version"] = model.candidate_residual_version
    if model.attack_risk_version:
        payload["attack_risk_version"] = model.attack_risk_version
    if getattr(model, "placement_mode", 0):
        payload["placement_mode"] = model.placement_mode
    if getattr(model, "direct_clock_version", 0):
        payload["direct_clock_version"] = model.direct_clock_version
    if model.clock_isolation_version:
        payload["clock_isolation_version"] = model.clock_isolation_version
    if model.yesno_mode != "off":
        payload["yesno_mode"] = model.yesno_mode
    if validated_meta is not None:
        payload["ppo_checkpoint_metadata"] = validated_meta
    return payload


def partition_actor_critic_params(
    model: arena.ArenaNet,
) -> tuple[list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]]]:
    """Partition ArenaNet(independent_critic_encoder=True) parameters by computation graph (P1-2).

    Actor path: state_encoder + actor_exclusive.
    Critic path: critic_encoder + critic (head).
    """
    if not getattr(model, "independent_critic_encoder", False) or getattr(model, "critic_encoder", None) is None:
        raise PPOUpdateGateError("dual Actor/Critic optimizers require ArenaNet(independent_critic_encoder=True)")
    if model.critic_encoder is model.state_encoder:
        raise PPOUpdateGateError("critic_encoder must be distinct from state_encoder")
    actor_named: list[tuple[str, nn.Parameter]] = []
    critic_named: list[tuple[str, nn.Parameter]] = []
    seen_ids: set[int] = set()
    for name, p in model.named_parameters():
        pid = id(p)
        if pid in seen_ids:
            raise PPOUpdateGateError(f"duplicate parameter registration detected: {name}")
        seen_ids.add(pid)
        if name.startswith(("critic_encoder.", "critic.")):
            critic_named.append((name, p))
        else:
            actor_named.append((name, p))
    if not actor_named or not critic_named:
        raise PPOUpdateGateError("actor or critic parameter partition is empty")
    return actor_named, critic_named


def build_dual_optimizers(
    model: arena.ArenaNet,
    *,
    actor_lr: float = 5e-5,
    critic_lr: float = 1e-4,
    actor_weight_decay: float = 0.0,
    critic_weight_decay: float = 0.0,
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    """Create strictly disjoint Actor and Critic Adam optimizers (P1-2)."""
    actor_named, critic_named = partition_actor_critic_params(model)
    actor_opt = torch.optim.Adam([p for _, p in actor_named], lr=actor_lr, weight_decay=actor_weight_decay)
    critic_opt = torch.optim.Adam([p for _, p in critic_named], lr=critic_lr, weight_decay=critic_weight_decay)
    validate_dual_optimizers(model, actor_opt, critic_opt)
    return actor_opt, critic_opt


def validate_dual_optimizers(
    model: arena.ArenaNet,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
) -> dict[str, int]:
    """Verify Actor and Critic optimizers have zero overlap, zero duplicates, and exact path ownership."""
    actor_named, critic_named = partition_actor_critic_params(model)
    expected_actor_ids = {id(p) for _, p in actor_named}
    expected_critic_ids = {id(p) for _, p in critic_named}

    def _collect_ids(opt: torch.optim.Optimizer, label: str) -> set[int]:
        ids: list[int] = []
        for g in opt.param_groups:
            for p in g["params"]:
                ids.append(id(p))
        if len(ids) != len(set(ids)):
            raise PPOUpdateGateError(f"duplicate parameter inside {label}")
        return set(ids)

    act_ids = _collect_ids(actor_optimizer, "actor_optimizer")
    cri_ids = _collect_ids(critic_optimizer, "critic_optimizer")
    if act_ids & cri_ids:
        raise PPOUpdateGateError("actor_optimizer and critic_optimizer share parameters")
    if act_ids - expected_actor_ids:
        raise PPOUpdateGateError("actor_optimizer contains non-Actor parameters")
    if cri_ids - expected_critic_ids:
        raise PPOUpdateGateError("critic_optimizer contains non-Critic parameters")
    if act_ids != expected_actor_ids:
        raise PPOUpdateGateError("actor_optimizer omitted Actor-path parameters")
    if cri_ids != expected_critic_ids:
        raise PPOUpdateGateError("critic_optimizer omitted Critic-path parameters")
    return {
        "actor_param_count": sum(p.numel() for _, p in actor_named),
        "critic_param_count": sum(p.numel() for _, p in critic_named),
        "total_param_count": sum(p.numel() for p in model.parameters()),
    }


def save_pre_update_snapshot(
    snapshot_path: Path | str,
    *,
    model: arena.ArenaNet,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    actor_scheduler: Any | None,
    critic_scheduler: Any | None,
    training_config: dict[str, Any],
    rollout_manifest: dict[str, Any],
    git_sha: str,
    formal_model_sha256: str,
    actor_checkpoint_sha256: str,
) -> str:
    """Atomically save a complete 17-item pre-PPO update snapshot and return its SHA256."""
    validate_dual_optimizers(model, actor_optimizer, critic_optimizer)
    payload = {
        "snapshot_version": "r47-c-prep-v1",
        "model_state_dict": deepcopy(model.state_dict()),
        "independent_critic_encoder": bool(getattr(model, "independent_critic_encoder", False)),
        "actor_optimizer_state_dict": deepcopy(actor_optimizer.state_dict()),
        "critic_optimizer_state_dict": deepcopy(critic_optimizer.state_dict()),
        "actor_scheduler_state_dict": deepcopy(actor_scheduler.state_dict()) if actor_scheduler is not None else None,
        "critic_scheduler_state_dict": deepcopy(critic_scheduler.state_dict()) if critic_scheduler is not None else None,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_cpu_rng_state": torch.get_rng_state().clone(),
        "torch_cuda_rng_state": (
            [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None
        ),
        "training_config": deepcopy(training_config),
        "rollout_manifest": deepcopy(rollout_manifest),
        "git_sha": git_sha,
        "formal_model_sha256": formal_model_sha256,
        "actor_checkpoint_sha256": actor_checkpoint_sha256,
    }
    atomic_save_checkpoint(payload, snapshot_path)
    import hashlib
    h = hashlib.sha256()
    with Path(snapshot_path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def restore_pre_update_snapshot(
    snapshot_path: Path | str,
    *,
    model: arena.ArenaNet,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    actor_scheduler: Any | None = None,
    critic_scheduler: Any | None = None,
) -> dict[str, Any]:
    """Load and restore complete pre-update snapshot (weights, buffers, optimizers, schedulers, RNGs)."""
    snap = torch.load(snapshot_path, map_location="cpu", weights_only=False)
    model.load_state_dict(snap["model_state_dict"], strict=True)
    actor_optimizer.load_state_dict(snap["actor_optimizer_state_dict"])
    critic_optimizer.load_state_dict(snap["critic_optimizer_state_dict"])
    if actor_scheduler is not None and snap.get("actor_scheduler_state_dict") is not None:
        actor_scheduler.load_state_dict(snap["actor_scheduler_state_dict"])
    if critic_scheduler is not None and snap.get("critic_scheduler_state_dict") is not None:
        critic_scheduler.load_state_dict(snap["critic_scheduler_state_dict"])
    random.setstate(snap["python_rng_state"])
    np.random.set_state(snap["numpy_rng_state"])
    torch.set_rng_state(snap["torch_cpu_rng_state"])
    if snap.get("torch_cuda_rng_state") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(snap["torch_cuda_rng_state"])
    return snap


@dataclass(frozen=True)
class PPOConfig:
    category_mix_eps: float = 0.10
    clip_eps: float = 0.20
    vf_coef: float = 0.50
    ent_coef: float = 0.01
    lr: float = 3e-4
    weight_decay: float = 0.0
    ppo_epochs: int = 3
    batch_size: int = 64
    max_grad_norm: float = 0.5
    actor_max_grad_norm: float | None = None
    critic_max_grad_norm: float | None = None
    target_kl: float = 0.03
    max_clip_fraction: float | None = None
    ratio_min_bound: float | None = None
    ratio_max_bound: float | None = None
    max_value_loss: float | None = None
    max_actor_grad_norm_gate: float | None = None
    max_critic_grad_norm_gate: float | None = None
    max_actor_param_delta: float | None = None
    max_critic_param_delta: float | None = None
    require_explicit_gates: bool = False
    max_updates: int = 300
    min_episodes: int = rlc.DEFAULT_MIN_PPO_EPISODES
    normalize_advantages: bool = True
    seed: int = 46001
    param_whitelist: tuple[str, ...] | None = None
    model_yesno: bool = False
    model_choose: bool = False
    placement_mode: int = 0
    actor_mc_advantage: bool = False
    isolate_mirror_main: bool = False
    early_main_coef: float = 1.0
    actor_gae_lambda: float = 0.95


def _mirror_ids(trajectories, manifest):
    """Use only the episode table covered by the independent audit."""
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != len(trajectories):
        raise PPOUpdateGateError("missing mirror episode table")
    seen, mirrors = set(), []
    for traj, row in zip(trajectories, episodes):
        meta = traj.meta
        decks = row.get("decks")
        if (meta.episode_id in seen or row.get("episode_id") != meta.episode_id
                or row.get("seed") != meta.seed or row.get("seat") != meta.seat
                or not isinstance(decks, list) or len(decks) != 2
                or not all(isinstance(d, str) and d.strip() for d in decks)
                or row.get("learner_deck") != decks[meta.seat - 1]):
            raise PPOUpdateGateError("mirror episode identity mismatch")
        seen.add(meta.episode_id)
        if decks[0] == decks[1]:
            mirrors.append(meta.episode_id)
    if not mirrors or len(mirrors) == len(seen):
        raise PPOUpdateGateError("mirror isolation requires mixed schedule")
    return mirrors


def _isolate_main(lp, within, mask, rows):
    """Keep the joint forward distribution, including entropy, with within-only gradients."""
    safe = within.masked_fill(~mask, 0.)
    return torch.where(rows[:, None], lp.detach() + (safe - safe.detach()), lp)


def _collate_transitions(transitions: list[rlc.RLTransition]) -> dict[str, torch.Tensor | None]:
    states = torch.tensor([t.state for t in transitions], dtype=torch.float32)
    cands = nn.utils.rnn.pad_sequence(
        [torch.tensor(t.candidates, dtype=torch.float32) for t in transitions], batch_first=True
    )
    ids = nn.utils.rnn.pad_sequence(
        [torch.tensor(t.card_ids, dtype=torch.long) for t in transitions], batch_first=True
    )
    cats = nn.utils.rnn.pad_sequence(
        [torch.tensor(t.categories, dtype=torch.long) for t in transitions], batch_first=True
    )
    counts = torch.tensor([len(t.action_mask) for t in transitions], dtype=torch.long)
    mask = arena.batch_mask(counts, cands.shape[1])
    # Respect any False entries inside individual action_masks too
    for i, t in enumerate(transitions):
        for j, ok in enumerate(t.action_mask):
            if not ok:
                mask[i, j] = False
    actions = torch.tensor([t.action for t in transitions], dtype=torch.long)
    old_lp = torch.tensor([t.behavior_log_prob for t in transitions], dtype=torch.float32)
    returns = torch.tensor([t.return_value for t in transitions], dtype=torch.float32)
    advantages = torch.tensor([t.advantage for t in transitions], dtype=torch.float32)
    return {
        "states": states,
        "candidates": cands,
        "ids": ids,
        "categories": cats,
        "yesno_v1": yn.batch([t.yesno_v1 for t in transitions]),
        "mask": mask,
        "actions": actions,
        "old_log_probs": old_lp,
        "returns": returns,
        "advantages": advantages,
    }


def _policy_entropies(action_log_probs: torch.Tensor, cat_log_probs: torch.Tensor, mask: torch.Tensor):
    """Explicitly separate full action entropy H(P_mix(a|s)) and category entropy H(P_mix(c|s))."""
    a_probs = torch.where(mask, action_log_probs.exp(), torch.zeros_like(action_log_probs))
    a_safe_lp = torch.where(mask & ~torch.isneginf(action_log_probs), action_log_probs, 0.)
    action_entropy = -(a_probs * a_safe_lp).sum(dim=-1)

    c_mask = torch.isfinite(cat_log_probs)
    c_probs = torch.where(c_mask, cat_log_probs.exp(), torch.zeros_like(cat_log_probs))
    c_safe_lp = torch.where(c_mask, cat_log_probs, torch.zeros_like(cat_log_probs))
    category_entropy = -(c_probs * c_safe_lp).sum(dim=-1)
    return action_entropy, category_entropy


def compute_mc_returns(
    trajectories: list[rlc.RLTrajectory],
    *,
    gamma: float = 0.99,
) -> list[float]:
    """Compute independent Monte Carlo returns G_t = gamma^(T-1-t) * r_T strictly from terminal game_result.

    NEVER reads old Critic values, GAE returns, or GAE advantages.
    """
    mc_targets: list[float] = []
    for traj in trajectories:
        r_t = float(traj.meta.game_result)
        if r_t not in (-1.0, 1.0):
            raise PPOUpdateGateError(f"invalid terminal game_result for MC return: {r_t}")
        t_len = len(traj.transitions)
        if t_len == 0:
            raise PPOUpdateGateError(f"empty trajectory in MC return computation: {traj.meta.episode_id}")
        for t_idx in range(t_len):
            mc_targets.append((gamma ** (t_len - 1 - t_idx)) * r_t)
    return mc_targets


def _early_main_weights(trajectories, coefficient):
    """Index within each audited learner trajectory before minibatch shuffling."""
    if type(coefficient) not in (float, int) or coefficient not in (1.0, 1.5):
        raise PPOUpdateGateError("invalid early main coefficient")
    if coefficient == 1.0:
        return None
    return torch.tensor([coefficient if i < 20 and t.decision_type == "main_action" else 1.0
                         for traj in trajectories for i, t in enumerate(traj.transitions)],
                        dtype=torch.float32)


def _actor_advantage_override(trajectories, cfg):
    """Optional policy-only credit reassignment before shuffle; keep audited targets."""
    lam = cfg.actor_gae_lambda
    if type(lam) is not float or lam not in (0.95, 0.97):
        raise PPOUpdateGateError("unsupported actor GAE lambda")
    if lam == 0.95:
        return actor_mc_advantages(trajectories) if cfg.actor_mc_advantage else None
    if cfg.actor_mc_advantage or cfg.early_main_coef != 1.0 or cfg.isolate_mirror_main:
        raise PPOUpdateGateError("actor GAE experiment requires an isolated override")
    out = []
    for traj in trajectories:
        ts = traj.transitions
        if (traj.gamma != 0.99 or traj.lam != 0.95 or traj.use_env_step_discount
                or not ts or traj.meta.game_result not in (-1, 1)):
            raise PPOUpdateGateError("unexpected actor GAE trajectory")
        for i, t in enumerate(ts):
            end = i == len(ts) - 1
            if (t.truncated or t.terminated != end or not math.isfinite(t.value)
                    or t.reward != (traj.meta.game_result if end else 0)):
                raise PPOUpdateGateError("actor GAE requires complete terminal-only rewards")
        policy, _ = rlc.compute_gae(
            [t.reward for t in ts], [t.value for t in ts],
            [t.terminated for t in ts], [t.truncated for t in ts],
            gamma=traj.gamma, lam=lam)
        out.extend(policy)
    result = torch.tensor(out, dtype=torch.float32)
    if not torch.isfinite(result).all():
        raise PPOUpdateGateError("non-finite actor advantage")
    return result


def actor_mc_advantages(trajectories: list[rlc.RLTrajectory]) -> torch.Tensor:
    """Actor-only lambda=1 for audited terminal-reward rollouts. Keep Critic GAE targets."""
    targets = compute_mc_returns(trajectories, gamma=0.99)
    values = []
    for traj in trajectories:
        if traj.gamma != 0.99 or traj.use_env_step_discount:
            raise PPOUpdateGateError("actor MC requires learner-step gamma=0.99")
        for i, t in enumerate(traj.transitions):
            end = i == len(traj.transitions) - 1
            if t.truncated or t.terminated != end or t.reward != (traj.meta.game_result if end else 0):
                raise PPOUpdateGateError("actor MC requires terminal-only rewards")
            values.append(t.value)
    return torch.tensor([g - v for g, v in zip(targets, values, strict=True)], dtype=torch.float32)


@torch.inference_mode()
def evaluate_critic(
    model: arena.ArenaNet,
    trajectories: list[rlc.RLTrajectory],
    *,
    target_mode: str = "gae",
    gamma: float = 0.99,
) -> dict[str, Any]:
    """Compute Value MSE, MAE, RMSE, Pearson correlation, per-seat error, and outcome calibration."""
    if target_mode not in ("gae", "mc"):
        raise ValueError(f"unsupported target_mode: {target_mode}")
    model.eval()
    preds_all, targets_all = [], []
    by_seat = defaultdict(lambda: ([], []))
    by_outcome = defaultdict(list)

    for traj in trajectories:
        states = torch.tensor([t.state for t in traj.transitions], dtype=torch.float32)
        vals = model.critic(model.encode_critic_state(states)).squeeze(-1).numpy()
        if target_mode == "mc":
            t_len = len(traj.transitions)
            r_t = float(traj.meta.game_result)
            rets = np.array([(gamma ** (t_len - 1 - i)) * r_t for i in range(t_len)], dtype=np.float32)
        else:
            rets = np.array([t.return_value for t in traj.transitions], dtype=np.float32)
        preds_all.append(vals)
        targets_all.append(rets)
        by_seat[traj.meta.seat][0].append(vals)
        by_seat[traj.meta.seat][1].append(rets)
        by_outcome["win" if traj.meta.game_result == 1 else "loss"].append(vals)

    p = np.concatenate(preds_all)
    y = np.concatenate(targets_all)
    mse = float(np.mean((p - y) ** 2))
    mae = float(np.mean(np.abs(p - y)))
    rmse = float(math.sqrt(mse))
    corr = float(np.corrcoef(p, y)[0, 1]) if (np.std(p) > 1e-8 and np.std(y) > 1e-8) else 0.0
    per_seat_mse = {
        seat: round(float(np.mean((np.concatenate(ps) - np.concatenate(ys)) ** 2)), 6)
        for seat, (ps, ys) in sorted(by_seat.items())
    }
    outcome_pred_mean = {
        k: round(float(np.mean(np.concatenate(vs))), 6)
        for k, vs in sorted(by_outcome.items())
    }
    return {
        "count": int(len(p)),
        "target_mode": target_mode,
        "mse": round(mse, 6),
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "pearson_corr": round(corr, 6),
        "pred_mean": round(float(np.mean(p)), 6),
        "pred_std": round(float(np.std(p)), 6),
        "target_mean": round(float(np.mean(y)), 6),
        "target_std": round(float(np.std(y)), 6),
        "zero_baseline_mse": round(float(np.mean(y ** 2)), 6),
        "per_seat_mse": per_seat_mse,
        "outcome_pred_mean": outcome_pred_mean,
    }


def run_critic_warmup(
    model: arena.ArenaNet,
    train_trajectories: list[rlc.RLTrajectory],
    *,
    val_trajectories: list[rlc.RLTrajectory] | None = None,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    max_updates: int = 200,
    max_grad_norm: float = 1.0,
    seed: int = 46001,
    target_mode: str = "gae",
    gamma: float = 0.99,
    patience: int | None = None,
    train_critic_encoder: bool = False,
    _inject_nan_after_step: int | None = None,
) -> dict[str, Any]:
    """Train ONLY model.critic.* (and optionally model.critic_encoder.* when decoupled)
    while strictly freezing state_encoder and all Actor modules.

    Wrapped in a single atomic transaction covering pre-eval, Critic updates, Actor/weight
    consistency checks, post-eval, and result construction. Any BaseException rolls back
    model state_dict, .grad, Torch CPU/CUDA RNG, Python RNG, NumPy RNG, requires_grad, and submodule modes.
    """
    if not train_trajectories:
        raise PPOUpdateGateError("empty train_trajectories for Critic warm-up")
    if target_mode not in ("gae", "mc"):
        raise PPOUpdateGateError(f"unsupported target_mode for Critic warm-up: {target_mode}")
    if train_critic_encoder and getattr(model, "critic_encoder", None) is None:
        raise PPOUpdateGateError("train_critic_encoder=True requires ArenaNet(independent_critic_encoder=True)")

    def _is_trainable_critic_param(name: str) -> bool:
        return name.startswith("critic.") or (train_critic_encoder and name.startswith("critic_encoder."))

    # Snapshot ALL required states BEFORE any model or RNG mutation
    rollback_state = deepcopy(model.state_dict())
    saved_torch_rng = torch.get_rng_state().clone()
    saved_cuda_rng = (
        [s.clone() for s in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else None
    )
    saved_py_rng = random.getstate()
    saved_np_rng = np.random.get_state()
    orig_req_grad = {name: p.requires_grad for name, p in model.named_parameters()}
    orig_grads = {
        name: (None if p.grad is None else p.grad.detach().clone())
        for name, p in model.named_parameters()
    }
    orig_module_modes = [(mod, mod.training) for mod in model.modules()]

    try:
        train_transitions = [t for traj in train_trajectories for t in traj.transitions]
        probe_batch = _collate_transitions(train_transitions[: min(16, len(train_transitions))])

        model.eval()
        with torch.inference_mode():
            actor_lp_before, _, _, _ = model.policy_distribution(
                probe_batch["states"], probe_batch["candidates"], probe_batch["ids"],
                categories=probe_batch["categories"], mask=probe_batch["mask"],
                category_mix_eps=train_transitions[0].category_mix_eps, yesno_v1=probe_batch["yesno_v1"],
            )
        non_critic_before = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if not _is_trainable_critic_param(name)
        }
        train_before = evaluate_critic(model, train_trajectories, target_mode=target_mode, gamma=gamma)
        val_before = (
            evaluate_critic(model, val_trajectories, target_mode=target_mode, gamma=gamma)
            if val_trajectories
            else None
        )

        updates = 0
        rng = random.Random(seed)
        torch.manual_seed(seed)

        for name, p in model.named_parameters():
            p.requires_grad = _is_trainable_critic_param(name)
        critic_params = [p for name, p in model.named_parameters() if _is_trainable_critic_param(name)]
        non_critic_named = [(name, p) for name, p in model.named_parameters() if not _is_trainable_critic_param(name)]
        optimizer = torch.optim.Adam(critic_params, lr=lr, weight_decay=weight_decay)

        all_states = torch.tensor([t.state for t in train_transitions], dtype=torch.float32)
        if target_mode == "mc":
            all_targets = torch.tensor(compute_mc_returns(train_trajectories, gamma=gamma), dtype=torch.float32)
        else:
            all_targets = torch.tensor([t.return_value for t in train_transitions], dtype=torch.float32)
        encoded_states = None
        if not train_critic_encoder:
            with torch.inference_mode():
                # Shared state_encoder is strictly frozen; precompute encoded features.
                encoded_states = model.encode_critic_state(all_states).detach()

        n = len(train_transitions)
        epoch_logs: list[dict[str, Any]] = []
        best_val_mse: float | None = None
        best_epoch: int | None = None
        best_critic_state: dict[str, torch.Tensor] | None = None
        no_improve = 0

        for ep in range(1, epochs + 1):
            model.train()
            order = list(range(n))
            rng.shuffle(order)
            ep_losses = []
            for start in range(0, n, batch_size):
                if updates >= max_updates:
                    break
                idx = order[start : start + batch_size]
                optimizer.zero_grad()
                if train_critic_encoder:
                    preds = model.critic(model.critic_encoder(all_states[idx])).squeeze(-1)
                else:
                    preds = model.critic(encoded_states[idx]).squeeze(-1)
                loss = F.mse_loss(preds, all_targets[idx])
                if not torch.isfinite(loss).item():
                    raise PPOUpdateGateError("non-finite Critic warm-up loss")
                loss.backward()
                if _inject_nan_after_step is not None and updates == _inject_nan_after_step:
                    critic_params[0].grad.fill_(float("nan"))
                for p in critic_params:
                    if p.grad is None or not torch.isfinite(p.grad).all().item():
                        raise PPOUpdateGateError("non-finite Critic warm-up gradient")
                for n_nc, p_nc in non_critic_named:
                    orig_g = orig_grads[n_nc]
                    if orig_g is None:
                        if p_nc.grad is not None:
                            raise PPOUpdateGateError(f"unexpected gradient on frozen non-critic parameter: {n_nc}")
                    elif p_nc.grad is None or not torch.equal(p_nc.grad, orig_g):
                        raise PPOUpdateGateError(f"frozen non-critic gradient mutated: {n_nc}")
                torch.nn.utils.clip_grad_norm_(critic_params, max_norm=max_grad_norm)
                optimizer.step()
                updates += 1
                ep_losses.append(float(loss.item()))

            ep_train_eval = evaluate_critic(model, train_trajectories, target_mode=target_mode, gamma=gamma)
            ep_val_eval = (
                evaluate_critic(model, val_trajectories, target_mode=target_mode, gamma=gamma)
                if val_trajectories
                else None
            )
            epoch_logs.append({
                "epoch": ep,
                "updates_total": updates,
                "train_batch_mse": round(float(np.mean(ep_losses)), 6) if ep_losses else None,
                "train_mse": ep_train_eval["mse"],
                "train_mae": ep_train_eval["mae"],
                "train_pearson": ep_train_eval["pearson_corr"],
                "val_mse": ep_val_eval["mse"] if ep_val_eval else None,
                "val_mae": ep_val_eval["mae"] if ep_val_eval else None,
                "val_rmse": ep_val_eval["rmse"] if ep_val_eval else None,
                "val_pearson": ep_val_eval["pearson_corr"] if ep_val_eval else None,
            })
            if ep_val_eval is not None and patience is not None:
                cur_mse = float(ep_val_eval["mse"])
                if best_val_mse is None or cur_mse < best_val_mse - 1e-7:
                    best_val_mse = cur_mse
                    best_epoch = ep
                    best_critic_state = {
                        k: v.detach().clone()
                        for k, v in model.state_dict().items()
                        if _is_trainable_critic_param(k)
                    }
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break
            if updates >= max_updates:
                break

        # If early-stopping / best-val selection was enabled, restore best validation critic.* weights
        if best_critic_state is not None:
            cur_sd = model.state_dict()
            cur_sd.update(best_critic_state)
            model.load_state_dict(cur_sd)

        # Clear residual gradients produced by this Warm-up before post-checks & return
        optimizer.zero_grad(set_to_none=True)

        # Post-update verification & evaluation INSIDE the same atomic transaction
        model.eval()
        with torch.inference_mode():
            actor_lp_after, _, _, _ = model.policy_distribution(
                probe_batch["states"], probe_batch["candidates"], probe_batch["ids"],
                categories=probe_batch["categories"], mask=probe_batch["mask"],
                category_mix_eps=train_transitions[0].category_mix_eps, yesno_v1=probe_batch["yesno_v1"],
            )
        valid_m = probe_batch["mask"]
        actor_max_delta = float((actor_lp_after[valid_m] - actor_lp_before[valid_m]).abs().max().item())
        non_critic_max_delta = max(
            float((p.detach() - non_critic_before[name]).abs().max().item())
            for name, p in model.named_parameters()
            if not _is_trainable_critic_param(name)
        )
        if actor_max_delta > 0.0 or non_critic_max_delta > 0.0:
            raise PPOUpdateGateError(
                f"Critic warm-up mutated Actor! delta={actor_max_delta}, weight_delta={non_critic_max_delta}"
            )

        train_after = evaluate_critic(model, train_trajectories, target_mode=target_mode, gamma=gamma)
        val_after = (
            evaluate_critic(model, val_trajectories, target_mode=target_mode, gamma=gamma)
            if val_trajectories
            else None
        )
        return {
            "target_mode": target_mode,
            "updates_executed": updates,
            "epochs_completed": len(epoch_logs),
            "best_epoch": best_epoch,
            "best_val_mse": best_val_mse,
            "actor_max_logp_delta": actor_max_delta,
            "non_critic_max_weight_delta": non_critic_max_delta,
            "train_before": train_before,
            "train_after": train_after,
            "val_before": val_before,
            "val_after": val_after,
            "epoch_logs": epoch_logs,
        }
    except BaseException:
        model.load_state_dict(rollback_state)
        for name, p in model.named_parameters():
            saved_g = orig_grads[name]
            p.grad = None if saved_g is None else saved_g.clone()
        torch.set_rng_state(saved_torch_rng)
        if saved_cuda_rng is not None:
            torch.cuda.set_rng_state_all(saved_cuda_rng)
        random.setstate(saved_py_rng)
        np.random.set_state(saved_np_rng)
        raise
    finally:
        for name, p in model.named_parameters():
            p.requires_grad = orig_req_grad[name]
        for mod, mode in orig_module_modes:
            mod.training = mode


class PPOUpdater:
    """Gated PPO-Clip + GAE updater with strict pre-checks, KL early-stop, and full state rollback."""

    def __init__(self, model: arena.ArenaNet, config: PPOConfig):
        if model.policy_arch_version != arena.POLICY_ARCH_HIERARCHICAL_V1:
            raise PPOUpdateGateError("PPOUpdater requires hierarchical_v1 ArenaNet")
        if getattr(model, "card_id_dropout_p", 0.0) != 0.0:
            raise PPOUpdateGateError("PPOUpdater requires card_id_dropout_p == 0.0 to prevent stochastic ratio drift")
        self.model = model
        self.config = config
        self.total_updates_executed = 0

    def validate_update_inputs(
        self,
        trajectories: list[rlc.RLTrajectory],
        *,
        rollout_manifest_path: Path | str | None = None,
        audit_manifest_path: Path | str | None = None,
        expected_audit_sha256: str | None = None,
        expected_audit_fingerprint: str | None = None,
        expected_checkpoint_sha: str | None = None,
        require_admission_binding: bool = False,
    ) -> dict[str, Any]:
        cfg = self.config
        expected_pver = rlc.policy_version_tag(
            self.model.policy_arch_version, gate.weights(self.model), cfg.category_mix_eps
        )
        if (type(cfg.placement_mode) is not int
                or cfg.placement_mode != getattr(self.model, "placement_mode", 0)
                or (cfg.placement_mode and not (cfg.model_choose and cfg.model_yesno))
                or (cfg.placement_mode != 2 and any(t.decision_type == "slot_place"
                                                     for tr in trajectories for t in tr.transitions))):
            raise PPOUpdateGateError("placement scope mismatch")
        if self.model.clock_isolation_version and not (cfg.model_choose and cfg.model_yesno):
            raise PPOUpdateGateError("clock isolation requires both decision scopes")
        if type(cfg.model_choose) is not bool or (not cfg.model_choose and any(
                tr.decision_type == "choose" for traj in trajectories for tr in traj.transitions)):
            raise PPOUpdateGateError("choose decision outside policy scope")
        if type(cfg.model_yesno) is not bool or (not cfg.model_yesno and any(
                tr.decision_type == "yesno" for traj in trajectories for tr in traj.transitions)):
            raise PPOUpdateGateError("yesno decision outside policy scope")
        must_bind = (
            cfg.model_yesno or cfg.model_choose or cfg.isolate_mirror_main or require_admission_binding
            or cfg.actor_gae_lambda != 0.95
            or cfg.require_explicit_gates
            or len(trajectories) >= 64
            or rollout_manifest_path is not None
            or audit_manifest_path is not None
            or expected_audit_sha256 is not None
            or expected_checkpoint_sha is not None
        )
        if must_bind:
            try:
                actual_traj_digest = gate.trajectories_digest(trajectories)
                binding = gate.validate_ppo_admission_binding(
                    manifest_path=rollout_manifest_path,
                    audit_manifest_path=audit_manifest_path,
                    expected_audit_sha256=expected_audit_sha256,
                    expected_gate_version=gate.LAYERED_V2_VERSION,
                    expected_audit_fingerprint=expected_audit_fingerprint,
                    expected_episodes=len(trajectories),
                    expected_transitions=sum(len(t.transitions) for t in trajectories),
                    expected_policy_version=expected_pver,
                    expected_checkpoint_sha256=expected_checkpoint_sha,
                    expected_trajectories_digest=actual_traj_digest, model_yesno=cfg.model_yesno,
                    model_choose=cfg.model_choose,
                    require_identity_fields=bool(expected_checkpoint_sha is not None or len(trajectories) >= 64),
                )
            except (ValueError, OSError) as exc:
                raise PPOUpdateGateError(str(exc)) from exc
        try:
            batch_diag = rlc.validate_ppo_batch(
                trajectories, min_episodes=cfg.min_episodes, expected_policy_version=expected_pver,
            )
        except ValueError as exc:
            raise PPOUpdateGateError(str(exc)) from exc

        max_lp_err = 0.0
        max_val_err = 0.0
        for traj in trajectories:
            if traj.meta.feature_schema_version != self.model.feature_schema_version:
                raise PPOUpdateGateError("feature_schema_version mismatch")
            if traj.meta.policy_arch_version != self.model.policy_arch_version:
                raise PPOUpdateGateError("policy_arch_version mismatch")
            if abs(traj.meta.category_mix_eps - cfg.category_mix_eps) > 1e-9:
                raise PPOUpdateGateError("category_mix_eps mismatch")
            for tr in traj.transitions:
                re_lp, re_v = rlc.recompute_transition_log_prob(self.model, tr)
                err = abs(re_lp - tr.behavior_log_prob)
                if err > 1e-5:
                    raise PPOUpdateGateError(f"behavior_log_prob recomputation mismatch: {err:.3e} > 1e-5")
                v_err = abs(re_v - tr.value)
                if v_err > 1e-5:
                    raise PPOUpdateGateError(
                        f"old_value / Critic version mismatch: {v_err:.3e} > 1e-5 "
                        f"(recompute trajectory values & GAE after Critic warm-up or collect fresh batch)"
                    )
                max_lp_err = max(max_lp_err, err)
                max_val_err = max(max_val_err, v_err)
        batch_diag["max_behavior_logp_err"] = max_lp_err
        batch_diag["max_old_value_err"] = max_val_err
        if cfg.isolate_mirror_main:
            batch_diag["mirror_ids"] = _mirror_ids(trajectories, binding["manifest"])
        return batch_diag

    def update(
        self,
        trajectories: list[rlc.RLTrajectory],
        *,
        optimizer: torch.optim.Optimizer | None = None,
        actor_optimizer: torch.optim.Optimizer | None = None,
        critic_optimizer: torch.optim.Optimizer | None = None,
        actor_scheduler: Any | None = None,
        critic_scheduler: Any | None = None,
        save_checkpoint_path: Path | None = None,
        deck_signature: str | None = None,
        deck_pool: list[str] | None = None,
        save_metadata: dict[str, Any] | None = None,
        formal_save: bool = False,
        expected_checkpoint_sha: str | None = None,
        actual_checkpoint_sha: str | None = None,
        rollout_manifest_path: Path | str | None = None,
        audit_manifest_path: Path | str | None = None,
        expected_audit_sha256: str | None = None,
        expected_audit_fingerprint: str | None = None,
        require_admission_binding: bool = False,
        _inject_nan_after_step: int | None = None,
        _inject_gate_override: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Run one gated PPO-Clip update batch (single or dual Actor/Critic optimizers).

        On ANY gate failure or BaseException (including KeyboardInterrupt and
        SystemExit), restores complete training state: model weights & buffers,
        optimizer state(s), scheduler state(s), requires_grad flags, parameter .grad
        tensors, per-submodule training modes, Torch CPU/CUDA RNG, Python
        random RNG, NumPy RNG, and update counter.
        """
        cfg = self.config
        use_dual = (actor_optimizer is not None) or (critic_optimizer is not None)
        if use_dual and optimizer is not None:
            raise PPOUpdateGateError("cannot combine legacy single optimizer with dual actor/critic optimizers")
        if use_dual and (actor_optimizer is None or critic_optimizer is None):
            raise PPOUpdateGateError("both actor_optimizer and critic_optimizer must be provided in dual mode")

        rollback_state = deepcopy(self.model.state_dict())
        saved_opt_state = deepcopy(optimizer.state_dict()) if optimizer is not None else None
        saved_act_opt_state = deepcopy(actor_optimizer.state_dict()) if actor_optimizer is not None else None
        saved_cri_opt_state = deepcopy(critic_optimizer.state_dict()) if critic_optimizer is not None else None
        saved_act_sched_state = deepcopy(actor_scheduler.state_dict()) if actor_scheduler is not None else None
        saved_cri_sched_state = deepcopy(critic_scheduler.state_dict()) if critic_scheduler is not None else None
        orig_req_grad = {name: p.requires_grad for name, p in self.model.named_parameters()}
        orig_grads = {
            name: (None if p.grad is None else p.grad.detach().clone())
            for name, p in self.model.named_parameters()
        }
        orig_module_modes = [(mod, mod.training) for mod in self.model.modules()]
        saved_torch_rng = torch.get_rng_state().clone()
        saved_cuda_rng = (
            [s.clone() for s in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else None
        )
        saved_py_rng = random.getstate()
        saved_np_rng = np.random.get_state()
        saved_total_updates = self.total_updates_executed
        step_logs = []
        self.last_step_logs = []

        try:
            # Gate 10: Checkpoint identity check when provided
            if expected_checkpoint_sha is not None:
                if actual_checkpoint_sha != expected_checkpoint_sha:
                    raise PPOUpdateGateError(
                        f"checkpoint identity mismatch: expected {expected_checkpoint_sha}, got {actual_checkpoint_sha}"
                    )

            # Enforce explicit stop-gate configuration when requested
            if cfg.require_explicit_gates:
                req_gates = (
                    "max_clip_fraction", "ratio_min_bound", "ratio_max_bound",
                    "max_value_loss", "max_actor_grad_norm_gate", "max_critic_grad_norm_gate",
                    "max_actor_param_delta", "max_critic_param_delta",
                )
                unset = [g for g in req_gates if getattr(cfg, g) is None]
                if unset:
                    raise PPOUpdateGateError(f"explicit stop-gate thresholds missing: {unset}")

            batch_diag = self.validate_update_inputs(
                trajectories,
                rollout_manifest_path=rollout_manifest_path,
                audit_manifest_path=audit_manifest_path,
                expected_audit_sha256=expected_audit_sha256,
                expected_audit_fingerprint=expected_audit_fingerprint,
                expected_checkpoint_sha=expected_checkpoint_sha,
                require_admission_binding=(
                    require_admission_binding
                    or formal_save
                    or cfg.require_explicit_gates
                    or len(trajectories) >= 64
                ),
            )
            transitions = [t for traj in trajectories for t in traj.transitions]
            isolate = None
            if cfg.isolate_mirror_main:
                mirrors = set(batch_diag.pop("mirror_ids"))
                isolate = torch.tensor([traj.meta.episode_id in mirrors and t.decision_type == "main_action"
                                        for traj in trajectories for t in traj.transitions], dtype=torch.bool)
                if not isolate.any():
                    raise PPOUpdateGateError("no mirror main decisions")
                batch_diag.update(mirror_episodes=len(mirrors), isolated_rows=int(isolate.sum()))
            policy_adv = _actor_advantage_override(trajectories, cfg)
            early = _early_main_weights(trajectories, cfg.early_main_coef)
            if early is not None:
                batch_diag.update(early_main_coef=cfg.early_main_coef,
                                  early_main_rows=int((early != 1).sum()))
            ep_count = len(trajectories)
            tr_count = len(transitions)

            if cfg.param_whitelist is not None:
                wl = set(cfg.param_whitelist)
                for name, p in self.model.named_parameters():
                    p.requires_grad = name in wl

            actor_named: list[tuple[str, nn.Parameter]] = []
            critic_named: list[tuple[str, nn.Parameter]] = []
            if use_dual:
                validate_dual_optimizers(self.model, actor_optimizer, critic_optimizer)
                actor_named, critic_named = partition_actor_critic_params(self.model)
                actor_params = [p for _, p in actor_named if p.requires_grad]
                critic_params = [p for _, p in critic_named if p.requires_grad]
                trainable_params = actor_params + critic_params
                opt = None
            else:
                trainable_params = [p for p in self.model.parameters() if p.requires_grad]
                if not trainable_params:
                    raise PPOUpdateGateError("empty trainable parameter set")
                opt = optimizer if optimizer is not None else torch.optim.Adam(
                    trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay
                )
                actor_params = []
                critic_params = []

            if not trainable_params:
                raise PPOUpdateGateError("empty trainable parameter set")

            act_clip = cfg.actor_max_grad_norm if cfg.actor_max_grad_norm is not None else cfg.max_grad_norm
            cri_clip = cfg.critic_max_grad_norm if cfg.critic_max_grad_norm is not None else cfg.max_grad_norm

            rng = random.Random(cfg.seed)
            torch.manual_seed(cfg.seed)

            updates = 0
            early_stopped_kl = False

            for ep in range(1, cfg.ppo_epochs + 1):
                order = list(range(len(transitions)))
                rng.shuffle(order)
                for mb_idx, start in enumerate(range(0, len(order), cfg.batch_size), start=1):
                    if updates >= cfg.max_updates:
                        raise PPOUpdateGateError(f"update budget exceeded: max_updates={cfg.max_updates}")
                    idx = order[start : start + cfg.batch_size]
                    batch = _collate_transitions([transitions[i] for i in idx])
                    adv = batch["advantages"] if policy_adv is None else policy_adv[idx]
                    if cfg.normalize_advantages and adv.numel() > 1:
                        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

                    if early is not None:
                        # Positive scale commutes with min(clipped, unclipped).
                        # Never renormalize or change the critic targets.
                        adv = adv * early[idx]

                    self.model.train()
                    if use_dual:
                        actor_optimizer.zero_grad(set_to_none=True)
                        critic_optimizer.zero_grad(set_to_none=True)
                    else:
                        opt.zero_grad()

                    new_lp_all, cat_lp, within_lp, values = self.model.policy_distribution(
                        batch["states"], batch["candidates"], batch["ids"],
                        categories=batch["categories"], mask=batch["mask"], yesno_v1=batch["yesno_v1"],
                        category_mix_eps=cfg.category_mix_eps,
                    )
                    if isolate is not None:
                        new_lp_all = _isolate_main(new_lp_all, within_lp, batch["mask"], isolate[idx])
                    new_lp = new_lp_all.gather(1, batch["actions"][:, None]).squeeze(1)
                    action_ent, cat_ent = _policy_entropies(new_lp_all, cat_lp, batch["mask"])

                    ppo_out = rlc.ppo_clip_loss(
                        new_lp, batch["old_log_probs"], adv, values, batch["returns"],
                        clip_eps=cfg.clip_eps, vf_coef=cfg.vf_coef, ent_coef=cfg.ent_coef,
                        entropy=action_ent,
                    )
                    actor_loss = ppo_out["policy_loss"] - cfg.ent_coef * ppo_out["entropy"]
                    critic_loss = cfg.vf_coef * ppo_out["value_loss"]
                    loss = ppo_out["total_loss"]
                    if not torch.isfinite(loss).item():
                        raise PPOUpdateGateError("non-finite PPO total loss")

                    # Compute explained variance & value stats
                    with torch.no_grad():
                        y_t = batch["returns"]
                        v_t = values
                        var_y = float(torch.var(y_t, unbiased=False).item())
                        ev = float(1.0 - float(torch.var(y_t - v_t, unbiased=False).item()) / (var_y + 1e-8)) if var_y > 1e-12 else 0.0
                        val_pred_mean = float(v_t.mean().item())
                        val_tgt_mean = float(y_t.mean().item())
                        ratio_mean = float(ppo_out["ratio_mean"].item())
                        ratio_min = float(ppo_out["ratio_min"].item())
                        ratio_max = float(ppo_out["ratio_max"].item())
                        approx_kl = float(ppo_out["approx_kl"].item())
                        clip_frac = float(ppo_out["clip_fraction"].item())
                        val_loss_val = float(ppo_out["value_loss"].item())

                    if _inject_gate_override:
                        ratio_min = _inject_gate_override.get("ratio_min", ratio_min)
                        ratio_max = _inject_gate_override.get("ratio_max", ratio_max)
                        approx_kl = _inject_gate_override.get("approx_kl", approx_kl)
                        clip_frac = _inject_gate_override.get("clip_fraction", clip_frac)
                        val_loss_val = _inject_gate_override.get("value_loss", val_loss_val)

                    if use_dual:
                        # Strictly isolated backward passes for Actor and Critic paths
                        actor_loss.backward()
                        for cname, cp in critic_named:
                            if cp.grad is not None:
                                raise PPOUpdateGateError(f"Actor loss leaked gradient into Critic parameter: {cname}")
                        if _inject_nan_after_step is not None and updates == _inject_nan_after_step:
                            actor_params[0].grad.fill_(float("nan"))
                        for p in actor_params:
                            if p.grad is not None and not torch.isfinite(p.grad).all().item():
                                raise PPOUpdateGateError("non-finite Actor gradient detected during PPO update")
                        actor_grad_norm = float(torch.nn.utils.clip_grad_norm_(actor_params, max_norm=act_clip).item())

                        critic_loss.backward()
                        for p in critic_params:
                            if p.grad is not None and not torch.isfinite(p.grad).all().item():
                                raise PPOUpdateGateError("non-finite Critic gradient detected during PPO update")
                        critic_grad_norm = float(torch.nn.utils.clip_grad_norm_(critic_params, max_norm=cri_clip).item())
                        grad_norm = float(math.sqrt(actor_grad_norm ** 2 + critic_grad_norm ** 2))
                    else:
                        loss.backward()
                        if _inject_nan_after_step is not None and updates == _inject_nan_after_step:
                            trainable_params[0].grad.fill_(float("nan"))
                        for p in trainable_params:
                            if p.grad is not None and not torch.isfinite(p.grad).all().item():
                                raise PPOUpdateGateError("non-finite gradient detected during PPO update")
                        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=cfg.max_grad_norm).item())
                        actor_grad_norm = grad_norm
                        critic_grad_norm = 0.0

                    if _inject_gate_override:
                        actor_grad_norm = _inject_gate_override.get("actor_grad_norm", actor_grad_norm)
                        critic_grad_norm = _inject_gate_override.get("critic_grad_norm", critic_grad_norm)

                    if not (math.isfinite(grad_norm) and math.isfinite(actor_grad_norm) and math.isfinite(critic_grad_norm)):
                        raise PPOUpdateGateError("non-finite clipped grad_norm")

                    # Auto-stop safety gates (P1-3)
                    if cfg.ratio_min_bound is not None and ratio_min < cfg.ratio_min_bound:
                        raise PPOUpdateGateError(f"ratio_min below bound: {ratio_min:.6f} < {cfg.ratio_min_bound}")
                    if cfg.ratio_max_bound is not None and ratio_max > cfg.ratio_max_bound:
                        raise PPOUpdateGateError(f"ratio_max above bound: {ratio_max:.6f} > {cfg.ratio_max_bound}")
                    if cfg.max_clip_fraction is not None and clip_frac > cfg.max_clip_fraction:
                        raise PPOUpdateGateError(f"clip_fraction above bound: {clip_frac:.6f} > {cfg.max_clip_fraction}")
                    if cfg.max_value_loss is not None and val_loss_val > cfg.max_value_loss:
                        raise PPOUpdateGateError(f"value_loss above bound: {val_loss_val:.6f} > {cfg.max_value_loss}")
                    if cfg.max_actor_grad_norm_gate is not None and actor_grad_norm > cfg.max_actor_grad_norm_gate:
                        raise PPOUpdateGateError(f"actor_grad_norm above gate: {actor_grad_norm:.6f} > {cfg.max_actor_grad_norm_gate}")
                    if cfg.max_critic_grad_norm_gate is not None and critic_grad_norm > cfg.max_critic_grad_norm_gate:
                        raise PPOUpdateGateError(f"critic_grad_norm above gate: {critic_grad_norm:.6f} > {cfg.max_critic_grad_norm_gate}")

                    if approx_kl > cfg.target_kl:
                        early_stopped_kl = True
                        break

                    if use_dual:
                        actor_optimizer.step()
                        critic_optimizer.step()
                        act_lr = float(actor_optimizer.param_groups[0]["lr"])
                        cri_lr = float(critic_optimizer.param_groups[0]["lr"])
                    else:
                        opt.step()
                        act_lr = float(opt.param_groups[0]["lr"])
                        cri_lr = act_lr

                    updates += 1

                    # Parameter change budgets (P1-3)
                    with torch.no_grad():
                        act_delta = math.sqrt(sum(
                            float((p.detach() - rollback_state[n]).pow(2).sum().item())
                            for n, p in self.model.named_parameters()
                            if not n.startswith(("critic_encoder.", "critic."))
                        ))
                        cri_delta = math.sqrt(sum(
                            float((p.detach() - rollback_state[n]).pow(2).sum().item())
                            for n, p in self.model.named_parameters()
                            if n.startswith(("critic_encoder.", "critic."))
                        ))
                    if _inject_gate_override:
                        act_delta = _inject_gate_override.get("actor_param_delta", act_delta)
                        cri_delta = _inject_gate_override.get("critic_param_delta", cri_delta)
                    if cfg.max_actor_param_delta is not None and act_delta > cfg.max_actor_param_delta:
                        raise PPOUpdateGateError(f"actor_param_delta exceeded budget: {act_delta:.6f} > {cfg.max_actor_param_delta}")
                    if cfg.max_critic_param_delta is not None and cri_delta > cfg.max_critic_param_delta:
                        raise PPOUpdateGateError(f"critic_param_delta exceeded budget: {cri_delta:.6f} > {cfg.max_critic_param_delta}")

                    step_logs.append({
                        "step": updates,
                        "update_index": saved_total_updates + updates,
                        "epoch": ep,
                        "minibatch_index": mb_idx,
                        "episode_count": ep_count,
                        "transition_count": tr_count,
                        "total_loss": round(float(loss.item()), 6),
                        "actor_loss": round(float(actor_loss.item()), 6),
                        "critic_loss": round(float(critic_loss.item()), 6),
                        "policy_loss": round(float(ppo_out["policy_loss"].item()), 6),
                        "value_loss": round(val_loss_val, 6),
                        "policy_entropy": round(float(action_ent.mean().item()), 6),
                        "action_entropy": round(float(action_ent.mean().item()), 6),
                        "category_entropy": round(float(cat_ent.mean().item()), 6),
                        "approx_kl": round(approx_kl, 6),
                        "clip_fraction": round(clip_frac, 6),
                        "ratio_mean": round(ratio_mean, 6),
                        "ratio_min": round(ratio_min, 6),
                        "ratio_max": round(ratio_max, 6),
                        "explained_variance": round(ev, 6),
                        "value_prediction_mean": round(val_pred_mean, 6),
                        "value_target_mean": round(val_tgt_mean, 6),
                        "grad_norm": round(grad_norm, 6),
                        "actor_grad_norm": round(actor_grad_norm, 6),
                        "critic_grad_norm": round(critic_grad_norm, 6),
                        "actor_param_delta": round(act_delta, 6),
                        "critic_param_delta": round(cri_delta, 6),
                        "actor_lr": act_lr,
                        "critic_lr": cri_lr,
                        "all_finite": True,
                    })
                if early_stopped_kl:
                    break
                if use_dual:
                    if actor_scheduler is not None:
                        actor_scheduler.step()
                    if critic_scheduler is not None:
                        critic_scheduler.step()

            if cfg.param_whitelist is not None:
                wl = set(cfg.param_whitelist)
                for name, p in self.model.named_parameters():
                    if name not in wl:
                        delta = float((p.detach() - rollback_state[name]).abs().max().item())
                        if delta > 0.0:
                            raise PPOUpdateGateError(f"non-whitelisted parameter mutated: {name}")

            self.model.eval()
            new_total_updates = saved_total_updates + updates
            param_deltas = {
                name: round(float((p.detach() - rollback_state[name]).norm().item()), 6)
                for name, p in self.model.named_parameters()
            }
            weights_after = gate.weights(self.model)
            result = {
                "updates_executed": updates,
                "total_updates_executed": new_total_updates,
                "early_stopped_kl": early_stopped_kl,
                "batch_diagnostics": batch_diag,
                "param_deltas": param_deltas,
                "step_logs": step_logs,
                "weights_after": weights_after,
            }
            if save_checkpoint_path is not None:
                payload = build_ppo_checkpoint_payload(
                    self.model,
                    deck_signature=deck_signature or "",
                    deck_pool=deck_pool,
                    save_metadata=save_metadata,
                    formal_save=formal_save,
                )
                atomic_save_checkpoint(payload, save_checkpoint_path)

            self.total_updates_executed = new_total_updates
            self.last_step_logs = list(step_logs)
            return result
        except BaseException as exc:
            self.model.load_state_dict(rollback_state)
            for name, p in self.model.named_parameters():
                p.grad = None if orig_grads[name] is None else orig_grads[name].clone()
            if optimizer is not None and saved_opt_state is not None:
                optimizer.load_state_dict(saved_opt_state)
            if actor_optimizer is not None and saved_act_opt_state is not None:
                actor_optimizer.load_state_dict(saved_act_opt_state)
            if critic_optimizer is not None and saved_cri_opt_state is not None:
                critic_optimizer.load_state_dict(saved_cri_opt_state)
            if actor_scheduler is not None and saved_act_sched_state is not None:
                actor_scheduler.load_state_dict(saved_act_sched_state)
            if critic_scheduler is not None and saved_cri_sched_state is not None:
                critic_scheduler.load_state_dict(saved_cri_sched_state)
            self.total_updates_executed = saved_total_updates
            torch.set_rng_state(saved_torch_rng)
            if saved_cuda_rng is not None:
                torch.cuda.set_rng_state_all(saved_cuda_rng)
            random.setstate(saved_py_rng)
            np.random.set_state(saved_np_rng)
            for mod, mode in orig_module_modes:
                mod.training = mode
            try:
                logs_copy = list(step_logs)
                self.last_step_logs = logs_copy
                if isinstance(exc, Exception):
                    exc.step_logs = logs_copy
            except Exception:
                pass
            raise
        finally:
            for name, p in self.model.named_parameters():
                p.requires_grad = orig_req_grad[name]
