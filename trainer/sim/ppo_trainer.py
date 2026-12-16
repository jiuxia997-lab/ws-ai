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
    target_kl: float = 0.03
    max_updates: int = 300
    min_episodes: int = rlc.DEFAULT_MIN_PPO_EPISODES
    normalize_advantages: bool = True
    seed: int = 46001
    param_whitelist: tuple[str, ...] | None = None


def _collate_transitions(transitions: list[rlc.RLTransition]) -> dict[str, torch.Tensor]:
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
        "mask": mask,
        "actions": actions,
        "old_log_probs": old_lp,
        "returns": returns,
        "advantages": advantages,
    }


def _policy_entropies(action_log_probs: torch.Tensor, cat_log_probs: torch.Tensor, mask: torch.Tensor):
    """Explicitly separate full action entropy H(P_mix(a|s)) and category entropy H(P_mix(c|s))."""
    a_probs = torch.where(mask, action_log_probs.exp(), torch.zeros_like(action_log_probs))
    a_safe_lp = torch.where(mask, action_log_probs, torch.zeros_like(action_log_probs))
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
                category_mix_eps=train_transitions[0].category_mix_eps,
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
                category_mix_eps=train_transitions[0].category_mix_eps,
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
        self.model = model
        self.config = config
        self.total_updates_executed = 0

    def validate_update_inputs(self, trajectories: list[rlc.RLTrajectory]) -> dict[str, Any]:
        cfg = self.config
        expected_pver = rlc.policy_version_tag(
            self.model.policy_arch_version, gate.weights(self.model), cfg.category_mix_eps
        )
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
        return batch_diag

    def update(
        self,
        trajectories: list[rlc.RLTrajectory],
        *,
        optimizer: torch.optim.Optimizer | None = None,
        save_checkpoint_path: Path | None = None,
        deck_signature: str | None = None,
        _inject_nan_after_step: int | None = None,
    ) -> dict[str, Any]:
        """Run one gated PPO-Clip update batch.

        On ANY gate failure or BaseException (including KeyboardInterrupt and
        SystemExit), restores complete training state: model weights & buffers,
        optimizer state (if provided), requires_grad flags, parameter .grad
        tensors, per-submodule training modes, Torch CPU/CUDA RNG, Python
        random RNG, NumPy RNG, and update counter.
        """
        cfg = self.config
        rollback_state = deepcopy(self.model.state_dict())
        saved_opt_state = deepcopy(optimizer.state_dict()) if optimizer is not None else None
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

        try:
            batch_diag = self.validate_update_inputs(trajectories)
            transitions = [t for traj in trajectories for t in traj.transitions]

            if cfg.param_whitelist is not None:
                wl = set(cfg.param_whitelist)
                for name, p in self.model.named_parameters():
                    p.requires_grad = name in wl
            trainable_params = [p for p in self.model.parameters() if p.requires_grad]
            if not trainable_params:
                raise PPOUpdateGateError("empty trainable parameter set")

            opt = optimizer if optimizer is not None else torch.optim.Adam(
                trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay
            )
            rng = random.Random(cfg.seed)
            torch.manual_seed(cfg.seed)

            updates = 0
            early_stopped_kl = False
            step_logs = []

            for ep in range(1, cfg.ppo_epochs + 1):
                order = list(range(len(transitions)))
                rng.shuffle(order)
                for start in range(0, len(order), cfg.batch_size):
                    if updates >= cfg.max_updates:
                        raise PPOUpdateGateError(f"update budget exceeded: max_updates={cfg.max_updates}")
                    idx = order[start : start + cfg.batch_size]
                    batch = _collate_transitions([transitions[i] for i in idx])
                    adv = batch["advantages"]
                    if cfg.normalize_advantages and adv.numel() > 1:
                        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

                    self.model.train()
                    opt.zero_grad()
                    new_lp_all, cat_lp, _, values = self.model.policy_distribution(
                        batch["states"], batch["candidates"], batch["ids"],
                        categories=batch["categories"], mask=batch["mask"],
                        category_mix_eps=cfg.category_mix_eps,
                    )
                    new_lp = new_lp_all.gather(1, batch["actions"][:, None]).squeeze(1)
                    action_ent, cat_ent = _policy_entropies(new_lp_all, cat_lp, batch["mask"])

                    ppo_out = rlc.ppo_clip_loss(
                        new_lp, batch["old_log_probs"], adv, values, batch["returns"],
                        clip_eps=cfg.clip_eps, vf_coef=cfg.vf_coef, ent_coef=cfg.ent_coef,
                        entropy=action_ent,
                    )
                    loss = ppo_out["total_loss"]
                    if not torch.isfinite(loss).item():
                        raise PPOUpdateGateError("non-finite PPO total loss")

                    loss.backward()
                    if _inject_nan_after_step is not None and updates == _inject_nan_after_step:
                        trainable_params[0].grad.fill_(float("nan"))

                    for p in trainable_params:
                        if p.grad is not None and not torch.isfinite(p.grad).all().item():
                            raise PPOUpdateGateError("non-finite gradient detected during PPO update")

                    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=cfg.max_grad_norm).item())
                    if not math.isfinite(grad_norm):
                        raise PPOUpdateGateError("non-finite clipped grad_norm")

                    approx_kl = float(ppo_out["approx_kl"].item())
                    if approx_kl > cfg.target_kl:
                        early_stopped_kl = True
                        break

                    opt.step()
                    updates += 1
                    step_logs.append({
                        "step": updates,
                        "epoch": ep,
                        "total_loss": round(float(loss.item()), 6),
                        "policy_loss": round(float(ppo_out["policy_loss"].item()), 6),
                        "value_loss": round(float(ppo_out["value_loss"].item()), 6),
                        "action_entropy": round(float(action_ent.mean().item()), 6),
                        "category_entropy": round(float(cat_ent.mean().item()), 6),
                        "approx_kl": round(approx_kl, 6),
                        "clip_fraction": round(float(ppo_out["clip_fraction"].item()), 6),
                        "grad_norm": round(grad_norm, 6),
                    })
                if early_stopped_kl:
                    break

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
                if not deck_signature:
                    raise PPOUpdateGateError("deck_signature required when saving checkpoint")
                payload = {
                    "arena_version": arena.HIERARCHICAL_FORMAT_VERSION,
                    "decision_protocol_version": arena.DECISION_PROTOCOL_VERSION,
                    "action_encoding_version": arena.ACTION_ENCODING_VERSION,
                    "feature_schema_version": self.model.feature_schema_version,
                    "policy_arch_version": self.model.policy_arch_version,
                    "deck_signature": deck_signature,
                    "deck_pool": ["synthetic"],
                    "card_vocab": list(self.model.card_vocab),
                    "model": self.model.state_dict(),
                }
                atomic_save_checkpoint(payload, save_checkpoint_path)

            self.total_updates_executed = new_total_updates
            return result
        except BaseException:
            self.model.load_state_dict(rollback_state)
            for name, p in self.model.named_parameters():
                p.grad = None if orig_grads[name] is None else orig_grads[name].clone()
            if optimizer is not None and saved_opt_state is not None:
                optimizer.load_state_dict(saved_opt_state)
            self.total_updates_executed = saved_total_updates
            torch.set_rng_state(saved_torch_rng)
            if saved_cuda_rng is not None:
                torch.cuda.set_rng_state_all(saved_cuda_rng)
            random.setstate(saved_py_rng)
            np.random.set_state(saved_np_rng)
            for mod, mode in orig_module_modes:
                mod.training = mode
            raise
        finally:
            for name, p in self.model.named_parameters():
                p.requires_grad = orig_req_grad[name]
