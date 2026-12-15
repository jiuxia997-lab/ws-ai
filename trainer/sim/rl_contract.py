"""R44 Phase 6: PPO-Clip + GAE RL data contract, decision-interval builder, and batch admission gate.

Strictly read-only / mathematical specification. Contains NO optimizer updates.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F


REQUIRED_ROW_FIELDS = (
    "state",
    "action",
    "action_mask",
    "behavior_log_prob",
    "value",
    "reward",
    "next_state",
    "terminated",
    "truncated",
    "return",
    "advantage",
    "policy_version",
    "decision_type",
)

REQUIRED_META_FIELDS = (
    "episode_id",
    "seat",
    "step_index",
    "model_sha256",
    "policy_arch_version",
    "feature_schema_version",
    "seed",
    "opponent_id",
    "game_result",
)

DEFAULT_MIN_PPO_EPISODES = 64


@dataclass(frozen=True)
class RLEpisodeMeta:
    episode_id: str
    seat: int
    model_sha256: str
    policy_arch_version: str
    feature_schema_version: int
    seed: int
    opponent_id: str
    game_result: int  # +1 win, -1 loss for `seat`

    def validate(self):
        if not isinstance(self.episode_id, str) or not self.episode_id:
            raise ValueError("invalid episode_id")
        if self.seat not in (1, 2):
            raise ValueError("seat must be 1 or 2")
        if not isinstance(self.model_sha256, str) or not self.model_sha256:
            raise ValueError("missing model_sha256")
        if not isinstance(self.policy_arch_version, str) or not self.policy_arch_version:
            raise ValueError("missing policy_arch_version")
        if type(self.feature_schema_version) is not int or self.feature_schema_version < 1:
            raise ValueError("invalid feature_schema_version")
        if type(self.seed) is not int:
            raise ValueError("invalid seed")
        if not isinstance(self.opponent_id, str) or not self.opponent_id:
            raise ValueError("missing opponent_id")
        if self.game_result not in (-1, 1):
            raise ValueError("game_result must be -1 or +1 for complete RL episodes")


@dataclass(frozen=True)
class RLTransition:
    # 13 mandatory row-level fields
    state: tuple[float, ...]
    action: int
    action_mask: tuple[bool, ...]
    behavior_log_prob: float
    value: float
    reward: float
    next_state: tuple[float, ...] | None
    terminated: bool
    truncated: bool
    return_value: float
    advantage: float
    policy_version: str
    decision_type: str
    # Step & interval provenance
    step_index: int
    raw_seq: int
    interval_steps: int
    categories: tuple[int, ...] | None = None

    def to_dict(self, meta: RLEpisodeMeta) -> dict[str, Any]:
        return {
            "state": list(self.state),
            "action": self.action,
            "action_mask": list(self.action_mask),
            "behavior_log_prob": self.behavior_log_prob,
            "value": self.value,
            "reward": self.reward,
            "next_state": list(self.next_state) if self.next_state is not None else None,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "return": self.return_value,
            "advantage": self.advantage,
            "policy_version": self.policy_version,
            "decision_type": self.decision_type,
            "episode_id": meta.episode_id,
            "seat": meta.seat,
            "step_index": self.step_index,
            "model_sha256": meta.model_sha256,
            "policy_arch_version": meta.policy_arch_version,
            "feature_schema_version": meta.feature_schema_version,
            "seed": meta.seed,
            "opponent_id": meta.opponent_id,
            "game_result": meta.game_result,
            "raw_seq": self.raw_seq,
            "interval_steps": self.interval_steps,
            "categories": list(self.categories) if self.categories is not None else None,
        }


@dataclass(frozen=True)
class RLTrajectory:
    meta: RLEpisodeMeta
    transitions: tuple[RLTransition, ...]
    gamma: float
    lam: float
    use_env_step_discount: bool = False


def compute_gae(
    rewards: list[float],
    values: list[float],
    terminated: list[bool],
    truncated: list[bool],
    *,
    gamma: float = 0.99,
    lam: float = 0.95,
    interval_discounts: list[float] | None = None,
) -> tuple[list[float], list[float]]:
    """Compute GAE advantages and target returns over a learner decision sequence.

    Strictly forbids unverified truncated steps unless explicitly handled upstream.
    """
    n = len(rewards)
    if not (len(values) == len(terminated) == len(truncated) == n) or n == 0:
        raise ValueError("mismatched or empty GAE input sequences")
    if any(truncated):
        raise ValueError("truncated trajectories are forbidden from formal GAE/RL batches")
    discounts = interval_discounts if interval_discounts is not None else [gamma] * n
    advantages = [0.0] * n
    returns = [0.0] * n
    gae = 0.0
    for t in range(n - 1, -1, -1):
        if terminated[t]:
            next_v = 0.0
            non_terminal = 0.0
        else:
            if t + 1 >= n:
                raise ValueError("non-terminal final step without bootstrap value")
            next_v = values[t + 1]
            non_terminal = 1.0
        disc = discounts[t]
        delta = rewards[t] + disc * next_v * non_terminal - values[t]
        gae = delta + disc * lam * non_terminal * gae
        advantages[t] = gae
        returns[t] = gae + values[t]
    return advantages, returns


def build_learner_trajectory(
    record: dict[str, Any],
    *,
    gamma: float = 0.99,
    lam: float = 0.95,
    use_env_step_discount: bool = False,
) -> RLTrajectory:
    """Convert an admitted Layered-v2 episode record into a validated learner-seat RLTrajectory.

    Explicitly constructs learner decision intervals across opponent/aux-teacher/forced rows so
    `next_state` is always the learner's next model decision state (never the next raw JSON row).
    """
    lv2 = record.get("layered_v2") or {}
    if not lv2.get("admitted"):
        raise ValueError("only Layered-v2 admitted episodes can enter RL trajectory construction")
    if record.get("truncated") or not record.get("terminated"):
        raise ValueError("truncated or non-terminated episodes cannot enter formal RL batches")
    if record.get("exception"):
        raise ValueError("episode with exception cannot enter RL batches")

    job = record["job"]
    seat = job["seat"]
    winner = record.get("winner")
    if winner not in (1, 2):
        raise ValueError("missing valid terminal winner")
    game_result = 1 if winner == seat else -1
    if record.get("reward") != game_result:
        raise ValueError("episode reward does not match seat-attributed winner")

    rows = record["rows"]
    actor_indices = record.get("actor_rows") or []
    if not actor_indices:
        raise ValueError("empty actor_rows")

    # Verify strict seat & teacher isolation before building intervals
    for idx in actor_indices:
        r = rows[idx]
        if r.get("source") != "model" or r.get("seat") != seat or r.get("seat_role") != "learner":
            raise ValueError(f"contaminated actor row at seq={idx}: source={r.get('source')}, seat={r.get('seat')}")
        if "value" not in r:
            raise ValueError(f"missing critic value at seq={idx} (required for PPO/GAE contract)")

    opponent_id = (
        f"selfplay:{job.get('weights', '')[:12]}"
        if job.get("opponent_mode") == "selfplay"
        else f"heuristic:{job.get('opponent_mode', 'unknown')}"
    )
    meta = RLEpisodeMeta(
        episode_id=job["episode"],
        seat=seat,
        model_sha256=job["policy"],
        policy_arch_version=job.get("policy_arch_version", "flat_v1"),
        feature_schema_version=job.get("feature_schema_version", 1),
        seed=job["seed"],
        opponent_id=opponent_id,
        game_result=game_result,
    )
    meta.validate()

    num_steps = len(actor_indices)
    policy_version = f"{meta.policy_arch_version}:{job['weights'][:16]}"
    interval_rewards = [0.0] * num_steps
    interval_rewards[-1] = float(game_result)
    values = [float(rows[idx]["value"]) for idx in actor_indices]
    terminated_flags = [t == num_steps - 1 for t in range(num_steps)]
    truncated_flags = [False] * num_steps

    interval_steps_list = []
    for t, seq_idx in enumerate(actor_indices):
        end_seq = actor_indices[t + 1] if t + 1 < num_steps else len(rows)
        interval_steps_list.append(max(1, end_seq - seq_idx))

    discounts = [gamma ** k for k in interval_steps_list] if use_env_step_discount else [gamma] * num_steps
    advantages, returns = compute_gae(
        interval_rewards, values, terminated_flags, truncated_flags,
        gamma=gamma, lam=lam, interval_discounts=discounts,
    )

    transitions = []
    for t, seq_idx in enumerate(actor_indices):
        r = rows[seq_idx]
        next_state = tuple(rows[actor_indices[t + 1]]["state"]) if t + 1 < num_steps else None
        tr = RLTransition(
            state=tuple(r["state"]),
            action=int(r["index"]),
            action_mask=tuple(bool(x) for x in r["mask"]),
            behavior_log_prob=float(r["log_prob"]),
            value=values[t],
            reward=interval_rewards[t],
            next_state=next_state,
            terminated=terminated_flags[t],
            truncated=False,
            return_value=returns[t],
            advantage=advantages[t],
            policy_version=policy_version,
            decision_type=str(r["t"]),
            step_index=t,
            raw_seq=seq_idx,
            interval_steps=interval_steps_list[t],
            categories=tuple(r["categories"]) if "categories" in r else None,
        )
        validate_transition(tr, meta)
        transitions.append(tr)

    return RLTrajectory(
        meta=meta,
        transitions=tuple(transitions),
        gamma=gamma,
        lam=lam,
        use_env_step_discount=use_env_step_discount,
    )


def validate_transition(tr: RLTransition, meta: RLEpisodeMeta):
    """Validate all 13 mandatory row fields and metadata consistency."""
    meta.validate()
    if not tr.state or not all(math.isfinite(x) for x in tr.state):
        raise ValueError("invalid or non-finite state")
    if not tr.action_mask or not (0 <= tr.action < len(tr.action_mask)):
        raise ValueError("action out of action_mask bounds")
    if not tr.action_mask[tr.action]:
        raise ValueError("selected action is masked out")
    if not math.isfinite(tr.behavior_log_prob) or tr.behavior_log_prob > 1e-6:
        raise ValueError("invalid behavior_log_prob")
    if not all(math.isfinite(x) for x in (tr.value, tr.reward, tr.return_value, tr.advantage)):
        raise ValueError("non-finite scalar RL field")
    if tr.truncated:
        raise ValueError("truncated transition forbidden in formal RL batch")
    if tr.terminated and tr.next_state is not None:
        raise ValueError("terminal transition must have next_state=None")
    if not tr.terminated and (tr.next_state is None or len(tr.next_state) != len(tr.state)):
        raise ValueError("non-terminal transition requires valid next_state of matching dimension")
    if not tr.policy_version or not tr.decision_type:
        raise ValueError("missing policy_version or decision_type")
    if tr.interval_steps < 1:
        raise ValueError("interval_steps must be >= 1")


def ppo_clip_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    values: torch.Tensor,
    returns: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    entropy: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Pure PPO-Clip + Critic objective for mathematical verification (never updates weights)."""
    log_ratio = new_log_probs - old_log_probs
    ratio = torch.exp(log_ratio)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()
    value_loss = 0.5 * F.smooth_l1_loss(values, returns)
    ent_term = entropy.mean() if entropy is not None else torch.tensor(0.0, device=values.device)
    total_loss = policy_loss + vf_coef * value_loss - ent_coef * ent_term
    with torch.no_grad():
        approx_kl = ((ratio - 1.0) - log_ratio).mean()
        clip_fraction = ((ratio - 1.0).abs() > clip_eps).float().mean()
    return {
        "total_loss": total_loss,
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": ent_term,
        "approx_kl": approx_kl,
        "clip_fraction": clip_fraction,
    }


def validate_ppo_batch(
    trajectories: list[RLTrajectory],
    *,
    min_episodes: int = DEFAULT_MIN_PPO_EPISODES,
    expected_policy_version: str | None = None,
) -> dict[str, Any]:
    """Verify PPO update admission criteria and return episode-clustered batch diagnostics."""
    if not trajectories:
        raise ValueError("empty PPO batch")
    seen_episodes = set()
    seeds = set()
    opponents = Counter()
    outcomes = Counter()
    policy_versions = Counter()
    decision_types = Counter()
    ep_lengths = []

    for traj in trajectories:
        traj.meta.validate()
        if traj.meta.episode_id in seen_episodes:
            raise ValueError(f"duplicate episode_id: {traj.meta.episode_id}")
        seen_episodes.add(traj.meta.episode_id)
        if not traj.transitions:
            raise ValueError(f"empty trajectory: {traj.meta.episode_id}")

        # Recompute GAE independently (matching trajectory's discount mode) and verify within 1e-5
        rewards = [t.reward for t in traj.transitions]
        values = [t.value for t in traj.transitions]
        terminated = [t.terminated for t in traj.transitions]
        truncated = [t.truncated for t in traj.transitions]
        discounts = (
            [traj.gamma ** t.interval_steps for t in traj.transitions]
            if traj.use_env_step_discount else None
        )
        re_adv, re_ret = compute_gae(
            rewards, values, terminated, truncated,
            gamma=traj.gamma, lam=traj.lam, interval_discounts=discounts,
        )
        for tr, a_re, r_re in zip(traj.transitions, re_adv, re_ret, strict=True):
            validate_transition(tr, traj.meta)
            if expected_policy_version is not None and tr.policy_version != expected_policy_version:
                raise ValueError(f"policy_version mismatch: {tr.policy_version} != {expected_policy_version}")
            if abs(tr.advantage - a_re) > 1e-5 or abs(tr.return_value - r_re) > 1e-5:
                raise ValueError("GAE advantage/return recomputation mismatch")
            policy_versions[tr.policy_version] += 1
            decision_types[tr.decision_type] += 1

        seeds.add(traj.meta.seed)
        opponents[traj.meta.opponent_id] += 1
        outcomes["win" if traj.meta.game_result == 1 else "loss"] += 1
        ep_lengths.append(len(traj.transitions))

    if len(trajectories) < min_episodes:
        raise ValueError(f"insufficient complete episodes: {len(trajectories)} < {min_episodes}")

    # Kish effective sample size clustered at episode granularity: (sum n_i)^2 / sum(n_i^2)
    total_rows = sum(ep_lengths)
    sum_sq = sum(n * n for n in ep_lengths)
    effective_episodes = (total_rows * total_rows) / sum_sq if sum_sq else 0.0

    return {
        "admitted_for_ppo_contract": True,
        "episode_count": len(trajectories),
        "total_transitions": total_rows,
        "unique_seeds": len(seeds),
        "opponent_distribution": dict(opponents),
        "win_loss_distribution": dict(outcomes),
        "policy_versions": dict(policy_versions),
        "decision_type_counts": dict(decision_types),
        "episode_clustered_ess": round(effective_episodes, 2),
    }
