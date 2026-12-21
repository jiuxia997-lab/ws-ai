"""R44/R46: PPO-Clip + GAE RL data contract, standalone 20-field RLTransition, and batch admission gate.

Strictly read-only / mathematical specification. Contains NO optimizer updates.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Any

import torch
import yesno_policy as yn
import torch.nn.functional as F

import arena


REQUIRED_ROW_FIELDS = (
    "episode_id",
    "step_index",
    "seat",
    "state",
    "action",
    "candidates",
    "card_ids",
    "action_mask",
    "decision_type",
    "behavior_log_prob",
    "value",
    "reward",
    "next_state",
    "terminated",
    "truncated",
    "return",
    "advantage",
    "policy_version",
    "feature_schema_version",
    "policy_arch_version",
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
    category_mix_eps: float = 0.0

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
        if not (0.0 <= float(self.category_mix_eps) <= 1.0):
            raise ValueError("category_mix_eps must be in [0, 1]")


@dataclass(frozen=True)
class RLTransition:
    # Full standalone 20-field RL transition schema (P1-C complete)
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
    step_index: int
    raw_seq: int
    interval_steps: int
    # Candidate & provenance fields required for standalone PPO log_prob recomputation
    candidates: tuple[tuple[float, ...], ...] = ()
    card_ids: tuple[int, ...] = ()
    categories: tuple[int, ...] | None = None
    menu: tuple[tuple[Any, ...], ...] = ()
    episode_id: str = ""
    seat: int = 1
    feature_schema_version: int = arena.FEATURE_SCHEMA_V2
    policy_arch_version: str = arena.POLICY_ARCH_HIERARCHICAL_V1
    category_mix_eps: float = 0.0

    yesno_v1: tuple[int, ...] | None = None

    @property
    def old_log_prob(self) -> float:
        return self.behavior_log_prob

    @property
    def old_value(self) -> float:
        return self.value

    def to_dict(self, meta: RLEpisodeMeta) -> dict[str, Any]:
        return {
            "episode_id": meta.episode_id,
            "step_index": self.step_index,
            "seat": meta.seat,
            "state": list(self.state),
            "action": self.action,
            "candidates": [list(c) for c in self.candidates],
            "card_ids": list(self.card_ids),
            "action_mask": list(self.action_mask),
            "categories": list(self.categories) if self.categories is not None else None,
            "menu": [list(m) for m in self.menu],
            "decision_type": self.decision_type,
            "behavior_log_prob": self.behavior_log_prob,
            "old_log_prob": self.behavior_log_prob,
            "value": self.value,
            "old_value": self.value,
            "reward": self.reward,
            "next_state": list(self.next_state) if self.next_state is not None else None,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "return": self.return_value,
            "advantage": self.advantage,
            "policy_version": self.policy_version,
            "feature_schema_version": meta.feature_schema_version,
            "policy_arch_version": meta.policy_arch_version,
            "category_mix_eps": self.category_mix_eps,
            "model_sha256": meta.model_sha256,
            "seed": meta.seed,
            "opponent_id": meta.opponent_id,
            "game_result": meta.game_result,
            **({"yesno_v1": list(self.yesno_v1)} if self.yesno_v1 is not None else {}),
            "raw_seq": self.raw_seq,
            "interval_steps": self.interval_steps,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RLTransition":
        if not isinstance(d, dict):
            raise ValueError("RLTransition dict must be a mapping")

        def _req(name: str):
            if name not in d:
                raise ValueError(f"missing required RLTransition field: {name}")
            return d[name]

        def _req_bool(val: Any, name: str) -> bool:
            if type(val) is not bool:
                raise ValueError(f"RLTransition field '{name}' must be bool, got {type(val).__name__}")
            return val

        def _req_int(val: Any, name: str) -> int:
            if type(val) is not int:
                raise ValueError(f"RLTransition field '{name}' must be int (not bool/float/str), got {type(val).__name__}")
            return val

        def _req_finite_num(val: Any, name: str) -> float:
            if type(val) not in (int, float):
                raise ValueError(f"RLTransition field '{name}' must be finite int/float, got {type(val).__name__}")
            f = float(val)
            if not math.isfinite(f):
                raise ValueError(f"RLTransition field '{name}' must be finite, got {val!r}")
            return f

        def _req_nonempty_str(val: Any, name: str) -> str:
            if type(val) is not str or not val:
                raise ValueError(f"RLTransition field '{name}' must be non-empty str")
            return val

        def _req_seq(val: Any, name: str):
            if not isinstance(val, (list, tuple)):
                raise ValueError(f"RLTransition field '{name}' must be list/tuple, got {type(val).__name__}")
            return val

        # Explicit alias handling without eager KeyError, implicit coercion, or silent defaults
        has_blp, has_olp = "behavior_log_prob" in d, "old_log_prob" in d
        if has_blp and has_olp:
            blp_a = _req_finite_num(d["behavior_log_prob"], "behavior_log_prob")
            blp_b = _req_finite_num(d["old_log_prob"], "old_log_prob")
            if abs(blp_a - blp_b) > 1e-9:
                raise ValueError("conflicting behavior_log_prob and old_log_prob")
            blp = blp_a
        elif has_blp:
            blp = _req_finite_num(d["behavior_log_prob"], "behavior_log_prob")
        elif has_olp:
            blp = _req_finite_num(d["old_log_prob"], "old_log_prob")
        else:
            raise ValueError("missing required RLTransition field: behavior_log_prob")

        has_val, has_oval = "value" in d, "old_value" in d
        if has_val and has_oval:
            val_a = _req_finite_num(d["value"], "value")
            val_b = _req_finite_num(d["old_value"], "old_value")
            if abs(val_a - val_b) > 1e-9:
                raise ValueError("conflicting value and old_value")
            val = val_a
        elif has_val:
            val = _req_finite_num(d["value"], "value")
        elif has_oval:
            val = _req_finite_num(d["old_value"], "old_value")
        else:
            raise ValueError("missing required RLTransition field: value")

        episode_id = _req_nonempty_str(_req("episode_id"), "episode_id")
        seat = _req_int(_req("seat"), "seat")
        if seat not in (1, 2):
            raise ValueError("invalid seat in RLTransition")
        fsv = _req_int(_req("feature_schema_version"), "feature_schema_version")
        if fsv < 1:
            raise ValueError("invalid feature_schema_version in RLTransition")
        pav = _req_nonempty_str(_req("policy_arch_version"), "policy_arch_version")
        mix_eps = _req_finite_num(_req("category_mix_eps"), "category_mix_eps")
        if not (0.0 <= mix_eps <= 1.0):
            raise ValueError("invalid category_mix_eps in RLTransition")

        state_seq = _req_seq(_req("state"), "state")
        state = tuple(_req_finite_num(x, "state[]") for x in state_seq)

        next_s_raw = _req("next_state")
        if next_s_raw is None:
            next_state = None
        else:
            next_s_seq = _req_seq(next_s_raw, "next_state")
            next_state = tuple(_req_finite_num(x, "next_state[]") for x in next_s_seq)

        mask_seq = _req_seq(_req("action_mask"), "action_mask")
        action_mask = tuple(_req_bool(x, "action_mask[]") for x in mask_seq)

        cands_seq = _req_seq(_req("candidates"), "candidates")
        candidates = tuple(
            tuple(_req_finite_num(x, "candidates[][]") for x in _req_seq(row, "candidates[]"))
            for row in cands_seq
        )

        card_ids_seq = _req_seq(_req("card_ids"), "card_ids")
        card_ids = tuple(_req_int(x, "card_ids[]") for x in card_ids_seq)

        raw_cats = d.get("categories")
        if pav == arena.POLICY_ARCH_HIERARCHICAL_V1 and raw_cats is None:
            raise ValueError("missing required RLTransition field: categories for hierarchical_v1")
        categories = (
            tuple(_req_int(x, "categories[]") for x in _req_seq(raw_cats, "categories"))
            if raw_cats is not None else None
        )

        interval_steps = _req_int(_req("interval_steps"), "interval_steps")
        if interval_steps < 1:
            raise ValueError("RLTransition field 'interval_steps' must be positive int")

        return cls(
            state=state,
            action=_req_int(_req("action"), "action"),
            action_mask=action_mask,
            behavior_log_prob=blp,
            value=val,
            reward=_req_finite_num(_req("reward"), "reward"),
            next_state=next_state,
            terminated=_req_bool(_req("terminated"), "terminated"),
            truncated=_req_bool(_req("truncated"), "truncated"),
            return_value=_req_finite_num(_req("return"), "return"),
            advantage=_req_finite_num(_req("advantage"), "advantage"),
            policy_version=_req_nonempty_str(_req("policy_version"), "policy_version"),
            decision_type=_req_nonempty_str(_req("decision_type"), "decision_type"),
            step_index=_req_int(_req("step_index"), "step_index"),
            raw_seq=_req_int(_req("raw_seq"), "raw_seq"),
            interval_steps=interval_steps,
            candidates=candidates,
            card_ids=card_ids,
            categories=categories,
            yesno_v1=yn.validate(d["yesno_v1"]) if "yesno_v1" in d else None,
            menu=tuple(tuple(m) for m in d.get("menu", ())),
            episode_id=episode_id,
            seat=seat,
            feature_schema_version=fsv,
            policy_arch_version=pav,
            category_mix_eps=mix_eps,
        )


@dataclass(frozen=True)
class RLTrajectory:
    meta: RLEpisodeMeta
    transitions: tuple[RLTransition, ...]
    gamma: float
    lam: float
    use_env_step_discount: bool = False


def policy_version_tag(policy_arch_version: str, weights_sha: str, category_mix_eps: float = 0.0) -> str:
    return f"{policy_arch_version}:eps={float(category_mix_eps):.4f}:{weights_sha[:16]}"


@torch.inference_mode()
def recompute_transition_log_prob(model: arena.ArenaNet, tr: RLTransition) -> tuple[float, float]:
    """Independently recompute (log_prob, value) directly from a standalone RLTransition."""
    if not tr.candidates or len(tr.candidates) != len(tr.action_mask):
        raise ValueError("RLTransition missing candidates matching action_mask")
    if len(tr.card_ids) != len(tr.action_mask):
        raise ValueError("RLTransition missing card_ids matching action_mask")
    s = torch.tensor([tr.state], dtype=torch.float32)
    c = torch.tensor([tr.candidates], dtype=torch.float32)
    ids = torch.tensor([tr.card_ids], dtype=torch.long)
    mask = torch.tensor([tr.action_mask], dtype=torch.bool)
    cats = torch.tensor([tr.categories], dtype=torch.long) if tr.categories is not None else None
    logp, _, _, val = model.policy_distribution(
        s, c, ids, categories=cats, mask=mask, category_mix_eps=tr.category_mix_eps,
        yesno_v1=yn.batch([tr.yesno_v1]),
    )
    return float(logp[0, tr.action].item()), float(val[0].item())


@torch.inference_mode()
def recompute_trajectory_values_and_gae(
    model: arena.ArenaNet,
    traj: RLTrajectory,
    *,
    weights_sha: str,
) -> RLTrajectory:
    """Explicitly re-evaluate Critic values and GAE after a frozen-Actor Critic Warm-up.

    Verifies that Actor behavior_log_prob remained invariant (<= 1e-5) and binds the trajectory
    to the warmed-up model's policy_version so stale Critic values are never silently accepted.
    """
    model.eval()
    new_vals = []
    for tr in traj.transitions:
        re_lp, re_v = recompute_transition_log_prob(model, tr)
        if abs(re_lp - tr.behavior_log_prob) > 1e-5:
            raise ValueError("cannot recompute Critic values when Actor behavior_log_prob changed")
        new_vals.append(re_v)

    rewards = [t.reward for t in traj.transitions]
    terminated = [t.terminated for t in traj.transitions]
    truncated = [t.truncated for t in traj.transitions]
    discounts = (
        [traj.gamma ** t.interval_steps for t in traj.transitions]
        if traj.use_env_step_discount else None
    )
    advs, rets = compute_gae(
        rewards, new_vals, terminated, truncated,
        gamma=traj.gamma, lam=traj.lam, interval_discounts=discounts,
    )
    new_pver = policy_version_tag(model.policy_arch_version, weights_sha, traj.meta.category_mix_eps)
    new_meta = RLEpisodeMeta(
        episode_id=traj.meta.episode_id,
        seat=traj.meta.seat,
        model_sha256=weights_sha,
        policy_arch_version=traj.meta.policy_arch_version,
        feature_schema_version=traj.meta.feature_schema_version,
        seed=traj.meta.seed,
        opponent_id=traj.meta.opponent_id,
        game_result=traj.meta.game_result,
        category_mix_eps=traj.meta.category_mix_eps,
    )
    new_trs = []
    for tr, v, a, r in zip(traj.transitions, new_vals, advs, rets, strict=True):
        ntr = RLTransition(
            state=tr.state,
            action=tr.action,
            action_mask=tr.action_mask,
            behavior_log_prob=tr.behavior_log_prob,
            value=v,
            reward=tr.reward,
            next_state=tr.next_state,
            terminated=tr.terminated,
            truncated=tr.truncated,
            return_value=r,
            advantage=a,
            policy_version=new_pver,
            decision_type=tr.decision_type,
            step_index=tr.step_index,
            raw_seq=tr.raw_seq,
            interval_steps=tr.interval_steps,
            candidates=tr.candidates,
            card_ids=tr.card_ids,
            categories=tr.categories, yesno_v1=tr.yesno_v1,
            menu=tr.menu,
            episode_id=tr.episode_id,
            seat=tr.seat,
            feature_schema_version=tr.feature_schema_version,
            policy_arch_version=tr.policy_arch_version,
            category_mix_eps=tr.category_mix_eps,
        )
        validate_transition(ntr, new_meta)
        new_trs.append(ntr)
    return RLTrajectory(
        meta=new_meta,
        transitions=tuple(new_trs),
        gamma=traj.gamma,
        lam=traj.lam,
        use_env_step_discount=traj.use_env_step_discount,
    )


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
    history_sha: str | None = None,
) -> RLTrajectory:
    """Convert an admitted Layered-v2 episode record into a validated standalone RLTrajectory."""
    job_info = record.get("job") or {}
    if job_info.get("opponent_mode") == "history_train":
        import training_gate as gate
        if not (gate._is_hex64(history_sha) and job_info.get("opponent_policy") == history_sha
                and gate._is_hex64(job_info.get("opponent_weights"))
                and history_sha != job_info.get("policy")
                and job_info.get("plan") == gate.digest({k:v for k,v in job_info.items() if k != "plan"})
                and record.get("seal") == gate.digest({k:v for k,v in record.items() if k != "seal"})):
            raise ValueError("unbound historical opponent")
    elif (history_sha is not None or job_info.get("opponent_mode") == "frozen_eval"
          or "opponent_weights" in job_info or "opponent_policy" in job_info):
        raise ValueError("frozen opponent evaluation is not training data")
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

    for idx in actor_indices:
        r = rows[idx]
        if r.get("source") != "model" or r.get("seat") != seat or r.get("seat_role") != "learner":
            raise ValueError(f"contaminated actor row at seq={idx}: source={r.get('source')}, seat={r.get('seat')}")
        if "value" not in r:
            raise ValueError(f"missing critic value at seq={idx} (required for PPO/GAE contract)")

    mix_eps = float(job.get("category_mix_eps", 0.0))
    opponent_id = (
        f"history:{history_sha}" if history_sha is not None else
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
        category_mix_eps=mix_eps,
    )
    meta.validate()

    num_steps = len(actor_indices)
    pver = policy_version_tag(meta.policy_arch_version, job["weights"], mix_eps)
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
            policy_version=pver,
            decision_type=str(r["t"]),
            step_index=t,
            raw_seq=seq_idx,
            interval_steps=interval_steps_list[t],
            candidates=tuple(tuple(float(x) for x in c) for c in r["candidates"]),
            card_ids=tuple(int(x) for x in r["ids"]),
            yesno_v1=yn.validate(r["yesno_v1"]) if "yesno_v1" in r else None,
            categories=tuple(r["categories"]) if "categories" in r else None,
            menu=tuple(tuple(m) for m in r.get("menu", ())),
            episode_id=meta.episode_id,
            seat=meta.seat,
            feature_schema_version=meta.feature_schema_version,
            policy_arch_version=meta.policy_arch_version,
            category_mix_eps=float(r.get("category_mix_eps", mix_eps)),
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
    """Validate all 20 standalone fields and metadata consistency."""
    meta.validate()
    if tr.yesno_v1 is not None:
        yn.validate(tr.yesno_v1)
        if tr.decision_type != "yesno":
            raise ValueError("yesno_v1 outside yesno")
    if not tr.state or not all(math.isfinite(x) for x in tr.state):
        raise ValueError("invalid or non-finite state")
    if not tr.action_mask or not (0 <= tr.action < len(tr.action_mask)):
        raise ValueError("action out of action_mask bounds")
    if not tr.action_mask[tr.action]:
        raise ValueError("selected action is masked out")
    if len(tr.candidates) != len(tr.action_mask):
        raise ValueError("candidates length must match action_mask")
    if len(tr.card_ids) != len(tr.action_mask):
        raise ValueError("card_ids length must match action_mask")
    if any(not c or not all(math.isfinite(x) for x in c) for c in tr.candidates):
        raise ValueError("non-finite or empty candidate vector")
    if tr.policy_arch_version == arena.POLICY_ARCH_HIERARCHICAL_V1:
        if tr.categories is None or len(tr.categories) != len(tr.action_mask):
            raise ValueError("hierarchical transition requires categories matching action_mask")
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
    if abs(tr.category_mix_eps - meta.category_mix_eps) > 1e-9:
        raise ValueError("transition category_mix_eps mismatch with episode metadata")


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
        ratio_mean = ratio.mean()
        ratio_min = ratio.min()
        ratio_max = ratio.max()
    return {
        "total_loss": total_loss,
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": ent_term,
        "approx_kl": approx_kl,
        "clip_fraction": clip_fraction,
        "ratio_mean": ratio_mean,
        "ratio_min": ratio_min,
        "ratio_max": ratio_max,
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
