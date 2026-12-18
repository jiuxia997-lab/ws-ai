"""Optional inference-only deployment scores for the existing Arena v2 menu."""
import math

import torch

import arena


def adjust_front(logp, menu, candidates, mask, *, bonus=0.0):
    """Shift open vs stronger odds within a hand instance, preserving group mass."""
    if bonus == 0:
        return logp
    if not 0 < bonus <= math.log(2):
        raise ValueError("front bonus must be between zero and log(2)")
    n = len(menu)
    if (logp.shape != (n,) or candidates.shape != (n, arena.ACTION_DIM_V2)
            or mask.shape != (n,) or mask.dtype != torch.bool):
        raise ValueError("expected one v2 action menu")
    # arena.encode_decision appends skip, slot flags, occupancy and defender features.
    occ = arena.features.CARD_DIM + 1 + len(arena.STAGE_ORDER)
    groups = {}
    for i, key in enumerate(menu):
        kind, uid, src, slot, dst, *_ = key
        if not mask[i] or kind != "play_char" or slot not in ("left", "mid", "right"):
            continue
        if type(uid) is not int or src != "hand" or slot != dst:
            raise ValueError("invalid hand instance or destination")
        row = candidates[i]
        if row[occ] or row[2] >= 1:  # Capped own power cannot establish a strict disadvantage.
            continue
        opened = row[occ + 1] == 0
        if not opened and row[occ + 3] * 16000 <= row[2] * 12000 + 1:
            continue
        groups.setdefault(uid, []).append((i, bool(opened)))
    result = logp.clone()
    for group in groups.values():
        if len({opened for _, opened in group}) < 2:
            continue
        idx = [i for i, _ in group]
        base = logp[idx]
        shifted = base + base.new_tensor([bonus if opened else 0 for _, opened in group])
        result[idx] = shifted.log_softmax(0) + base.logsumexp(0)
    return result


class FrontPositionDriver(arena.ArenaDriver):
    """Evaluation only. PPO and the standard driver retain the original policy."""

    def __init__(self, *args, front_bonus=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        if self.record or not 0 <= front_bonus <= math.log(2):
            raise ValueError("requires inference only and a bounded bonus")
        self.front_bonus = front_bonus

    @torch.inference_mode()
    def answer(self, req):
        if not self.front_bonus or req["t"] != "main_action" or (
                self.model_decisions is not None and req["t"] not in self.model_decisions):
            return super().answer(req)
        if (self.record or self.model is None or self.model.training
                or self.action_encoding != arena.ACTION_ENCODING_VERSION
                or self.feature_schema_version != arena.FEATURE_SCHEMA_V2
                or self.model.policy_arch_version != arena.POLICY_ARCH_HIERARCHICAL_V1):
            raise ValueError("requires a frozen hierarchical v2 evaluation model")
        actions = arena.enumerate_actions(self.eng, req)
        if len(actions) <= 1:
            return super().answer(req)
        state, cards = arena.observe(self.eng, req, actions, action_encoding=self.action_encoding,
                                     feature_schema_version=self.feature_schema_version)
        ids = torch.tensor([[self.card_lookup.get((a.card or {}).get("id"), 0) for a in actions]])
        cats = torch.tensor([arena.action_categories(req["t"], actions)])
        mask = torch.ones_like(cats, dtype=torch.bool)
        lp = self.model.policy_distribution(state[None], cards[None], ids, categories=cats,
                                            mask=mask, category_mix_eps=self.category_mix_eps)[0][0]
        scores = adjust_front(lp, [a.semantic_key for a in actions], cards, mask[0],
                              bonus=self.front_bonus)
        idx = scores.argmax() if self.greedy else torch.multinomial(scores.exp(), 1, generator=self.rng)
        self.decision_sources[req["t"], "front_eval"] += 1
        return actions[int(idx.item())].answer
