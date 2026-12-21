"""Opt-in offline value residual. No actor, checkpoint or rollout format changes."""

import torch
from torch import nn

import arena

# card_features: level/cost/power/soul, colours and card types, then
# four posture fields (excluded), trait buckets, card ID buckets (excluded).
_PUBLIC = 13
_TRAITS = slice(17, 17 + arena.features.N_TRAIT_BINS)
WIDTH = _PUBLIC + arena.features.N_TRAIT_BINS


def hand_vector(*, state, menu, categories, mask, candidates):
    """Pool complete, unpadded Clock menus from an independently verified seat.

    Instance IDs are only used to check multiplicity. Completeness cannot
    be established from the saturated hand counter at 12 or more cards.
    """
    if len(state) not in (arena.STATE_DIM, arena.STATE_DIM_V2):
        raise ValueError("unknown state layout")
    if state[arena.features.STATE_DIM + arena.DECISIONS.index("clock")] != 1:
        raise ValueError("expected clock state")
    if not len(menu) == len(categories) == len(mask) == len(candidates):
        raise ValueError("unaligned clock menu")
    seen, cards, skips = set(), [], 0
    for action, category, legal, vector in zip(menu, categories, mask, candidates):
        if legal is not True or len(action) != 8 or type(category) is not int:
            raise ValueError("invalid clock option")
        uid = action[6]
        if category == arena.CATEGORY_INDEX["clock_skip"]:
            if list(action) != ["skip", None, None, None, None, None, None, 0]:
                raise ValueError("invalid skip")
            skips += 1
            continue
        if (category != arena.CATEGORY_INDEX["clock_card"] or type(uid) is not int
                or uid <= 0 or uid in seen
                or list(action) != ["clock", None, None, None, None, None, uid, 1]):
            raise ValueError("invalid clock instance")
        seen.add(uid)
        cards.append(list(vector[:_PUBLIC]) + list(vector[_TRAITS]))
    if skips != 1 or not 0 < len(cards) < 12 or not abs(state[3] * 12 - len(cards)) < 1e-5:
        raise ValueError("incomplete clock hand")
    x = torch.tensor(cards, dtype=torch.float32)
    if x.shape != (len(cards), WIDTH) or not torch.isfinite(x).all():
        raise ValueError("invalid public features")
    # Deterministic even under a permutation of the candidates. Scale by
    # opening hand size, not by sample count, to retain duplicate copies.
    return x.sort(dim=0).values.sum(dim=0) / 6


class ClockHandValue(nn.Module):
    """Separate zero-initialized Critic branch for audited Clock rows only."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(WIDTH))

    def forward(self, values, hands):
        if hands.shape != (*values.shape, WIDTH):
            raise ValueError("unaligned value batch")
        return values + hands @ self.weight


def _opening_mask(values, learner_step):
    if (learner_step.dtype != torch.long or learner_step.shape != values.shape
            or (learner_step < 0).any()):
        raise ValueError("invalid learner step")
    return learner_step == 0


class LaterClockHandValue(ClockHandValue):
    """Offline Clock rows only. Step zero is the learner's first action on either seat."""

    def forward(self, values, hands, learner_step):
        opening = _opening_mask(values, learner_step)
        return torch.where(opening, values, super().forward(values, hands))


class PhaseClockHandValue(nn.Module):
    """Offline Clock residual split by the learner's action history, not game turn."""

    def __init__(self):
        super().__init__()
        self.opening = ClockHandValue()
        self.later = ClockHandValue()

    def forward(self, values, hands, learner_step):
        return torch.where(_opening_mask(values, learner_step), self.opening(values, hands),
                           self.later(values, hands))
