"""Frozen evaluation only: restore choose policy, leaving other actions and value alone."""
import torch
from torch import nn

import arena


class ChoosePolicy(nn.Module):
    def __init__(self, primary, reference):
        super().__init__()
        for attr in ("card_vocab", "card_lookup", "feature_schema_version", "action_encoding",
                     "policy_arch_version", "yesno_mode", "attack_risk_version",
                     "candidate_residual_version", "placement_mode", "clock_isolation_version",
                     "direct_clock_version"):
            value = getattr(primary, attr)
            if value != getattr(reference, attr):
                raise ValueError("policy mismatch: " + attr)
            setattr(self, attr, value)
        if (self.direct_clock_version != 1 or self.placement_mode != 1 or
                self.yesno_mode != "learned_v1" or primary.training or reference.training):
            raise ValueError("requires frozen protected policies")
        self.primary = primary
        self.reference = reference
        self.register_buffer("choose_only_v1", torch.tensor(1))
        self.eval()

    def policy_distribution(self, states, candidates, card_ids, *, categories, mask,
                            category_mix_eps=0.0, yesno_v1=None):
        if (self.training or self.primary.training or self.reference.training
                or torch.is_grad_enabled() or category_mix_eps != 0.0):
            raise ValueError("frozen evaluation only")
        start = arena.features.STATE_DIM
        flags = states[:, start:start + len(arena.DECISIONS)]
        flag = flags[:, arena.DECISIONS.index("choose")]
        choose = flag == 1
        # slot_place shares choose_select, but has its own negative slot priors.
        select = categories == arena.CATEGORY_INDEX["choose_select"]
        skip = categories == arena.CATEGORY_INDEX["choose_skip"]
        prior = candidates[:, :, arena.PRIOR_COLUMN]
        slot = (prior == -1) | (prior == -3)
        valid = torch.where(choose[:, None], (select | skip) & ~slot, ~skip & (~select | slot))
        if (not ((flag == 0) | (choose & (flags.abs().sum(1) == 1))).all()
                or not mask.any(1).all() or not (valid | ~mask).all()):
            raise ValueError("inconsistent choose encoding")
        inputs = dict(categories=categories, mask=mask, yesno_v1=yesno_v1)
        base = self.primary.policy_distribution(states, candidates, card_ids, **inputs)
        if not choose.any():
            return base
        ref = self.reference.policy_distribution(states, candidates, card_ids, **inputs)
        if not torch.equal(torch.isneginf(base[0]), torch.isneginf(ref[0])):
            raise ValueError("inconsistent action support")
        # Return the entire joint, category and conditional distributions.
        # The normal driver samples exactly once, with its existing RNG.
        return (*[torch.where(choose[:, None], ref[i], base[i]) for i in range(3)], base[3])
