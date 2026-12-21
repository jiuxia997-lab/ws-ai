"""Evaluation only. Sample once through ArenaDriver after mixing full action probabilities."""
import math

import torch
from torch import nn


class PolicyMean(nn.Module):
    def __init__(self, left, right):
        super().__init__()
        for attr in ("card_vocab", "card_lookup", "feature_schema_version", "action_encoding",
                     "policy_arch_version", "yesno_mode", "attack_risk_version",
                     "candidate_residual_version", "placement_mode", "clock_isolation_version",
                     "direct_clock_version"):
            value = getattr(left, attr)
            if value != getattr(right, attr):
                raise ValueError("policy mismatch: " + attr)
            setattr(self, attr, value)
        if (self.direct_clock_version != 1 or self.placement_mode != 1 or
                self.yesno_mode != "learned_v1" or left.training or right.training):
            raise ValueError("requires frozen protected policies")
        self.left = left
        self.right = right
        self.register_buffer("action_mean_v1", torch.tensor([0.5, 0.5]))
        self.eval()

    def policy_distribution(self, states, candidates, card_ids, *, categories, mask,
                            category_mix_eps=0.0, yesno_v1=None):
        if (self.training or self.left.training or self.right.training
                or torch.is_grad_enabled() or category_mix_eps != 0.0):
            raise ValueError("evaluation only, no exploration")
        inputs = dict(categories=categories, mask=mask, yesno_v1=yesno_v1)
        a, ca, _, va = self.left.policy_distribution(states, candidates, card_ids, **inputs)
        b, cb, _, vb = self.right.policy_distribution(states, candidates, card_ids, **inputs)
        if not torch.equal(torch.isneginf(a), torch.isneginf(b)):
            raise ValueError("inconsistent action support")
        lp = torch.logaddexp(a, b) - math.log(2)
        cat = torch.logaddexp(ca, cb) - math.log(2)
        # Conditional probabilities follow from the joint mixture, not a second mean.
        denom = cat.gather(1, categories.clamp(0, cat.shape[1] - 1))
        within = torch.where(mask & torch.isfinite(denom), lp - denom, 0.)
        return lp, cat, within, (va + vb) * 0.5
