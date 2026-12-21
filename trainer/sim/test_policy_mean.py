"""No game or optimizer needed. Run with tools and trainer/sim on PYTHONPATH."""
import unittest
from unittest.mock import patch

import torch

from r115_policy_mean import PolicyMean


class Fixture(torch.nn.Module):
    card_vocab = ("card",)
    card_lookup = {"card": 1}
    feature_schema_version = action_encoding = 2
    policy_arch_version = "hierarchical_v1"
    yesno_mode = "learned_v1"
    placement_mode = direct_clock_version = 1
    attack_risk_version = candidate_residual_version = clock_isolation_version = 0

    def __init__(self, probs):
        super().__init__()
        self.p = torch.tensor([probs])
        self.eval()

    def policy_distribution(self, states, candidates, ids, *, categories, mask, yesno_v1):
        probs = self.p.gather(1, ids)
        cats = torch.zeros(1, 2).scatter_add_(1, categories, probs)
        return probs.log(), cats.log(), None, torch.zeros(1)


class TestMean(unittest.TestCase):
    def setUp(self):
        self.a = Fixture([.75, .05, .20, 0.])
        self.b = Fixture([.02, .18, .80, 0.])
        self.c = PolicyMean(self.a, self.b)

    def score(self, order, eps=0.):
        idx = torch.tensor([order])
        return self.c.policy_distribution(None, None, idx, mask=idx != 3,
                                          categories=(idx == 2).long(), category_mix_eps=eps)

    @torch.inference_mode()
    def test_joint_and_reorder(self):
        for order in [[0,1,2,3], [2,3,1,0]]:
            with patch("torch.multinomial", side_effect=AssertionError("nested sampling")):
                lp, cat, within, _ = self.score(order)
            expected = torch.tensor([[.385, .115, .5, 0.]])[:, order]
            torch.testing.assert_close(lp.exp(), expected)
            torch.testing.assert_close(cat.exp(), torch.tensor([[.5, .5]]))
            valid = expected > 0
            recomposed = (cat.gather(1, (torch.tensor([order]) == 2).long()) + within).exp()
            torch.testing.assert_close(recomposed[valid], expected[valid])

    def test_reject(self):
        with self.assertRaises(ValueError):
            self.score([0,1,2,3])
        with torch.inference_mode():
            with self.assertRaises(ValueError):
                self.score([0,1,2,3], .05)
            self.b.p[0, 1] = 0
            with self.assertRaises(ValueError):
                self.score([0,1,2,3])
        self.b.card_vocab = ("different",)
        with self.assertRaises(ValueError):
            PolicyMean(self.a, self.b)
