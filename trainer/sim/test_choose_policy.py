import unittest
import torch
import arena
from r119_choose_policy import ChoosePolicy
from test_policy_mean import Fixture


class Scores(Fixture):
    def policy_distribution(self, states, candidates, ids, **kwargs):
        scores = self.p.expand_as(ids).masked_fill(~kwargs["mask"], -torch.inf)
        return scores, scores + 1, scores + 2, scores[:, 0]


class ChooseOnlyTests(unittest.TestCase):
    def setUp(self):
        self.policy = ChoosePolicy(Scores([1., 2.]), Scores([3., 4.]))
        self.x = torch.zeros(3, arena.STATE_DIM_V2)
        self.x[0, arena.features.STATE_DIM + arena.DECISIONS.index("choose")] = 1
        self.c = torch.zeros(3, 2, arena.ACTION_DIM_V2)
        self.c[0, 1, arena.PRIOR_COLUMN] = -2
        self.c[1, :, arena.PRIOR_COLUMN] = torch.tensor([-1., -3.])
        idx = arena.CATEGORY_INDEX
        self.cat = torch.tensor([[idx["choose_select"], idx["choose_skip"]],
                                 [idx["choose_select"]]*2, [idx["main_pass"]]*2])
        self.mask = torch.ones_like(self.cat, dtype=torch.bool)

    def run_policy(self, eps=0.):
        return self.policy.policy_distribution(self.x, self.c, self.cat, categories=self.cat,
                                               mask=self.mask, category_mix_eps=eps)

    @torch.inference_mode()
    def test_mixed_menu_value_padding_and_rng(self):
        rng = torch.get_rng_state()
        self.mask[2, 1] = False
        *policies, value = self.run_policy()
        for i, scores in enumerate(policies):
            torch.testing.assert_close(scores, torch.tensor([[3., 4.], [1., 2.], [1., -torch.inf]]) + i)
        torch.testing.assert_close(value, torch.ones(3))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.cat[0, 1] = self.cat[0, 0]
        self.c[0, 1, arena.PRIOR_COLUMN] = 0
        self.assertEqual(self.run_policy()[0][0, 0], 3)

    def test_reject_ambiguous_or_training(self):
        with self.assertRaises(ValueError):
            self.run_policy()
        with torch.inference_mode():
            with self.assertRaises(ValueError):
                self.run_policy(.05)
            self.x[0].zero_()
            with self.assertRaises(ValueError):
                self.run_policy()
            self.mask[0].zero_()
            with self.assertRaises(ValueError):
                self.run_policy()
