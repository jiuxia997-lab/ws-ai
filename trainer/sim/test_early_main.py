"""R113 episode-local PPO surrogate weighting."""
import unittest
from types import SimpleNamespace as NS

import torch

import ppo_trainer as ppo
import rl_contract as rc


class EarlyMainTests(unittest.TestCase):
    def test_boundary_and_shuffle(self):
        main, other = NS(decision_type="main_action"), NS(decision_type="yesno")
        episodes = [NS(transitions=[other]*19+[main, main]), NS(transitions=[main, other])]
        self.assertIsNone(ppo._early_main_weights(episodes, 1.0))
        for bad in [True, 0, 2, float("nan")]:
            with self.assertRaises(ppo.PPOUpdateGateError):
                ppo._early_main_weights(episodes, bad)
        w = ppo._early_main_weights(episodes, 1.5)
        self.assertEqual(w[[20, 21, 19, 22, 0]].tolist(), [1., 1.5, 1.5, 1., 1.])

    def test_only_surrogate(self):
        adv = torch.tensor([-2., 1., 2., -1.])
        adv = adv / adv.std(unbiased=False)
        ratio = torch.tensor([.6, 1.4, .7, 1.3])
        weights = torch.tensor([1.5, 1.5, 1., 1.])
        z = torch.zeros(4)
        def loss(a):
            return rc.ppo_clip_loss(ratio.log(), z, a, z, z+1, clip_eps=.15,
                                   vf_coef=.5, ent_coef=.01, entropy=z+.1)
        control, test = loss(adv), loss(adv*weights)
        expected = -torch.minimum(adv*ratio, adv*ratio.clamp(.85, 1.15))
        torch.testing.assert_close(test["policy_loss"], (expected*weights).mean())
        for key in ["value_loss", "entropy", "approx_kl", "clip_fraction"]:
            torch.testing.assert_close(test[key], control[key])
