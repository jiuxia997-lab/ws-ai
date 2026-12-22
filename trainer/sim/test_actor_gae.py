import unittest
from types import SimpleNamespace as NS

import torch

import ppo_trainer as ppo


def episode(w):
    return NS(gamma=.99, lam=.95, use_env_step_discount=False, meta=NS(game_result=w),
              transitions=[NS(value=v, reward=w if i == 2 else 0, terminated=i == 2,
                              truncated=False, advantage=42., return_=43.)
                           for i, v in enumerate([.3, -.1, .2])])


class ActorGAE(unittest.TestCase):
    def test_separate_episodes_and_unchanged_critic(self):
        pair = [episode(1), episode(-1)]
        before = repr(pair)
        self.assertIsNone(ppo._actor_advantage_override(pair, ppo.PPOConfig()))
        cfg = ppo.PPOConfig(actor_gae_lambda=.97)
        got = ppo._actor_advantage_override(pair, cfg)
        expected = []
        for w in (1, -1):
            # Independent forward expansion of lambda returns.
            expected += [.03*(-.1*.99 + .97*.99**2*.2) + .97**2*.99**2*w - .3,
                         .03*.99*.2 + .97*.99*w + .1, w-.2]
        torch.testing.assert_close(got, torch.tensor(expected))
        self.assertEqual(before, repr(pair))

    def test_fail_closed(self):
        cfg = ppo.PPOConfig(actor_gae_lambda=.97)
        for name, bad in [('actor_gae_lambda', True), ('actor_gae_lambda', .99),
                          ('actor_gae_lambda', float('nan')), ('early_main_coef', 1.5),
                          ('actor_mc_advantage', True), ('isolate_mirror_main', True)]:
            with self.assertRaises(ppo.PPOUpdateGateError):
                ppo._actor_advantage_override([episode(1)], ppo.PPOConfig(**{**vars(cfg), name: bad}))
        for name, bad in [('reward', 1), ('truncated', True), ('terminated', True),
                          ('gamma', 1), ('lam', .97), ('use_env_step_discount', True),
                          ('value', float('nan'))]:
            e = episode(1)
            setattr(e if hasattr(e, name) else e.transitions[0], name, bad)
            with self.assertRaises(ppo.PPOUpdateGateError):
                ppo._actor_advantage_override([e], cfg)
