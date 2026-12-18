from types import SimpleNamespace as NS
import unittest

import torch
import ppo_trainer as ppo


class ActorMonteCarlo(unittest.TestCase):
    def sample(self, reward):
        a = NS(value=.25, reward=0, terminated=False, truncated=False, return_value=.5, advantage=.25)
        b = NS(value=-.2, reward=reward, terminated=True, truncated=False)
        return NS(transitions=[a, b], gamma=.99, use_env_step_discount=False, meta=NS(game_result=reward))

    def test_separate_episodes_and_preserve_targets(self):
        self.assertFalse(ppo.PPOConfig().actor_mc_advantage)
        t = self.sample(1)
        adv = ppo.actor_mc_advantages([t, self.sample(-1)])
        torch.testing.assert_close(adv, torch.tensor([.74, 1.2, -1.24, -.8]))
        self.assertEqual((t.transitions[0].return_value, t.transitions[0].advantage), (.5, .25))

    def test_invalid(self):
        for key, value in (("gamma", .98), ("use_env_step_discount", True),
                           ("truncated", True), ("reward", 1), ("terminated", True)):
            t = self.sample(1)
            setattr(t if hasattr(t, key) else t.transitions[0], key, value)
            with self.assertRaises(ppo.PPOUpdateGateError):
                ppo.actor_mc_advantages([t])
