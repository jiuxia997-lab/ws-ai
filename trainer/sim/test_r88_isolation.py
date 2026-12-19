import unittest
from types import SimpleNamespace

import torch
import ppo_trainer as ppo


class MirrorIsolation(unittest.TestCase):
    def test_binding(self):
        rows = [dict(episode_id=str(i), seed=i, seat=1, decks=["x", other], learner_deck="x")
                for i, other in enumerate(["t", "x"])]
        ts = [SimpleNamespace(meta=SimpleNamespace(**e)) for e in rows]
        self.assertEqual(ppo._mirror_ids(ts, dict(episodes=rows)), ["1"])
        for bad in [rows[::-1], rows[:1], [rows[0], dict(rows[1], seed=0)],
                    [rows[0], dict(rows[1], decks=["x", "t"])]]:
            with self.assertRaises(ppo.PPOUpdateGateError):
                ppo._mirror_ids(ts, dict(episodes=bad))

    def test_padded_joint_and_entropy(self):
        cat = torch.tensor([[1., 2.]] * 3, requires_grad=True)
        scores = torch.tensor([[1., 3., 0., 0.]] * 3, requires_grad=True)
        cats = torch.tensor([[0, 0, 1, -1]] * 3)
        mask = cats >= 0
        lp, cl, within = ppo.arena.hierarchical_log_probs(cat, scores, cats, mask)
        iso = ppo._isolate_main(lp, within, mask, torch.tensor([False, True, False]))
        self.assertTrue(torch.equal(lp, iso))
        for entropy in [False, True]:
            def grad(x):
                obj = ppo._policy_entropies(x, cl, mask)[0] if entropy else x[:, 1]
                return torch.autograd.grad(obj.sum(), (cat, scores), retain_graph=True)
            c, s = grad(lp)
            ic, iss = grad(iso)
            self.assertGreater(c[1].abs().sum(), 0)
            self.assertGreater(s[1].abs().sum(), 0)
            self.assertTrue(torch.equal(iss, s))
            c[1].zero_()
            self.assertTrue(torch.equal(c, ic))
