"""Candidate-aware policy extension. No optimizer updates."""
import unittest

import torch

import arena
import ppo_trainer


class ResidualTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(52)
        kw = dict(card_vocab=['x'], feature_schema_version=arena.FEATURE_SCHEMA_V2,
                  policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1, independent_critic_encoder=True)
        self.old = arena.ArenaNet(**kw)
        self.net = arena.ArenaNet(**kw, candidate_residual_version=1)
        self.w = self.net.category_head.candidate_residual_v1
        self.net.load_state_dict({**self.old.state_dict(),
                                  'category_head.candidate_residual_v1': torch.zeros(192)}, strict=True)
        self.s = torch.randn(2, self.net.state_dim)
        self.a = torch.randn(2, 5, self.net.action_dim)
        self.c = torch.tensor([[0, 1, 2, 2, 1], [0, 0, 0, 0, 0]])
        self.m = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
        self.ids = torch.ones_like(self.c)

    def dist(self, net, order=slice(None)):
        return net.policy_distribution(self.s, self.a[:, order], self.ids[:, order],
                                       categories=self.c[:, order], mask=self.m[:, order])

    def test_zero_and_gradient(self):
        for a, b in zip(self.dist(self.old), self.dist(self.net)):
            self.assertTrue(torch.equal(a, b))
        self.dist(self.net)[0][0, 1].backward()
        self.assertTrue(torch.isfinite(self.w.grad).all() and self.w.grad.norm() > 0)
        actor, critic = ppo_trainer.partition_actor_critic_params(self.net)
        self.assertEqual(sum(p.numel() for _, p in actor if p is self.w), 192)
        self.assertFalse(any(p is self.w for _, p in critic))
        with self.assertRaises(RuntimeError):
            self.net.load_state_dict(self.old.state_dict())

    def test_conditional_logits(self):
        with torch.no_grad():
            self.w.normal_()
            self.net.card_embedding.weight[1].normal_()
            self.old.card_embedding.weight.copy_(self.net.card_embedding.weight)
        actions, cats, within, value = self.dist(self.net)
        state = self.net.state_encoder(self.s)[0]
        base = self.net.category_head(state)
        for cid in (1, 2):
            sel = self.m[0] & (self.c[0] == cid)
            e = self.net.action_encoder(self.a[0, sel]) + self.net.card_embedding(self.ids[0, sel])
            ref = torch.cat((state * e.mean(0), state * e.amax(0))) @ self.w
            torch.testing.assert_close(cats[0, cid] - cats[0, 0], base[cid] - base[0] + ref)
        self.assertTrue(torch.isneginf(actions[~self.m]).all())
        self.assertTrue(torch.equal(actions[1], self.dist(self.old)[0][1]))
        self.a[~self.m] = 9999.
        order = [4, 0, 3, 1, 2]
        moved = self.dist(self.net, order)
        for a, b in zip((actions[:, order], cats, within[:, order], value), moved):
            torch.testing.assert_close(a, b)

    def test_version(self):
        for k in (True, -1, 2):
            with self.assertRaises(ValueError):
                arena.ArenaNet(candidate_residual_version=k)
