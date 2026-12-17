"""No rollout, parameter updates or user files required."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from r51_offline import arena, candidate_signal, check_residual, ridge, tags, weights


class DiagnosticTests(unittest.TestCase):
    def test_mask_and_permutation(self):
        h = torch.ones(1, 2)
        emb = torch.tensor([[[2., -3.], [4., -5.], [80., 70.]]])
        cat = torch.tensor([[2, 2, 2]])
        mask = torch.tensor([[True, True, False]])
        actual = candidate_signal(emb, h, cat, mask, 2)
        self.assertEqual(actual.tolist(), [[3., -4., 4., -3.]])
        self.assertTrue(torch.equal(actual, candidate_signal(emb.flip(1), h, cat.flip(1), mask.flip(1), 2)))
        self.assertFalse(candidate_signal(emb, h, cat, mask, 1).any())

    def test_singleton_gradient_channel(self):
        # Artificial inputs only, no model parameter is involved.
        h = torch.tensor([[2., 3.]])
        emb = torch.tensor([[[1., 2.], [3., 4.]]])
        cat = torch.tensor([[1, 2]])
        mask = torch.ones_like(cat, dtype=torch.bool)
        scores = torch.tensor([[2., -3.]], requires_grad=True)
        reference = arena.hierarchical_log_probs(torch.zeros(1,3), scores, cat, mask)
        self.assertEqual(torch.autograd.grad(reference[0][0,0], scores)[0].abs().sum(), 0.)
        net = SimpleNamespace(category_head=lambda x: torch.zeros(1,3), score_actions=lambda *args: scores)
        signals = check_residual(net, h, emb, emb, None, cat, mask, reference)
        v = torch.zeros(4, requires_grad=True)
        logits = torch.stack([torch.zeros(1), signals[1] @ v, signals[2] @ v], dim=1)
        lp = arena.hierarchical_log_probs(logits, scores, cat, mask)[0]
        deriv = torch.autograd.grad(lp[0,0], v)[0]
        self.assertTrue(torch.equal(deriv, (signals[1][0]-signals[2][0])/2))
        self.assertGreater(float(deriv.norm()),0.)

    def test_tags_ignore_identity_and_ui(self):
        raw = dict(card='X',kind='use_act',blocks=[dict(arg='1 RestSelf',condition='',uses=0,
                  body=['Message MillOpponent 7','SearchLocationForTargets WaitingRoom 0 1 Any'])])
        self.assertEqual(tags(raw), {'stock','cost_RestSelf','optional','search_WaitingRoom'})
        self.assertEqual(tags(raw), tags(dict(raw,card='Y')))

    def test_readout_split(self):
        w = weights(np.array([0,0,1]))
        self.assertEqual(w.tolist(),[.5,.5,1])
        x = np.array([[0,1],[1,1],[2,1.]])
        label = np.array([[0.],[1.],[1.]])
        a = ridge(x,x[:1],w,label)
        b = ridge(x,np.array([[0,1],[100,1]]),w,label)
        np.testing.assert_allclose(a,b[:1])


if __name__ == '__main__':
    unittest.main()
