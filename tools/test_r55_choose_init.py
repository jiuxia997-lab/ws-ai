import unittest

import torch

import r55_choose_init as init


class CalibrationTests(unittest.TestCase):
    def test_seed_split_and_optional_smoothing(self):
        def sample(seed, optional, idx):
            row = dict(state=[1.] * (init.COLUMN + 1), n=2, optional=optional, idx=idx,
                       ids=[1, 2] + ([0] if optional else []))
            return dict(seed=seed, rows=[row])
        train, valid, rate = init.split([sample(1, True, 0), sample(2, False, 1),
                                         sample(4, True, 2), sample(4, True, 1)])
        self.assertEqual((len(train), len(valid)), (2, 2))
        self.assertAlmostEqual(rate, 2/3)

    def test_order_and_padding(self):
        torch.manual_seed(55)
        pre = torch.randn(2, 96)
        enc = torch.randn(2, 3, 96)
        mask = torch.tensor([[True, True, False], [True, True, True]])
        bias = torch.randn(2, 3)
        true = torch.tensor([0, 1])
        before = (pre, enc, bias, mask, true)
        order = torch.tensor([1, 0, 2])
        enc[0, 2] = 10000.
        after = (pre, enc[:, order], bias[:, order], mask[:, order], 1 - true)
        w = init.fit_delta(before)
        self.assertLessEqual(w.norm(), 1.000001)
        torch.testing.assert_close(w, init.fit_delta(after))
        self.assertTrue(torch.isneginf(init.scores(before, w)[0, 2]))

    def test_non_choice_identity(self):
        net = init.arena.ArenaNet(feature_schema_version=init.arena.FEATURE_SCHEMA_V2,
                                  policy_arch_version=init.arena.POLICY_ARCH_HIERARCHICAL_V1)
        states = torch.randn(3, net.state_dim)
        states[:, init.COLUMN] = 0
        cand = torch.randn(3, 2, net.action_dim)
        cats = torch.tensor([[1, 2], [17, 18], [2, 0]])
        def policy():
            return net.policy_distribution(states, cand, categories=cats)
        with torch.no_grad():
            before = policy()
            net.state_encoder[0].weight[:, init.COLUMN].add_(1.)
            net.category_head.bias[init.SELECT] += 3
            net.category_head.bias[init.SKIP] -= 3
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(before, policy())))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
