import math
import unittest

import torch
import arena
from front_position import adjust_front, FrontPositionDriver


class FrontTest(unittest.TestCase):
    def setUp(self):
        self.lp = torch.tensor([.05, .25, .12, .18, .10, .11, .19]).log()
        self.cards = torch.zeros(7, arena.ACTION_DIM_V2)
        self.mask = torch.ones(7, dtype=torch.bool)
        self.menu = [("play_char", uid, "hand", slot, slot) for uid, slot in
                     [(1, "left"), (1, "mid"), (1, "right"), (2, "left"),
                      (1, "leftback"), (3, "mid")]] + [("pass", None, None, None, None)]
        self.occ = arena.features.CARD_DIM + 6
        self.cards[:, 2] = 3000/12000
        self.cards[[1, 2, 5], self.occ+1] = 1
        self.cards[[1, 5], self.occ+3] = 4000/16000
        self.cards[2, self.occ+3] = 2000/16000

    def apply(self):
        return adjust_front(self.lp, self.menu, self.cards, self.mask, bonus=math.log(2))

    def test_local_odds(self):
        self.assertTrue(torch.equal(self.lp, adjust_front(self.lp, self.menu, self.cards, self.mask)))
        result = self.apply()
        self.assertTrue(torch.equal(result[2:], self.lp[2:]))
        self.assertAlmostEqual(result.exp().sum().item(), 1., places=6)
        self.assertAlmostEqual((result[0]-result[1]).exp().item(), .4, places=6)

    def test_mask_and_occupancy(self):
        self.mask[0] = False
        self.lp[0] = -torch.inf
        self.assertTrue(torch.equal(self.apply(), self.lp))
        self.mask[0] = True
        self.lp[0] = math.log(.05)
        self.cards[0, self.occ] = 1
        self.assertTrue(torch.equal(self.apply(), self.lp))

    def test_tie_and_capped_power(self):
        for power in [3000, 12000]:
            self.cards[1, 2] = power/12000
            self.cards[1, self.occ+3] = (3000 if power == 3000 else 15000)/16000
            self.assertTrue(torch.equal(self.apply(), self.lp))

    def test_order(self):
        p = torch.arange(6, -1, -1)
        result = adjust_front(self.lp[p], self.menu[::-1], self.cards[p], self.mask[p],
                              bonus=math.log(2))
        torch.testing.assert_close(result[p], self.apply())

    def test_no_training(self):
        with self.assertRaises(ValueError):
            FrontPositionDriver(None, None, None, record=True, front_bonus=.2)
