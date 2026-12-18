import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch

import arena
from conditional_yesno import ConditionalYesNoDriver, Resources, condition, current_offer, describe


class ConditionalTests(unittest.TestCase):
    def setUp(self):
        self.r = Resources(stock=3, hand=4, stage=3, level=2, clock=5)
        self.body = ["PayCost 1 SendFromWaitingRoomToBottom 1 Clock HasTrait T",
                     "{", "SearchDeck IsCharacter", "}"]
        self.cats = torch.tensor([arena.CATEGORY_INDEX["yesno_" + s] for s in ("decline", "accept")])
        self.mask = torch.tensor([True, True])
        self.bias = torch.zeros(int(self.cats.max()) + 1)
        self.bias[self.cats[1]] = 4.
        self.lp = self.bias[self.cats].log_softmax(0)

    def score(self, r, mode="semantic"):
        return condition(self.lp, self.cats, self.mask, describe(self.body, r), self.bias,
                         mode=mode).exp()[1].item()

    def test_off_and_unknown_preserve_original(self):
        self.assertIs(condition(self.lp, self.cats, self.mask, describe(self.body, self.r),
                                self.bias), self.lp)
        for body in (["PayCost "] + self.body[1:], ["PayCost 1", "{", "Unknown", "}"],
                     self.body[:-1] + ["Unknown", "}"],
                     ["PayCost RestSelf"] + self.body[1:]):
            offer = describe(body, self.r)
            self.assertIsNone(offer)
            self.assertIs(condition(self.lp, self.cats, self.mask, offer, self.bias,
                                    mode="semantic"), self.lp)

    def test_lethal_boundary_and_scarcity(self):
        risk = replace(self.r, level=3, clock=6)
        self.assertAlmostEqual(self.score(risk), .0001, places=7)
        self.assertAlmostEqual(self.score(risk, "center"), .5)
        self.assertGreater(self.score(replace(risk, clock=5)), self.score(risk))
        self.assertGreater(self.score(replace(risk, level=2)), self.score(risk))
        self.assertLess(self.score(replace(self.r, stock=1)), self.score(self.r))
        self.assertIsNone(describe(self.body, replace(self.r, stock=0)))

    def test_opportunity_and_spend_are_separate(self):
        cost = "PayCost Discard 1 Any"
        conditional = describe([cost, "{", "TargetTop Deck 1", "Reveal", "IfTarget IsCharacter",
                                "{", "MoveCard Hand", "}", "}"], self.r)
        search = describe([cost] + self.body[1:], self.r)
        self.assertLess(conditional.contrast(), search.contrast())
        self.assertLess(replace(search, resources=replace(self.r, hand=1)).contrast(),
                        search.contrast())
        self.assertFalse(replace(search, resources=replace(self.r, level=3, clock=6)).lethal)

    def test_reorder_and_masks(self):
        o = describe(self.body, self.r)
        def run(a, c, m):
            return condition(a, c, m, o, self.bias, mode="semantic")
        scores = run(self.lp, self.cats, self.mask)
        self.assertTrue(torch.equal(scores.flip(0), run(self.lp.flip(0), self.cats.flip(0), self.mask)))
        self.assertTrue(torch.isfinite(scores).all())
        self.assertAlmostEqual(scores.exp().sum().item(), 1., places=6)
        for args in ((self.lp, self.cats, ~self.mask), (self.lp, self.cats * 0, self.mask),
                     (self.lp * float("nan"), self.cats, self.mask)):
            with self.assertRaises(ValueError):
                run(*args)

    def test_public_counts_and_active_source_only(self):
        p = SimpleNamespace(stock=SimpleNamespace(size=3), hand=SimpleNamespace(size=4),
                            all_stage_cards=lambda: range(3), level=2, clock=SimpleNamespace(size=5))
        tx = dict(source=10, owner=1, path=[0], body=self.body, returned=False)
        req = dict(t="yesno", opt=1, p=1, effect_source=10, meta="Pay " + self.body[0][8:] + "?")
        eng = SimpleNamespace(gs=SimpleNamespace(players=[p]), stack=[tx])
        observed = current_offer(eng, req)
        self.assertEqual(observed.resources, self.r)
        p.deck = object()
        tx.update(after={"hand": [99]}, moves=[[3, "deck", "hand"]], paid=[True])
        self.assertEqual(current_offer(eng, req), observed)
        for change in (dict(effect_source=11), dict(meta="Pay 1?"), dict(p=2), dict(opt=0)):
            self.assertIsNone(current_offer(eng, dict(req, **change)))
        tx["returned"] = True
        self.assertIsNone(current_offer(eng, req))

    def test_no_training_records(self):
        with self.assertRaises(ValueError):
            ConditionalYesNoDriver(None, None, None, mode="semantic", record=True)
