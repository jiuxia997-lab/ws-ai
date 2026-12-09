"""Regression checks for information exposed to a decision maker."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encode

ROOT = Path(__file__).resolve().parents[2]


class FakePlayer:
    def __init__(self, hand, deck_climax, stock):
        self.hand = hand
        self.deck_climax = deck_climax
        self.stock = stock
        self.zones = {}
        self.stage = {}

    def snapshot(self):
        return {
            "hand": self.hand, "hnd": len(self.hand), "dk": 20,
            "dkclimax": self.deck_climax, "stkid": self.stock,
            "stkclimax": len(self.stock), "stage": [], "lv": 1,
        }


class ObservationPrivacyTests(unittest.TestCase):
    def test_both_seats_see_only_their_own_hand(self):
        players = [FakePlayer(["first"], 2, ["stock-a"]),
                   FakePlayer(["second"], 5, ["stock-b"])]
        engine = SimpleNamespace(gs=SimpleNamespace(players=players))
        for seat in (1, 2):
            req = encode.build(engine, {"p": seat, "t": "yesno"})
            self.assertEqual(req["me"]["hand"], players[seat - 1].hand)
            self.assertNotIn("hand", req["op"])
            for side in (req["me"], req["op"]):
                for key in ("stkid", "stkclimax", "dkclimax"):
                    self.assertNotIn(key, side)

    def test_hidden_changes_do_not_change_observation(self):
        me = FakePlayer(["own"], 2, ["a"])
        opponent = FakePlayer(["hidden-a"], 3, ["b"])
        engine = SimpleNamespace(gs=SimpleNamespace(players=[me, opponent]))
        before = encode.build(engine, {"p": 1, "t": "yesno"})
        me.deck_climax = 7
        me.stock = ["different"]
        opponent.hand = ["hidden-b"]
        opponent.deck_climax = 1
        opponent.stock = ["different"]
        self.assertEqual(before, encode.build(engine, {"p": 1, "t": "yesno"}))
        opponent.hand.append("another")
        self.assertNotEqual(before, encode.build(engine, {"p": 1, "t": "yesno"}))

    def test_legacy_privileged_features_are_ignored(self):
        for relative in ("python/features.py", "fixed_engine/python/features.py"):
            spec = importlib.util.spec_from_file_location("privacy_features", ROOT / relative)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            old = {"p": 1, "me": {"dk": 20, "dkclimax": 8},
                   "op": {"dk": 20, "dkclimax": 6}}
            clean = {"p": 1, "me": {"dk": 20}, "op": {"dk": 20}}
            with self.subTest(relative=relative):
                actual = module.state_features(old)
                self.assertEqual(actual, module.state_features(clean))
                self.assertEqual(len(actual), module.STATE_DIM)
                self.assertEqual(actual[-2:], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
