"""Regression tests for level selection, independent of installed game data."""
import sys
import unittest
from pathlib import Path

from cards import Card
from rules import Engine
from state import GameState

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from bridge_server import restrict_level_candidates


class LevelSelectionTests(unittest.TestCase):
    def setUp(self):
        self.gs = GameState({}, [[], []])
        self.engine = Engine(self.gs, None)
        self.player = self.gs.players[0]

    def put(self, zone, count, category="Character"):
        cards = []
        for _ in range(count):
            card = Card(str(self.gs.uid), cat=category)
            inst = self.gs.spawn(card, self.player.idx)
            self.gs.move(inst, zone)
            cards.append(inst)
        return cards

    def test_only_first_seven_are_eligible_and_excess_clock_remains(self):
        climax = self.put(self.player.clock, 5, "Climax")
        candidates = self.put(self.player.clock, 2)
        overflow = self.put(self.player.clock, 2)
        gen = self.engine.level_check(self.player)
        self.assertEqual(next(gen)["uids"], [c.uid for c in climax + candidates])
        with self.assertRaises(StopIteration):
            gen.send([6])
        self.assertEqual(self.player.level_zone.cards, candidates[1:])
        self.assertEqual(self.player.clock.cards, overflow)
        self.assertEqual(self.player.wr.size, 6)
        self.assertEqual(self.player.wr.count_climax(), 5)

    def test_all_seven_climax_still_allow_a_choice(self):
        clock = self.put(self.player.clock, 7, "Climax")
        self.put(self.player.clock, 1)
        gen = self.engine.level_check(self.player)
        self.assertEqual(next(gen)["uids"], [c.uid for c in clock])
        with self.assertRaises(StopIteration):
            gen.send([6])
        self.assertEqual(self.player.level_zone.cards, [clock[6]])
        self.assertEqual(self.player.clock.size, 1)

    def test_refresh_penalty_waits_for_level_selection_before_draw(self):
        candidates = self.put(self.player.clock, 2)
        climax = self.put(self.player.clock, 4, "Climax")
        self.put(self.player.wr, 3, "Climax")
        gen = self.engine.draw(self.player)
        request = next(gen)
        self.assertEqual(request["uids"][:6], [c.uid for c in candidates + climax])
        self.assertEqual(len(request["uids"]), 7)
        self.assertEqual(self.player.hand.size, 0)
        self.assertEqual(self.player.clock.size, 7)
        with self.assertRaises(StopIteration):
            gen.send([0])
        self.assertEqual(self.player.level_zone.cards, candidates[:1])
        self.assertEqual(self.player.wr.count_climax(), 5)
        self.assertEqual(self.player.hand.size, 1)

    def test_climax_is_a_legal_level_choice(self):
        climax = self.put(self.player.clock, 6, "Climax")
        self.put(self.player.clock, 1)
        routine = self.engine.level_check(self.player)
        self.assertEqual(len(next(routine)["uids"]), 7)
        with self.assertRaises(StopIteration):
            routine.send([0])
        self.assertEqual(self.player.level_zone.cards, climax[:1])

    def test_old_plugin_indices_and_teacher_fallback(self):
        cards = [{"i": 0, "cat": "C"}, {"i": 1, "cat": "E"}, {"i": 2, "cat": "H"}]
        req = {"t": "level", "cards": cards, "teacher": [0]}
        narrowed, teacher, original_indices = restrict_level_candidates(req, req["teacher"])
        self.assertEqual(narrowed["cards"], [{"i": 0, "cat": "E"}, {"i": 1, "cat": "H"}])
        self.assertEqual(teacher, [0])
        self.assertEqual(original_indices, [1, 2])
        self.assertEqual(req["cards"], cards)
        self.assertEqual(restrict_level_candidates({"cards": cards[:1]}, [0])[1:], ([0], None))


if __name__ == "__main__":
    unittest.main()
