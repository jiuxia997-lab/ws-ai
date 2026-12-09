"""Regression checks for the arena's observations and action interface."""
import unittest

import torch

from arena import ACTION_DIM, STATE_DIM, ArenaNet, enumerate_actions, load_snapshot, observe, snapshot_weights
from cards import Card
from eval_expert import TacticalDriver
from rules import Engine
from state import GameState


class ArenaTests(unittest.TestCase):
    def setUp(self):
        self.gs = GameState({}, [[], []])
        self.eng = Engine(self.gs, None)
        self.p, self.op = self.gs.players

    def spawn(self, player, zone, spec):
        inst = self.gs.spawn(spec, player.idx)
        self.gs.move(inst, zone)
        return inst

    def test_hidden_cards_do_not_change_observation(self):
        regular = Card("plain")
        climax = Card("cx", cat="Climax", trigger="Book")
        hand = self.spawn(self.p, self.p.hand, regular)
        own_hidden = self.spawn(self.p, self.p.deck, regular)
        opp_hidden = self.spawn(self.op, self.op.hand, climax)
        req = {"t": "clock", "p": 1, "opt": 1, "uids": [hand.uid]}
        first = observe(self.eng, req, enumerate_actions(self.eng, req))
        own_hidden.card = climax
        opp_hidden.card = regular
        second = observe(self.eng, req, enumerate_actions(self.eng, req))
        self.assertTrue(torch.equal(first[0], second[0]))
        self.assertTrue(torch.equal(first[1], second[1]))
        self.assertEqual(first[0].numel(), STATE_DIM)
        self.assertEqual(first[1].shape, (2, ACTION_DIM))

    def test_attack_options_include_pass_and_facing_context(self):
        card = self.spawn(self.p, self.p.stage["left"], Card("own", soul=2))
        self.spawn(self.op, self.op.stage["right"], Card("opp", power=5000, level=1))
        req = {"t": "attack_choice", "p": 1, "slots": ["left"], "uids": [card.uid]}
        actions = enumerate_actions(self.eng, req)
        self.assertEqual([action.answer for action in actions], [[0], []])
        state, features = observe(self.eng, req, actions)
        before = features[0].clone()
        self.gs.move(self.op.stage["right"].top, self.op.wr)
        _, features = observe(self.eng, req, actions)
        self.assertFalse(torch.equal(before, features[0]))
        logits, value = ArenaNet()(state.unsqueeze(0), features.unsqueeze(0))
        self.assertEqual(logits.shape, (1, 2))
        self.assertEqual(value.shape, (1,))

    def test_card_id_embedding_starts_equivalent_and_keeps_unknown_fallback(self):
        base = ArenaNet().eval()
        with_ids = ArenaNet(["known"]).eval()
        result = with_ids.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(result.missing_keys, ["card_embedding.weight"])
        self.assertFalse(result.unexpected_keys)
        states = torch.ones((1, STATE_DIM))
        cards = torch.ones((1, 2, ACTION_DIM))
        ids = torch.tensor([[0, with_ids.card_lookup["known"]]])
        old_scores, old_value = base(states, cards)
        scores, value = with_ids(states, cards, ids)
        self.assertTrue(torch.equal(scores, old_scores))
        self.assertTrue(torch.equal(value, old_value))

        with torch.no_grad():
            with_ids.card_embedding.weight[1].fill_(1.0)
        restored = load_snapshot(snapshot_weights(with_ids))
        self.assertEqual(restored.card_lookup.get("unknown", 0), 0)
        scores, value = restored(states, cards, ids)
        self.assertEqual(scores[0, 0].item(), old_scores[0, 0].item())
        self.assertNotEqual(scores[0, 1].item(), old_scores[0, 1].item())
        self.assertTrue(torch.equal(value, old_value))

    def test_lethal_packet_can_choose_side_without_overriding_a_pass(self):
        attacker = self.spawn(self.p, self.p.stage["mid"], Card("own", power=5000, soul=2))
        defender = self.spawn(self.op, self.op.stage["mid"], Card("opp", power=4000, level=1))
        self.op.level = 3
        for i in range(6):
            self.spawn(self.op, self.op.clock, Card(f"clock-{i}"))
        for i in range(3):
            self.spawn(self.op, self.op.deck, Card(f"hidden-{i}"))
        driver = TacticalDriver(self.eng, "lethal_packet")
        mode_request = {"t": "attack_mode", "p": 1, "slot": "mid", "attacker": attacker.id, "facing": defender.id}
        self.assertEqual(driver.answer(mode_request), "side")

        class PassingDriver:
            def answer(self, request):
                return []

        driver = TacticalDriver(self.eng, "lethal_packet", PassingDriver())
        self.assertEqual(driver.answer({"t": "attack_choice", "p": 1, "slots": ["mid"]}), [])
        self.assertEqual(driver.changes, 0)


if __name__ == "__main__":
    unittest.main()
