"""Regression checks for the arena's observations and action interface."""
import unittest

import torch

from arena import ACTION_DIM, STATE_DIM, ArenaNet, enumerate_actions, observe
from cards import Card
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


if __name__ == "__main__":
    unittest.main()
