"""Regression checks for the arena's observations and action interface."""
import unittest
from hashlib import sha256
from unittest.mock import patch

import torch

from arena import ACTION_DIM, STATE_DIM, ArenaNet, deck_fingerprint, enumerate_actions, evaluate, load_snapshot, observe, snapshot_weights
from cards import Block, Card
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

    def test_evaluation_distinguishes_model_wins_from_seat_wins(self):
        def rollout(db, decks, job, model, opponents, **kwargs):
            if job.learner_deck == "a" and job.opponent_deck == "a" and job.seat == 1:
                return None, []
            return (1 if job.seat == 1 else -1), []

        with patch("arena.rollout_job", side_effect=rollout):
            report = evaluate(None, {"a": [], "b": []}, None, None, 1, 1)
        self.assertEqual((report["games"], report["timeouts"]), (8, 1))
        self.assertEqual((report["learner_wins"], report["learner_losses"], report["decisive_games"]), (3, 4, 7))
        self.assertEqual(report["learner_win_rate"], 3 / 7)
        self.assertEqual((report["p1_wins"], report["p2_wins"]), (3, 0))
        self.assertEqual((report["first_seat_wins"], report["second_seat_wins"]), (7, 0))
        row = report["matchups"][0]
        self.assertEqual((row["learner_wins"], row["learner_losses"], row["learner_win_rate"]), (0, 1, 0.0))

    def test_evaluation_without_decisive_games_has_no_win_rate(self):
        with patch("arena.rollout_job", return_value=(None, [])):
            report = evaluate(None, [], None, None, 1, 1)
        self.assertEqual(report["decisive_games"], 0)
        self.assertIsNone(report["learner_win_rate"])

    def test_deck_fingerprint_tracks_effect_turn_limits(self):
        class Database:
            def __init__(self, card):
                self.card = card

            def get(self, card_id):
                return self.card

        effect = Block("Auto", "OnAttack", ["Message test"])
        card = Card("id", blocks=[effect])
        db = Database(card)
        unlimited = deck_fingerprint(db, [card.id])
        legacy = {k: v for k, v in vars(card).items() if k != "backup_power"
                  and (k not in ("event_counter", "play_requirement") or v)}
        legacy["blocks"] = [{"label": effect.label, "arg": effect.arg, "body": effect.body}]
        self.assertEqual(unlimited, sha256(repr(([card.id], [legacy])).encode("utf-8")).hexdigest())
        effect.times_per_turn = 1
        once = deck_fingerprint(db, [card.id])
        effect.times_per_turn = 2
        twice = deck_fingerprint(db, [card.id])
        self.assertEqual(len({unlimited, once, twice}), 3)
        effect.times_per_turn = 0
        self.assertEqual(deck_fingerprint(db, [card.id]), unlimited)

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


if __name__ == "__main__":
    unittest.main()
