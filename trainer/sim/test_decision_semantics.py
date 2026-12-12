"""Regression coverage for action ordering, replay intents and encoding versions."""

from copy import deepcopy
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

import arena
from cards import Card
from native_replay import Divergence, Tape, canonical_action, preplay_swap
from rules import Engine
from state import GameState


class ArenaDecisionTests(unittest.TestCase):
    def test_move_destinations_survive_reordering_and_execute(self):
        game = GameState({}, [[], []])
        player = game.players[0]
        engine = Engine(game, None, stage_moves=True)
        card = game.spawn(Card("actor"), 0)
        game.move(card, player.stage["left"])
        routine = engine.main_phase(player)
        request = next(routine)
        actions = arena.enumerate_actions(engine, request)
        state, features = arena.observe(engine, request, actions)
        movements = [i for i, action in enumerate(actions) if action.kind == "move"]
        self.assertEqual(len(movements), 4)
        self.assertEqual(features[movements].unique(dim=0).shape[0], 4)
        self.assertEqual(len({actions[i].semantic_key for i in movements}), 4)
        self.assertEqual({actions[i].instance for i in movements}, {card.uid})

        reordered = dict(request, acts=request["acts"][::-1], cards=request["cards"][::-1])
        reversed_actions = arena.enumerate_actions(engine, reordered)
        reversed_state, reversed_features = arena.observe(engine, reordered, reversed_actions)
        torch.testing.assert_close(state, reversed_state)
        torch.testing.assert_close(features, reversed_features.flip(0))
        model = arena.ArenaNet()
        scores, _ = model(state[None], features[None])
        reversed_scores, _ = model(reversed_state[None], reversed_features[None])
        torch.testing.assert_close(scores, reversed_scores.flip(1))
        answer = next(action.answer for action in reversed_actions if action.destination == "leftback")
        routine.send(answer)
        self.assertIs(player.stage["leftback"].top, card)
        self.assertIsNone(player.stage["left"].top)
        routine.close()

    def test_uid_identity_maps_to_original_candidate_under_permutation(self):
        game = GameState({}, [[], []])
        p, opponent = game.players
        engine = Engine(game, None)
        cards = [game.spawn(Card("same"), 0) for _ in range(2)]
        for card in cards:
            game.move(card, p.hand)
        hidden = game.spawn(Card("secret"), 1)
        game.move(hidden, opponent.hand)
        req = {"t": "choose", "p": 1, "uids": [c.uid for c in cards], "opt": 1, "amt": 1}
        actions = arena.enumerate_actions(engine, req)
        state, before = arena.observe(engine, req, actions)
        hidden.card = Card("different-secret", cat="Climax")
        req["uids"].reverse()
        reversed_actions = arena.enumerate_actions(engine, req)
        new_state, after = arena.observe(engine, req, reversed_actions)
        self.assertEqual(actions[0].semantic_key, reversed_actions[1].semantic_key)
        self.assertEqual(reversed_actions[1].answer, [1])
        self.assertNotEqual(actions[0].semantic_key, actions[1].semantic_key)
        torch.testing.assert_close(state, new_state)
        torch.testing.assert_close(before, after[[1, 0, 2]])

    def test_new_and_legacy_checkpoint_versions_do_not_alias(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.pt"
            payload = {"deck_signature": "test", "arena_version": arena.SEMANTIC_FORMAT_VERSION,
                       "decision_protocol_version": arena.DECISION_PROTOCOL_VERSION,
                       "action_encoding_version": arena.ACTION_ENCODING_VERSION,
                       "model": arena.ArenaNet().state_dict()}
            torch.save(payload, path)
            self.assertEqual(arena.checkpoint_action_encoding(arena.load_checkpoint(path)),
                             arena.ACTION_ENCODING_VERSION)
            torch.save(dict(payload, action_encoding_version=arena.LEGACY_ACTION_ENCODING), path)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                arena.load_checkpoint(path)
            legacy = {"deck_signature": "test", "arena_version": arena.FORMAT_VERSION,
                      "model": arena.ArenaNet(action_encoding=arena.LEGACY_ACTION_ENCODING).state_dict()}
            torch.save(legacy, path)
            self.assertEqual(arena.checkpoint_action_encoding(arena.load_checkpoint(path)),
                             arena.LEGACY_ACTION_ENCODING)
            torch.save(dict(legacy, model=payload["model"]), path)
            with self.assertRaisesRegex(ValueError, "shape"):
                arena.load_checkpoint(path)


class PreplayTraceTests(unittest.TestCase):
    def test_reorder_uses_swap_requests_not_resulting_deck(self):
        from types import SimpleNamespace
        from native_replay import ReplayEffects
        tape = Tape.__new__(Tape)
        tape.gs = SimpleNamespace(turn_no=2, phase="Main")
        tape.native_keys = {1: 10, 2: 20, 3: 30}
        tape.matched = Counter()
        tape.compare_state = lambda row: None
        fx = ReplayEffects.__new__(ReplayEffects)
        fx.eng = SimpleNamespace(tape=tape)
        cards = [SimpleNamespace(uid=i) for i in range(1, 4)]
        deck = SimpleNamespace(cards=list(cards))
        ctx = SimpleNamespace(targets=cards[:0:-1], owner=SimpleNamespace(idx=0, deck=deck))
        row = dict(type="decision", decision="deck_reorder", seat=1, turn=2, phase="Main",
                   options=[30, 20], answer=[[30, 20]], detail={"deck_after": [10, 30, 20]})
        for bad in (dict(row, answer=[]), dict(row, answer=[[10, 30]]),
                    dict(row, options=[20, 30]), dict(row, seat=2), dict(row, detail=None)):
            tape.cursor, tape.rows = 0, [bad]
            with self.assertRaises(Divergence):
                fx._deck_reorder(ctx)
            self.assertEqual(deck.cards, cards)
            self.assertEqual(tape.cursor, 0)
        tape.rows = [row]
        fx._deck_reorder(ctx)
        self.assertEqual(tape.native_ids(deck.cards), [10, 30, 20])
        self.assertEqual(tape.matched["deck_reorder"], 1)

    def test_optional_group_requires_source_and_reorder_evidence(self):
        from types import SimpleNamespace
        from native_replay import ReplayEffects
        tape = Tape.__new__(Tape)
        tape.gs = SimpleNamespace(turn_no=2, phase="Main")
        tape.native_keys = {1: 10, 2: 20, 3: 30}
        req = {"t": "choose", "amt": 2, "opt": True, "uids": [1, 2], "source_uid": 3}
        row = {"options": [20, 10], "answer": [20, 10],
               "detail": {"source": 30, "optional": True, "amount": 2}}
        self.assertEqual(tape.card_choice(req, row), [1, 0])
        with self.assertRaises(Divergence):
            tape.card_choice(dict(req, source_uid=2), row)
        empty = dict(req, uids=[], amt=1)
        empty_row = dict(row, options=[], answer=[], detail=dict(row["detail"], amount=1))
        self.assertEqual(tape.card_choice(empty, empty_row), [])
        with self.assertRaises(Divergence):
            tape.card_choice(empty, dict(empty_row, options=[10]))
        tape.cursor, tape.rows = 0, [dict(row, type="decision", decision="choose")]
        fx = ReplayEffects.__new__(ReplayEffects)
        fx.eng = SimpleNamespace(tape=tape)
        with self.assertRaises(Divergence) as error:
            fx._deck_reorder(SimpleNamespace(targets=[1, 2]))
        self.assertEqual(error.exception.detail["kind"], "missing_reorder_evidence")
        self.assertEqual(tape.cursor, 0)

    def test_hand_clock_requires_cost_identity_and_one_payment(self):
        from types import SimpleNamespace
        tape = Tape.__new__(Tape)
        tape.gs = SimpleNamespace(turn_no=2, phase="Attack")
        tape.native_keys = {1: 10, 2: 20}
        req = {"t": "choose", "meta": "Pay: HandClock", "uids": [1, 2]}
        row = {"options": [20, 10], "answer": [20],
               "detail": {"cost": "HandClock", "optional": False, "amount": 1}}
        self.assertEqual(tape.card_choice(req, row), [1])
        for answer in ([], [20, 10], [30]):
            with self.assertRaises(Divergence):
                tape.card_choice(req, dict(row, answer=answer))
        with self.assertRaises(Divergence):
            tape.card_choice(req, dict(row, detail=None))
        with self.assertRaises(Divergence):
            tape.card_choice(dict(req, meta="Ordinary choice"), row)

    def frames(self, full):
        def slot(uid):
            return {"cards": [uid] if uid else [], "pos": 0 if uid else None}

        tags = {"seat": 1, "turn": 4, "game": 1, "phase": "Main"}
        before = [{"seat": 1, "hand": [20], "stage": {
            "left": slot(10), "leftback": slot(30 if full else None),
            "mid": slot(31 if full else None), "right": slot(32 if full else None),
            "rightback": slot(33 if full else None)}}]
        after = deepcopy(before)
        after[0]["hand"] = []
        after[0]["stage"].update(left=slot(20), leftback=slot(10))
        return (dict(tags, state=before, answer={"kind": "play_char", "slot": "left", "card": 20}),
                dict(tags, type="stage_swap", state=deepcopy(before), **{"from": "left", "to": "leftback"}),
                dict(tags, type="decision", state=after))

    def test_empty_destination_and_occupied_destination(self):
        for full in (False, True):
            with self.subTest(full=full):
                intent, swap, following = self.frames(full)
                self.assertEqual(preplay_swap(intent, swap, following), ("left", "leftback"))
                swap.update(type="decision", decision="main_action", answer={
                    "kind": "move", "slot": "left", "destination": "leftback"})
                self.assertEqual(preplay_swap(intent, swap, following), ("left", "leftback"))

    def test_direct_overplay_and_unrelated_swaps_do_not_reorder(self):
        intent, swap, following = self.frames(False)
        self.assertIsNone(preplay_swap(intent, following, following))
        swap["from"] = "mid"
        self.assertIsNone(preplay_swap(intent, swap, following))
        swap["from"] = "left"
        self.assertIsNone(preplay_swap(intent, swap, dict(following, state=[])))

    def test_immovable_incumbent_rejects_observed_compound_move(self):
        intent, swap, following = self.frames(False)
        gs = GameState({}, [[], []])
        player = gs.players[0]
        incumbent = gs.spawn(Card("incumbent"), 0)
        gs.move(incumbent, player.stage["left"])
        incoming = gs.spawn(Card("incoming"), 0)
        gs.move(incoming, player.hand)
        incumbent.static_bonus["cannot_move"] = 1
        engine = Engine(gs, None, stage_moves=True)
        acts = engine.legal_main_actions(player)
        self.assertTrue(any(act["kind"] == "play_char" and act["slot"] == "left" for act in acts))
        self.assertFalse(any(act["kind"] == "move" and act["slot"] == "left" for act in acts))

        tape = Tape.__new__(Tape)
        tape.gs = gs
        tape.native_keys = {incumbent.uid: 10, incoming.uid: 20}
        tape.cursor = 1
        tape.rows = [intent, swap, following]
        tape.matched = Counter()
        intent["options"] = [{"kind": act["kind"], "card": 20 if "hand" in act else None,
                              "slot": act.get("slot")} for act in acts]
        self.assertIn(canonical_action(intent["answer"]), map(canonical_action, intent["options"]))
        with self.assertRaises(Divergence) as error:
            tape.main_action({"p": 1, "acts": acts}, intent)
        self.assertEqual(error.exception.detail["kind"], "preplay_swap_not_legal")
        self.assertIs(player.stage["left"].top, incumbent)


if __name__ == "__main__":
    unittest.main()
