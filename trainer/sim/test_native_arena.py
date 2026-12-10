"""Regression cases for the native v1 wire, encoding and execution audit."""

from copy import deepcopy
import unittest

import torch

import arena
from cards import Card
from native_arena import audit, infer, project, shadow
from rules import Engine
from state import GameState


def frame_for_clock():
    definition = Card("public-choice", color="R")
    gs = GameState({}, [[], []])
    own, opposing = gs.players
    card = gs.spawn(definition, 0)
    gs.move(card, own.hand)
    gs.move(gs.spawn(Card("private", cat="Climax"), 1), opposing.hand)
    req = {"p": 1, "t": "clock", "amt": 1, "opt": 1, "uids": [card.uid]}
    me, _ = arena.public_snapshot(own, own=True)
    op, _ = arena.public_snapshot(opposing, own=False)
    schema = {"source": "hand", "slot": -1, "destination": -1, "instance": None, "ability": None}
    wire = {"event": "decision", "protocol": 1, "encoding": 2, "scope": "native_rule_candidates",
            "session": "probe", "episode": 1, "decision": 2, "p": 1, "t": "clock", "amt": 1, "opt": 1,
            "me": me, "op": op, "arena": {"ownTurn": int(gs.turn == 0), "firstTurn": int(gs.turn_no == 1),
                                           "meKnown": 0, "opKnown": 0, "meColors": 0, "opColors": 0,
                                           "facing": [None] * 5},
            "actions": [dict(schema, kind="clock", target=card.uid, amount=1, skip=False),
                        dict(schema, kind="skip", target=None, amount=0, skip=True)],
            "cards": [dict(arena.encode.card_json(card), arenaStand=True), None]}
    return Engine(gs, None), req, wire


class NativeArenaTests(unittest.TestCase):
    def test_native_clock_matches_the_real_python_observer(self):
        eng, req, frame = frame_for_clock()
        red = eng.gs.players[0].hand.top
        # The simulator position convention is carried in the native frame.
        frame["cards"][0]["arenaStand"] = red.pos == "Stand"
        state, cards, _ = project(frame)
        expected = arena.observe(eng, req, arena.enumerate_actions(eng, req))
        torch.testing.assert_close(state, expected[0], rtol=0, atol=0)
        torch.testing.assert_close(cards, expected[1], rtol=0, atol=0)

    def test_shadow_handles_permutation_and_hidden_fields(self):
        _, _, frame = frame_for_clock()
        model = arena.ArenaNet()
        prediction = dict(infer(model, frame), policy_sha256="frozen")
        result = shadow(model, [frame], [prediction], "frozen")
        self.assertEqual(result["failed"], [])
        self.assertEqual(result["passed"][0]["nontrivial"], 1)

    def test_audit_isolates_missing_duplicate_and_mismatching_execution(self):
        _, _, frame = frame_for_clock()
        response = dict(infer(arena.ArenaNet(), frame), policy_sha256="frozen")
        header = {"session": "probe", "episode": 1}
        start = dict(header, event="reset")
        terminal = dict(header, event="terminal", winner="p2")
        receipt = dict(header, event="execution", decision=2, seat=1, source="model",
                       action=response["action"], index=response["index"])
        run = [start, frame, receipt, terminal]
        trusted = audit(run, [response])["episodes"][0]
        self.assertEqual(trusted["status"], "verified")
        self.assertEqual(trusted["transitions"][0]["reward"], -1)
        self.assertTrue(trusted["transitions"][0]["terminated"])
        for broken in ([start, frame, terminal], run[:-1], [*run, receipt], [*run, terminal],
                       [start, frame, dict(receipt, index=99), terminal]):
            with self.subTest(size=len(broken)):
                episode = audit(broken, [response])["episodes"][0]
                self.assertEqual(episode["status"], "quarantined")
                self.assertEqual(episode["transitions"], [])

    def test_wire_rejects_duplicate_semantics_and_version_mismatch(self):
        _, _, frame = frame_for_clock()
        bad = deepcopy(frame)
        bad["actions"].append(bad["actions"][0])
        bad["cards"].append(dict(bad["cards"][0], i=2))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            project(bad)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            project(dict(frame, encoding=1))
        with self.assertRaisesRegex(ValueError, "candidate order"):
            project(dict(frame, cards=[dict(frame["cards"][0], i=1), None]))


if __name__ == "__main__":
    unittest.main()
