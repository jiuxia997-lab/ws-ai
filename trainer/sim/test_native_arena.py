"""Regression cases for the native v1 wire, encoding and execution audit."""

from copy import deepcopy
import unittest

import torch

import act_map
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


def ability_for_brd(ability_id="nact:probe:1:2:77:2", ordinal=2):
    return {
        "schema": 1, "kind": "act", "id": ability_id,
        "card": {"template": "BRD/W139-001", "instance": 77},
        "slot": "left", "ordinal": ordinal, "effect_number": 2, "category": "Act",
        "granted": False, "origin": None,
        "semantic": {
            "cost": "1 RestSelf",
            "text_sha256": "7eba7310a6ba3d74207277a73504b04d8dfdd2bc180aad5e2cf1be2fe6c86ab4",
            "lines_sha256": "f18292be4ece83a0461e5f1f148a0841f990cc73e06339bfa7b187e27637d0f8",
            "requirement_sha256": "565d240f5343e625ae579a4d45a770f1f02c6368b5ed4d06da4fbe6f47c28866",
            "activation_limit": 0,
        },
        "map": "act_map_v1",
    }


def frame_for_act(protocol=2, contract="act_v1", act_map_name="act_map_v1",
                  ability=None, duplicate=False):
    _, _, base = frame_for_clock()
    card = {"i": 0, "id": "BRD/W139-001", "lv": 1, "co": 0, "pw": 5000, "so": 1,
            "col": 2, "cat": "H", "tr": "", "st": True, "arenaStand": True}
    use = dict(ability or ability_for_brd())
    action = {"kind": "use_act", "instance": 77, "source": "left", "slot": 0,
              "destination": -1, "ability": use, "target": None, "amount": 1, "skip": False}
    pass_action = {"kind": "pass", "instance": None, "source": None, "slot": -1,
                   "destination": -1, "ability": None, "target": None, "amount": 0, "skip": True}
    actions = [action, pass_action]
    cards = [dict(card), None]
    if duplicate:
        second = dict(action, ability=ability_for_brd("nact:probe:1:2:77:3", ordinal=3))
        actions.insert(1, second)
        cards.insert(1, dict(card, i=1))
    frame = dict(base, protocol=protocol, t="main_action", amt=0, opt=0,
                 actions=actions, cards=cards)
    if protocol == 2:
        frame["contract"] = contract
        frame["act_map"] = act_map_name
        frame["map_sha256"] = act_map.describe()["sha256"]
    return frame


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
        for bad_response in (dict(response, wire_protocol=2),
                             dict(response, act_map_sha256="0" * 64)):
            with self.subTest(response=bad_response.get("wire_protocol")):
                episode = audit(run, [bad_response])["episodes"][0]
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

    def test_v2_act_accepts_evidence_backed_ability(self):
        _, _, actions = project(frame_for_act())
        use_act = next(action for action in actions if action.kind == "use_act")
        self.assertEqual(use_act.ability_index, 0)
        self.assertEqual(use_act.ability_ref["id"], "nact:probe:1:2:77:2")

    def test_legacy_protocol_rejects_act(self):
        with self.assertRaisesRegex(ValueError, "legacy protocol cannot carry native ACT"):
            project(frame_for_act(protocol=1))

    def test_v2_act_requires_contract_and_map(self):
        with self.assertRaisesRegex(ValueError, "contract"):
            project(frame_for_act(contract="wrong"))
        with self.assertRaisesRegex(ValueError, "map version"):
            project(frame_for_act(act_map_name="act_map_v2"))
        frame = frame_for_act()
        frame["map_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "map hash"):
            project(frame)

    def test_v2_act_checks_identity_slot_and_origin(self):
        frame = frame_for_act()
        frame["actions"][0]["ability"]["id"] = "nact:wrong"
        with self.assertRaisesRegex(ValueError, "decision identity"):
            project(frame)
        frame = frame_for_act()
        frame["actions"][0]["ability"]["slot"] = "right"
        with self.assertRaisesRegex(ValueError, "slot mismatch"):
            project(frame)
        frame = frame_for_act()
        frame["actions"][0]["ability"]["granted"] = True
        with self.assertRaisesRegex(ValueError, "grant origin"):
            project(frame)

    def test_v2_rejects_cost_only_or_unknown_ability(self):
        bad = ability_for_brd()
        bad["semantic"]["text_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "mapping rejected"):
            project(frame_for_act(ability=bad))
        frame = frame_for_act()
        frame["actions"][1]["ability"] = {"schema": 1}
        with self.assertRaisesRegex(ValueError, "non-ACT candidate carries an ability identity"):
            project(frame)

    def test_v2_rejects_two_abilities_that_encode_identically(self):
        with self.assertRaisesRegex(ValueError, "share one Python ability index"):
            project(frame_for_act(duplicate=True))

    def test_v2_candidate_permutation_preserves_act_identity(self):
        frame = frame_for_act()
        frame["actions"] = frame["actions"][::-1]
        frame["cards"] = frame["cards"][::-1]
        frame["cards"][1]["i"] = 1
        _, _, actions = project(frame)
        use_act = next(action for action in actions if action.kind == "use_act")
        self.assertEqual(use_act.ability_index, 0)
        self.assertEqual(use_act.ability_ref["card"]["instance"], 77)


if __name__ == "__main__":
    unittest.main()
