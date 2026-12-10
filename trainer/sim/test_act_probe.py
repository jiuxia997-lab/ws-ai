"""Regression tests for the native ACT evidence summarizer."""

import unittest

from act_probe import summarize


def _effect(runtime, number, cost, text, granted=False, origin=None):
    return {"runtimeOrdinal": runtime, "number": number, "category": "Act",
            "cost": cost, "costNorm": cost, "textHash": text, "linesHash": text,
            "requirementHash": "req", "activationLimit": 0,
            "granted": granted, "origin": origin}


def _action(act_number, effect_number, cost, text, granted=False, origin=None, runtime=1):
    return {"type": "UseAct", "actNumber": act_number, "effectNumber": effect_number,
            "category": "Act", "cost": cost, "costNorm": cost, "textHash": text,
            "linesHash": text, "requirementHash": "req", "activationLimit": 0,
            "granted": granted, "runtimeOrdinal": runtime, "origin": origin}


def _origin(instance, number=0):
    return {"id": "TEST/002", "instance": instance, "effectNumber": number,
            "category": "Cont"}


def _frames():
    first = {
        "event": "act_probe", "session": "s", "episode": 1, "seat": 1, "turn": 1,
        "frame": 1, "phase": "Main",
        "unsupported": [{"instance": 100, "id": "TEST/001", "slot": 0,
                         "type": "HandAction", "reason": "unsupported_action"}],
        "actionTypes": {"HandAction": 1, "UseAct": 1, "PlayFromHand": 2},
        "cards": [{
            "instance": 100, "id": "TEST/001", "name": "A", "location": "Stage",
            "slot": 0, "position": "Stand",
            "actions": [_action(1, 1, "1 RestSelf", "written")],
            "actEffects": [_effect(1, 1, "1 RestSelf", "written")],
            "applied": [],
        }],
    }
    second = {
        "event": "act_probe", "session": "s", "episode": 1, "seat": 1, "turn": 2,
        "frame": 2, "phase": "Main",
        "unsupported": [],
        "actionTypes": {"UseAct": 5},
        "cards": [
            {
                "instance": 100, "id": "TEST/001", "name": "A", "location": "Stage",
                "slot": 0, "position": "Stand",
                "actions": [
                    _action(1, 1, "1 RestSelf", "written"),
                    _action(0, 0, "1 RestSelf", "grant-a", True, _origin(200), 2),
                    _action(0, 0, "1 RestSelf", "grant-b", True, _origin(201), 3),
                ],
                "actEffects": [
                    _effect(1, 1, "1 RestSelf", "written"),
                    _effect(2, 0, "1 RestSelf", "grant-a", True, _origin(200)),
                    _effect(3, 0, "1 RestSelf", "grant-b", True, _origin(201)),
                ],
                "applied": [{"type": "GiveEffect", "givenCategory": "Act",
                             "givenNumber": 0, "givenOrigin": _origin(200)}],
            },
            {
                "instance": 101, "id": "TEST/003", "name": "B", "location": "Stage",
                "slot": 1, "position": "Stand",
                "actions": [
                    _action(1, 1, "RestSelf", "same-cost-a", runtime=1),
                    _action(2, 2, "RestSelf", "same-cost-b", runtime=2),
                ],
                "actEffects": [
                    _effect(1, 1, "RestSelf", "same-cost-a"),
                    _effect(2, 2, "RestSelf", "same-cost-b"),
                ],
                "applied": [],
            },
        ],
    }
    return [first, second]


class ActProbeTests(unittest.TestCase):
    def test_summary_counts_candidates_and_unsupported_actions(self):
        report = summarize(_frames())
        self.assertEqual(report["frames"], 2)
        self.assertEqual(report["candidate_counts"]["total"], 6)
        self.assertEqual(report["candidate_counts"]["by_card"],
                         {"TEST/001": 4, "TEST/003": 2})
        self.assertEqual(report["candidate_counts"]["granted"], 2)
        self.assertEqual(report["unsupported"],
                         [{"type": "HandAction", "reason": "unsupported_action", "count": 1}])
        self.assertEqual(report["action_types"],
                         {"HandAction": 1, "PlayFromHand": 2, "UseAct": 6})

    def test_ability_list_changes_record_grants(self):
        report = summarize(_frames())
        changes = report["ability_list_changes"][0]["changes"]
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["card_instance"], 100)
        self.assertEqual(len(changes[0]["added"]), 2)

    def test_grants_and_first_seen_are_recorded(self):
        report = summarize(_frames())
        self.assertEqual(len(report["grants"]), 2)
        self.assertEqual({item["runtimeOrdinal"] for item in report["grants"]}, {2, 3})
        self.assertTrue(all(item["card_id"] == "TEST/001" for item in report["grants"]))
        first = {(item["session"], item["episode"], item["card_instance"]): item
                 for item in report["first_seen"]}
        self.assertEqual(first[("s", 1, 100)]["turn"], 1)
        self.assertEqual(len(first[("s", 1, 100)]["actEffects"]), 1)

    def test_mapping_risks_flag_number_and_cost_collisions(self):
        report = summarize(_frames())
        risks = {(item["card_id"], item["kind"]) for item in report["mapping_risks"]}
        self.assertIn(("TEST/001", "number_collision"), risks)
        self.assertIn(("TEST/001", "granted_zero_collision"), risks)
        self.assertIn(("TEST/003", "same_cost_multiple_acts"), risks)
        collision = next(item for item in report["mapping_risks"]
                         if item["kind"] == "granted_zero_collision")
        self.assertEqual(collision["frame"], 2)
        self.assertEqual(collision["distinct_abilities"], 2)

    def _single_grant_frame(self, session, frame, text, origin_instance):
        return {
            "event": "act_probe", "session": session, "episode": 1, "seat": 1,
            "turn": frame, "frame": frame, "phase": "Main", "unsupported": [],
            "actionTypes": {"UseAct": 1},
            "cards": [{
                "instance": 100, "id": "TEST/001", "name": "A", "location": "Stage",
                "slot": 0, "position": "Stand",
                "actions": [_action(0, 0, "1 RestSelf", text, True,
                                    _origin(origin_instance), 1)],
                "actEffects": [_effect(1, 0, "1 RestSelf", text, True,
                                       _origin(origin_instance))],
                "applied": [],
            }],
        }

    def test_repeated_grant_in_later_frames_is_not_a_collision(self):
        first = self._single_grant_frame("s", 1, "grant-a", 200)
        repeated = self._single_grant_frame("s", 2, "grant-a", 200)
        report = summarize([first, repeated])
        kinds = {item["kind"] for item in report["mapping_risks"]}
        self.assertNotIn("granted_zero_collision", kinds)

    def test_same_instance_in_different_sessions_is_not_conflated(self):
        first = self._single_grant_frame("s1", 1, "grant-a", 200)
        other = self._single_grant_frame("s2", 1, "grant-b", 201)
        report = summarize([first, other])
        self.assertEqual(len(report["grants"]), 2)
        kinds = {item["kind"] for item in report["mapping_risks"]}
        self.assertNotIn("granted_zero_collision", kinds)

    def test_revocation_is_recorded_as_state_change(self):
        active = self._single_grant_frame("s", 1, "grant-a", 200)
        revoked = self._single_grant_frame("s", 2, "grant-a", 200)
        revoked["cards"][0]["applied"] = [{"type": "CannotUseOwnAct",
                                            "givenCategory": None, "givenOrigin": None}]
        revoked["cards"][0]["actions"] = [{"type": "MoveCard"}]
        report = summarize([active, revoked])
        changes = report["state_changes"][0]["changes"]
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["card_instance"], 100)
        self.assertEqual(changes[0]["added"][0][0][0], "CannotUseOwnAct")
        self.assertTrue(any(item for item in changes[0]["removed"]))


if __name__ == "__main__":
    unittest.main()
