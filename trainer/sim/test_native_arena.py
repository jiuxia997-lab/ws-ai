"""Regression cases for the native v1 wire, encoding and execution audit."""

from copy import deepcopy
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest

import torch

import act_map
import arena
from cards import Card
from native_active import NativeEpisode
from native_arena import audit, infer, project, shadow
from native_curve import native_result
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
        model = arena.ArenaNet()
        response = dict(infer(model, frame), policy_sha256="frozen")
        header = {"session": "probe", "episode": 1}
        start = dict(header, event="reset")
        terminal = dict(header, event="terminal", winner="p2")
        receipt = dict(header, event="execution", decision=2, seat=1, source="model",
                       action=response["action"], index=response["index"])
        run = [start, frame, receipt, terminal]
        trusted = audit(run, [response], model=model, policy_sha="frozen")["episodes"][0]
        self.assertEqual(trusted["status"], "verified")
        self.assertEqual(trusted["transitions"][0]["reward"], -1)
        self.assertTrue(trusted["transitions"][0]["terminated"])
        for trace, pred in (([dict(start, directed=True), *run[1:]], response),
                            (run, dict(response, directed=True))):
            blocked = audit(trace, [pred], model=model, policy_sha="frozen")["episodes"][0]
            self.assertFalse(blocked["training_eligible"])
            self.assertEqual(blocked["transitions"], [])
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

    def evidence_run(self, frame=None):
        if frame is None:
            _, _, frame = frame_for_clock()
        model = arena.ArenaNet()
        response = dict(infer(model, frame), policy_sha256="fixture")
        game = {"session": frame["session"], "episode": frame["episode"]}
        receipt = dict(game, event="execution", decision=frame["decision"], seat=frame["p"],
                       source="model" if len(frame["actions"]) > 1 else "forced",
                       index=response["index"], action=response["action"])
        trace = [dict(game, event="reset"), frame, receipt, dict(game, event="terminal", winner="p2")]
        return model, trace, response

    def active_request(self):
        _, trace, response = self.evidence_run()
        client, peer = socket.socketpair()
        self.addCleanup(client.close)
        self.addCleanup(peer.close)
        folder = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(folder) / "trace"
        path.write_text("".join(json.dumps(x) + "\n" for x in trace[:2]), encoding="utf8")
        peer.sendall((json.dumps(trace[1]) + "\n").encode())
        env = NativeEpisode(client, path, 1, timeout=1)
        self.assertIsNotNone(env.reset())
        self.assertEqual(env.legal_actions(), (0, 1))
        return env, trace, response, peer

    def test_active_terminal_receipt_and_single_reply(self):
        env, trace, response, peer = self.active_request()
        with self.assertRaises(ValueError):
            env.step(-1)
        with env.trace.open("a") as f:
            for x in trace[2:]:
                print(json.dumps(x), file=f)
        self.assertEqual(env.step(response["index"]), (None, -1, True, False))
        self.assertEqual(peer.recv(256).decode().strip(), f"pick probe 1 2 {response['index']}")
        with self.assertRaises(RuntimeError):
            env.step(0)
        with self.assertRaises(RuntimeError):
            env.reset()

    def test_next_game_frame_arriving_during_select_is_not_consumed(self):
        from unittest.mock import patch
        _, trace, response = self.evidence_run()
        client, peer = socket.socketpair()
        self.addCleanup(client.close)
        self.addCleanup(peer.close)
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "trace"
        trace[0].update(isolated_probe=True, controlled_seat=1)
        def append(rows):
            with path.open("a") as out:
                for row in rows:
                    print(json.dumps(row), file=out)
        append(trace[:2])
        peer.sendall((json.dumps(trace[1]) + "\n").encode())
        first = NativeEpisode(client, path, 1, timeout=.5)
        first.reset()
        new_frame = dict(trace[1], episode=2, decision=3)
        def ready(*args):
            append(trace[2:] + [dict(trace[0], episode=2), new_frame])
            peer.sendall((json.dumps(new_frame) + "\n").encode())
            return [client], [], []
        with patch("native_active.select.select", side_effect=ready):
            self.assertEqual(first.step(response["index"]), (None, -1, True, False))
        second = first.next_episode()
        self.assertIsNotNone(second.reset())
        self.assertEqual(second.frame, new_frame)
        self.assertFalse(second.rejected)
        self.assertFalse(second.pending)
        self.assertEqual(second.teacher.counter_passes, 0)
        append([dict(trace[2], episode=2, decision=3), dict(trace[3], episode=2, winner="p1")])
        self.assertEqual(second.step(response["index"]), (None, 1, True, False))

    def test_sequential_active_episodes_share_only_trace_offset_and_order(self):
        for number in (2, 1, 3):
            _, trace, response = self.evidence_run()
            client, peer = socket.socketpair()
            self.addCleanup(client.close)
            self.addCleanup(peer.close)
            path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "trace"
            trace[0].update(isolated_probe=True, controlled_seat=1)
            with path.open("w") as out:
                for row in trace[:2]:
                    print(json.dumps(row), file=out)
            peer.sendall((json.dumps(trace[1]) + "\n").encode())
            env = NativeEpisode(client, path, 1, timeout=1)
            env.reset()
            with self.assertRaises(RuntimeError):
                env.next_episode()
            with path.open("a") as out:
                for row in trace[2:] + [dict(trace[0], episode=number), dict(trace[-1], episode=number, winner="p1")]:
                    print(json.dumps(row), file=out)
            self.assertEqual(env.step(response["index"]), (None, -1, True, False))
            second = env.next_episode()
            self.assertEqual(second.reward, 0)
            self.assertIsNone(second.reset())
            self.assertEqual(second.truncated, number != 2)
            self.assertEqual(second.reward, int(number == 2))
            with self.assertRaises(RuntimeError):
                env.next_episode()

    def test_teacher_pairing_and_isolation_survive_prediction_marker_removal(self):
        model, trace, response = self.evidence_run()
        first = dict(trace[0], isolated_probe=True, controlled_seat=1)
        teacher = dict(trace[0], event="fallback", seat=1, decision=0, kind="main_action",
                       reason="teacher_unrepresented_native_action")
        enter = dict(trace[0], event="teacher_main", seat=1, turn=2, phase="enter")
        done = dict(enter, phase="return")
        def check(reset, middle, expected):
            result = audit([reset, *middle, *trace[1:]], [response], model=model, policy_sha="fixture")
            game = result["episodes"][0]
            self.assertEqual(game["status"], expected)
            self.assertFalse(game["training_eligible"])
            self.assertFalse(game["transitions"])
        check(first, [], "verified")
        check(first, [teacher, enter, done], "verified_mixed")
        check(trace[0], [teacher], "verified_mixed")
        for invalid in ([teacher], [enter, done], [teacher, enter], [teacher, enter, dict(done, turn=3)],
                        [teacher, enter, dict(done, seat=2)], [teacher, enter, done, done],
                        [dict(teacher, kind="counter", reason="isolated_counter_pass")]):
            check(first, invalid, "quarantined")

    def test_counter_teacher_needs_exact_window_and_pass(self):
        from native_arena import TeacherLedger
        enter = dict(event="teacher_counter", phase="enter", seat=1, turn=3, options=["72:PlayEvent"])
        passed = dict(event="fallback", seat=1, decision=0, kind="counter", reason="isolated_counter_pass")
        done = dict(enter, phase="return")
        ledger = TeacherLedger(1)
        for row in (enter, passed, done):
            ledger.record(row)
        self.assertEqual(ledger.counter_passes, 1)
        for rows in ([passed], [enter, done], [enter, passed, passed], [enter, passed, dict(done, turn=4)],
                     [enter, passed, dict(done, options=[])], [enter, dict(passed, seat=2)],
                     [enter, passed, dict(event="terminal")], [dict(enter, options=["72:PlayCharacter"])]):
            with self.assertRaises(ValueError):
                ledger = TeacherLedger(1)
                for row in rows:
                    ledger.record(row)

    def test_active_rejects_wrong_source_invalid_identity_and_unsafe_teacher(self):
        for bad in (dict(source="forced"), dict(seat=True), dict(episode=True), dict(directed=True),
                    dict(event="fallback", kind="clock", reason="bridge_or_reply"),
                    dict(event="fallback", kind="counter", decision=0, reason="invalid_counter_participants"),
                    dict(event="fallback", kind="main_action", decision=0, reason="v6_illegal_attacker_swap")):
            env, trace, response, peer = self.active_request()
            with env.trace.open("a") as out:
                print(json.dumps(dict(trace[2], **bad)), file=out)
                print(json.dumps(trace[-1]), file=out)
            self.assertEqual(env.step(response["index"]), (None, 0, False, True))

    def test_active_missing_or_wrong_receipt_and_disconnect(self):
        for case in ("missing", "mismatch", "disconnect"):
            env, trace, response, peer = self.active_request()
            if case == "disconnect":
                peer.close()
            else:
                with env.trace.open("a") as f:
                    if case == "mismatch":
                        print(json.dumps(dict(trace[2], index=1-response["index"])), file=f)
                    print(json.dumps(trace[-1]), file=f)
            self.assertEqual(env.step(response["index"]), (None, 0, False, True))

    def test_isolated_probe_and_invalid_v6_never_admit(self):
        model, trace, response = self.evidence_run()
        def check(trace, prediction):
            ep = audit(trace, [prediction], model=model, policy_sha="fixture")["episodes"][0]
            self.assertFalse(ep["training_eligible"])
            self.assertEqual(ep["transitions"], [])
            return ep["status"]
        self.assertEqual(check(trace, dict(response, isolated_probe=True)), "verified")
        for reason in ("invalid_counter_participants", "v6_illegal_attacker_swap", "v6_swap_check_failed", "null_scry_argument"):
            failure = dict(trace[0], event="fallback", decision=0, kind="main_action", reason=reason, seat=1)
            self.assertEqual(check(trace[:-1] + [failure, trace[-1]], response), "quarantined")

    def test_audit_revalidates_raw_v2_header_and_candidate(self):
        _, _, frame = frame_for_clock()
        frame.update(protocol=2, contract=arena.ACT_CONTRACT_VERSION, act_map=arena.ACT_MAP_VERSION,
                     map_sha256=act_map.describe()["sha256"])
        _, trace, response = self.evidence_run(frame)
        for key, value in (("map_sha256", "0" * 64), ("contract", "wrong"), ("p", True),
                           ("protocol", 2.0), ("cards", []), ("actions", [{}])):
            with self.subTest(field=key):
                bad = [trace[0], dict(frame, **{key: value}), *trace[2:]]
                result = audit(bad, [response])["episodes"][0]
                self.assertEqual(result["status"], "quarantined")
                self.assertEqual(result["transitions"], [])

    def test_audit_recomputes_inputs_and_does_not_copy_unverified_metadata(self):
        model, trace, response = self.evidence_run()
        for field, bad in (("state", [-999]), ("candidates", []), ("mask", [1, True]),
                           ("logits", [float("nan"), 1])):
            with self.subTest(field=field):
                game = audit(trace, [dict(response, **{field: bad})])["episodes"][0]
                self.assertEqual(game["status"], "quarantined")
                self.assertEqual(game["transitions"], [])
        with_private = dict(response, private_field={"hidden": 1})
        verified = audit(trace, [with_private], model=model, policy_sha="fixture")
        transition = verified["episodes"][0]["transitions"][0]
        self.assertEqual(transition["state"], response["state"])
        self.assertNotIn("private_field", transition)
        self.assertEqual(transition["logits"], response["logits"])

    def test_only_last_verified_model_action_receives_terminal_reward(self):
        model, trace, prediction = self.evidence_run()
        rows, proposals = [trace[0]], []
        for number in range(1, 4):
            frame = dict(trace[1], decision=number)
            if number == 3:
                frame.update(actions=frame["actions"][-1:], cards=frame["cards"][-1:])
            choice = dict(infer(model, frame), policy_sha256="fixture")
            receipt = dict(trace[2], decision=number, index=choice["index"], action=choice["action"],
                           source="forced" if number == 3 else "model")
            rows.extend([frame, receipt])
            proposals.append(choice)
        for winner, reward in (("p1", 1), ("draw", 0), ("p2", -1)):
            episode = audit(rows + [dict(trace[-1], winner=winner)], proposals, model=model,
                            policy_sha="fixture")["episodes"][0]
            self.assertEqual([(a["identity"][-1], a["reward"], a["terminated"])
                              for a in episode["transitions"]], [(1, 0, False), (2, reward, True)])
        failed = audit(rows, proposals, model=model, policy_sha="fixture")["episodes"][0]
        self.assertEqual(failed["transitions"], [])
        self.assertTrue(failed["truncated"])

    def test_audit_requires_checkpoint_recomputation_for_training_admission(self):
        model, trace, response = self.evidence_run()
        shifted = dict(response, logits=[value + 10.0 for value in response["logits"]])
        structure = audit(trace, [shifted])
        accepted = audit(trace, [response], model=model, policy_sha="fixture")
        self.assertFalse(structure["policy_recomputed"])
        self.assertIsNone(structure["checkpoint_sha256"])
        self.assertTrue(accepted["policy_recomputed"])
        self.assertEqual(accepted["checkpoint_sha256"], "fixture")
        self.assertEqual(structure["episodes"][0]["status"], "verified")
        self.assertEqual(structure["episodes"][0]["structural_model_actions"], 1)
        self.assertFalse(structure["episodes"][0]["training_eligible"])
        self.assertEqual(structure["episodes"][0]["transitions"], [])
        self.assertTrue(accepted["episodes"][0]["training_eligible"])
        for prediction, policy_sha in ((shifted, "fixture"), (response, "another-checkpoint")):
            rejected = audit(trace, [prediction], model=model, policy_sha=policy_sha)["episodes"][0]
            self.assertEqual(rejected["status"], "quarantined")
            self.assertFalse(rejected["training_eligible"])
            self.assertEqual(rejected["transitions"], [])

    def test_curve_counts_screening_episodes_without_training_admission(self):
        _, trace, response = self.evidence_run()
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            docs = {
                "summary.json": {"seat": 1, "p1_deck": "alpha", "p2_deck": "beta", "games_requested": 1},
                "fingerprints.json": {"weights": "fixture", "assembly": "asm", "plugin": "plugin"},
            }
            for filename, content in docs.items():
                (directory / filename).write_text(json.dumps(content), encoding="utf-8")
            for filename, rows in (("native_policy.jsonl", trace), ("predictions.jsonl", [response])):
                (directory / filename).write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            screening = native_result(directory, "fixture")
        self.assertEqual(screening["audited"], 1)
        self.assertEqual(screening["audit_scope"], "structure_only")

    def test_decision_order_rejects_reordered_pairs_and_allows_nested_receipts(self):
        model, (start, frame, receipt, terminal), first = self.evidence_run()
        nested = dict(frame, decision=frame["decision"] + 1)
        second = dict(infer(model, nested), policy_sha256="fixture")
        inner_receipt = dict(receipt, decision=nested["decision"], index=second["index"],
                             action=second["action"])
        predictions = [second, first]  # Prediction rows are joined by identity.
        args = {"model": model, "policy_sha": "fixture"}
        in_order = [start, frame, nested, inner_receipt, receipt, terminal]
        chronological = audit(in_order, predictions, **args)["episodes"][0]
        self.assertTrue(chronological["training_eligible"])
        self.assertEqual([sample["identity"][2] for sample in chronological["transitions"]], [2, 3])
        self.assertEqual(shadow(model, in_order, predictions, "fixture", full_trace=True)["failed"], [])
        reordered = [start, nested, inner_receipt, frame, receipt, terminal]
        bad = audit(reordered, predictions, **args)["episodes"][0]
        self.assertIn("decision_out_of_order:2", bad["failures"])
        self.assertFalse(bad["training_eligible"])
        self.assertEqual(bad["transitions"], [])
        shadow_failures = shadow(model, reordered, predictions, "fixture", full_trace=True)["failed"]
        self.assertIn("decision_out_of_order", [failure["reason"] for failure in shadow_failures])

    def test_duplicate_orphan_missing_and_late_evidence_fails(self):
        model, trace, response = self.evidence_run()
        orphan = dict(response, identity=["unseen-game", 1, 2])
        for rows in ([response, dict(response)], [response, orphan], []):
            with self.subTest(responses=len(rows)):
                audit_result = audit(trace, rows)
                self.assertEqual(audit_result["episodes"][0]["transitions"], [])
                self.assertTrue(shadow(model, trace, rows, "fixture")["failed"])
        for changed in ([trace[0], trace[2], trace[1], trace[3]],
                        [trace[0], trace[1], trace[3], trace[2]],
                        [*trace, dict(trace[1], decision=3)],
                        [*trace[:2], dict(trace[2], seat=2), trace[3]]):
            result = audit(changed, [response])["episodes"][0]
            self.assertEqual(result["status"], "quarantined")
            self.assertEqual(result["transitions"], [])

    def test_legacy_v1_is_opt_in_and_never_migrates_v2_or_partial_metadata(self):
        model, trace, response = self.evidence_run()
        old = {key: value for key, value in response.items()
               if key not in ("wire_protocol", "act_map_sha256")}
        self.assertEqual(audit(trace, [old])["episodes"][0]["status"], "quarantined")
        accepted = audit(trace, [old], legacy_v1=True)
        self.assertEqual(accepted["episodes"][0]["status"], "verified")
        self.assertEqual(accepted["legacy_v1_predictions"], 1)
        self.assertEqual(shadow(model, trace, [old], "fixture", legacy_v1=True)["failed"], [])
        self.assertTrue(shadow(model, trace, [dict(old, wire_protocol=1)], "fixture", legacy_v1=True)["failed"])
        frame = frame_for_act()
        model, trace, response = self.evidence_run(frame)
        self.assertEqual(audit(trace, [dict(old, **{k: response[k] for k in ("kind", "action", "index",
                                                                                 "state", "candidates", "mask", "logits")})],
                               legacy_v1=True)["episodes"][0]["status"], "quarantined")
        self.assertTrue(shadow(model, trace, [{k: v for k, v in response.items()
                                               if k not in ("wire_protocol", "act_map_sha256")}],
                               "fixture", legacy_v1=True)["failed"])

    def test_audit_distinguishes_forced_teacher_and_pre_execution_rejection(self):
        _, _, frame = frame_for_clock()
        frame = dict(frame, t="level", opt=0, actions=[dict(frame["actions"][0], kind="level")],
                     cards=frame["cards"][:1])
        _, trace, response = self.evidence_run(frame)
        teacher = dict(trace[2], event="fallback", decision=0, kind="mulligan", reason="teacher_unsupported")
        result = audit([trace[0], teacher, *trace[1:]], [response])["episodes"][0]
        self.assertEqual(result["status"], "verified_mixed")
        self.assertEqual(result["decision_outcomes"], {"forced": 1})
        self.assertEqual(result["transitions"], [])
        rejection = dict(teacher, decision=frame["decision"], kind="level", reason="bridge_or_reply")
        pred_error = {"identity": response["identity"], "error": "projection rejected"}
        result = audit([trace[0], trace[1], rejection, trace[3]], [pred_error])["episodes"][0]
        self.assertEqual(result["decision_outcomes"], {"rejected_before_execution": 1})
        self.assertEqual(result["status"], "quarantined")
        result = audit([trace[0], trace[1], rejection, trace[3]], [response])["episodes"][0]
        self.assertEqual(result["decision_outcomes"], {"abnormal_execution": 1})

    def test_audit_diagnostic_act_selection_is_never_a_transition(self):
        frame = frame_for_act()
        _, trace, response = self.evidence_run(frame)
        response.update(index=0, logits=[1.0, 0.0], action=frame["actions"][0])
        fallback = dict(trace[2], event="fallback", kind="main_action",
                        reason="teacher_act_execution_disabled")
        result = audit([trace[0], frame, fallback, trace[3]], [response])["episodes"][0]
        self.assertEqual(result["status"], "quarantined")
        self.assertEqual(result["decision_outcomes"], {"teacher_after_model_choice": 1})
        self.assertEqual(result["transitions"], [])

    def test_experimental_episode_is_never_admitted_even_without_an_act(self):
        model, trace, row = self.evidence_run()
        args = {"model": model, "policy_sha": "fixture"}
        experiment = [dict(trace[0], act_experiment=True), *trace[1:]]
        self.assertTrue(audit(trace, [row], **args)["episodes"][0]["training_eligible"])
        result = audit(experiment, [row], **args)["episodes"][0]
        self.assertIn("act_experimental_episode", result["failures"])
        self.assertFalse(result["training_eligible"])
        self.assertEqual(result["transitions"], [])
        self.assertEqual(shadow(model, experiment, [row], "fixture", full_trace=True)["failed"], [])

    def test_unsettled_act_cannot_be_admitted_with_an_apparently_valid_receipt(self):
        frame = frame_for_act()
        model, trace, row = self.evidence_run(frame)
        # Deterministically select the ACT without changing its projected features.
        row.update(index=0, logits=[1.0, 0.0], action=frame["actions"][0])
        actual = dict(trace[2], index=0, action=row["action"])
        from unittest.mock import patch
        with patch("native_arena.infer", return_value=row):
            result = audit([*trace[:2], actual, trace[-1]], [row],
                           model=model, policy_sha="fixture")["episodes"][0]
        self.assertIn("act_execution_without_settlement_contract:2", result["failures"])
        self.assertEqual(result["transitions"], [])
        for reason, outcome in (("act_experiment_rejected", "rejected_before_execution"),
                                ("act_experiment_unverified", "experimental_act_unverified")):
            fallback = dict(actual, event="fallback", kind="main_action", reason=reason)
            report = audit([*trace[:2], fallback, trace[-1]], [row])["episodes"][0]
            self.assertIn(f"{reason}:2", report["failures"])
            self.assertEqual(report["decision_outcomes"], {outcome: 1})
            self.assertEqual(report["transitions"], [])

    def test_act_settlement_requires_independent_paid_effect_and_queue_evidence(self):
        frame = frame_for_act()
        model, trace, row = self.evidence_run(frame)
        row.update(index=0, logits=[1.0, 0.0], action=frame["actions"][0])
        cost = {"scope": "activation", "parts": ["Stock", "RestSelf"], "stock_paid": 1,
                "expected_stock": 1, "rested": 1, "expected_rested": 1,
                "sent": 0, "expected_sent": 0, "moves": 1, "engine_committed": True,
                "verified": True}
        evidence = {"schema": 2, "outcome": "settled", "effect_completed": True,
                    "queue_completed": True, "optional_answer": None, "costs": [cost],
                    "target_counts": [1], "targets": [[1]], "slot_choices": 0,
                    "effect_moves": 1, "effect_move_tokens": [1],
                    "brd": {"source_rested": True, "brainstorm_count": 4, "flips": 4,
                            "hits": 1, "peeked": 3, "kept": 1, "discarded": 2}}
        receipt = dict(trace[2], index=0, action=row["action"], act_evidence=evidence)
        experimental = [dict(trace[0], act_experiment=True), frame, receipt, trace[-1]]
        from unittest.mock import patch
        with patch("native_arena.infer", return_value=row):
            verified = audit(experimental, [row], model=model, policy_sha="fixture")["episodes"][0]
            self.assertEqual(verified["decision_outcomes"], {"experimental_act_settled": 1})
            self.assertFalse(verified["training_eligible"])
        without_flag = audit([trace[0], *experimental[1:]], [row])["episodes"][0]
        self.assertIn("act_settlement_outside_experimental_episode:2", without_flag["failures"])
        for changed in (dict(evidence, effect_completed=False), dict(evidence, queue_completed=False),
                        dict(evidence, costs=[dict(cost, stock_paid=0)]),
                        dict(evidence, costs=[dict(cost, stock_paid=0, expected_stock=0)]),
                        dict(evidence, brd=dict(evidence["brd"], kept=0)),
                        dict(evidence, effect_move_tokens=[])):
            bad = audit([*experimental[:2], dict(receipt, act_evidence=changed), experimental[-1]],
                        [row])["episodes"][0]
            self.assertIn("act_execution_without_settlement_contract:2", bad["failures"])
            self.assertEqual(bad["transitions"], [])

    def test_brd_placement_requires_the_selected_token_in_a_final_stage_slot(self):
        from native_arena import _act_settlement
        ability = ability_for_brd()
        semantic = next(key for (card, key), entry in act_map.ENTRIES.items()
                        if card == "BRD/W139-001" and entry["block_index"] == 1)
        ability["semantic"].update(dict(zip(
            ("cost", "text_sha256", "lines_sha256", "requirement_sha256", "activation_limit"),
            semantic[1:6], strict=True)))
        def cost(scope, parts, stock, sent):
            return {"scope": scope, "parts": parts, "stock_paid": stock, "expected_stock": stock,
                    "rested": 0, "expected_rested": 0, "sent": sent, "expected_sent": sent,
                    "moves": stock + sent, "engine_committed": True, "verified": True}
        proof = {"schema": 2, "outcome": "settled", "effect_completed": True, "queue_completed": True,
                 "optional_answer": True, "target_counts": [1], "targets": [[2]], "slot_choices": 1,
                 "effect_moves": 1, "effect_move_tokens": [2],
                 "costs": [cost("activation", ["Stock"], 0, 0), cost("effect", ["Stock", "SendSelf"], 1, 1)],
                 "brd": {"source_sent": True, "placement_targets": [2], "placed_token": 2,
                         "moved_from_waiting_room": True, "entered_slot": 1, "final_slot": 1}}
        receipt = {"action": {"ability": ability, "instance": 77}, "act_evidence": proof}
        self.assertEqual(_act_settlement(receipt), "settled")
        for changed in ({"placed_token": 0, "final_slot": -1}, {"placed_token": 3}, {"placement_targets": None},
                        {"moved_from_waiting_room": False}, {"entered_slot": 0}):
            bad = dict(proof, brd=dict(proof["brd"], **changed))
            self.assertIsNone(_act_settlement(dict(receipt, act_evidence=bad)))
        empty = dict(proof, target_counts=[], targets=[], effect_moves=0, effect_move_tokens=[],
                     brd=dict(proof["brd"], placement_targets=[], placed_token=0, final_slot=-1))
        self.assertEqual(_act_settlement(dict(receipt, act_evidence=empty)), "settled")
        refusal = dict(empty, outcome="declined", optional_answer=False, costs=proof["costs"][:1])
        self.assertEqual(_act_settlement(dict(receipt, act_evidence=refusal)), "declined")

    def test_recovery_receipt_binds_cost_choice_move_and_final_location(self):
        from native_arena import _act_settlement
        ability = ability_for_brd()
        card_id = "STS/W140-024"
        semantic = next(key for card, key in act_map.ENTRIES if card == card_id)
        ability["card"]["template"] = card_id
        ability["semantic"].update(dict(zip(
            ("cost", "text_sha256", "lines_sha256", "requirement_sha256", "activation_limit"),
            semantic[1:6], strict=True)))
        cost = {"scope": "activation", "parts": ["Stock", "SendSelf"], "stock_paid": 0, "expected_stock": 0,
                "rested": 0, "expected_rested": 0, "sent": 1, "expected_sent": 1,
                "moves": 1, "engine_committed": True, "verified": True}
        recovery = {"source_in_memory": True, "prompts": 1, "selection_points": 1, "choices": [3],
                    "moved_to_hand": [3], "final_in_hand": [3]}
        proof = {"schema": 2, "outcome": "settled", "effect_completed": True, "queue_completed": True,
                 "optional_answer": None, "target_counts": [1], "targets": [[3]], "slot_choices": 0,
                 "effect_moves": 1, "effect_move_tokens": [3], "costs": [cost], "brd": {},
                 "recovery": recovery}
        receipt = {"action": {"ability": ability, "instance": 77}, "act_evidence": proof}
        self.assertEqual(_act_settlement(receipt), "settled")
        for change in ({"choices": [4]}, {"final_in_hand": []}, {"moved_to_hand": []},
                       {"source_in_memory": False}, {"prompts": True}):
            self.assertIsNone(_act_settlement(dict(receipt, act_evidence=dict(
                proof, recovery=dict(recovery, **change)))))
        staged = dict(proof, recovery=dict(recovery, eligible_count=1),
                      effect_moves=2, effect_move_tokens=[3, 3])
        self.assertEqual(_act_settlement(dict(receipt, act_evidence=staged)), "settled")
        empty = dict(recovery, eligible_count=0, choices=[], moved_to_hand=[], final_in_hand=[])
        empty_proof = dict(proof, recovery=empty, target_counts=[], targets=[],
                           effect_moves=0, effect_move_tokens=[])
        self.assertEqual(_act_settlement(dict(receipt, act_evidence=empty_proof)), "settled")
        for eligible in (1, True, -1, None):
            self.assertIsNone(_act_settlement(dict(receipt, act_evidence=dict(
                empty_proof, recovery=dict(empty, eligible_count=eligible)))))
        self.assertIsNone(_act_settlement(dict(receipt, act_evidence=dict(
            empty_proof, effect_moves=1, effect_move_tokens=[3]))))
        self.assertIsNone(_act_settlement(dict(receipt, act_evidence=dict(
            empty_proof, target_counts=[1], targets=[[3]]))))
        for record in (proof, staged):
            self.assertIsNone(_act_settlement(dict(receipt, act_evidence=dict(
                record, target_counts=[1], targets=[[4]]))))
        self.assertEqual(_act_settlement(dict(receipt, act_evidence=dict(
            staged, target_counts=[1], targets=[[3]]))), "settled")
        false_cost = dict(cost, sent=0, expected_sent=0)
        self.assertIsNone(_act_settlement(dict(receipt, act_evidence=dict(proof, costs=[false_cost]))))
        self.assertIsNone(_act_settlement(dict(receipt, act_evidence=dict(
            proof, fault_injected="after_stock_before_remaining_cost"))))

    def test_extended_sts_contracts_reject_incomplete_moves_and_effects(self):
        from native_arena import _verified_sts
        sacrifice = [(["Stock", "SendSelf"], 0, 0, 1)]
        pairs = [
            ("STS/W140-013", 1, sacrifice,
             {"choices": [2], "own_mill": 2, "opponent_mill": 2, "climaxes": 1, "bounced": [2]},
             ({"opponent_mill": 1}, {"bounced": []}, {"climaxes": 0})),
            ("STS/W140-019", 1, sacrifice,
             {"choices": [2], "changed_token": 2, "original_slot": 0, "final_slot": 0,
              "level": 3, "standing": True, "power_2000": True},
             ({"changed_token": 3}, {"final_slot": 1}, {"power_2000": False}, {"standing": False})),
            ("STS/W140-077", 0, [(["Stock", "Stock", "Discard", "Stock", "SendSelf"], 0, 0, 2)],
             {"choices": [2, 3], "discarded_token": 1, "recovered": [2], "memory_token": 3},
             ({"discarded_token": 2}, {"recovered": []}, {"memory_token": 0})),
        ]
        for card, block, costs, body, variants in pairs:
            with self.subTest(card=card):
                proof = dict(body, source_sent=True)
                self.assertTrue(_verified_sts(card, block, costs, {"sts": proof}))
                for variant in variants:
                    self.assertFalse(_verified_sts(card, block, costs, {"sts": dict(proof, **variant)}))
                self.assertFalse(_verified_sts(card, block, [], {"sts": proof}))

    def test_fixture_pick_is_not_a_model_prediction(self):
        model, trace, row = self.evidence_run()
        evidence = audit(trace, [dict(row, fixture_index=row["index"])],
                         model=model, policy_sha="fixture")["episodes"][0]
        self.assertIn("invalid_prediction:2:fixture_selection_requires_independent_audit", evidence["failures"])
        self.assertFalse(evidence["training_eligible"])

    def test_cli_returns_failure_and_preserves_report(self):
        _, trace, response = self.evidence_run()
        with tempfile.TemporaryDirectory() as temp:
            trace_path, predictions_path, output = [Path(temp) / p for p in ("trace", "pred", "result")]
            trace_path.write_text("\n".join(json.dumps(row) for row in trace), encoding="utf-8")
            predictions_path.write_text(json.dumps(dict(response, mask=[False, False])), encoding="utf-8")
            cmd = [sys.executable, "-B", str(Path(__file__).with_name("native_arena.py")), "audit",
                   "--trace", str(trace_path), "--predictions", str(predictions_path), "--output", str(output)]
            self.assertEqual(subprocess.run(cmd, capture_output=True, timeout=30).returncode, 1)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["episodes"][0]["status"], "quarantined")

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
        first = frame["actions"][0]
        second = deepcopy(first)
        second["ability"].update(id="nact:probe:1:2:77:1", ordinal=1, effect_number=1)
        semantic = next(key for (card, key), entry in act_map.ENTRIES.items()
                        if card == "BRD/W139-001" and entry["block_index"] == 1)
        second["ability"]["semantic"].update(dict(zip(
            ("cost", "text_sha256", "lines_sha256", "requirement_sha256", "activation_limit"),
            semantic[1:6], strict=True)))
        other = deepcopy(first)
        other.update(instance=78, slot=1, source="mid")
        other["ability"].update(id="nact:probe:1:2:78:2", slot="mid")
        other["ability"]["card"]["instance"] = 78
        frame["actions"][1:1] = [second, other]
        frame["cards"][1:1] = [dict(frame["cards"][0], i=i) for i in (1, 2)]
        state, vectors, actions = project(frame)
        self.assertEqual([(row.instance, row.ability_index) for row in actions[:3]], [(77, 0), (77, 1), (78, 0)])
        self.assertEqual((vectors[0] != vectors[1]).nonzero().flatten().tolist(), [arena.ACTION_DIM - 3])
        self.assertFalse(torch.equal(vectors[0], vectors[2]))

        order = [2, 0, 3, 1]
        cards = [dict(frame["cards"][j], i=i) if frame["cards"][j] else None
                 for i, j in enumerate(order)]
        reordered = dict(frame, actions=[frame["actions"][j] for j in order], cards=cards)
        new_state, new_vectors, new_actions = project(reordered)
        torch.testing.assert_close(new_state, state, rtol=0, atol=0)
        torch.testing.assert_close(new_vectors, vectors[order], rtol=0, atol=0)
        self.assertEqual([a.semantic_key for a in new_actions], [actions[j].semantic_key for j in order])

    def test_nested_diagnostics_cannot_change_policy_or_admission(self):
        model, trace, prediction = self.evidence_run()
        secret = "local-diagnostic-marker"
        frame = dict(trace[1], act_probe={"deck_order": [secret]}, oracle={"hand": [secret]})
        nested = dict(frame, decision=3)
        second = dict(infer(model, nested), policy_sha256="fixture")
        receipt = dict(trace[2], decision=3, action=second["action"], index=second["index"])
        events = [trace[0], trace[1], nested, receipt, trace[2], trace[3]]
        diagnostic = [{"event": kind, "episode": None, "action": secret}
                      for kind in ("act_probe", "act_apply", "act_move")]
        instrumented = [trace[0], frame, diagnostic[0], nested, diagnostic[1],
                        receipt, diagnostic[2], trace[2], trace[3]]
        self.assertEqual(infer(model, frame), infer(model, trace[1]))
        predictions = [prediction, second]
        kwargs = {"model": model, "policy_sha": "fixture"}
        observed = audit(instrumented, predictions, **kwargs)
        self.assertEqual(observed, audit(events, predictions, **kwargs))
        self.assertTrue(observed["episodes"][0]["training_eligible"])
        self.assertNotIn(secret, json.dumps(observed))
        self.assertEqual(shadow(model, instrumented, predictions, "fixture", full_trace=True)["failed"], [])


if __name__ == "__main__":
    unittest.main()
