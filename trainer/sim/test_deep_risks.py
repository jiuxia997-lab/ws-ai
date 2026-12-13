"""Regression checks for training output safety, exact resume and replay validation."""
import argparse
from collections import Counter
from copy import deepcopy
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import arena
from cards import Card
import native_replay
from rules import Engine
from state import GameState

from selfplay import DEFAULT_GAME_ROOT

GAME_ROOT = DEFAULT_GAME_ROOT


class CheckpointSafetyTests(unittest.TestCase):
    def test_reject_nonfinite_and_malformed_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.pt"
            for bad in ([1], {"arena_version": 1},
                        {"arena_version": 1, "deck_signature": "test", "model": {"x": torch.tensor(float('nan'))}}):
                with self.subTest(bad_type=type(bad).__name__):
                    torch.save(bad, path)
                    with self.assertRaises(ValueError):
                        arena.load_checkpoint(path)

    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            path.write_bytes(b"existing-model")
            with self.assertRaisesRegex(ValueError, "already exists"):
                with arena.training_output(path):
                    self.fail("an existing model must not become writable")
            self.assertEqual(path.read_bytes(), b"existing-model")
            self.assertFalse(path.with_suffix(".pt.lock").exists())

    def test_output_lock_has_one_owner_and_allows_explicit_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            path.write_bytes(b"existing-model")
            with arena.training_output(path, path):
                with self.assertRaisesRegex(ValueError, "locked"):
                    with arena.training_output(path, path):
                        self.fail("second writer acquired the same checkpoint")
                self.assertTrue(path.with_suffix(".pt.lock").exists())
            self.assertFalse(path.with_suffix(".pt.lock").exists())

    def test_failed_atomic_save_keeps_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            path.write_bytes(b"previous-checkpoint")
            with patch("arena.torch.save", side_effect=OSError("disk write failed")):
                with self.assertRaises(OSError):
                    arena.save_checkpoint(path, {"model": "new"})
            self.assertEqual(path.read_bytes(), b"previous-checkpoint")
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_resume_rejects_changed_schedule_and_legacy_configuration(self):
        args = SimpleNamespace(batch_games=2, eval_every=8, warmup_games=0, entropy=.01,
                               lr=.0003, seed=7, games=8)
        checkpoint = {"training_config_version": 1, "training_config": arena.training_config(args), "resume_safe_boundary": True,
                      "games": 4, "seed": 7, "optimizer": {}, "league": []}
        arena.validate_resume(checkpoint, args)
        for key in arena.RESUME_PARAMETERS:
            with self.subTest(key=key):
                changed = deepcopy(checkpoint)
                changed["training_config"][key] += 1
                with self.assertRaisesRegex(ValueError, key):
                    arena.validate_resume(changed, args)
        with self.assertRaisesRegex(ValueError, "versioned training configuration"):
            arena.validate_resume({}, args)
        checkpoint["resume_safe_boundary"] = False
        with self.assertRaisesRegex(ValueError, "partial training batch"):
            arena.validate_resume(checkpoint, args)

    def test_main_action_safety_limit_truncates_instead_of_skipping_phase(self):
        gs = GameState({}, [[], []])
        eng = Engine(gs, None, stage_moves=True)
        eng.rule_audit = Counter()
        card = gs.spawn(Card("movable"), 0)
        gs.move(card, gs.players[0].stage["mid"])
        routine = eng.main_phase(gs.players[0])
        request = next(routine)
        with self.assertRaises(StopIteration):
            for _ in range(61):
                move = next(action for action in request["acts"] if action["kind"] == "move")
                request = routine.send(move)
        self.assertTrue(gs.game_over)
        self.assertIsNone(gs.winner)
        self.assertEqual(eng.rule_audit["safety limit: main actions"], 1)


class ReplaySafetyTests(unittest.TestCase):
    def test_unlogged_stock_clock_cost_requires_exact_unique_state(self):
        tape = self.tape("yesno", [False, True], True)
        player = tape.gs.players[0]
        for zone, name in ((player.stock, "stock"), (player.deck, "bottom"), (player.deck, "clock")):
            tape.gs.move(tape.gs.spawn(Card(name), 0), zone)
        original = tape.gs
        tape.rows = [{"type": "decision", "decision": "choose", "seat": 1,
                      "turn": 0, "phase": "Main", "seq": 1}]
        def compare(row):
            p = tape.gs.players[0]
            if p.stock.size != 0 or p.clock.size != 1 or p.wr.size != 1:
                tape.fail("state_difference", row)
        tape.compare_state = compare
        self.assertTrue(tape.answer({"t": "yesno", "p": 1, "meta": "Pay 1 Clock?"}))
        self.assertIs(tape.gs, original)
        self.assertEqual(player.stock.size, 1)
        self.assertEqual(player.clock.size, 0)
        self.assertEqual(tape.boundaries["inferred_unlogged_stock_clock_cost"], 1)
        tape.compare_state = lambda row: tape.fail("state_difference", row)
        with self.assertRaises(native_replay.Divergence):
            tape.answer({"t": "yesno", "p": 1, "meta": "Pay 1 Clock?"})

    def test_unlogged_stock_payment_needs_unique_post_trigger_state(self):
        tape = self.tape("yesno", [False, True], True)
        player = tape.gs.players[0]
        for zone, name in ((player.stock, "stock"), (player.deck, "bottom"), (player.deck, "trigger")):
            tape.gs.move(tape.gs.spawn(Card(name), 0), zone)
        original = tape.gs
        tape.rows = [{"type": "decision", "decision": "yesno", "seat": 1, "turn": 0,
                      "phase": "Main", "options": [False, True], "answer": True,
                      "detail": {"prompt": "抽1张卡?"}, "seq": 1}]
        def compare(row):
            if tape.gs.players[0].stock.size != 0 or tape.gs.trigger_zone.size != 1:
                tape.fail("state_difference", row)
        tape.compare_state = compare
        self.assertTrue(tape.answer({"t": "yesno", "p": 1, "meta": "Pay 1?"}))
        self.assertIs(tape.gs, original)
        self.assertEqual(player.stock.size, 1)
        self.assertEqual(tape.boundaries["inferred_unlogged_stock_cost"], 1)
        tape.compare_state = lambda row: tape.fail("state_difference", row)
        with self.assertRaises(native_replay.Divergence):
            tape.answer({"t": "yesno", "p": 1, "meta": "Pay 1?"})

    def test_unlogged_discard_requires_unique_matching_zone_delta(self):
        tape = self.tape("yesno", [False, True], True)
        player = tape.gs.players[0]
        a = tape.gs.spawn(Card("a"), 0)
        b = tape.gs.spawn(Card("b"), 0)
        tape.gs.move(a, player.hand)
        tape.gs.move(b, player.hand)
        tape.native_keys = {a.uid: 101, b.uid: 102}
        tape.rows = [{"type": "boundary", "seat": 1, "state": [{"seat": 1, "hand": [102], "wr": [101]}]}]
        req = {"t": "choose", "p": 1, "meta": "Discard", "amt": 1, "opt": False,
               "uids": [a.uid, b.uid]}
        self.assertEqual(tape.answer(req), [0])
        self.assertEqual(tape.boundaries["inferred_unlogged_discards"], 1)
        tape.rows[0]["state"][0]["wr"] = []
        with self.assertRaises(native_replay.Divergence):
            tape.answer(req)

    def test_encore_needs_explicit_ai_branch_or_genuine_decision(self):
        tape = self.tape("encore", [False, True], True)
        gs, p = tape.gs, tape.gs.players[0]
        source = gs.spawn(Card("source"), 0)
        gs.move(source, p.wr)
        tape.native_keys = {source.uid: 91}
        req = {"t": "encore", "p": 1, "uids": [source.uid]}
        asked = dict(tape.rows[0], detail={"source": 91})
        auto = dict(type="auto_decline", cost="Encore3", source=91, seat=1, turn=0,
                    phase="Main", evidence="payable_ai_false")
        tape.rows = [auto]
        with self.assertRaises(native_replay.Divergence):
            tape.answer(req)
        for _ in range(3):
            gs.move(gs.spawn(Card("stock"), 0), p.stock)
        for bad in (dict(type="boundary", seat=1, seq=1), dict(auto, source=90),
                    dict(auto, seat=2), dict(auto, cost="other"), dict(auto, evidence=None), dict(asked, detail={})):
            tape.rows = [bad]
            with self.assertRaises(native_replay.Divergence):
                tape.answer(req)
            self.assertEqual(tape.cursor, 0)
        tape.rows = [auto, asked]
        self.assertFalse(tape.answer(req))
        self.assertEqual(tape.boundaries, {"observed_auto_decline_encore": 1})
        self.assertFalse(tape.matched)
        self.assertTrue(tape.answer(req))
        self.assertEqual(tape.matched["encore"], 1)
        tape.cursor = 0
        tape.compare_state = lambda row: tape.fail("state_difference", row)
        with self.assertRaises(native_replay.Divergence):
            tape.answer(req)

    def test_legacy_main_must_not_ignore_missing_hand_action(self):
        tape = self.tape("main_action", [{"kind": "pass"}], {"kind": "pass"})
        tape.rows[0]["menu_failure"] = "unsupported_action:HandAction"
        with self.assertRaises(native_replay.Divergence) as error:
            tape.answer({"t": "main_action", "p": 1, "acts": [{"kind": "pass"}]})
        self.assertEqual(error.exception.detail["kind"], "unsupported_hand_action")

    def test_opponent_stage_removal_asks_the_departing_owner(self):
        tape = self.tape("yesno", [False, True], True)
        engine = native_replay.NativeReplayEngine(tape)
        gs = tape.gs
        p, opponent = gs.players
        for _ in range(3):
            gs.move(gs.spawn(Card("stock"), 1), opponent.stock)
        target = gs.spawn(Card("target"), 1)
        gs.move(target, opponent.stage["mid"])
        fx = engine.fx.run(["MoveCard OpponentWaitingRoom"], None, p, targets=[target])
        question = next(fx)
        self.assertEqual((question["t"], question["p"], question["uids"]), ("encore", 2, [target.uid]))
        with self.assertRaises(StopIteration):
            fx.send(False)
        self.assertIs(target.zone, opponent.wr)

    def test_paid_stage_departure_waits_until_effect_resolves_for_encore(self):
        tape = self.tape("yesno", [False, True], True)
        eng = native_replay.NativeReplayEngine(tape)
        gs, p = eng.gs, eng.gs.players[0]
        def put(zone):
            card = gs.spawn(Card("target"), p.idx)
            gs.move(card, zone)
            return card
        for _ in range(3):
            put(p.stock)
        put(p.deck)
        top = put(p.deck)
        source, ally = put(p.stage["left"]), put(p.stage["mid"])
        fx = eng.fx.run(["PayCost Send 1 WaitingRoom Other", "{", "TargetTop Deck 1",
                         "MoveCard Hand", "}"], source, p)
        self.assertEqual(next(fx)["effect_source"], source.uid)
        pay = fx.send(True)
        self.assertEqual((pay["meta"], pay["uids"]), ("Pay: StageSend", [ally.uid]))
        self.assertFalse(native_replay.forced_choice(dict(
            type="decision", decision="choose", options=[1], answer=[1],
            detail={"optional": False, "cost": "StageSend"})))
        encore = fx.send([0])
        self.assertEqual((encore["t"], encore["uids"]), ("encore", [ally.uid]))
        self.assertIs(top.zone, p.hand)
        self.assertIs(ally.zone, p.wr)
        with self.assertRaises(StopIteration):
            fx.send(False)
        self.assertEqual(p.stock.size, 3)

    def test_question_identity_distinguishes_marker_from_on_play_payment(self):
        for detail in ({"source": 21, "prompt": "marker"}, {"source": 22, "effect": 1}):
            tape = self.tape("yesno", [False, True], True)
            tape.native_keys = {1: 21}
            tape.rows[0]["detail"] = detail
            with self.assertRaises(native_replay.Divergence):
                tape.answer({"t": "yesno", "p": 1, "effect_source": 1, "meta": "Pay Discard 1 Any?"})

    def test_stage_send_cannot_consume_an_unrelated_later_choice(self):
        tape = self.tape("choose", [21, 22], [22])
        tape.native_keys = {1: 21, 2: 22}
        req = {"t": "choose", "p": 1, "meta": "Pay: StageSend", "uids": [2, 1]}
        row = tape.rows[0]
        row["detail"] = {"amount": 1, "optional": False}
        with self.assertRaises(native_replay.Divergence) as error:
            tape.answer(req)
        self.assertEqual(error.exception.detail["kind"], "missing_stage_send_evidence")
        self.assertEqual(tape.cursor, 0)
        row["detail"]["cost"] = "StageSend"
        for bad in ([], [22, 21], [23]):
            with self.assertRaises(native_replay.Divergence):
                tape.card_choice(req, dict(row, answer=bad))
        self.assertEqual(tape.answer(req), [0])

    def test_recorded_stage_movement_checks_state_and_destination(self):
        tape = self.tape("yesno", [False, True], True)
        gs = tape.gs
        card = gs.spawn(Card("test"), 0)
        gs.move(card, gs.players[0].stage["left"])
        tape.rows = [{"type": "stage_swap", "seat": 1, "from": "left", "to": "rightback", "seq": 1}]
        seen = []
        tape.compare_state = lambda row: seen.append(card.zone.name)
        engine = native_replay.NativeReplayEngine(tape)
        engine.move_to_open_stage(card, gs.players[0].stage["rightback"])
        self.assertEqual(seen, ["left"])
        self.assertEqual(card.zone.name, "rightback")
        self.assertEqual(tape.boundaries["stage_swap"], 1)

    def test_recorded_stage_movement_rejects_wrong_slot(self):
        tape = self.tape("yesno", [False, True], True)
        gs = tape.gs
        card = gs.spawn(Card("test"), 0)
        gs.move(card, gs.players[0].stage["left"])
        tape.rows = [{"type": "stage_swap", "seat": 1, "from": "left", "to": "rightback", "seq": 1}]
        with self.assertRaises(native_replay.Divergence):
            native_replay.NativeReplayEngine(tape).move_to_open_stage(card, gs.players[0].stage["leftback"])
        self.assertEqual(card.zone.name, "left")

    def tape(self, kind, options, answer):
        tape = object.__new__(native_replay.Tape)
        tape.gs = GameState({}, [[], []])
        tape.gs.phase = "Main"
        tape.rows = [{"type": "decision", "decision": kind, "seat": 1, "turn": 0,
                      "phase": "Main", "seq": 1, "options": options, "answer": answer}]
        tape.cursor = 0
        tape.pending_main_play = None
        tape.matched = Counter()
        tape.boundaries = Counter()
        tape.compare_state = lambda row: None
        return tape

    def test_transfer_receipt_requires_exact_request_actor_and_zone(self):
        for change in ({}, {"actor": 8}, {"request": 2}, {"seat": 2}, {"missing": True}):
            tape = self.tape("choose", [7], [7])
            tape.rows[0].update(transferEvidence=1, detail={"cost": "StageSend"})
            tape.cursor = 1
            p = tape.gs.players[0]
            card = tape.gs.spawn(Card("a"), 0)
            tape.gs.move(card, p.wr)
            tape.native_keys = {card.uid: 7}
            if not change.get("missing"):
                receipt = dict(type="boundary", name="stage_payment", seq=2, seat=1,
                               turn=0, phase="Main", request=1, actor=7)
                tape.rows.append({**receipt, **change})
            if change:
                with self.assertRaises(native_replay.Divergence):
                    tape.check_stage_payment(p)
            else:
                tape.check_stage_payment(p)
                self.assertEqual(tape.boundaries["stage_payment"], 1)

    def test_terminal_hand_clock_checks_exact_disposal(self):
        from native_parity import card_execution
        old = dict(seat=1, hand=[7], level=[11, 12, 13], clock=list(range(1, 7)), wr=[])
        new = dict(seat=1, hand=[], level=[11, 12, 13, 1], clock=[], wr=list(range(2, 8)))
        before = dict(seat=1, decision="choose", answer=[7], detail={"cost": "HandClock"}, state=[old])
        self.assertTrue(card_execution(before, dict(state=[new])))
        new["wr"].reverse()
        self.assertFalse(card_execution(before, dict(state=[new])))

    def test_terminal_rpg_search_keeps_trait_and_source(self):
        for source in (1, 2):
            tape = self.tape("choose", [2], [2])
            p = tape.gs.players[0]
            cards = [tape.gs.spawn(c, 0) for c in (Card("BRD/W139-075"),
                     Card("a", traits=("RPG",), level=2), Card("b"))]
            for c in cards:
                tape.gs.move(c, p.stage["mid"] if c is cards[0] else p.deck)
            tape.native_keys = {c.uid: i for i, c in enumerate(cards, 1)}
            tape.gs.winner = 1
            tape.terminal_search = cards[0]
            tape.rows[0]["detail"] = dict(source=source, optional=True, amount=1)
            tape.rows.extend([dict(type="shuffle", seat=1, order=[3]), dict(type="winner", winner=2)])
            if source == 1:
                tape.winner()
                self.assertEqual(p.hand.cards, [cards[1]])
            else:
                with self.assertRaises(native_replay.Divergence):
                    tape.winner()

    def test_boolean_candidate_mismatch_is_a_divergence(self):
        with self.assertRaises(native_replay.Divergence) as exc:
            self.tape("yesno", [True], True).answer({"t": "yesno", "p": 1})
        self.assertEqual(exc.exception.detail["kind"], "candidate_difference")
        self.assertIn(False, exc.exception.detail["python_options"])

    def test_multi_candidate_contents_and_order_are_checked(self):
        for choices in (["A", "C"], ["B", "A"], None):
            with self.subTest(choices=choices):
                with self.assertRaises(native_replay.Divergence):
                    self.tape("multi", ["A", "B"], 1).answer({"t": "multi", "p": 1, "choices": choices})
        self.assertEqual(self.tape("multi", ["A", "B"], 1).answer(
            {"t": "multi", "p": 1, "choices": ["A", "B"]}), [1])

    def test_interpreter_exposes_real_multiple_choice_candidates(self):
        gs = GameState({}, [[], []])
        source = gs.spawn(Card("test"), 0)
        gs.move(source, gs.players[0].stage["mid"])
        routine = Engine(gs, None).fx.run(["MultipleChoiceQuestion Question|A|B"], source, gs.players[0])
        try:
            request = next(routine)
            self.assertEqual(request["t"], "multi")
            self.assertEqual(request["choices"], ["A", "B"])
        finally:
            routine.close()

    def test_replay_cannot_overwrite_or_double_count_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Weiss Schwarz_Data/StreamingAssets/Cards").mkdir(parents=True)
            first, second, output = root / "a.jsonl", root / "b.jsonl", root / "report.json"
            first.write_bytes(b"")
            second.write_bytes(b"")
            for tapes, out, message in (([first], first, "must differ"),
                                        ([first, first], output, "duplicate --tape"),
                                        ([first, second], output, "duplicate tape contents")):
                with self.subTest(message=message):
                    argv = ["native_replay.py", "--game-root", str(root), "--output", str(out)]
                    for path in tapes:
                        argv += ["--tape", str(path)]
                    error = io.StringIO()
                    with patch.object(sys, "argv", argv), patch("native_replay.CardDB", return_value=object()), redirect_stderr(error):
                        with self.assertRaises(SystemExit) as exc:
                            native_replay.main()
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn(message, error.getvalue())
                    self.assertEqual(first.read_bytes(), b"")
                    self.assertFalse(output.exists())


class ResumeIntegrationTests(unittest.TestCase):
    def test_split_resume_matches_uninterrupted_training(self):
        if not (GAME_ROOT / "Weiss Schwarz_Data/StreamingAssets/Cards").is_dir():
            self.skipTest("CH-0.7 card resources are required")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            initial, whole, split = (root / name for name in ("initial.pt", "whole.pt", "split.pt"))
            torch.manual_seed(7)
            torch.save({"arena_version": 1, "deck_signature": "init-only",
                        "model": arena.ArenaNet(action_encoding=arena.LEGACY_ACTION_ENCODING).state_dict()}, initial)
            command = [sys.executable, "-B", "-X", "utf8", str(arena.SIM / "arena.py"),
                       "--game-root", str(GAME_ROOT), "--deck", "bd2", "--seed", "7",
                       "--batch-games", "2", "--warmup-games", "0", "--eval-every", "8", "--eval-pairs", "1"]
            for mode, source, total, out in (("--init", initial, 8, whole), ("--init", initial, 4, split),
                                             ("--resume", split, 8, None)):
                args = command + [mode, str(source), "--games", str(total)]
                if out is not None:
                    args += ["--out", str(out)]
                result = subprocess.run(args, cwd=root, capture_output=True, text=True, encoding="utf-8", timeout=90)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            a, b = (torch.load(path, map_location="cpu", weights_only=True) for path in (whole, split))
            self.assertEqual((a["games"], b["games"]), (8, 8))
            self.assertEqual(len(a["league"]), len(b["league"]))
            for left, right in zip(a["league"], b["league"], strict=True):
                for key in left:
                    self.assertTrue(torch.equal(left[key], right[key]), f"league.{key}")
            for key in a["model"]:
                self.assertTrue(torch.equal(a["model"][key], b["model"][key]), key)
            self.assertEqual(a["optimizer"]["param_groups"], b["optimizer"]["param_groups"])
            for key in a["optimizer"]["state"]:
                for field in a["optimizer"]["state"][key]:
                    self.assertTrue(torch.equal(a["optimizer"]["state"][key][field],
                                                b["optimizer"]["state"][key][field]), f"optimizer.{key}.{field}")
            partial = root / "partial.pt"
            result = subprocess.run(command + ["--init", str(initial), "--games", "3", "--out", str(partial)],
                                    cwd=root, capture_output=True, text=True, encoding="utf-8", timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            saved = torch.load(partial, map_location="cpu", weights_only=True)
            self.assertIs(saved["resume_safe_boundary"], False)
            result = subprocess.run(command + ["--resume", str(partial), "--games", "8"],
                                    cwd=root, capture_output=True, text=True, encoding="utf-8", timeout=90)
            self.assertEqual(result.returncode, 2)
            self.assertIn("partial training batch", result.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--game-root", type=Path, default=GAME_ROOT)
    args, rest = parser.parse_known_args()
    GAME_ROOT = args.game_root
    unittest.main(argv=[__file__, *rest])
