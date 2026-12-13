"""Synthetic counterexamples, never counted as natural frames."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from cards import CardDB, Card, Block
from types import SimpleNamespace
import unittest

import torch

from native_parity import classify, align, compare_encoded, execution, game_id, native_inputs, visible
from native_replay import ReplayEffects, Tape, Divergence
from effects import Ctx
from state import STAGE_ORDER


def side(seat):
    snapshot = dict(seat=seat, lv=0, hand=[11, 12], deck=[13], stock=[14],
                    wr=[], clock=[], memory=[], climax=[])
    snapshot["stage"] = {s: dict(cards=[], pos=None) for s in STAGE_ORDER}
    return snapshot


class ParityTests(unittest.TestCase):
    def test_replay_provenance_is_explicit_and_uniform(self):
        from native_replay import sample_class
        for flags, expected in (([False], "natural"), ([True], "directed"), ([0], "invalid"),
                                ([None], "invalid"), ([False, True], "invalid")):
            self.assertEqual(sample_class({i: [dict(type="initial", directed=f)]
                                           for i, f in enumerate(flags)}), expected)
        self.assertEqual(sample_class({1: [dict(type="initial")]}), "legacy")
        self.assertEqual(sample_class({1: [dict(type="initial", directed=False),
                                           dict(type="decision", directed=True)]}), "invalid")

    def test_choice_needs_matching_trigger_reveal_and_destination(self):
        from native_parity import choice_destination
        before = dict(game=1, turn=4, seat=1, detail=dict(source=8), answer=[9],
                      state=[dict(seat=1, trigger=[8], wr=[9])])
        prompt = dict(game=1, turn=4, seat=1, decision="multi", answer=0,
                      detail=dict(source=8, prompt="将这张卡返回手牌还是放置到费用区?"),
                      state=[dict(seat=1, trigger=[8], wr=[], scry=[9])])
        self.assertEqual(choice_destination(before, prompt), "hand")
        self.assertEqual(choice_destination(before, dict(prompt, answer=1)), "stock")
        for change in (dict(answer=True), dict(turn=5), dict(detail=dict(prompt["detail"], source=7)),
                       dict(state=[dict(prompt["state"][0], scry=[10])])):
            self.assertIsNone(choice_destination(before, dict(prompt, **change)))

    def test_process_quarantine_is_fail_closed(self):
        from native_replay import run_evidence
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "native_replay.jsonl"
            rows = {1: [dict(type="winner", winner=1)]}
            def errors():
                return run_evidence(path, rows)["errors"]
            self.assertTrue(errors())
            (path.parent / "summary.json").write_text(
                '{"status":"requested_terminals","terminal_count":1,"games_requested":1}')
            terminal = "NATIVE_RESULT game=1 winner=p1\n"
            for name in ("ws_train.log", "LogOutput.log", "unity-player.log"):
                (path.parent / name).write_text(terminal)
            self.assertFalse(errors())
            unity = path.parent / "unity-player.log"
            for bad in ("NullReferenceException: fault\n at AIVersion6+<AICounterStep>",
                        "REPLAY_COUNTER_FAIL", "InvalidOperationException: x",
                        "REPLAY_INVALID", "COUNTER_NULL"):
                unity.write_text(terminal + bad)
                self.assertTrue(errors(), bad)
            unity.write_text(terminal.replace("p1", "p2"))
            self.assertTrue(errors())
            unity.write_text("")
            self.assertTrue(errors())

    def test_end_discard_count_and_duplicates(self):
        tape = Tape.__new__(Tape)
        tape.gs = SimpleNamespace(turn_no=2, phase="End")
        tape.native_keys = {1: 41, 2: 42, 3: 43}
        req = dict(t="end_discard", uids=[1, 2, 3], amt=2)
        row = dict(type="decision", options=[41, 42, 43], answer=[43, 41],
                   detail=dict(amount=2, optional=False))
        self.assertEqual(tape.card_choice(req, row), [2, 0])
        for answer in ([41], [41, 41], [41, 42, 43]):
            with self.assertRaises(Divergence):
                tape.card_choice(req, dict(row, answer=answer))

    def test_card_projection_reorder_and_hidden_invariance(self):
        from native_parity import project_cards, card_contract
        arena = dict(slots=[-1, -1], meColors=0, opColors=0, ownTurn=1, firstTurn=1,
                     meKnown=0, opKnown=0, facing=[None]*5)
        cards = [dict(i=i, id=str(i), lv=i, co=0, pw=1000, so=1, col=0, cat="H", tr="", st=0,
                      arenaStand=1) for i in range(2)]
        row = dict(seat=1, decision="clock", options=[11, 12], state=[side(1), side(2)],
                   menu=dict(uids=[11, 12], cards=cards, arena=arena))
        ids = {11: "0", 12: "1"}
        def project():
            return project_cards(row, ids, card_contract(row))
        initial, encoded = project()
        from native_parity import check_masks
        row["state"][0]["hand"] = [11, 90]
        with self.assertRaisesRegex(ValueError, "illegal_candidate_zone"):
            project()
        row["state"][0]["hand"] = [11, 12]
        row["state"][1].update(deck=[98], hand=[90, 91], stock=[92])
        row["menu"]["uids"].reverse()
        row["options"].reverse()
        row["menu"]["cards"] = [dict(c, i=i) for i, c in enumerate(reversed(cards))]
        keys, other = project()
        self.assertEqual(compare_encoded(encoded, other, align(initial, keys)), (None, []))
        self.assertFalse(check_masks(initial, keys, align(initial, keys),
                                     [True]*len(keys), [True]*len(keys))["fallback_required"])
        row["menu"]["uids"][0] = 11
        with self.assertRaises(ValueError):
            project()

    def test_mode_needs_same_snapshot_instance_and_distinct_modes(self):
        from native_parity import project_cards
        public = dict(slots=[STAGE_ORDER.index("mid")], meColors=0, opColors=0,
                      ownTurn=1, firstTurn=0, meKnown=0, opKnown=0, facing=[None]*5)
        card = dict(i=0, id="A", lv=1, co=0, pw=1000, so=1, col=0, cat="H",
                    tr="", st=1, arenaStand=1)
        row = dict(seq=4, turn=3, phase="Attack", game=1, seat=1, decision="attack_choice",
                   answer=[17], options=[17], state=[side(1), side(2)],
                   menu=dict(uids=[17], cards=[card], arena=public))
        row["state"][0]["stage"]["mid"] = dict(cards=[17], pos=0)
        mode = dict(row, seq=5, decision="attack_mode", options=["frontal", "side"])
        def project(m):
            return project_cards(row, {17:"A"}, {"t":"attack_choice"}, mode_row=m)
        keys, encoded = project(mode)
        self.assertNotEqual(keys[0], keys[1])
        self.assertFalse(torch.equal(encoded[1][0], encoded[1][1]))
        reverse, other = project(dict(mode, options=["side", "frontal"]))
        self.assertEqual(compare_encoded(encoded, other, align(keys, reverse)), (None, []))
        for change in (dict(seq=6), dict(seat=2), dict(state=[]), dict(options=["side", "side"])):
            with self.assertRaises(ValueError):
                project(dict(mode, **change))

    def test_climax_requires_actual_hand_to_climax_move(self):
        from native_parity import card_execution
        before = dict(decision="climax_play", seat=1, answer=[11], state=[side(1)])
        after = deepcopy(before)
        self.assertFalse(card_execution(before, after))
        after["state"][0].update(hand=[12], climax=[11])
        self.assertTrue(card_execution(before, after))
        after["state"][0]["climax"] = [12]
        self.assertFalse(card_execution(before, after))

    def test_counter_and_attack_require_positive_evidence(self):
        from native_parity import card_execution
        row = dict(decision="counter", answer=[], state=[side(1)], seat=1)
        self.assertFalse(card_execution(row, row))
        self.assertTrue(card_execution(row, dict(row, name="counter_return")))
        row.update(decision="attack_choice", answer=[42])
        row["state"][0]["stage"]["mid"] = dict(cards=[42], pos=0)
        after = deepcopy(row)
        self.assertFalse(card_execution(row, after))
        after["state"][0]["stage"]["mid"]["pos"] = 1
        self.assertTrue(card_execution(row, after))
        after["state"][0]["stage"]["mid"]["cards"] = [43]
        self.assertFalse(card_execution(row, after))

    def test_reversed_card_leaving_stage_is_standing_at_level_selection(self):
        from state import GameState, Pos
        gs = GameState({}, [[], []])
        p = gs.players[0]
        card = gs.spawn(Card("BRD/W139-075"), 0)
        gs.move(card, p.stage["right"])
        card.pos = Pos.REVERSE
        gs.move(card, p.wr)
        self.assertEqual(card.pos, Pos.STAND)
        gs.move(card, p.clock)
        self.assertEqual(card.pos, Pos.STAND)

    def test_positive_counter_needs_own_return_after_nested_choice(self):
        from native_parity import CardParityTape
        tape = CardParityTape.__new__(CardParityTape)
        tape.gs = SimpleNamespace(turn_no=1, phase="Attack")
        tape.inferred = lambda: False
        before = dict(seq=203, seat=2)
        record = {}
        tape.pending_counter = before, record
        receipt = dict(seq=205, seat=2, name="counter_return")
        for bad in (dict(receipt, name="choose"), dict(receipt, seat=1), dict(receipt, seq=203)):
            with self.assertRaises(Divergence):
                tape.confirm_counter(before, bad)
        with self.assertRaises(Divergence):
            tape.confirm_counter(dict(before), receipt)
        self.assertFalse(record)
        tape.confirm_counter(before, receipt)
        self.assertEqual(record, dict(next_state=205, execution=True, inferred=False))
        with self.assertRaises(Divergence):
            tape.confirm_counter(before, receipt)

    def test_counter_rejects_missing_or_contradictory_call_evidence(self):
        tape = Tape.__new__(Tape)
        tape.gs = SimpleNamespace(turn_no=1, phase="Attack")
        tape.native_keys = {1: 41, 2: 42, 3: 43}
        tape.by_native = {43: SimpleNamespace(is_event=False)}
        req = dict(t="counter", uids=[3], attacker=1, defender=2, stock=2, reversed=False)
        detail = dict(attacker=41, defender=42, stock=2, reversed=False, path="v6_decline")
        row = dict(type="decision", options=[43], answer=[], detail=detail)
        self.assertEqual(tape.card_choice(req, row), [])
        for patch in (dict(path=None), dict(stock=1), dict(attacker=42), dict(defender=41),
                      dict(reversed=True), dict(path="UseBackup")):
            with self.subTest(patch=patch), self.assertRaises(Divergence):
                tape.card_choice(req, dict(row, detail={**detail, **patch}))
        call = dict(row, answer=[43], detail=dict(detail, path="UseBackup"))
        self.assertEqual(tape.card_choice(req, call), [0])
        for bad in (dict(call, options=[]), dict(call, answer=[43, 43]),
                    dict(call, detail=dict(detail, path="PlayEvent")), dict(call, detail=detail)):
            with self.assertRaises(Divergence):
                tape.card_choice(req, bad)

    def test_multiletter_artwork_requires_exact_number_and_final_letter(self):
        with TemporaryDirectory() as tmp:
            cards = Path(tmp) / "Cards"
            cards.mkdir()
            art = cards.parent / "AlternateArtwork" / "S108"
            art.mkdir(parents=True)
            db = CardDB(cards)
            base = Card("SFN/S108-022")
            db.cards[base.id] = base
            for name in ("sfn_s108_0221ofr.png", "sfn_s108_022ofr.tmp", "sfn_s108_022ofs.png"):
                (art / name).touch()
            self.assertIs(db.get(base.id + "r"), base)
            (art / "sfn_s108_022ofr.png").touch()
            self.assertEqual(db.get(base.id + "r").id, base.id + "r")
            self.assertIs(db.get(base.id), base)

    def test_print_preserves_vocab_key_without_rebinding_base(self):
        with TemporaryDirectory() as tmp:
            cards = Path(tmp) / "Cards"
            cards.mkdir()
            art = cards.parent / "AlternateArtwork" / "S108"
            art.mkdir(parents=True)
            (art / "sfn_s108_t13r.png").touch()
            db = CardDB(cards)
            base = Card("SFN/S108-T13", blocks=[Block("Auto", "OnThisTriggerCheck", [])])
            db.cards[base.id] = base
            variant = db.get(base.id + "r")
            self.assertEqual(variant.id, "SFN/S108-T13r")
            self.assertEqual(variant.blocks, base.blocks)
            self.assertEqual({base.id: 1, variant.id: 2}[variant.id], 2)
            self.assertIs(db.get(base.id + "s"), base)
            explicit = Card(variant.id, blocks=[Block("Act", "RestSelf", [])])
            db.cards[explicit.id] = explicit
            self.assertIs(db.get(explicit.id), explicit)
            self.assertEqual(base.id, "SFN/S108-T13")

    def test_menu_failures_stop_and_preserve_cause(self):
        for reason, category in [(None, "capture_or_unsupported"),
                                 ("unsupported_action:HandAction", "unsupported_native_menu"),
                                 ("capture_error:InvalidOperationException", "capture_error")]:
            with self.assertRaises(ValueError) as error:
                native_inputs({"menu": None, "menu_failure": reason}, {})
            self.assertEqual(classify({"kind": "menu_unavailable", "reason": str(error.exception)}),
                             category)

    def test_hidden_and_same_name_instances(self):
        p = side(2)
        ids = {11: "same", 12: "same"}
        before = visible(p, ids)
        p.update(hand=[90, 91], deck=[92], stock=[93])
        self.assertEqual(before, visible(p, {}))
        a, b = ("play_char", 11, "mid"), ("play_char", 12, "mid")
        self.assertEqual(align([a, b], [b, a]), [1, 0])
        self.assertIsNone(align([a], [b]))
        with self.assertRaises(ValueError):
            align([a, a], [a, b])

    def test_wire_alias_and_wrong_seat(self):
        actions = [dict(kind="play_char", instance=i, source="hand") for i in (1, 2)]
        wire = dict(p=1, episode=1, decision=5, t="main_action", actions=actions,
                    cards=[dict(id="X"), dict(id="X")])
        row = dict(menu=dict(wire=wire, uids=[11, 12]), state=[side(1), side(2)],
                   seat=1, seq=5, game=1)
        ids = {11: "X", 12: "X"}
        native_inputs(row, ids)
        actions[1]["instance"] = 1
        with self.assertRaisesRegex(ValueError, "instance_identity"):
            native_inputs(row, ids)
        wire["p"] = 2
        with self.assertRaisesRegex(ValueError, "frame_identity"):
            native_inputs(row, ids)

    def test_independent_masks_permutation_padding_and_fallback(self):
        from native_parity import check_masks
        from arena import batch_mask
        a, b = ("pass", None), ("hand_action", 4)
        args = ([a, b], [b, a], [1, 0], [True, False], [False, True])
        verdict = check_masks(*args)
        self.assertTrue(verdict["fallback_required"])
        self.assertEqual((verdict["legal_count"], verdict["portable_count"]), (2, 1))
        for field in ("wire", "batch"):
            for bits in ([True, False, False, False], [True, True, True, False]):
                with self.assertRaises(ValueError):
                    check_masks(*args, **{field: torch.tensor(bits)})
        for change in ([0, 1], [0, 0]):
            with self.assertRaises(ValueError):
                check_masks(*args[:2], change, *args[3:])
        with self.assertRaises(ValueError):
            check_masks(*args[:4], [True, False])
        with self.assertRaises(ValueError):
            check_masks([a, a], *args[1:])
        mask = batch_mask(torch.tensor([1, 3]), 3)
        logits = torch.tensor([[1., 9., 7.], [1., 2., 3.]])
        self.assertEqual(logits.masked_fill(~mask, -torch.inf).argmax(1).tolist(), [0, 2])

    def test_permutation_state_mask_and_encoding_are_distinct(self):
        s = torch.tensor([1.])
        c = torch.tensor([[1.], [2.]])
        def result(t, rows):
            return compare_encoded((s, c), (t, rows), [1, 0])[0]
        self.assertIsNone(result(s, c.flip(0)))
        self.assertEqual(result(s+1, c.flip(0)), "state_encoding")
        self.assertEqual(result(s, c), "candidate_encoding")
        self.assertEqual(result(s, c[:1]), "mask")

    def test_selected_move_must_swap_both_stacks(self):
        p = side(1)
        p["stage"]["left"] = dict(cards=[3, 4], pos=1)
        p["stage"]["mid"] = dict(cards=[5], pos=0)
        before = dict(seat=1, state=[p], answer=dict(kind="move", card=4, slot="left", destination="mid"))
        after = deepcopy(before)
        stage = after["state"][0]["stage"]
        stage["mid"], stage["left"] = stage["left"], stage["mid"]
        self.assertTrue(execution(before, after))
        stage["left"]["cards"].clear()
        self.assertFalse(execution(before, after))

    def test_terminal_paid_tail_requires_real_choice_and_unchanged_defeat(self):
        from collections import Counter
        tape = Tape.__new__(Tape)
        zone = SimpleNamespace()
        source = SimpleNamespace(id="SFN/S108-T13r", owner=0, uid=1, zone=zone)
        card = SimpleNamespace(uid=2, card=SimpleNamespace(traits=["魔法"]))
        owner = SimpleNamespace(idx=0, level=4, deck=SimpleNamespace(cards=[card]),
                                hand=[], wr=zone, memory=SimpleNamespace(size=3))
        tape.gs = SimpleNamespace(game_over=True, winner=1, players=[owner], turn_no=13, phase="Encore")
        tape.native_keys = {1: 10, 2: 20}
        tape.boundaries = Counter()
        tape.compare_state = lambda row: None
        tape.shuffle = lambda zone: self.assertIs(zone, owner.deck)
        row = dict(type="decision", decision="choose", seat=1, turn=13, phase="Encore",
                   options=[20], answer=[], detail=dict(optional=True, amount=1, source=10))
        for rows in ([], [dict(row, turn=14)], [dict(row, answer=[30])],
                     [dict(row, detail=dict(row["detail"], source=11))], [dict(row, options=[])]):
            tape.rows, tape.cursor = rows, 0
            with self.assertRaises(Divergence):
                tape.finish_clock_tail(source)
        tape.rows, tape.cursor = [row], 0
        tape.finish_clock_tail(source)
        self.assertEqual(tape.boundaries["terminal_choice"], 1)
        tape.gs.winner = 0
        with self.assertRaises(Divergence):
            tape.finish_clock_tail(source)

    def test_stage_transfer_after_discard_needs_matching_actor(self):
        from collections import Counter
        from state import GameState
        from rules import Engine
        for actor in (42, 43):
            tape = Tape.__new__(Tape)
            gs = tape.gs = GameState(None, [[], []], seed=14)
            eng = Engine(gs, None)
            eng.tape = tape
            owner = gs.players[0]
            source, mate, discard = [gs.spawn(Card(name), 0) for name in ("source", "mate", "cost")]
            gs.move(source, owner.stage["mid"])
            gs.move(mate, owner.stage["left"])
            gs.move(discard, owner.hand)
            tape.native_keys = {mate.uid: 42, discard.uid: 44}
            tape.rows = [dict(type="initial", transferEvidence=1),
                         dict(seq=2, type="decision", decision="choose", detail=dict(cost="StageSend"),
                              answer=[42]),
                         dict(type="boundary", name="stage_payment", request=2, actor=actor, seat=1,
                              phase=gs.phase, turn=gs.turn_no)]
            tape.cursor = 1
            tape.boundaries = Counter()
            tape.compare_state = lambda row: self.assertEqual(owner.wr.cards, [discard, mate])
            payment = ReplayEffects(eng)._pay_effect_cost(
                "Discard 1 Any &&& Send 1 WaitingRoom Other", Ctx(source, owner), False, defer=True)
            self.assertEqual(next(payment)["meta"], "Pay: StageSend")
            tape.cursor += 1
            with self.assertRaises(StopIteration if actor == 42 else Divergence):
                payment.send([0])
            self.assertEqual(tape.boundaries["stage_payment"], int(actor == 42))

    def test_no_duplicate_by_session(self):
        row = dict(game=1, seq=1, menu={"session": "A"}, state=[side(1)])
        self.assertEqual(game_id([row]), game_id([dict(row, game=3, seq=9, menu=None)]))

    def test_mandatory_empty_search_requires_zero_limit_and_nonempty_location(self):
        owner = SimpleNamespace(idx=0, wr=SimpleNamespace(size=1))
        ctx = Ctx(SimpleNamespace(uid=17), owner)
        fx = ReplayEffects(SimpleNamespace(gs=SimpleNamespace(trigger_zone=SimpleNamespace(top=None)),
                                           ask=lambda req: iter([req]), tape=None))
        def requests():
            return list(fx._choose(ctx, [], 1, 1, "SearchLocationForTargets", refresh_options=lambda: []))
        req, = requests()
        self.assertEqual((req["source_uid"], req["amt"], req["opt"], req["uids"]), (17, 0, True, []))
        owner.wr.size = 0
        self.assertEqual(requests(), [])

    def test_optional_empty_search_needs_same_source(self):
        from collections import Counter
        row = dict(type="decision", decision="choose", seat=1, turn=1, phase="Main",
                   options=[], answer=[], detail=dict(optional=True, amount=1, source=44))
        tape = SimpleNamespace(cursor=0, rows=[row], native_keys={1: 43}, boundaries=Counter(),
                               compare_state=lambda r: self.assertIs(r, row))
        eng = SimpleNamespace(tape=tape, gs=SimpleNamespace(turn_no=1, phase="Main",
                                                          trigger_zone=SimpleNamespace(top=None)))
        fx = ReplayEffects(eng)
        ctx = Ctx(SimpleNamespace(uid=1), SimpleNamespace(idx=0))
        for label in ("SearchWaitingRoom", "SearchDeck", "SearchLocationForTargets"):
            tape.cursor = 0
            for source, expected in ((43, 0), (44, 1)):
                tape.native_keys[1] = source
                self.assertEqual(list(fx._choose(ctx, [], 0, 1, label)), [])
                self.assertEqual(tape.cursor, expected)

    def test_last_card_scry_requires_independent_return_and_viewed_uid(self):
        tape = Tape.__new__(Tape)
        tape.native_keys = {5: 42}
        tape.gs = SimpleNamespace(effect_zone=SimpleNamespace(cards=[SimpleNamespace(uid=5, owner=0)]))
        tape.cursor = 2
        before = dict(seat=1, deck=[42], scry=[])
        viewed = dict(seat=1, deck=[], scry=[42])
        row = dict(state=[viewed], answer=False)
        req = dict(p=1, meta="是否将此卡放到卡组底?")
        tape.rows = [dict(state=[before]), row, dict(state=[before])]
        tape.boundaries = {"empty_deck_scry_return": 0}
        tape.check_empty_scry(row, req)
        self.assertEqual(tape.boundaries["empty_deck_scry_return"], 1)
        tape.gs.turn_no, tape.gs.phase = 1, "Main"
        for change in (dict(answer=True), dict(state=[dict(viewed, scry=[43])]),
                       dict(state=[dict(viewed, scry=[42, 43])]), dict(state=[])):
            with self.assertRaises(Divergence):
                tape.check_empty_scry({**row, **change}, req)
        for index in (0, 2):
            saved = tape.rows[index]
            tape.rows[index] = dict(state=[dict(before, deck=[43])])
            with self.assertRaises(Divergence):
                tape.check_empty_scry(row, req)
            tape.rows[index] = saved
        tape.rows.pop()
        with self.assertRaises(Divergence):
            tape.check_empty_scry(row, req)

    def test_scry_needs_top_instance_and_matching_prompt(self):
        top = SimpleNamespace(uid=1)
        p = SimpleNamespace(deck=SimpleNamespace(top=top))
        req = dict(t="yesno", p=1, meta="是否将此卡放到卡组底?")
        row = dict(type="decision", decision="yesno", seat=1, phase="Main", turn=1,
                   options=[False, True], answer=True, detail={"scry": 42})
        tape = Tape.__new__(Tape)
        tape.gs = SimpleNamespace(players=[p], turn_no=1, phase="Main")
        tape.native_keys = {1: 42}
        tape.rows = [row]
        tape.compare_state = lambda r: None
        tape.pending_main_play = None
        tape.matched = {"yesno": 0}
        tape.cursor = 0
        self.assertTrue(tape.answer(req))
        for detail in ({"scry": 43}, {}):
            row["detail"] = detail
            tape.cursor = 0
            with self.assertRaises(Divergence):
                tape.answer(req)

    def test_choice_trigger_requires_order_and_source(self):
        tape = Tape.__new__(Tape)
        tape.gs = SimpleNamespace(turn_no=1, phase="Attack",
                                  trigger_zone=SimpleNamespace(top=SimpleNamespace(uid=1)))
        tape.native_keys = {1: 42}
        tape.pending_main_play = None
        tape.compare_state = lambda row: None
        tape.matched = {"multi": 0}
        req = dict(t="yesno", p=1, meta="Choice: stock this card instead of taking it to hand?")
        row = dict(type="decision", decision="multi", seat=1, phase="Attack", turn=1,
                   options=["手牌", "费用区"], detail={"prompt": "将这张卡返回手牌还是放置到费用区?", "source": 42})
        tape.rows = [row]
        for answer in (0, 1):
            row["answer"] = answer
            tape.cursor = 0
            self.assertIs(tape.answer(req), bool(answer))
        row["options"].reverse()
        tape.cursor = 0
        with self.assertRaises(Divergence):
            tape.answer(req)
        row["options"].reverse()
        row["detail"]["source"] = 43
        tape.cursor = 0
        with self.assertRaises(Divergence):
            tape.answer(req)

    def test_legacy_act_cannot_overwrite_another_ability(self):
        tape = Tape.__new__(Tape)
        p = SimpleNamespace(stage={"mid": SimpleNamespace(top=SimpleNamespace(uid=1))})
        tape.gs = SimpleNamespace(players=[p], turn_no=1, phase="Main")
        tape.native_keys = {1: 42}
        acts = [dict(kind="use_act", slot="mid", ability=i) for i in (0, 1)]
        with self.assertRaises(Divergence) as exc:
            tape.main_action(dict(p=1, acts=acts), dict(type="decision"))
        self.assertEqual(exc.exception.detail["kind"], "ambiguous_legacy_action")
