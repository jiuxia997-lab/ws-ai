"""R42 tests: Reorder, target-count boundaries, P0 UNKNOWN/control-flow safety, and Layered-v2."""
from copy import deepcopy
import unittest

import torch

import arena
import cards
import effects
import players
import rules
import training_gate as gate


def _make_card(cid, *, cat="Character", level=0, power=1000, traits=(), blocks=()):
    return cards.Card(id=cid, name=cid, cat=cat, level=level, power=power, traits=tuple(traits), blocks=list(blocks))


class P0SafetyTests(unittest.TestCase):
    def test_nested_reveal_keeps_its_own_move(self):
        db = {"C": _make_card("C")}
        gs, eng = self._engine_with_cards(db, ["C"] * 10, ["C"] * 10)
        p = gs.players[0]
        gs.move(p.deck.top, p.hand)
        # Simulate an active parent on the observer stack. No sibling exception needed.
        parent = dict(id=1, children=[])
        eng.programs.append(parent)
        eng.stack.append(parent)
        gen = eng.fx.run(["RevealUpTo Deck 1", "PutTheRestIntoTheWaitingRoom"], p.hand.top, p)
        req = next(gen)
        start = len(gs.moves)
        eng.rows.append(dict(seq=0, episode=eng.episode, t=req["t"], seat=1, answer=True))
        with self.assertRaises(StopIteration):
            gen.send(True)
        eng.rows[0]["moves"] = gs.moves[start:]
        self.assertEqual(eng.programs[1]["parent"], 1)
        self.assertEqual(eng.rows[0]["moves"][0][1:], ["deck", "effect"])
        self.assertEqual(gate.l1_violations({}, eng.programs, eng.rows), {})

    def test_decline_then_adjacent_auto_peek(self):
        for answer in (True, False):
            self._check_adjacent_auto_peek(answer)

    def _check_adjacent_auto_peek(self, bottom):
        blocks = [cards.Block("Auto", "OnPlay", body) for body in (
            ["RevealUpTo Deck 3", "If HasTarget", "{", "DrawCard 1", "}"],
            ["PeekTop Deck", "AIChoice Scry", "Question bottom?", "If Yes", "{",
             "MoveCardToBottom Deck", "}", "If No", "{", "EndPeek Deck", "}"])]
        db = {"C": _make_card("C", blocks=blocks)}
        gs, eng = self._engine_with_cards(db, ["C"] * 10, ["C"] * 10)
        p = gs.players[0]
        gs.move(p.deck.top, p.hand)
        def queued():
            for block in blocks:
                yield from eng.fx.run(block.body, p.hand.top, p, from_auto=True)
        gen = queued()
        req = next(gen)
        for i, answer in enumerate((False, bottom)):
            row = dict(seq=i, episode=eng.episode, t=req["t"], seat=1, answer=answer,
                       turn=2, phase="Main", before=str(i), after=str(i + 1))
            eng.rows.append(row)
            start = len(gs.moves)
            if i == 0:
                req = gen.send(answer)
            else:
                with self.assertRaises(StopIteration):
                    gen.send(answer)
            row["moves"] = gs.moves[start:]
        self.assertEqual(eng.rows[0]["moves"][0][1:], ["deck", "effect"])
        self.assertEqual(gate.l1_violations({}, eng.programs, eng.rows), {})
        for field in ("parent", "window", "uid", "duplicate", "missing", "turn",
                      "nested", "deck", "answer", "return", "extra", "missing_move"):
            with self.subTest(field=field):
                txs, rows = deepcopy(eng.programs), deepcopy(eng.rows)
                tx = txs[1]
                if field == "parent": rows[1]["effect_input"]["parent"] = 1
                if field == "window": tx["body"][0] = "DrawCard 1"
                if field == "uid": rows[0]["moves"][0][0] = -1
                if field == "duplicate": rows[0]["moves"] *= 2
                if field == "missing": rows.pop()
                if field == "turn": rows[1]["turn"] += 1
                if field == "nested": tx["parent"] = 1
                if field == "deck": tx["before"]["deck"].reverse()
                if field == "answer": rows[1]["answer"] = not bottom
                if field == "missing_move": rows[0]["moves"] = []
                if field == "return": tx["returned"] = False
                if field == "extra": rows[1]["moves"].append([3, "deck", "effect"])
                with self.assertRaises((ValueError, IndexError)):
                    gate._reveal_boundary(txs[0], rows, tx)
                self.assertTrue(gate.l1_violations({}, txs, rows))

    def test_accepted_last_reveal_then_auto_peek(self):
        for bottom in (False, True):
            blocks = [cards.Block("Auto", "OnPlay", body) for body in (
                ["RevealUpTo Deck 3", "PutTheRestIntoTheWaitingRoom", "Discard 1 Any"],
                ["PeekTop Deck", "AIChoice Scry", "Question bottom?", "If Yes", "{",
                 "MoveCardToBottom Deck", "}", "If No", "{", "EndPeek Deck", "}"])]
            db = {"C": _make_card("C", blocks=blocks)}
            gs, eng = self._engine_with_cards(db, ["C"] * 10, ["C"] * 10)
            p = gs.players[0]
            gs.move(p.deck.top, p.hand)
            while p.deck.size > 1:
                gs.move(p.deck.top, p.wr)

            def queued():
                for block in blocks:
                    yield from eng.fx.run(block.body, p.wr.top, p, from_auto=True)

            gen = queued()
            req = next(gen)
            for i, answer in enumerate((True, bottom)):
                row = dict(seq=i, episode=eng.episode, t=req["t"], seat=1, answer=answer,
                           turn=2, phase="Main", before=str(i), after=str(i + 1), receipt=True)
                eng.rows.append(row)
                start = len(gs.moves)
                if i == 0:
                    req = gen.send(answer)
                else:
                    with self.assertRaises(StopIteration):
                        gen.send(answer)
                row["moves"] = gs.moves[start:]
            self.assertEqual(len(eng.programs), 2)
            self.assertEqual(eng.rows[0]["moves"], eng.programs[0]["moves"] + eng.programs[1]["moves"][:1])
            self.assertEqual(gate.l1_violations({}, eng.programs, eng.rows), {})
            for key in ("missing", "discard", "receipt", "pool", "window", "owner", "boundary"):
                with self.subTest(bottom=bottom, key=key):
                    ts, rows = deepcopy((eng.programs, eng.rows))
                    if key == "missing": rows[0]["moves"].pop()
                    if key == "receipt": rows[1]["receipt"] = False
                    if key == "owner": ts[1]["owner"] = 2
                    if key == "window": ts[0]["body"][-1] = "DrawCard 1"
                    if key == "boundary": rows[1]["before"] = "other"
                    if key in ("pool", "discard"):
                        pos = 2 if key == "pool" else len(ts[0]["moves"]) - 1
                        ts[0]["moves"][pos][0] = rows[0]["moves"][pos][0] = 999
                    with self.assertRaises(ValueError):
                        gate._reveal_boundary(ts[0], rows, ts[1])

    def _engine_with_cards(self, db, deck_a, deck_b, *, deck_reorder=True):
        gs = gate.ObservedState(db, [deck_a, deck_b], seed=42)
        gs.moves = []
        eng = gate.StrictEngine(gs, 42, deck_reorder=deck_reorder)
        eng.episode, eng.rows = "p0-test", []
        return gs, eng

    def test_choose_scope_and_multistep(self):
        db = {"C/1": _make_card("C/1")}
        gs, eng = self._engine_with_cards(db, ["C/1"] * 50, ["C/1"] * 50)
        pool = gs.players[0].deck.cards[:2]
        req = dict(t="choose", p=1, amt=1, opt=True, meta="test",
                   ids=[c.id for c in pool], uids=[c.uid for c in pool])
        self.assertNotIn("choose", gate.model_scope(True))
        self.assertIn("choose", gate.model_scope(True, True))
        self.assertEqual(gate.choose_teacher_reason(eng, req), "no_single_contract")
        eng.stack.append(dict(id=3))
        eng.choice_window = (0, 2, pool)
        self.assertEqual(gate.choose_teacher_reason(eng, req), "multi_step")
        self.assertEqual(gate.choose_teacher_reason(eng, dict(req, amt=2)), "group")
        eng.choice_window = (0, 1, pool)
        self.assertIsNone(gate.choose_teacher_reason(eng, req))
        with self.assertRaises(ValueError):
            gate.choose_teacher_reason(eng, dict(req, uids=req["uids"][::-1]))
        for optional in (True, False):
            req["opt"] = optional
            actions = arena.enumerate_actions(eng, req)
            self.assertEqual(len(actions), 2 + optional)
            for i, action in enumerate(actions):
                row = dict(seat=1, parent=3, index=i, answer=action.answer,
                           choose_request=req, choose_return=dict(request=req, parent=3, answer=action.answer),
                           menu=[list(a.semantic_key) for a in actions],
                           categories=arena.action_categories("choose", actions),
                           picked_uids=[pool[j].uid for j in action.answer])
                self.assertTrue(gate._choose_receipt(row))
                for bad in (dict(index=True), dict(answer=[False]), dict(picked_uids=[9999]),
                            dict(menu=row["menu"][::-1]), dict(parent=9)):
                    with self.assertRaises(ValueError):
                        gate._choose_receipt(dict(row, **bad))

    def test_three_valued_unknown_condition(self):
        db = {"C/1": _make_card("C/1")}
        gs, eng = self._engine_with_cards(db, ["C/1"] * 50, ["C/1"] * 50)
        p = gs.players[0]
        src = p.deck.cards[0]
        ctx = effects.Ctx(src, p)
        self.assertIs(eng.fx.cond_eval("Any", ctx, src), True)
        self.assertIs(eng.fx.cond_eval("Not Any", ctx, src), False)
        self.assertIs(eng.fx.cond_eval("UnknownClauseR42", ctx, src), effects.UNKNOWN)
        self.assertIs(eng.fx.cond_eval("Not UnknownClauseR42", ctx, src), effects.UNKNOWN)
        self.assertIs(eng.fx.cond_eval("Not Any && UnknownClauseR42", ctx, src), False)
        self.assertIs(eng.fx.cond_eval("Any && UnknownClauseR42", ctx, src), effects.UNKNOWN)
        self.assertIs(eng.fx.cond_eval("Any || UnknownClauseR42", ctx, src), True)
        self.assertIs(eng.fx.cond_eval("Not Any || UnknownClauseR42", ctx, src), effects.UNKNOWN)
        with self.assertRaises(TypeError):
            bool(effects.UNKNOWN)
        self.assertGreaterEqual(eng.rule_audit["C/1 condition: UnknownClauseR42"], 1)

    def test_unknown_condition_executes_neither_if_nor_else(self):
        db = {"C/1": _make_card("C/1", power=1000)}
        gs, eng = self._engine_with_cards(db, ["C/1"] * 50, ["C/1"] * 50)
        p = gs.players[0]
        src = p.deck.cards[0]
        gs.move(src, p.stage["left"])
        body = ["If UnknownClauseR42", "{", "GainPower 3000", "}", "Else", "{", "GainPower 5000", "}"]
        ctx = None
        gen = eng.fx.run(body, src, p, targets=[src])
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            ctx = stop.value
        self.assertEqual(src.power(), 1000)
        self.assertIn("UnknownClauseR42", ctx.unknown_conditions)
        self.assertEqual(eng.rule_audit["C/1 condition: UnknownClauseR42"], 1)
        self.assertTrue(gate.l1_violations(eng.rule_audit, eng.programs))

    def test_unknown_control_flow_skips_child_block(self):
        # AW/S18-E051 / AT/WX02-016 pattern: ScheduleEffectForTargets must NOT run child MoveCard!
        db = {"AW/S18-E051": _make_card("AW/S18-E051")}
        gs, eng = self._engine_with_cards(db, ["AW/S18-E051"] * 50, ["AW/S18-E051"] * 50)
        p = gs.players[0]
        src = p.deck.cards[0]
        gs.move(src, p.stage["left"])
        body = ["ScheduleEffectForTargets EndOfMyTurn", "{", "MoveCard WaitingRoom", "}"]
        gen = eng.fx.run(body, src, p, targets=[src])
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            ctx = stop.value
        # Child MoveCard MUST NOT have executed prematurely!
        self.assertIs(src.zone, p.stage["left"])
        self.assertEqual(len(ctx.unknown_control_flows), 1)
        self.assertIn("AW/S18-E051 unknown control flow: ScheduleEffectForTargets", eng.rule_audit)
        self.assertTrue(gate.l1_violations(eng.rule_audit, eng.programs))

    def test_add_self_to_targets_and_faceup_and_movecards(self):
        db = {"C/1": _make_card("C/1"), "C/2": _make_card("C/2")}
        gs, eng = self._engine_with_cards(db, ["C/1"] * 25 + ["C/2"] * 25, ["C/1"] * 50)
        p = gs.players[0]
        a, b = p.deck.cards[0], p.deck.cards[1]
        a.face_up, b.face_up = True, False
        ctx = effects.Ctx(a, p)
        self.assertIs(eng.fx.cond_eval("FaceUp", ctx, a), True)
        self.assertIs(eng.fx.cond_eval("FaceUp", ctx, b), False)
        list(eng.fx.run(["AddSelfToTargets"], a, p, targets=[b]))
        # Verify via direct ctx inspection
        gen = eng.fx.run(["AddSelfToTargets"], a, p, targets=[b])
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            res = stop.value
        self.assertEqual(res.targets, [b, a])
        # MoveCards alias
        list(eng.fx.run(["MoveCards Hand"], a, p, targets=[b]))
        self.assertIs(b.zone, p.hand)

    def _reveal(self, size, answers):
        db = {"C/1": _make_card("C/1")}
        gs, eng = self._engine_with_cards(db, ["C/1"] * (size + 4), ["C/1"] * 5)
        p = gs.players[0]
        src = p.deck.top
        gs.move(src, p.hand)
        for _ in range(3):
            gs.move(p.deck.top, p.wr)
        body = ["RevealUpTo Deck 3", "PutTheRestIntoTheWaitingRoom"]
        gen = eng.fx.run(body, src, p)
        req = next(gen)
        for i, answer in enumerate(answers):
            self.assertEqual(req["t"], "yesno")
            start = len(gs.moves)
            row = dict(seq=i, episode=eng.episode, t="yesno", seat=1, answer=answer)
            eng.rows.append(row)
            if i + 1 < len(answers):
                req = gen.send(answer)
            else:
                with self.assertRaises(StopIteration):
                    gen.send(answer)
            row["moves"] = gs.moves[start:]
        return eng.programs, eng.rows

    def test_encore_draw_suffix(self):
        tx = dict(returned=True, parent=None, children=[], kind="Auto", requests=[{}],
                  after=dict(deck=[3, 4], hand=[]), moves=[[2, "deck", "effect"], [2, "effect", "wr"]])
        play = dict(episode="e", turn=7, seat=1, phase="Climax", t="climax_play", receipt=True,
                    selected=["climax_play", None, None, None, None, None, 1, 1], moves=[[1, "hand", "climax"]])
        row = dict(episode="e", turn=7, seat=2, phase="Encore", receipt=True, after="hash",
                   moves=tx["moves"] + [[1, "climax", "wr"], [4, "deck", "hand"]])
        nxt = dict(episode="e", seq=2, turn=8, seat=2, phase="Clock", t="clock", receipt=True,
                   before="hash", mask=[True, True], menu=[["clock", None, None, None, None, None, 4, 1],
                                                         ["skip", None, None, None, None, None, None, 0]])
        gate._encore_draw_suffix(tx, [play, row, nxt], 1)
        for item, key, bad in ((play, "moves", []), (row, "moves", row["moves"] + [[3, "deck", "hand"]]),
                               (nxt, "turn", 7), (nxt, "seat", 1), (nxt, "before", "different"),
                               (nxt, "menu", []), (tx, "after", dict(deck=[4, 3], hand=[]))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                altered = dict(item, **{key: bad})
                rows = [altered if r is item else r for r in (play, row, nxt)]
                gate._encore_draw_suffix(altered if item is tx else tx, rows, 1)

        # No playable climax: Main pass goes directly to Attack. Prior entries
        # must be balanced, even if the current turn contains no climax move.
        skip = ["pass", None, None, None, None, None, None, 1]
        prev = dict(play, seq=0, turn=6, after="a", moves=[[1, "hand", "climax"], [1, "climax", "wr"]])
        main = dict(play, seq=1, before="a", after="b", t="main_action", phase="Main",
                    index=0, menu=[skip], mask=[True], selected=skip, moves=[])
        attack = dict(main, seq=2, before="b", after="c", phase="Attack", t="attack_choice")
        reveal = dict(row, seq=3, before="c", moves=tx["moves"] + [[4, "deck", "hand"]])
        clean = [prev, main, attack, reveal, dict(nxt, seq=4)]
        gate._encore_draw_suffix(tx, clean, 3)
        for pos, key, bad in ((0, "moves", prev["moves"][:1]), (0, "moves", prev["moves"][1:]),
                              (1, "mask", [False]), (1, "selected", ["play_char"]),
                              (2, "phase", "Climax"), (2, "seat", 2), (2, "before", "bad"),
                              (2, "receipt", False), (2, "seq", 5), (2, "episode", "other"),
                              (3, "moves", row["moves"]), (3, "moves", tx["moves"] + [[3, "deck", "hand"]])):
            with self.subTest(pos=pos, key=key), self.assertRaises(ValueError):
                altered = clean.copy()
                altered[pos] = dict(clean[pos], **{key: bad})
                gate._encore_draw_suffix(tx, altered, 3)

    def test_reveal_gate_accepts_pre_draw_and_multiple_reveal_stages(self):
        db = {"C/1": _make_card("C/1")}
        gs, eng = self._engine_with_cards(db, ["C/1"] * 12, ["C/1"] * 5)
        p = gs.players[0]
        src = p.deck.top
        gs.move(src, p.hand)
        body = [
            "DrawCard 1",
            "RevealUpTo Deck 2",
            "PutTheRestIntoTheWaitingRoom",
            "RevealUpTo Deck 2",
            "PutTheRestIntoTheWaitingRoom",
        ]
        gen = eng.fx.run(body, src, p)
        req = next(gen)
        answers = [True, False, True, True]
        for i, answer in enumerate(answers):
            self.assertEqual(req["t"], "yesno")
            start = len(gs.moves)
            row = dict(seq=i, episode=eng.episode, t="yesno", seat=1, answer=answer)
            eng.rows.append(row)
            if i + 1 < len(answers):
                req = gen.send(answer)
            else:
                with self.assertRaises(StopIteration):
                    gen.send(answer)
            row["moves"] = gs.moves[start:]
        self.assertFalse(gate.l1_violations({}, eng.programs, eng.rows))

    def test_reveal_gate_blocks_window_gap_ordered_deck_swap_and_bad_pc(self):
        original = self._reveal(4, [True, True, False])
        programs, rows = deepcopy(original)
        tx = programs[0]
        hidden = [tx["before"]["deck"][0], "deck", "effect"]
        tx["moves"].insert(tx["cmd_windows"][0]["end"], hidden)
        tx["cmd_windows"][1]["start"] += 1
        tx["cmd_windows"][1]["end"] += 1
        self.assertTrue(gate.l1_violations({}, programs, rows))

        programs, rows = deepcopy(original)
        tx = programs[0]
        db = tx["cmd_windows"][0]["deck_before"]
        db[-1], db[-2] = db[-2], db[-1]
        tx["moves"][0][0], tx["moves"][1][0] = tx["moves"][1][0], tx["moves"][0][0]
        rows[0]["moves"][0][0], rows[1]["moves"][0][0] = rows[1]["moves"][0][0], rows[0]["moves"][0][0]
        self.assertTrue(gate.l1_violations({}, programs, rows))

        programs, rows = deepcopy(original)
        rows[0]["moves"].append([programs[0]["before"]["deck"][0], "deck", "hand"])
        self.assertTrue(gate.l1_violations({}, programs, rows))

        for bad_pc in (999, True):
            programs, rows = deepcopy(original)
            programs[0]["path"][0] = bad_pc
            programs[0]["cmd_windows"][0]["pc"] = bad_pc
            self.assertTrue(gate.l1_violations({}, programs, rows))

        programs, rows = deepcopy(original)
        rows[0]["effect_input"]["pc"] = False
        self.assertTrue(gate.l1_violations({}, programs, rows))

    def test_reveal_gate_accepts_post_reveal_draw_command(self):
        db = {"C/1": _make_card("C/1")}
        gs, eng = self._engine_with_cards(db, ["C/1"] * 10, ["C/1"] * 5)
        p = gs.players[0]
        src = p.deck.top
        gs.move(src, p.hand)
        body = ["RevealUpTo Deck 1", "PutTheRestIntoTheWaitingRoom", "DrawCard 1"]
        gen = eng.fx.run(body, src, p)
        req = next(gen)
        self.assertEqual(req["t"], "yesno")
        start = len(gs.moves)
        row = dict(seq=0, episode=eng.episode, t="yesno", seat=1, answer=True)
        eng.rows.append(row)
        with self.assertRaises(StopIteration):
            gen.send(True)
        row["moves"] = gs.moves[start:]
        self.assertFalse(gate.l1_violations({}, eng.programs, eng.rows))

        # Adversarial 1: extra deck->hand draw appended to row['moves'] beyond DrawCard 1 must fail
        extra_rows = deepcopy(eng.rows)
        extra_rows[0]["moves"].append([p.deck.top.uid, "deck", "hand"])
        self.assertTrue(gate.l1_violations({}, eng.programs, extra_rows))

        # Adversarial 2: wrong card UID / non-top draw order inside DrawCard 1 window must fail
        bad_order_progs = deepcopy(eng.programs)
        bad_order_rows = deepcopy(eng.rows)
        wrong_uid = p.deck.cards[0].uid
        draw_win = bad_order_progs[0]["cmd_windows"][-1]
        bad_order_progs[0]["moves"][draw_win["start"]] = [wrong_uid, "deck", "hand"]
        for idx_m, m in enumerate(bad_order_rows[0]["moves"]):
            if m[1:] == ["deck", "hand"]:
                bad_order_rows[0]["moves"][idx_m] = [wrong_uid, "deck", "hand"]
        self.assertTrue(gate.l1_violations({}, bad_order_progs, bad_order_rows))

        # Adversarial 3: DrawCard 1 window drawing 2 cards must fail
        extra_win_progs = deepcopy(eng.programs)
        extra_win_rows = deepcopy(eng.rows)
        extra_move = [p.deck.top.uid, "deck", "hand"]
        extra_win_progs[0]["moves"].append(extra_move)
        extra_win_progs[0]["cmd_windows"][-1]["end"] += 1
        extra_win_rows[0]["moves"].append(extra_move)
        self.assertTrue(gate.l1_violations({}, extra_win_progs, extra_win_rows))

    def test_reveal_gate_rejects_draw_on_intermediate_prompt_or_from_pre_draw_only(self):
        db = {"C/1": _make_card("C/1")}
        # Case A: DrawCard BEFORE RevealUpTo must NOT authorize a post-reveal deck->hand move
        gs, eng = self._engine_with_cards(db, ["C/1"] * 10, ["C/1"] * 5)
        p = gs.players[0]
        src = p.deck.top
        gs.move(src, p.hand)
        body = ["DrawCard 1", "RevealUpTo Deck 1", "PutTheRestIntoTheWaitingRoom"]
        gen = eng.fx.run(body, src, p)
        req = next(gen)
        start = len(gs.moves)
        row = dict(seq=0, episode=eng.episode, t="yesno", seat=1, answer=True)
        eng.rows.append(row)
        with self.assertRaises(StopIteration):
            gen.send(True)
        row["moves"] = gs.moves[start:]
        self.assertFalse(gate.l1_violations({}, eng.programs, eng.rows))
        forged_rows = deepcopy(eng.rows)
        forged_rows[0]["moves"].append([p.deck.top.uid, "deck", "hand"])
        self.assertTrue(gate.l1_violations({}, eng.programs, forged_rows))

        # Case B: Intermediate RevealUpTo prompt row cannot contain deck->hand even if DrawCard follows
        gs2, eng2 = self._engine_with_cards(db, ["C/1"] * 10, ["C/1"] * 5)
        p2 = gs2.players[0]
        src2 = p2.deck.top
        gs2.move(src2, p2.hand)
        body2 = ["RevealUpTo Deck 2", "PutTheRestIntoTheWaitingRoom", "DrawCard 1"]
        gen2 = eng2.fx.run(body2, src2, p2)
        req2 = next(gen2)
        for seq_i, ans in enumerate((True, True)):
            start2 = len(gs2.moves)
            r2 = dict(seq=seq_i, episode=eng2.episode, t="yesno", seat=1, answer=ans)
            eng2.rows.append(r2)
            if seq_i == 0:
                req2 = gen2.send(ans)
            else:
                with self.assertRaises(StopIteration):
                    gen2.send(ans)
            r2["moves"] = gs2.moves[start2:]
        self.assertFalse(gate.l1_violations({}, eng2.programs, eng2.rows))
        tampered_mid = deepcopy(eng2.rows)
        tampered_mid[0]["moves"].append([p2.deck.top.uid, "deck", "hand"])
        self.assertTrue(gate.l1_violations({}, eng2.programs, tampered_mid))


class ReorderAndTargetBoundaryTests(unittest.TestCase):
    def _run_gen(self, eng, gen, responder):
        val = None
        while True:
            try:
                req = gen.send(val)
            except StopIteration as stop:
                return stop.value
            eng.rows.append(dict(seq=len(eng.rows)))
            val = responder(req)

    def test_reorder_sts_w140_008_and_035(self):
        db = {"STS/W140-008": _make_card("STS/W140-008"), "STS/W140-035": _make_card("STS/W140-035")}
        gs = gate.ObservedState(db, [["STS/W140-008"] * 25 + ["STS/W140-035"] * 25, ["STS/W140-008"] * 50], seed=7)
        gs.moves = []
        eng = gate.StrictEngine(gs, 7, deck_reorder=True)
        eng.episode, eng.rows = "reorder-test", []
        p = gs.players[0]
        src008 = p.deck.cards[0]
        # 1) STS/W140-008 granted: TargetTop Deck 2; Reorder with actual swap
        top2_before = [p.deck.cards[-1].uid, p.deck.cards[-2].uid]
        rest_before = [c.uid for c in p.deck.cards[:-2]]
        ctx1 = self._run_gen(
            eng,
            eng.fx.run(["TargetTop Deck 2", "Reorder"], src008, p),
            lambda req: [[req["uids"][0], req["uids"][1]]] if req["t"] == "deck_reorder" else [],
        )
        self.assertEqual(ctx1.unsupported, [])
        self.assertEqual([p.deck.cards[-1].uid, p.deck.cards[-2].uid], [top2_before[1], top2_before[0]])
        self.assertEqual([c.uid for c in p.deck.cards[:-2]], rest_before)
        self.assertEqual(len(gs.cards_by_uid), 100)

        # 2) STS/W140-035: Peek Deck 2; ChooseCardsFromTargets 0 2 Any; MoveCard Deck; Reorder; PutTheRestIntoTheWaitingRoom
        # Case A: select 1 card -> 1 returns to deck, 1 goes to WR, Reorder is no-op
        src035 = p.deck.cards[0]
        peek_top2 = [p.deck.cards[-1].uid, p.deck.cards[-2].uid]
        deck_sz_before = p.deck.size
        body035 = ["Peek Deck 2", "ChooseCardsFromTargets 0 2 Any", "MoveCard Deck", "Reorder", "PutTheRestIntoTheWaitingRoom"]
        ctx2 = self._run_gen(
            eng,
            eng.fx.run(body035, src035, p),
            lambda req: [0] if req["t"] == "choose" else [],
        )
        self.assertEqual(ctx2.unsupported, [])
        self.assertEqual(p.deck.size, deck_sz_before - 1)
        self.assertEqual(p.deck.top.uid, peek_top2[0])
        self.assertEqual([c.uid for c in p.wr.cards], [peek_top2[1]])

        # Case B: select 2 cards and swap via Reorder using HeuristicDriver (keeps order) & explicit swap
        heur = players.HeuristicDriver(eng)
        peek2 = [p.deck.cards[-1].uid, p.deck.cards[-2].uid]
        ctx3 = self._run_gen(
            eng,
            eng.fx.run(body035, src035, p),
            lambda req: [0, 1] if req["t"] == "choose" else heur.answer(req),
        )
        self.assertEqual(ctx3.unsupported, [])
        self.assertEqual(set([p.deck.cards[-1].uid, p.deck.cards[-2].uid]), set(peek2))
        self.assertFalse(gate.l1_violations(eng.rule_audit, eng.programs))

    def test_target_count_boundaries(self):
        db = {"C/A": _make_card("C/A", traits=("RPG",)), "C/B": _make_card("C/B", traits=("Other",))}
        gs = gate.ObservedState(db, [["C/A"] * 25 + ["C/B"] * 25, ["C/A"] * 50], seed=9)
        gs.moves = []
        eng = gate.StrictEngine(gs, 9, deck_reorder=True)
        eng.episode, eng.rows = "target-test", []
        p = gs.players[0]
        src = p.deck.cards[0]
        ctx = effects.Ctx(src, p)

        # 1) Mandatory 1 with 0 legal targets -> [] is legal (NOT unverified target count!)
        picked = self._run_gen(eng, eng.fx._choose(ctx, [], 1, 1, "SearchLocationForTargets"), lambda req: [])
        self.assertEqual(picked, [])
        self.assertNotIn("unverified target count: SearchLocationForTargets", eng.rule_audit)

        # 2) Optional 0..2 with 0 legal targets -> [] is legal
        picked = self._run_gen(eng, eng.fx._choose(ctx, [], 0, 2, "ChooseCharacterFromTargets"), lambda req: [])
        self.assertEqual(picked, [])
        self.assertNotIn("unverified target count: ChooseCharacterFromTargets", eng.rule_audit)

        # 3) Mandatory 2 with only 1 legal target -> picks 1 ("do as much as possible"), NOT unverified!
        one = [p.deck.cards[1]]
        picked = self._run_gen(eng, eng.fx._choose(ctx, one, 2, 2, "ChooseCharacterFromTargets"), lambda req: [0])
        self.assertEqual(picked, one)
        self.assertNotIn("unverified target count: ChooseCharacterFromTargets", eng.rule_audit)

        # 4) Target invalidation via refresh_options mid-selection
        two = [p.deck.cards[1], p.deck.cards[2]]
        live = list(two)
        def responder_invalidate(req):
            # After first pick, second card disappears from live pool
            live.pop()
            return [0]
        picked = self._run_gen(
            eng,
            eng.fx._choose(ctx, two, 2, 2, "SearchLocationForTargets", refresh_options=lambda: list(live)),
            responder_invalidate,
        )
        self.assertEqual(len(picked), 1)
        self.assertNotIn("unverified target count: SearchLocationForTargets", eng.rule_audit)

        # 5) Illegal over-selection (simulated bad return) IS caught by StrictEffects._choose
        self.assertEqual(len(eng.rule_audit), 0)
        # Verify aux teacher rejects illegal choose answer when mandatory target exists
        with self.assertRaisesRegex(ValueError, "mandatory choose"):
            gate.validate_aux_teacher({"t": "choose", "p": 1, "amt": 1, "opt": False, "uids": [1, 2]}, [])


class LayeredV2GateTests(unittest.TestCase):
    def test_yesno_authority(self):
        self.assertNotIn("yesno", gate.model_scope(False))
        scope = gate.model_scope(True)
        self.assertEqual(scope - arena.LIVE_DECISIONS, {"yesno"})
        self.assertNotIn("choose", scope)
        with self.assertRaises(ValueError):
            gate.model_scope(1)
        job = dict(model_yesno=True, decisions=sorted(scope),
                   policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
                   aux_teacher=sorted(gate.AUX_TEACHER_DECISIONS - scope))
        self.assertEqual(gate._job_scope(dict(job, plan=gate.digest(job))), scope)
        job["aux_teacher"].append("yesno")
        with self.assertRaises(ValueError):
            gate._job_scope(dict(job, plan=gate.digest(job)))

    def test_yesno_resume_and_identity(self):
        req = dict(t="yesno", p=1, opt=1, meta="Book: draw a card?")
        actions = arena.enumerate_actions(None, req)
        self.assertEqual([a.kind for a in actions], ["decline", "accept"])
        for i, answer in enumerate((False, True)):
            row = dict(yesno_request=req, source="model", seat=1, index=i, answer=answer,
                       menu=[list(a.semantic_key) for a in actions],
                       categories=arena.action_categories("yesno", actions),
                       yesno_return=dict(request=req, answer=answer, parent=None))
            self.assertTrue(gate._yesno_receipt(row))
            for bad in (dict(answer=i), dict(index=not i), dict(index=1-i),
                        dict(menu=row["menu"][::-1]), dict(categories=row["categories"][::-1]),
                        dict(yesno_return=dict(row["yesno_return"], answer=not answer)),
                        dict(yesno_request=dict(req, meta="other")), dict(parent=1)):
                with self.assertRaises(ValueError):
                    gate._yesno_receipt(dict(row, **bad))

    def test_settled_reveal_with_opponent_cleanup(self):
        req = dict(t="yesno", p=1, opt=1, meta=gate._REVEAL_PROMPT)
        actions = arena.enumerate_actions(None, req)
        moves = [[8, "deck", "effect"], [8, "effect", "wr"], [4, "hand", "wr"]]
        draw = [7, "deck", "hand"]
        tx = dict(id=2, episode="e", owner=1, source_owner=1, kind="Auto", from_auto=True,
                  parent=None, children=[], paid=[], payment_moves=[], returned=True, moves=moves,
                  requests=[dict(seq=1), dict(seq=2)], before=dict(deck=[6,7,8], hand=[4], wr=[]),
                  after=dict(deck=[6,7], hand=[], wr=[8,4]), path=[0,1,2],
                  body=["RevealUpTo Deck 3","PutTheRestIntoTheWaitingRoom","Discard 1 Any"],
                  cmd_windows=[dict(pc=i, start=i, end=i+1) for i in range(3)])
        rows = [dict(episode="e", seat=2, phase="Climax", turn=2, t="climax_play", source="opponent",
                     receipt=True, moves=[[99,"hand","climax"]])]
        for answer in [True,False]:
            rows.append(dict(episode="e", turn=2, phase="Encore", parent=2, seat=1, source="model",
                             receipt=True, answer=answer, index=int(answer), seq=len(rows),
                             before="a", after="a" if answer else "b", yesno_request=req,
                             menu=[list(a.semantic_key) for a in actions], categories=arena.action_categories("yesno", actions),
                             yesno_return=dict(request=req, answer=answer, parent=2),
                             moves=moves[:1] if answer else moves[1:]+[[99,"climax","wr"],draw]))
        rows[2]["turn_draw"] = dict(turn=3, seat=1, start=3, before=[], after=[7], top=7, clock="b", moves=[draw])
        rows.append(dict(episode="e", seq=3, seat=1, phase="Clock", turn=3, t="clock", receipt=True,
                         before="b", mask=[True,True], menu=[["clock",None,None,None,None,None,7,1],
                                                           ["skip",None,None,None,None,None,None,0]]))
        gate._decline_draw_suffix(tx, rows, 2)
        for i,key,value in [(0,"receipt",False),(1,"moves",[]),(2,"moves",moves[1:]+[draw]),(3,"menu",[])]:
            bad=deepcopy(rows)
            bad[i][key]=value
            with self.assertRaises(ValueError):
                gate._decline_draw_suffix(tx,bad,2)
        with self.assertRaises(ValueError):
            gate._decline_draw_suffix(dict(tx,after=tx["before"]),rows,2)
        selected = ["climax_play",None,None,None,None,None,99,1]
        rows[0].update(source="model", seat_role="opponent_model", index=0,
                       menu=[selected], mask=[True], selected=selected, answer=[0])
        rows[2]["seat_role"] = "learner"
        gate._decline_draw_suffix(tx, rows, 2)
        for change in (dict(selected=selected[:6]+[98,1]), dict(mask=[False]), dict(index=False),
                       dict(menu=[]), dict(receipt=False), dict(answer=[1]), dict(source="unknown"),
                       dict(seat_role="learner"), dict(moves=[[98,"hand","climax"]])):
            with self.assertRaises(ValueError):
                gate._decline_draw_suffix(tx, [dict(rows[0], **change), *rows[1:]], 2)

    def test_decline_needs_distinct_turn_draw_evidence(self):
        req = dict(t="yesno", p=2, opt=1, meta=gate._REVEAL_PROMPT)
        actions = arena.enumerate_actions(None, req)
        move = [37, "deck", "hand"]
        row = dict(phase="Attack", seq=0, turn=4, episode="test", seat=2, parent=8, source="model",
                   receipt=True, answer=False, index=0, yesno_request=req, after="clock_hash",
                   menu=[list(a.semantic_key) for a in actions], categories=arena.action_categories("yesno", actions),
                   yesno_return=dict(request=req, answer=False, parent=8),
                   moves=[[18, "damage", "clock"], move],
                   turn_draw=dict(seat=1, turn=5, start=1, top=37, moves=[move], clock="clock_hash",
                                  before=[41], after=[41, 37]))
        nxt = dict(phase="Clock", seq=1, turn=5, episode="test", seat=1, t="clock",
                   before="clock_hash", receipt=True)
        tx = dict(returned=True, moves=[], children=[], requests=[{}])
        gate._decline_draw_suffix(tx, [row, nxt], 0)
        for key in ("start", "top", "moves", "seat", "turn", "clock", "after"):
            bad = deepcopy(row)
            bad["turn_draw"][key] = None
            with self.assertRaises(ValueError):
                gate._decline_draw_suffix(tx, [bad, nxt], 0)
        with self.assertRaises(ValueError):
            gate._decline_draw_suffix(dict(tx, moves=[move]), [row, nxt], 0)

    def test_decline_requires_witnessed_lethal_clock_skip(self):
        req = dict(t="yesno", p=1, opt=1, meta=gate._REVEAL_PROMPT)
        actions = arena.enumerate_actions(None, req)
        zones = dict(level=[1, 2, 3], clock=list(range(4, 10)), deck=[10, 11, 12, 13],
                     wr=[], hand=[14], right=[15])
        tx = dict(id=1, episode="e", kind="Auto", from_auto=True, owner=1, source_owner=1,
                  parent=None, moves=[], children=[], payment_moves=[], paid=[], returned=True,
                  before=zones, after=zones, requests=[dict(seq=0)])
        layout = [[name, [[i, 0, True] for i in ids]] for name, ids in
                  dict(zones, right=[], wr=[15], deck=[10, 11, 12], hand=[14, 13]).items()]
        layout += [[name, []] for name in zones]
        proof = [layout, 0, 5, "Clock", None]
        main = gate.digest([layout, 0, 5, "Main", None])
        draw = [13, "deck", "hand"]
        row = dict(phase="Encore", seq=0, turn=4, episode="e", seat=1, parent=1, source="model",
                   receipt=True, answer=False, index=0, yesno_request=req, after=main,
                   menu=[list(a.semantic_key) for a in actions], categories=arena.action_categories("yesno", actions),
                   yesno_return=dict(request=req, answer=False, parent=1),
                   moves=[[15, "right", "wr"], draw],
                   turn_draw=dict(seat=1, turn=5, start=1, top=13, moves=[draw], clock=gate.digest(proof),
                                  before=[14], after=[14, 13], silent_clock=proof))
        nxt = dict(phase="Main", seq=1, turn=5, episode="e", seat=1, t="main_action",
                   before=main, receipt=True)
        gate._decline_draw_suffix(tx, [row, nxt], 0)
        for key, value in (("clock", [4, 5, 6, 7, 8]), ("level", [1, 2]), ("deck", [13, 12, 11, 10])):
            bad = dict(zones, **{key: value})
            with self.assertRaises(ValueError):
                gate._decline_draw_suffix(dict(tx, before=bad, after=bad), [row, nxt], 0)
        for change in (dict(t="clock"), dict(seat=2), dict(before="bad"), dict(receipt=False)):
            with self.assertRaises(ValueError):
                gate._decline_draw_suffix(tx, [row, dict(nxt, **change)], 0)
        for change in (dict(moves=[draw, draw]), dict(moves=[[16,"right","wr"],draw]),
                       dict(turn_draw=dict(row["turn_draw"], clock="bad")),
                       dict(turn_draw={k:v for k,v in row["turn_draw"].items() if k!="silent_clock"})):
            with self.assertRaises(ValueError):
                gate._decline_draw_suffix(tx, [dict(row, **change), nxt], 0)

    def test_yesno_rejects_unrepresented_requests(self):
        req = dict(t="yesno", p=1, opt=1, meta="question")
        for bad in (dict(p=2), dict(opt=0), dict(amt=2), dict(uids=[1]), dict(meta=None)):
            with self.assertRaises(ValueError):
                gate._yesno_request(dict(req, **bad), 1)

    def test_l2_aux_teacher_validation(self):
        gate.validate_aux_teacher({"t": "yesno", "p": 1}, True)
        gate.validate_aux_teacher({"t": "encore", "p": 1}, False)
        gate.validate_aux_teacher({"t": "slot_place", "p": 1, "slots": ["left", "mid"]}, "mid")
        gate.validate_aux_teacher({"t": "multi", "p": 1, "choices": ["a", "b"]}, [1])
        gate.validate_aux_teacher({"t": "counter", "p": 1, "uids": [10, 20]}, [])
        gate.validate_aux_teacher({"t": "number", "p": 1, "minimum": 1, "maximum": 3}, 2)
        gate.validate_aux_teacher({"t": "deck_reorder", "p": 1, "uids": [10, 20]}, [[10, 20]])
        for bad_req, bad_ans in [
            ({"t": "main_action", "p": 1}, {"kind": "pass"}),
            ({"t": "yesno", "p": 1}, 1),
            ({"t": "slot_place", "p": 1, "slots": ["left"]}, "right"),
            ({"t": "multi", "p": 1, "choices": ["a"]}, [2]),
            ({"t": "number", "p": 1, "minimum": 1, "maximum": 3}, 5),
            ({"t": "deck_reorder", "p": 1, "uids": [10, 20]}, [[10, 10]]),
            ({"t": "deck_reorder", "p": 1, "uids": [10, 20]}, [[10, 99]]),
        ]:
            with self.subTest(bad_req=bad_req, bad_ans=bad_ans):
                with self.assertRaises(ValueError):
                    gate.validate_aux_teacher(bad_req, bad_ans)

    def test_cross_seat_refresh_then_draw(self):
        # An accepted reveal consumes the attacking player's last card.
        # The next draw belongs to the defending player on the new turn.
        before = dict(deck=[1], hand=[], wr=[2, 3], clock=[], level=[], stock=[])
        after = dict(before, deck=[3, 1], wr=[], clock=[2])
        moves = [[1, "deck", "effect"], [1, "effect", "wr"]]
        moves += [[uid, None, "deck"] for uid in [2, 3, 1]] + [[2, "deck", "clock"]]
        tx = dict(id=8, owner=1, source_owner=1, kind="Auto", from_auto=True, episode="e",
                  returned=True, parent=None, children=[], paid=[], payment_moves=[], moves=moves,
                  requests=[dict(seq=0, seat=1, answer=True)], before=before, after=after)
        layout = []
        for zones in (dict(after, memory=range(4, 51)),
                      dict(before, deck=range(51, 100), hand=[100], wr=[])):
            layout.extend([[name, [[uid, "Stand", False] for uid in uids]] for name, uids in zones.items()])
        clock = gate.digest([layout, 1, 5, "Clock", None])
        draw = [[100, "deck", "hand"]]
        proof = dict(top=100, seat=2, start=len(moves), turn=5, prior_deck=list(range(51, 101)),
                     before=[], after=[100], moves=draw, draw_layout=layout, clock=clock)
        req = dict(t="yesno", p=1, opt=1, meta=gate._REVEAL_PROMPT)
        actions = arena.enumerate_actions(None, req)
        row = dict(seq=0, episode="e", phase="Encore", turn=4, seat=1, parent=8,
                   moves=moves+draw, answer=True, after=clock, receipt=True, source="model",
                   yesno_request=req, yesno_return=dict(request=req, answer=True, parent=8),
                   index=1, turn_draw=proof, menu=[list(a.semantic_key) for a in actions],
                   categories=arena.action_categories("yesno", actions))
        nxt = dict(seq=1, episode="e", seat=2, turn=5, phase="Clock", t="clock", receipt=True,
                   before=clock, mask=[True, True], menu=[["clock",None,None,None,None,None,100,1],
                                                         ["skip",None,None,None,None,None,None,0]])
        gate._cross_seat_draw(tx, [row, nxt], 0)
        for wrong in (dict(seat=1), dict(top=1), dict(start=5), dict(prior_deck=[51,100]),
                      dict(after=[51]), dict(clock="fake"), dict(moves=[])):
            with self.assertRaises(ValueError):
                gate._cross_seat_draw(tx, [dict(row, turn_draw=dict(proof, **wrong)), nxt], 0)
        for wrong in (dict(receipt=False), dict(seat=1), dict(mask=[True,False]),
                      dict(menu=[]), dict(turn=4), dict(episode="other")):
            with self.assertRaises(ValueError):
                gate._cross_seat_draw(tx, [row, dict(nxt, **wrong)], 0)
        for wrong in (dict(moves=moves[:-1]), dict(after=dict(after, deck=[1,3])),
                      dict(paid=[True]), dict(returned=False)):
            with self.assertRaises(ValueError):
                gate._cross_seat_draw(dict(tx, **wrong), [row, nxt], 0)

        # R114: one mandatory discard after refresh; the next seat already holds 99.
        before["hand"] = [4]
        after.update(hand=[], wr=[4])
        moves.append([4, "hand", "wr"])
        tx.update(body=["RevealUpTo Deck 3", "PutTheRestIntoTheWaitingRoom", "Discard 1 Any"],
                  path=[0, 1, 2], cmd_windows=[dict(pc=0, start=0, end=1), dict(pc=1, start=1, end=6),
                                              dict(pc=2, start=6, end=7)])
        next(zone for name, zone in layout if name == "wr").append([4, "Stand", False])
        for name, zone in layout:
            if name == "memory":
                zone[:] = [c for c in zone if c[0] != 4]
            if name == "deck" and zone[-1][0] == 99:
                zone.pop()
            if name == "hand" and zone:
                zone.insert(0, [99, "Stand", False])
        clock = gate.digest([layout, 1, 5, "Clock", None])
        proof.update(before=[99], after=[99, 100], prior_deck=list(range(51, 99))+[100],
                     clock=clock, start=7)
        row.update(after=clock, moves=moves+draw)
        nxt.update(before=clock, mask=[True]*3)
        nxt["menu"].insert(0, ["clock", None, None, None, None, None, 99, 1])
        gate._cross_seat_draw(tx, [row, nxt], 0)
        for wrong in (dict(body=tx["body"][:2]+["Discard 1 IsCharacter"]),
                      dict(moves=moves[:-1]+[[5, "hand", "wr"]]),
                      dict(after=dict(after, wr=[])), dict(before=dict(before, hand=[4, 5])),
                      dict(cmd_windows=tx["cmd_windows"][:-1])):
            with self.assertRaises(ValueError):
                gate._cross_seat_draw(dict(tx, **wrong), [row, nxt], 0)
        for wrong in (dict(before=[]), dict(after=[100, 99]), dict(start=6)):
            with self.assertRaises(ValueError):
                gate._cross_seat_draw(tx, [dict(row, turn_draw=dict(proof, **wrong)), nxt], 0)
        with self.assertRaises(ValueError):
            gate._cross_seat_draw(tx, [row, dict(nxt, menu=nxt["menu"][1:])], 0)

    def test_heuristic_search_receipt(self):
        for answer, picked, tag in [([0], [27], "take_last"), ([], [], "skip_last")]:
            counts = [3, 6, 1, 0, 1, 1]
            event = dict(seq=0, pc=1, window=1, counts=counts, pre=gate.search_risk(*counts),
                         result=tag, selected=picked)
            req = dict(t="choose", meta="SearchDeck", pc=1, seat=1, uids=[27],
                       source=None, amt=1, opt=True)
            moves = [[27, "deck", "hand"]] if picked else []
            tx = dict(id=57, owner=1, episode="e", source=3, search_risk_v1=[event],
                      before=dict(deck=[27], level=[1,2,3], clock=[4,5,6,7,8]),
                      moves=[[30, "wr", "clock"]]+moves, path=[0,1],
                      body=["PayCost SendFromWaitingRoomToBottom 1 Clock HasTrait X", "SearchDeck Any"],
                      cmd_windows=[dict(pc=0, start=0, end=1), dict(pc=1, start=1, end=1+len(moves))],
                      requests=[dict(req, tx=57, episode="e", seq=0, answer=answer)])
            row = dict(source="opponent", receipt=True, episode="e", t="choose", seat=1,
                       seq=0, parent=57, answer=answer, moves=moves,
                       effect_input=dict(req, parent=57, source_uid=3))
            gate.verify_search_risk(tx, [row], heuristic_seat=1)
            for seat in (None, 2):
                with self.assertRaises(ValueError):
                    gate.verify_search_risk(tx, [row], heuristic_seat=seat)
            for wrong in (dict(answer=[False]), dict(source="model"), dict(receipt=False),
                          dict(mask=[True]), dict(parent=3), dict(moves=[[99, "deck", "hand"]]),
                          dict(effect_input=dict(row["effect_input"], uids=[28]))):
                with self.assertRaises(ValueError):
                    gate.verify_search_risk(tx, [dict(row, **wrong)], heuristic_seat=1)
            for wrong in (dict(requests=[]), dict(requests=tx["requests"]*2),
                          dict(before=dict(tx["before"], deck=[28])),
                          dict(before=dict(tx["before"], clock=[]))):
                with self.assertRaises(ValueError):
                    gate.verify_search_risk(dict(tx, **wrong), [row], heuristic_seat=1)

    def test_last_card_refresh_order_and_receipt(self):
        import random
        rng = random.Random(86)
        wr = [2, 3, 4]
        deck = wr.copy()
        state = rng.getstate()
        rng.shuffle(deck)
        penalty = deck.pop()
        zones = dict(hand=[1], deck=[5], wr=wr, clock=[])
        tx = dict(before=zones, after=zones, kind="Auto", id=7, episode="e", owner=1,
                  source_owner=1, parent=None, from_auto=True, moves=[], paid=[],
                  payment_moves=[], requests=[dict(seq=1)])
        moves = [[5,"deck","hand"]] + [[i,None,"deck"] for i in wr] + [[penalty,"deck","clock"]]
        draw = dict(start=1, seat=1, top=5, before=[1], after=[1,5], moves=moves,
                    refresh=dict(rng=state, deck=deck, clock=[penalty], wr=[]))
        rows = [dict(episode="e", phase="Climax", turn=2, seat=2, receipt=True, t="climax_play",
                     source="opponent", moves=[[51,"hand","climax"]]),
                dict(episode="e", phase="Encore", turn=2, seat=1, parent=7,
                     moves=[[51,"climax","wr"]]+moves, turn_draw=draw),
                dict(menu=[["clock",None,None,None,None,None,i,1] for i in [1,5]]
                          + [["skip",None,None,None,None,None,None,0]], mask=[True]*3)]
        gate._last_card_refresh(tx, rows, 1)
        for change in (dict(deck=deck[::-1]), dict(clock=[5]), dict(wr=[2])):
            bad = deepcopy(rows)
            bad[1]["turn_draw"]["refresh"].update(change)
            with self.assertRaises(ValueError):
                gate._last_card_refresh(tx, bad, 1)

        # R101 seed 10110489: both exits join the learner's shuffle, not the climax.
        zones.update(mid=[6], right=[7])
        rng.setstate(state)
        pool = wr + [6, 7]
        deck = pool.copy()
        rng.shuffle(deck)
        penalty = deck.pop()
        moves = [[5, "deck", "hand"]] + [[i, None, "deck"] for i in pool] + [[penalty, "deck", "clock"]]
        draw.update(start=3, moves=moves, refresh=dict(rng=state, deck=deck, clock=[penalty], wr=[]))
        rows[1]["moves"] = [[6, "mid", "wr"], [7, "right", "wr"], [51, "climax", "wr"]] + moves
        gate._last_card_refresh(tx, rows, 1)
        for index, move in ((0, [7,"mid","wr"]), (0, [6,"mid","hand"]), (1, [6,"mid","wr"]),
                            (2, [52,"climax","wr"]), (7, [51,None,"deck"])):
            bad = deepcopy(rows)
            bad[1]["moves"][index] = move
            with self.assertRaises(ValueError):
                gate._last_card_refresh(tx, bad, 1)
        bad = deepcopy(rows)
        bad[1]["moves"][:2] = reversed(bad[1]["moves"][:2])
        with self.assertRaises(ValueError):
            gate._last_card_refresh(tx, bad, 1)

    def test_frozen_opponent_is_bound_and_eval_only(self):
        import rl_contract
        db, decks = gate.synthetic_inputs()
        model, other = [arena.ArenaNet(card_vocab=("SYNTHETIC/UNPLAYABLE",)).eval() for _ in range(2)]
        job = gate.layered_v2_job("two-policies", decks, ["fixture", "fixture"],
                                  seed=42001, seat=1, first=1, opponent_mode="frozen_eval",
                                  model=model, db=db, opponent_model=other, opponent_sha="7"*64)
        rec = gate.collect_layered_v2(job, db, decks, model, opponent_model=other)
        gate.verify_layered_v2(rec, job, model, db, decks, opponent_model=other)
        with self.assertRaisesRegex(ValueError, "not training"):
            rl_contract.build_learner_trajectory(rec)
        for bad in (None, model):
            with self.assertRaisesRegex(ValueError, "wrong frozen opponent"):
                gate.verify_layered_v2(rec, job, model, db, decks, opponent_model=bad)
        with self.assertRaisesRegex(ValueError, "requires replay"):
            gate.verify_layered_v2(rec, job, model, db, decks, opponent_model=other, replay=False)
        opponent = next(w for w in rec["rows"] if w["seat"] == 2 and w["source"] == "model")
        self.assertNotIn(opponent["seq"], rec["actor_rows"])
        opponent["log_prob"] -= .01
        rec.pop("seal")
        rec["seal"] = gate.digest(rec)
        with self.assertRaisesRegex(ValueError, "sampling|recomputation"):
            gate.verify_layered_v2(rec, job, model, db, decks, opponent_model=other)

    def test_history_training_keeps_opponent_out_of_ppo(self):
        import rl_contract
        db, decks = gate.synthetic_inputs()
        model, other = [arena.ArenaNet(card_vocab=("SYNTHETIC/UNPLAYABLE",),
                                      policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1).eval()
                        for _ in range(2)]
        job = gate.layered_v2_job("history", decks, ["fixture", "fixture"], seed=42001,
                                  seat=1, first=1, opponent_mode="history_train", model=model,
                                  db=db, opponent_model=other, opponent_sha="7"*64, checkpoint_sha="a"*64)
        rec = gate.collect_layered_v2(job, db, decks, model, opponent_model=other)
        gate.verify_layered_v2(rec, job, model, db, decks, opponent_model=other)
        for pin in (None, "8"*64):
            with self.assertRaises(ValueError):
                rl_contract.build_learner_trajectory(rec, history_sha=pin)
        traj = rl_contract.build_learner_trajectory(rec, history_sha="7"*64)
        self.assertEqual(traj.meta.opponent_id, "history:" + "7"*64)
        self.assertEqual(len(traj.transitions), len(rec["actor_rows"]))
        bad = deepcopy(rec)
        bad["actor_rows"].append(next(w["seq"] for w in rec["rows"]
                                      if w["source"] == "model" and w["seat"] == 2))
        bad.pop("seal")
        bad["seal"] = gate.digest(bad)
        with self.assertRaisesRegex(ValueError, "contaminated"):
            rl_contract.build_learner_trajectory(bad, history_sha="7"*64)
        with self.assertRaises(ValueError):
            gate.verify_layered_v2(rec, job, model, db, decks, opponent_model=model)

    def test_layered_v2_end_to_end_and_tamper_rejection(self):
        db, decks = gate.synthetic_inputs()
        model = arena.ArenaNet(card_vocab=("SYNTHETIC/UNPLAYABLE",)).eval()
        job = gate.layered_v2_job(
            "R42-unit-synth", decks, ["fixture", "fixture"],
            seed=42001, seat=1, first=1, opponent_mode="heuristic", model=model, db=db,
        )
        rec = gate.collect_layered_v2(job, db, decks, model)
        self.assertTrue(rec["layered_v2"]["admitted"])
        self.assertFalse(rec["training_eligible"])
        self.assertEqual(rec["status"], "layered_v2_admitted")
        out = gate.verify_layered_v2(rec, job, model, db, decks, replay=True)
        self.assertLessEqual(out["max_logp_err"], 1e-5)
        self.assertFalse(out["training_eligible"])

        # Negative tampering tests
        def re_seal(r):
            r = deepcopy(r)
            r.pop("seal", None)
            r["seal"] = gate.digest(r)
            return r

        # 1. Tamper seal
        bad = deepcopy(rec)
        bad["reward"] = -bad["reward"]
        with self.assertRaisesRegex(ValueError, "worker seal"):
            gate.verify_layered_v2(bad, job, model, db, decks, replay=False)

        # 2. Tamper log_prob > 1e-5
        bad = deepcopy(rec)
        idx = bad["actor_rows"][0]
        bad["rows"][idx]["log_prob"] += 1e-3
        with self.assertRaisesRegex(ValueError, "sampling|recomputation"):
            gate.verify_layered_v2(re_seal(bad), job, model, db, decks, replay=False)

        # 3. Inject L1 unknown command
        bad = deepcopy(rec)
        bad["rules"]["X/1 command: FakeCmd"] = 1
        with self.assertRaisesRegex(ValueError, "L1 unknown rule"):
            gate.verify_layered_v2(re_seal(bad), job, model, db, decks, replay=False)

        # 4. Inject L1 UNKNOWN condition
        bad = deepcopy(rec)
        bad["rules"]["X/1 condition: FakeCond"] = 1
        with self.assertRaisesRegex(ValueError, "L1 unknown rule"):
            gate.verify_layered_v2(re_seal(bad), job, model, db, decks, replay=False)

        # 5. Inject L1 unknown control flow
        bad = deepcopy(rec)
        bad["rules"]["AW/S18-E051 unknown control flow: ScheduleEffectForTargets"] = 1
        with self.assertRaisesRegex(ValueError, "L1 unknown rule"):
            gate.verify_layered_v2(re_seal(bad), job, model, db, decks, replay=False)

        # 6. Inject L1 unverified target count
        bad = deepcopy(rec)
        bad["rules"]["unverified target count: ChooseCharacterFromTargets"] = 1
        with self.assertRaisesRegex(ValueError, "L1 unknown rule"):
            gate.verify_layered_v2(re_seal(bad), job, model, db, decks, replay=False)

        # 7. Inject teacher row into actor_rows
        bad = deepcopy(rec)
        aux_idx = next(i for i, r in enumerate(bad["rows"]) if r["source"] == "aux_teacher")
        bad["actor_rows"].append(aux_idx)
        with self.assertRaisesRegex(ValueError, "actor_rows|teacher"):
            gate.verify_layered_v2(re_seal(bad), job, model, db, decks, replay=False)

        # 8. Optimizer update remains disabled
        with self.assertRaisesRegex(PermissionError, "parameter updates disabled"):
            arena.update(model, None, [(1, [])], False, 0.01)


class TuiziXingtaPublicPrimitivesTests(unittest.TestCase):
    """Verify public primitives used by tuizi & xingta: SendClimax, Stand, IfOwner, generic Resonate, Reorder 0/2."""

    def _run_gen(self, eng, gen, responder):
        val = None
        while True:
            try:
                req = gen.send(val)
            except StopIteration as stop:
                return stop.value
            eng.rows.append(dict(seq=len(eng.rows)))
            val = responder(req)

    def test_send_climax_cost_and_stand_command(self):
        db = {
            "C/1": cards.Card(id="C/1", name="Hero", cat="Character", traits=("芸能界",)),
            "CX/1": cards.Card(id="CX/1", name="CX", cat="Climax"),
        }
        gs = gate.ObservedState(db, [["C/1"] * 42 + ["CX/1"] * 8, ["C/1"] * 50], seed=101)
        gs.moves = []
        eng = gate.StrictEngine(gs, 101, deck_reorder=True)
        eng.episode, eng.rows = "sendclimax-stand", []
        p = gs.players[0]
        src = next(c for c in p.deck.cards if c.id == "C/1")
        cx = next(c for c in p.deck.cards if c.id == "CX/1")
        gs.move(src, p.stage["left"])
        src.pos = rules.Pos.REST

        # Without climax in climax zone: insufficient (not unsupported!)
        plan_empty = eng.fx.cost_plan("SendClimax WaitingRoom", effects.Ctx(src, p))
        self.assertIs(plan_empty.status, effects.CostStatus.INSUFFICIENT)
        self.assertEqual(gate.l1_violations(eng.rule_audit, []), {})

        # With climax in climax zone: pays SendClimax WaitingRoom and executes Stand
        gs.move(cx, p.climax)
        body = ["PayCost SendClimax WaitingRoom", "{", "Stand", "}"]
        ctx = self._run_gen(eng, eng.fx.run(body, src, p), lambda req: True if req["t"] == "yesno" else [0])
        self.assertEqual(ctx.unsupported, [])
        self.assertEqual(ctx.unknown_conditions, [])
        self.assertEqual(p.climax.size, 0)
        self.assertIn(cx, p.wr.cards)
        self.assertEqual(src.pos, rules.Pos.STAND)

    def test_stand_empty_explicit_targets_and_departed_source(self):
        """Regression for CyberWS Stand semantics: explicit empty targets MUST NOT stand rested source."""
        db = {"C/1": cards.Card(id="C/1", name="Hero", cat="Character", traits=("芸能界",))}
        gs = gate.ObservedState(db, [["C/1"] * 50, ["C/1"] * 50], seed=105)
        gs.moves = []
        eng = gate.StrictEngine(gs, 105, deck_reorder=True)
        eng.episode, eng.rows = "stand-empty-targets", []
        p = gs.players[0]
        opp = gs.players[1]
        src = p.deck.top
        gs.move(src, p.stage["left"])
        src.pos = rules.Pos.REST

        # Case 1: TargetLocation OpponentStage when opponent stage is empty -> Stand must NOT stand rested source!
        self.assertEqual(list(opp.all_stage_cards()), [])
        ctx_empty = self._run_gen(eng, eng.fx.run(["TargetLocation OpponentStage", "Stand"], src, p), lambda req: [])
        self.assertEqual(ctx_empty.unsupported, [])
        self.assertEqual(src.pos, rules.Pos.REST)

        # Case 2: TargetLocation OpponentStage when opponent has a rested character -> stands opponent, NOT source
        opp_c = opp.deck.top
        gs.move(opp_c, opp.stage["mid"])
        opp_c.pos = rules.Pos.REST
        ctx_opp = self._run_gen(eng, eng.fx.run(["TargetLocation OpponentStage", "Stand"], src, p), lambda req: [])
        self.assertEqual(ctx_opp.unsupported, [])
        self.assertEqual(opp_c.pos, rules.Pos.STAND)
        self.assertEqual(src.pos, rules.Pos.REST)

        # Case 3: Default initial target when source is no longer on stage (departed to WR) -> no-op
        gs.move(src, p.wr)
        src.pos = rules.Pos.REST
        ctx_dep = self._run_gen(eng, eng.fx.run(["Stand"], src, p), lambda req: [])
        self.assertEqual(ctx_dep.unsupported, [])
        self.assertFalse(src.on_stage)
        self.assertEqual(src.pos, rules.Pos.REST)

    def test_if_owner_evaluates_source_not_recipient(self):
        c_src = cards.Card(
            id="C/SRC", name="Aura", cat="Character", traits=("芸能界",), power=5000,
            blocks=[cards.Block("Cont", "GiveAll", [
                "IfOwner InLocation CenterStage", "{", "If HasTrait 芸能界", "{", "GainPower 1000", "}", "}",
            ])],
        )
        c_ally = cards.Card(id="C/ALLY", name="Ally", cat="Character", traits=("芸能界",), power=3000)
        db = {"C/SRC": c_src, "C/ALLY": c_ally}
        gs = gate.ObservedState(db, [["C/SRC"] * 4 + ["C/ALLY"] * 46, ["C/ALLY"] * 50], seed=102)
        gs.moves = []
        eng = gate.StrictEngine(gs, 102, deck_reorder=True)
        p = gs.players[0]
        src = next(c for c in p.deck.cards if c.id == "C/SRC")
        ally_back = next(c for c in p.deck.cards if c.id == "C/ALLY")
        ally_front = next(c for c in p.deck.cards if c.id == "C/ALLY" and c is not ally_back)

        # Source in CenterStage -> both backstage and center-stage allies get +1000
        gs.move(src, p.stage["mid"])
        gs.move(ally_back, p.stage["leftback"])
        gs.move(ally_front, p.stage["left"])
        eng.recompute_static()
        self.assertEqual(ally_back.power(), 4000)
        self.assertEqual(ally_front.power(), 4000)
        self.assertEqual(src.power(), 6000)

        # Move source to BackStage -> NO ally gets +1000 (not even center-stage ally!)
        gs.move(src, p.stage["rightback"])
        eng.recompute_static()
        self.assertEqual(ally_back.power(), 3000)
        self.assertEqual(ally_front.power(), 3000)
        self.assertEqual(src.power(), 5000)

    def test_generic_resonate_cost_reserves_named_card(self):
        db = {
            "C/1": cards.Card(id="C/1", name="Other", cat="Character", traits=("芸能界",)),
            "C/RES": cards.Card(id="C/RES", name="TargetRes", cat="Character", traits=("芸能界",)),
        }
        gs = gate.ObservedState(db, [["C/1"] * 46 + ["C/RES"] * 4, ["C/1"] * 50], seed=103)
        gs.moves = []
        eng = gate.StrictEngine(gs, 103, deck_reorder=True)
        eng.episode, eng.rows = "resonate-test", []
        p = gs.players[0]
        src = next(c for c in p.deck.cards if c.id == "C/1")
        res_card = next(c for c in p.deck.cards if c.id == "C/RES")
        disc_card = next(c for c in p.deck.cards if c.id == "C/1" and c is not src)
        gs.move(src, p.stage["mid"])
        gs.move(res_card, p.hand)
        gs.move(p.deck.top, p.stock)

        # Only the resonate card in hand -> insufficient for Discard 1 + Resonate
        plan_short = eng.fx.cost_plan("1 Discard 1 HasTrait 芸能界 &&& Resonate TargetRes", effects.Ctx(src, p))
        self.assertIs(plan_short.status, effects.CostStatus.INSUFFICIENT)

        # Add a discardable 芸能界 card -> valid; discards disc_card and preserves res_card in hand
        gs.move(disc_card, p.hand)
        body = ["PayCost 1 Discard 1 HasTrait 芸能界 &&& Resonate TargetRes", "{", "TargetSelf", "GainPower 500", "}"]
        ctx = self._run_gen(eng, eng.fx.run(body, src, p), lambda req: True if req["t"] == "yesno" else [0])
        self.assertTrue(ctx.resonated)
        self.assertIn(disc_card, p.wr.cards)
        self.assertIn(res_card, p.hand.cards)

    def test_reorder_zero_of_two_and_nonempty_swap_on_peek(self):
        db = {"STS/W140-035": _make_card("STS/W140-035")}
        gs = gate.ObservedState(db, [["STS/W140-035"] * 50, ["STS/W140-035"] * 50], seed=104)
        gs.moves = []
        eng = gate.StrictEngine(gs, 104, deck_reorder=True)
        eng.episode, eng.rows = "reorder-02", []
        p = gs.players[0]
        src = p.deck.cards[0]
        body = ["Peek Deck 2", "ChooseCardsFromTargets 0 2 Any", "MoveCard Deck", "Reorder", "PutTheRestIntoTheWaitingRoom"]

        # 0 of 2 chosen -> both go to WR, no deck_reorder asked
        top2 = [p.deck.cards[-1].uid, p.deck.cards[-2].uid]
        asked_reorder = []
        ctx0 = self._run_gen(
            eng, eng.fx.run(body, src, p),
            lambda req: (asked_reorder.append(req), [])[1] if req["t"] == "deck_reorder" else [],
        )
        self.assertEqual(ctx0.unsupported, [])
        self.assertEqual(asked_reorder, [])
        self.assertEqual(set(c.uid for c in p.wr.cards), set(top2))

        # 2 of 2 chosen + empty swap -> MoveCard Deck pushes [top, second] so top becomes second
        top2_a = [p.deck.cards[-1].uid, p.deck.cards[-2].uid]
        ctx1 = self._run_gen(
            eng, eng.fx.run(body, src, p),
            lambda req: [] if req["t"] == "deck_reorder" else [0, 1],
        )
        self.assertEqual(ctx1.unsupported, [])
        self.assertEqual([p.deck.cards[-1].uid, p.deck.cards[-2].uid], [top2_a[1], top2_a[0]])

        # 2 of 2 chosen + non-empty swap -> Reorder swaps them back to [top, second]!
        top2_b = [p.deck.cards[-1].uid, p.deck.cards[-2].uid]
        ctx2 = self._run_gen(
            eng, eng.fx.run(body, src, p),
            lambda req: [[req["uids"][0], req["uids"][1]]] if req["t"] == "deck_reorder" else [0, 1],
        )
        self.assertEqual(ctx2.unsupported, [])
        self.assertEqual([p.deck.cards[-1].uid, p.deck.cards[-2].uid], [top2_b[0], top2_b[1]])


if __name__ == "__main__":
    unittest.main()
