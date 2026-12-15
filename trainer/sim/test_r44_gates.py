"""R44 Phase 2 tests: 3-valued cost_plan and dynamic Act grant L1 gate."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parent))

import cards as cards_db
import effects
from effects import CostStatus, Ctx
from rules import Engine
from state import CardInst, GameState, Pos
import training_gate as gate


def _empty_strict_engine():
    dummy = cards_db.Card(id="DUMMY/001", name="Dummy", cat="Character", level=0, cost=0, color="Red", power=500, soul=1)
    db = {"DUMMY/001": dummy}
    gs = GameState(db, (["DUMMY/001"] * 10, ["DUMMY/001"] * 10), seed=1)
    for p in gs.players:
        p.hand.cards.clear()
        p.deck.cards.clear()
        p.stock.cards.clear()
        p.wr.cards.clear()
        p.clock.cards.clear()
    eng = gate.StrictEngine(gs, seed=1)
    return gs, eng, gs.players[0]


def _put(gs, p, zone, card):
    uid = max(gs.cards_by_uid, default=0) + 1
    inst = CardInst(uid, card, p.idx)
    gs.cards_by_uid[uid] = inst
    gs.move(inst, zone, face_up=True)
    return inst


class CostPlanThreeValuedTests(unittest.TestCase):
    def test_valid_cost_and_zero_stock_insufficient(self):
        gs, eng, p = _empty_strict_engine()
        src = _put(gs, p, p.stage["mid"], cards_db.Card(id="SRC/1", cat="Character"))
        ctx = Ctx(src, p)
        # Zero stock -> INSUFFICIENT, NOT UNSUPPORTED, NOT L1 violation
        res0 = eng.fx.cost_plan("1 RestSelf", ctx)
        self.assertIs(res0.status, CostStatus.INSUFFICIENT)
        self.assertFalse(res0.is_valid)
        self.assertEqual(gate.l1_violations(eng.rule_audit, []), {})
        # Add 1 stock -> VALID
        _put(gs, p, p.stock, cards_db.Card(id="STK/1", cat="Character"))
        res1 = eng.fx.cost_plan("1 RestSelf", ctx)
        self.assertIs(res1.status, CostStatus.VALID)
        self.assertTrue(res1.is_valid)
        self.assertEqual(res1.stock, 1)
        self.assertEqual(len(res1.plan), 1)
        self.assertEqual(gate.l1_violations(eng.rule_audit, []), {})

    def test_partial_insufficient_and_compound_cost(self):
        gs, eng, p = _empty_strict_engine()
        src = _put(gs, p, p.stage["mid"], cards_db.Card(id="SRC/2", cat="Character"))
        _put(gs, p, p.stock, cards_db.Card(id="STK/1", cat="Character"))
        # Have stock=1 and STAND src, but empty hand -> Discard 1 Any fails as INSUFFICIENT
        ctx = Ctx(src, p)
        spec = "1 Discard 1 Any &&& RestSelf"
        res_ins = eng.fx.cost_plan(spec, ctx)
        self.assertIs(res_ins.status, CostStatus.INSUFFICIENT)
        self.assertEqual(gate.l1_violations(eng.rule_audit, []), {})
        # Add hand card -> VALID compound cost
        hcard = _put(gs, p, p.hand, cards_db.Card(id="H/1", cat="Character"))
        res_ok = eng.fx.cost_plan(spec, ctx)
        self.assertIs(res_ok.status, CostStatus.VALID)
        self.assertEqual(res_ok.stock, 1)
        self.assertEqual(len(res_ok.plan), 2)
        # Execute payment (only 1 hand card -> auto-selected without prompt) and verify state transition
        gen = eng.fx._pay_effect_cost(spec, ctx, optional=False)
        with self.assertRaises(StopIteration) as cm:
            next(gen)
        self.assertTrue(cm.exception.value)
        self.assertEqual(p.stock.size, 0)
        self.assertIs(hcard.zone, p.wr)
        self.assertEqual(src.pos, Pos.REST)

    def test_unknown_cost_syntax_triggers_unsupported_and_l1_even_with_zero_stock(self):
        gs, eng, p = _empty_strict_engine()
        src = _put(gs, p, p.stage["mid"], cards_db.Card(id="SRC/3", cat="Character"))
        ctx = Ctx(src, p)
        # Stock is 0, yet second token is unknown -> must report UNSUPPORTED (not masked as INSUFFICIENT!)
        res = eng.fx.cost_plan("1 FlipMarker 1 Any", ctx)
        self.assertIs(res.status, CostStatus.UNSUPPORTED)
        self.assertFalse(res.is_valid)
        self.assertIn("SRC/3 unsupported cost: 1 FlipMarker 1 Any", eng.rule_audit)
        l1 = gate.l1_violations(eng.rule_audit, [])
        self.assertIn("SRC/3 unsupported cost: 1 FlipMarker 1 Any", l1)

    def test_multi_payment_and_state_invariance_on_failure(self):
        gs, eng, p = _empty_strict_engine()
        src = _put(gs, p, p.stage["mid"], cards_db.Card(id="SRC/4", cat="Character"))
        _put(gs, p, p.stock, cards_db.Card(id="STK/1", cat="Character"))
        _put(gs, p, p.stock, cards_db.Card(id="STK/2", cat="Character"))
        ctx = Ctx(src, p)
        # First payment succeeds
        gen1 = eng.fx._pay_effect_cost("1", ctx, optional=False)
        with self.assertRaises(StopIteration) as cm1:
            next(gen1)
        self.assertTrue(cm1.exception.value)
        self.assertEqual(p.stock.size, 1)
        # Snapshot state before failed payment (needs 2 stock, only 1 left)
        before_snap = (p.stock.size, p.wr.size, p.hand.size, src.pos, gs.stage_revision)
        gen2 = eng.fx._pay_effect_cost("2", ctx, optional=False)
        with self.assertRaises(StopIteration) as cm2:
            next(gen2)
        self.assertFalse(cm2.exception.value)
        after_snap = (p.stock.size, p.wr.size, p.hand.size, src.pos, gs.stage_revision)
        self.assertEqual(before_snap, after_snap)
        # Also verify state invariance on UNSUPPORTED payment
        gen3 = eng.fx._pay_effect_cost("1 UnknownToken", ctx, optional=False)
        with self.assertRaises(StopIteration) as cm3:
            next(gen3)
        self.assertFalse(cm3.exception.value)
        self.assertEqual(before_snap, (p.stock.size, p.wr.size, p.hand.size, src.pos, gs.stage_revision))


class DynamicActGrantGateTests(unittest.TestCase):
    def test_non_act_grants_are_not_rejected_by_l1(self):
        gs, eng, p = _empty_strict_engine()
        src = _put(gs, p, p.stage["mid"], cards_db.Card(id="SRC/CONT", cat="Character"))
        src.static_grants.append(cards_db.Block("Cont", "GiveSelf", ["GainPower 500"]))
        src.timed_grants.append((cards_db.Block("Auto", "OnAttack", ["GainPower 500"]), 5))
        eng.legal_main_actions(p)
        self.assertEqual(eng.rule_audit["unverified grants: SRC/CONT"], 1)
        self.assertEqual(gate.l1_violations(eng.rule_audit, []), {})

    def test_unbound_static_and_timed_dynamic_act_grants_rejected_by_l1(self):
        gs, eng, p = _empty_strict_engine()
        src = _put(gs, p, p.stage["mid"], cards_db.Card(id="SRC/DYN", cat="Character"))
        src.static_grants.append(cards_db.Block("Act", "1 RestSelf", ["Draw 1"], granted=True))
        eng.legal_main_actions(p)
        l1 = gate.l1_violations(eng.rule_audit, [])
        self.assertIn("unverified dynamic act grant: SRC/DYN 1 RestSelf", l1)

        # Timed dynamic Act grant
        gs2, eng2, p2 = _empty_strict_engine()
        src2 = _put(gs2, p2, p2.stage["left"], cards_db.Card(id="SRC/TIMED", cat="Character"))
        src2.timed_grants.append((cards_db.Block("Act", "2", ["Draw 1"], granted=True), gs2.turn_no + 1))
        eng2.legal_main_actions(p2)
        l1_2 = gate.l1_violations(eng2.rule_audit, [])
        self.assertIn("unverified dynamic act grant: SRC/TIMED 2", l1_2)

    def test_sts_w140_001_bound_self_grant_act_passes_l1(self):
        game_root = Path(os.environ.get("WS_GAME_ROOT", r"D:\temp\ws-d11-native-9bfda18\client"))
        cards_dir = game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards"
        if not cards_dir.exists():
            self.skipTest("CH-0.7 cards directory not present")
        db = cards_db.CardDB(cards_dir)
        c001 = db.get("STS/W140-001")
        c024 = db.get("STS/W140-024")
        gs = GameState(db, (["STS/W140-001"] * 10, ["STS/W140-001"] * 10), seed=7)
        p = gs.players[0]
        p.hand.cards.clear()
        p.memory.cards.clear()
        eng = gate.StrictEngine(gs, seed=7)
        src = _put(gs, p, p.stage["mid"], c001)
        _put(gs, p, p.stage["left"], c024)
        eng.recompute_static()
        # Even when STS/W140-001's bound granted Act is present in static_grants, it must pass L1 cleanly.
        bound_act = dict(eng.main_act_blocks(c001))[2]
        if bound_act not in src.static_grants:
            src.static_grants.append(bound_act)
        actions = eng.legal_main_actions(p)
        self.assertTrue(any(a.get("kind") == "use_act" and a.get("slot") == "mid" and a.get("ability") == 2 for a in actions))
        self.assertEqual(gate.l1_violations(eng.rule_audit, []), {})


if __name__ == "__main__":
    unittest.main()
