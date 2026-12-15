"""R44 Phase 5 offline verification suite for ArenaNet hierarchical policy & v2 state encoding."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).parent))

import arena
import cards as cards_db
from rules import Engine
from state import CardInst, GameState, Pos
import training_gate as gate


def _make_hier_model(seed: int = 44001, vocab=("SYNTHETIC/UNPLAYABLE",)):
    torch.manual_seed(seed)
    return arena.ArenaNet(
        card_vocab=vocab,
        action_encoding=arena.ACTION_ENCODING_VERSION,
        feature_schema_version=arena.FEATURE_SCHEMA_V2,
        policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
    ).eval()


class HierarchicalPolicyOfflineTests(unittest.TestCase):
    def test_01_single_category_legal_candidates(self):
        model = _make_hier_model()
        state = torch.randn(1, arena.STATE_DIM_V2)
        cands = torch.randn(1, 4, arena.ACTION_DIM_V2)
        ids = torch.zeros(1, 4, dtype=torch.long)
        cats = torch.full((1, 4), arena.CATEGORY_INDEX["level_select"], dtype=torch.long)
        mask = torch.tensor([[True, True, True, False]])
        logp, cat_lp, within_lp, val = model.policy_distribution(state, cands, ids, categories=cats, mask=mask)
        probs = logp[0].exp()
        self.assertAlmostEqual(float(cat_lp[0, arena.CATEGORY_INDEX["level_select"]].exp()), 1.0, places=5)
        self.assertAlmostEqual(float(probs[:3].sum()), 1.0, places=5)
        self.assertEqual(float(probs[3]), 0.0)
        self.assertTrue(torch.isfinite(val).all().item())

    def test_02_multi_category_and_independent_recomputation(self):
        model = _make_hier_model()
        state = torch.randn(1, arena.STATE_DIM_V2)
        cat_names = ["main_play_char", "main_play_char", "main_play_event", "main_use_act",
                     "main_move", "main_move", "main_move", "main_pass"]
        K = len(cat_names)
        cands = torch.randn(1, K, arena.ACTION_DIM_V2)
        ids = torch.zeros(1, K, dtype=torch.long)
        cats = torch.tensor([[arena.CATEGORY_INDEX[n] for n in cat_names]], dtype=torch.long)
        mask = torch.ones(1, K, dtype=torch.bool)
        logp, cat_lp, within_lp, _ = model.policy_distribution(state, cands, ids, categories=cats, mask=mask)
        probs = logp[0].exp()
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)
        # Independent recomputation of P(a|s) = P(c|s) * P(a|c,s) and log_prob
        for i, cname in enumerate(cat_names):
            cid = arena.CATEGORY_INDEX[cname]
            re_lp = float(cat_lp[0, cid]) + float(within_lp[0, i])
            self.assertLessEqual(abs(float(logp[0, i]) - re_lp), 1e-5)
            re_p = math.exp(float(cat_lp[0, cid])) * math.exp(float(within_lp[0, i]))
            self.assertLessEqual(abs(float(probs[i]) - re_p), 1e-5)
        # Every absent category has exact probability 0
        present = {arena.CATEGORY_INDEX[n] for n in cat_names}
        for cid in range(arena.NUM_ACTION_CATEGORIES):
            if cid not in present:
                self.assertEqual(float(cat_lp[0, cid].exp()), 0.0)

    def test_03_04_06_candidate_count_invariance_20_and_100_moves_vs_1_pass(self):
        """Core mathematical invariant: 1, 20, or 100 move candidates yield IDENTICAL P(move|s) and P(pass|s)."""
        model = _make_hier_model()
        state = torch.randn(1, arena.STATE_DIM_V2)
        torch.manual_seed(999)
        pass_cand = torch.randn(1, 1, arena.ACTION_DIM_V2)
        move_pool = torch.randn(1, 100, arena.ACTION_DIM_V2)

        def eval_n_moves(n_moves: int):
            cands = torch.cat([move_pool[:, :n_moves, :], pass_cand], dim=1)
            ids = torch.zeros(1, n_moves + 1, dtype=torch.long)
            cats = torch.tensor(
                [[arena.CATEGORY_INDEX["main_move"]] * n_moves + [arena.CATEGORY_INDEX["main_pass"]]],
                dtype=torch.long,
            )
            mask = torch.ones(1, n_moves + 1, dtype=torch.bool)
            logp, cat_lp, within_lp, _ = model.policy_distribution(state, cands, ids, categories=cats, mask=mask)
            probs = logp[0].exp()
            p_move_total = float(probs[:n_moves].sum())
            p_pass = float(probs[n_moves])
            p_move_cat = float(cat_lp[0, arena.CATEGORY_INDEX["main_move"]].exp())
            p_pass_cat = float(cat_lp[0, arena.CATEGORY_INDEX["main_pass"]].exp())
            within_move_sum = float(within_lp[0, :n_moves].exp().sum())
            return p_move_total, p_pass, p_move_cat, p_pass_cat, within_move_sum

        r1 = eval_n_moves(1)
        r20 = eval_n_moves(20)
        r100 = eval_n_moves(100)

        for r in (r1, r20, r100):
            # Sum of probs == 1, category sum matches total move prob, within-category normalized to 1
            self.assertAlmostEqual(r[0] + r[1], 1.0, places=5)
            self.assertAlmostEqual(r[0], r[2], places=5)
            self.assertAlmostEqual(r[1], r[3], places=5)
            self.assertAlmostEqual(r[4], 1.0, places=5)

        # Strict invariance: P(move|s) and P(pass|s) DO NOT CHANGE between 1, 20, and 100 moves!
        self.assertLessEqual(abs(r1[0] - r20[0]), 1e-6)
        self.assertLessEqual(abs(r20[0] - r100[0]), 1e-6)
        self.assertLessEqual(abs(r1[1] - r100[1]), 1e-6)
        # Under random init with 2 categories, pass prob is near 0.5 (not ~1/21 = 0.0476 or ~1/101 = 0.0099!)
        self.assertGreater(r20[1], 0.2)
        self.assertGreater(r100[1], 0.2)

    def test_05_category_count_change_and_mask_correctness(self):
        model = _make_hier_model()
        state = torch.randn(1, arena.STATE_DIM_V2)
        cands = torch.randn(1, 5, arena.ACTION_DIM_V2)
        ids = torch.zeros(1, 5, dtype=torch.long)
        cats = torch.tensor([[
            arena.CATEGORY_INDEX["main_play_char"],
            arena.CATEGORY_INDEX["main_move"],
            arena.CATEGORY_INDEX["main_move"],
            arena.CATEGORY_INDEX["main_pass"],
            arena.CATEGORY_INDEX["main_use_act"],
        ]], dtype=torch.long)
        # Mask out main_use_act (index 4) and one move (index 2)
        mask = torch.tensor([[True, True, False, True, False]])
        logp, cat_lp, _, _ = model.policy_distribution(state, cands, ids, categories=cats, mask=mask)
        probs = logp[0].exp()
        self.assertEqual(float(probs[2]), 0.0)
        self.assertEqual(float(probs[4]), 0.0)
        self.assertEqual(float(cat_lp[0, arena.CATEGORY_INDEX["main_use_act"]].exp()), 0.0)
        self.assertAlmostEqual(float(probs[mask[0]].sum()), 1.0, places=5)
        # Unmasking main_use_act adds a 4th active category and reduces existing category probs strictly
        mask_all = torch.ones(1, 5, dtype=torch.bool)
        _, cat_lp_all, _, _ = model.policy_distribution(state, cands, ids, categories=cats, mask=mask_all)
        self.assertGreater(float(cat_lp_all[0, arena.CATEGORY_INDEX["main_use_act"]].exp()), 0.0)
        self.assertLess(float(cat_lp_all[0, arena.CATEGORY_INDEX["main_pass"]].exp()),
                        float(cat_lp[0, arena.CATEGORY_INDEX["main_pass"]].exp()))

    def test_10_rng_deterministic_replay_under_layered_v2(self):
        db, decks = gate.synthetic_inputs()
        model = _make_hier_model()
        job = gate.layered_v2_job(
            "R44-hier-replay", decks, ["fixture", "fixture"],
            seed=44101, seat=1, first=1, opponent_mode="heuristic", model=model, db=db,
        )
        rec = gate.collect_layered_v2(job, db, decks, model)
        self.assertTrue(rec["layered_v2"]["admitted"], rec["layered_v2"])
        ver = gate.verify_layered_v2(rec, job, model, db, decks, replay=True)
        self.assertLessEqual(ver["max_logp_err"], 1e-5)
        self.assertLessEqual(ver["max_prob_err"], 1e-5)

    def test_11_old_and_new_checkpoint_isolation(self):
        hier = _make_hier_model(vocab=("CARD/A", "CARD/B"))
        flat = arena.ArenaNet(card_vocab=("CARD/A", "CARD/B")).eval()
        with tempfile.TemporaryDirectory() as td:
            p_hier = Path(td) / "hier.pt"
            p_flat = Path(td) / "flat.pt"
            torch.save({
                "arena_version": arena.HIERARCHICAL_FORMAT_VERSION,
                "decision_protocol_version": arena.DECISION_PROTOCOL_VERSION,
                "action_encoding_version": arena.ACTION_ENCODING_VERSION,
                "feature_schema_version": arena.FEATURE_SCHEMA_V2,
                "policy_arch_version": arena.POLICY_ARCH_HIERARCHICAL_V1,
                "deck_signature": "sig-v4",
                "deck_pool": ["bd2"],
                "card_vocab": list(hier.card_vocab),
                "model": hier.state_dict(),
            }, p_hier)
            torch.save({
                "arena_version": arena.SEMANTIC_FORMAT_VERSION,
                "decision_protocol_version": arena.DECISION_PROTOCOL_VERSION,
                "action_encoding_version": arena.ACTION_ENCODING_VERSION,
                "deck_signature": "sig-v3",
                "deck_pool": ["bd2"],
                "card_vocab": list(flat.card_vocab),
                "model": flat.state_dict(),
            }, p_flat)
            loaded_h = arena.load_checkpoint(p_hier)
            rebuilt_h = arena.build_model_from_checkpoint(loaded_h).eval()
            self.assertEqual(gate.weights(rebuilt_h), gate.weights(hier))
            self.assertEqual(rebuilt_h.policy_arch_version, arena.POLICY_ARCH_HIERARCHICAL_V1)
            self.assertEqual(rebuilt_h.feature_schema_version, arena.FEATURE_SCHEMA_V2)

            loaded_f = arena.load_checkpoint(p_flat)
            rebuilt_f = arena.build_model_from_checkpoint(loaded_f).eval()
            self.assertEqual(gate.weights(rebuilt_f), gate.weights(flat))
            self.assertEqual(rebuilt_f.policy_arch_version, arena.POLICY_ARCH_FLAT_V1)
            self.assertEqual(rebuilt_f.feature_schema_version, arena.FEATURE_SCHEMA_V1)

            # Cross-loading flat weights into hierarchical model MUST fail
            with self.assertRaises(RuntimeError):
                hier.load_state_dict(loaded_f["model"])
            # Tampering v3 checkpoint to claim hierarchical_v1 MUST fail load_checkpoint
            bad_p = Path(td) / "bad.pt"
            bad_data = dict(loaded_f, policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1)
            torch.save(bad_data, bad_p)
            with self.assertRaises(ValueError):
                arena.load_checkpoint(bad_p)

    def test_12_13_state_encoding_counters_reset_and_reverse_move_recognition(self):
        c1 = cards_db.Card(id="C/1", name="One", cat="Character", level=0, cost=0, color="Red", power=1000, soul=1)
        c2 = cards_db.Card(id="C/2", name="Two", cat="Character", level=0, cost=0, color="Red", power=1000, soul=1)
        db = {"C/1": c1, "C/2": c2}
        gs = GameState(db, (["C/1"] * 10, ["C/2"] * 10), seed=5)
        p = gs.players[0]
        p.hand.cards.clear()
        p.deck.cards.clear()
        eng = Engine(gs, None, seed=5, stage_moves=True)
        u1 = CardInst(901, c1, p.idx)
        u2 = CardInst(902, c2, p.idx)
        gs.cards_by_uid[901] = u1
        gs.cards_by_uid[902] = u2
        gs.move(u1, p.stage["left"], face_up=True)
        gs.move(u2, p.stage["mid"], face_up=True)

        # Run main_phase step by step
        main = eng.main_phase(p)
        req0 = next(main)
        acts0 = arena.enumerate_actions(eng, req0)
        s0, cand0 = arena.observe(eng, req0, acts0, feature_schema_version=arena.FEATURE_SCHEMA_V2)
        self.assertEqual(len(s0), arena.STATE_DIM_V2)
        self.assertEqual(cand0.shape[1], arena.ACTION_DIM_V2)
        # Counters start at 0, no reverse move
        self.assertEqual(float(s0[-2]), 0.0)
        self.assertEqual(float(s0[-1]), 0.0)
        self.assertEqual(float(cand0[:, -1].sum()), 0.0)

        # 1) Single-card move: left (u1) -> right (empty)
        move_single = next(a for a in req0["acts"] if a["kind"] == "move" and a["slot"] == "left" and a["destination"] == "right")
        req1 = main.send(move_single)
        acts1 = arena.enumerate_actions(eng, req1)
        s1, cand1 = arena.observe(eng, req1, acts1, feature_schema_version=arena.FEATURE_SCHEMA_V2)
        self.assertAlmostEqual(float(s1[-2]), 1.0 / 60.0, places=6)
        self.assertAlmostEqual(float(s1[-1]), 1.0 / 10.0, places=6)
        rev_indices = [i for i, a in enumerate(acts1) if float(cand1[i, -1]) == 1.0]
        self.assertEqual(len(rev_indices), 1)
        rev_act = acts1[rev_indices[0]]
        self.assertEqual((rev_act.kind, rev_act.slot, rev_act.destination), ("move", "right", "left"))
        # Legal move is STILL in acts1 (never masked/removed!)
        self.assertIn({"kind": "move", "slot": "right", "destination": "left"}, req1["acts"])

        # 2) Two-card swap: right (u1) <-> mid (u2)
        swap_act = next(a for a in req1["acts"] if a["kind"] == "move" and a["slot"] == "right" and a["destination"] == "mid")
        req2 = main.send(swap_act)
        acts2 = arena.enumerate_actions(eng, req2)
        s2, cand2 = arena.observe(eng, req2, acts2, feature_schema_version=arena.FEATURE_SCHEMA_V2)
        self.assertAlmostEqual(float(s2[-2]), 2.0 / 60.0, places=6)
        self.assertAlmostEqual(float(s2[-1]), 2.0 / 10.0, places=6)
        # BOTH right->mid and mid->right reverse the two-card swap!
        rev_pairs = {(acts2[i].slot, acts2[i].destination) for i in range(len(acts2)) if float(cand2[i, -1]) == 1.0}
        self.assertEqual(rev_pairs, {("right", "mid"), ("mid", "right")})

        # Pass ends main_phase; next main_phase resets counters & last_main_move
        with self.assertRaises(StopIteration):
            main.send({"kind": "pass"})
        main_next = eng.main_phase(p)
        req_next = next(main_next)
        acts_next = arena.enumerate_actions(eng, req_next)
        s_next, cand_next = arena.observe(eng, req_next, acts_next, feature_schema_version=arena.FEATURE_SCHEMA_V2)
        self.assertEqual(float(s_next[-2]), 0.0)
        self.assertEqual(float(s_next[-1]), 0.0)
        self.assertEqual(float(cand_next[:, -1].sum()), 0.0)
        main_next.close()

    def test_14_six_decision_types_stage_conditioned_categories(self):
        # Verify stop/pass/skip categories are strictly distinct across decision types
        cat_main_pass = arena.action_category("main_action", arena.Action({"kind": "pass"}, skip=True, kind="pass"))
        cat_atk_stop = arena.action_category("attack_choice", arena.Action([], skip=True, kind="skip"))
        cat_clx_skip = arena.action_category("climax_play", arena.Action([], skip=True, kind="skip"))
        cat_clk_skip = arena.action_category("clock", arena.Action([], skip=True, kind="skip"))
        cat_yn_dec = arena.action_category("yesno", arena.Action(False, skip=True, kind="decline"))
        self.assertEqual(len({cat_main_pass, cat_atk_stop, cat_clx_skip, cat_clk_skip, cat_yn_dec}), 5)

        # Verify all 6 live decision types map cleanly
        self.assertEqual(arena.action_category("level", arena.Action([0], kind="level")), arena.CATEGORY_INDEX["level_select"])
        self.assertEqual(arena.action_category("attack_mode", arena.Action("frontal", kind="frontal")), arena.CATEGORY_INDEX["attack_front"])
        self.assertEqual(arena.action_category("attack_mode", arena.Action("side", kind="side")), arena.CATEGORY_INDEX["attack_side"])
        self.assertEqual(arena.action_category("attack_mode", arena.Action("direct", kind="direct")), arena.CATEGORY_INDEX["attack_direct"])
        self.assertEqual(arena.action_category("attack_choice", arena.Action([0], kind="attack_choice")), arena.CATEGORY_INDEX["attack_select"])
        self.assertEqual(arena.action_category("clock", arena.Action([0], kind="clock")), arena.CATEGORY_INDEX["clock_card"])
        self.assertEqual(arena.action_category("climax_play", arena.Action([0], kind="climax_play")), arena.CATEGORY_INDEX["climax_card"])

    def test_f3_play_event_failed_payment_does_not_increment_counter(self):
        ev = cards_db.Card(id="EV/1", name="ExpensiveEvent", cat="Event", level=0, cost=2, color="Red")
        db = {"EV/1": ev}
        gs = GameState(db, (["EV/1"] * 10, ["EV/1"] * 10), seed=9)
        p = gs.players[0]
        p.hand.cards.clear()
        p.stock.cards.clear()
        eng = Engine(gs, None, seed=9, stage_moves=True)
        card = CardInst(950, ev, p.idx)
        gs.cards_by_uid[950] = card
        gs.move(card, p.hand, face_up=True)
        # Stock is 0, event costs 2 -> play_event returns False, counter stays 0, card stays in hand
        gen = eng.play_event(p, card)
        with self.assertRaises(StopIteration) as cm:
            next(gen)
        self.assertFalse(cm.exception.value)
        self.assertEqual(eng.main_actions_this_turn, 0)
        self.assertIs(card.zone, p.hand)

    def test_f4_diagnostic_loss_rejects_hierarchical_model(self):
        hier = _make_hier_model()
        with self.assertRaisesRegex(ValueError, "flat_v1"):
            arena.diagnostic_loss(hier, [], False, 0.01)


if __name__ == "__main__":
    unittest.main()
