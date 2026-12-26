"""Unit tests for R163 universal CardDB quest & prompt-intent semantic features (schema v3)."""
import os
from pathlib import Path
import tempfile
import unittest
import torch

import arena as a
import cards
import quest_features as qf
import training_gate as g


class TestR163QuestFeatures(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("WS_GAME_ROOT"), "requires WS_GAME_ROOT")
    def setUp(self):
        self.root = Path(os.environ["WS_GAME_ROOT"])
        self.db = cards.CardDB(self.root / "Weiss Schwarz_Data/StreamingAssets/Cards")
        self.decks = a.load_decks(self.db, self.root, ["gay", "hyj", "airen_v2", "tuizi"])

    def test_universal_parser_detects_gay_name_quest_and_hyj_exp_8000(self):
        # gay: LocationContains Level 1 NameEquals "ブラツクオニキス" 帝 (zero hardcoded card IDs!)
        q_gay = qf.analyze_deck_quests(self.db, self.decks["gay"])
        self.assertGreaterEqual(len(q_gay.level_reqs), 1)
        self.assertTrue(any("ブラツクオニキス" in (r.name_equals or "") for r in q_gay.level_reqs))
        # At least one card in gay matches that requirement
        matching = [cid for cid in set(self.decks["gay"])
                    if any(q_gay.card_matches_req(self.db.get(cid), r) for r in q_gay.level_reqs)]
        self.assertTrue(len(matching) >= 1)

        # hyj: Compare Experience 8000 OrMore + GainLevel 8000 on CPK/WE53-37
        q_hyj = qf.analyze_deck_quests(self.db, self.decks["hyj"])
        self.assertEqual(q_hyj.max_exp_req, 8000)
        self.assertGreaterEqual(q_hyj.effective_level("CPK/WE53-37", 3), 8000)

        # tuizi: no level/experience quest -> clean zero
        q_tuizi = qf.analyze_deck_quests(self.db, self.decks["tuizi"])
        self.assertEqual(q_tuizi.level_reqs, ())
        self.assertEqual(q_tuizi.max_exp_req, 0)

    def test_static_deck_and_rest_front_without_hidden_zones(self):
        gs = g.ObservedState(self.db, [self.decks["hyj"], self.decks["gay"]], seed=174)
        gs.moves = []
        eng = g.StrictEngine(gs, 174, deck_reorder=True)
        p = gs.players[0]
        self.assertIsInstance(p.own_deck_ids, frozenset)
        self.assertEqual(p.own_deck_ids, set(self.decks["hyj"]))
        gs.phase = "Attack"
        card = p.deck.top
        gs.move(card, p.stage["mid"])
        card.pos = "Rest"
        p.zones["deck"] = p.zones["stock"] = object()
        state, rows = qf.extract_semantic_features(
            eng, {"p": 1, "t": "choose"}, [a.Action([0], target=card.uid)])
        self.assertEqual(state[4], 1.0)
        self.assertEqual(rows[0][3:5], [0.0, 1.0])
        frame = {"me": {"deck": self.decks["hyj"], "stock": self.decks["gay"]}}
        project = qf.extract_semantic_features_from_frame
        self.assertEqual(project(frame, [], self.db)[0][4], 0.0)
        self.assertEqual(project(frame, [], self.db, own_deck_ids=p.own_deck_ids)[0][4], 1.0)
        frame["me"]["wr_cards"] = self.decks["gay"]
        self.assertEqual(project(frame, [], self.db)[0][4], 1.0)

    def test_rest_and_move_to_backstage_distinguishes_standing_vs_rested_attacker(self):
        gs = g.ObservedState(self.db, [self.decks["gay"], self.decks["tuizi"]], seed=16301)
        gs.moves = []
        eng = g.StrictEngine(gs, 16301, deck_reorder=True)
        p0 = gs.players[0]
        gs.phase = "Attack"
        c_stand = p0.deck.top
        gs.move(c_stand, p0.stage["left"])
        c_stand.pos = "Stand"
        c_rest = p0.deck.top
        gs.move(c_rest, p0.stage["right"])
        c_rest.pos = "Rest"

        req = {"t": "choose", "p": 1, "amt": 1, "opt": 1, "meta": "选择1个角色横置并移动至后列",
               "uids": [c_stand.uid, c_rest.uid]}
        actions = [
            a.Action([0], a.encode.card_json(c_stand, 0), None, kind="choose", target=c_stand.uid),
            a.Action([1], a.encode.card_json(c_rest, 1), None, kind="choose", target=c_rest.uid),
            a.Action([], skip=True, kind="skip", amount=0),
        ]
        s_ext, c_ext = qf.extract_semantic_features(eng, req, actions)
        # state: intent_rest_back == 1.0
        self.assertEqual(s_ext[2], 1.0)
        self.assertEqual(s_ext[0], 0.0)
        # cand 0 (Stand front): is_stand_front=1.0, is_rest_front=0.0
        self.assertEqual(c_ext[0][3], 1.0)
        self.assertEqual(c_ext[0][4], 0.0)
        # cand 1 (Rest front): is_stand_front=0.0, is_rest_front=1.0
        self.assertEqual(c_ext[1][3], 0.0)
        self.assertEqual(c_ext[1][4], 1.0)
        # cand 2 (skip): is_skip=1.0
        self.assertEqual(c_ext[2][5], 1.0)

    def test_lossless_upgrade_to_schema_v3_zero_drift_and_roundtrip(self):
        ckpt_path = Path(r"D:\temp\ws-d11-native-9bfda18\r160\zero_teacher_zt2\r160_v3_ZT2.pt")
        if not ckpt_path.is_file():
            self.skipTest("R160_v3_ZT2 checkpoint not present")
        ck = a.load_checkpoint(ckpt_path)
        m2 = a.build_model_from_checkpoint(ck).eval()
        m3 = a.ArenaNetV3.upgrade_to_schema_v3(ck).eval()
        self.assertEqual(m3.feature_schema_version, a.FEATURE_SCHEMA_V3)
        self.assertEqual(m3.state_dim, a.STATE_DIM_V3)
        self.assertEqual(m3.action_dim, a.ACTION_DIM_V3)

        gs = g.ObservedState(self.db, [self.decks["gay"], self.decks["hyj"]], seed=16302)
        gs.moves = []
        eng = g.StrictEngine(gs, 16302, deck_reorder=True)
        p0 = gs.players[0]
        for _ in range(5):
            gs.move(p0.deck.top, p0.hand)
        req = {"t": "clock", "p": 1, "uids": [c.uid for c in p0.hand.cards]}
        acts = a.enumerate_actions(eng, req)
        s2, c2 = a.observe(eng, req, acts, action_encoding=2, feature_schema_version=a.FEATURE_SCHEMA_V2)
        s3, c3 = a.observe(eng, req, acts, action_encoding=2, feature_schema_version=a.FEATURE_SCHEMA_V3)
        ids = torch.tensor([m2.card_lookup.get((x.card or {}).get("id"), 0) for x in acts], dtype=torch.long)
        cats = torch.tensor([a.action_categories("clock", acts)], dtype=torch.long)
        mask = torch.ones((1, len(acts)), dtype=torch.bool)
        with torch.inference_mode():
            lp2, _, _, v2 = m2.policy_distribution(s2.unsqueeze(0), c2.unsqueeze(0), ids.unsqueeze(0), categories=cats, mask=mask)
            lp3, _, _, v3 = m3.policy_distribution(s3.unsqueeze(0), c3.unsqueeze(0), ids.unsqueeze(0), categories=cats, mask=mask)
        self.assertEqual(float((lp2 - lp3).abs().max().item()), 0.0)
        self.assertEqual(float((v2 - v3).abs().max().item()), 0.0)

        # Save and reload roundtrip
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "v3_s3.pt"
            ck3 = dict(ck)
            ck3["feature_schema_version"] = a.FEATURE_SCHEMA_V3
            ck3["model"] = m3.state_dict()
            torch.save(ck3, out_p)
            reloaded = a.build_model_from_checkpoint(a.load_checkpoint(out_p)).eval()
            self.assertEqual(reloaded.feature_schema_version, a.FEATURE_SCHEMA_V3)
            with torch.inference_mode():
                lp_r, _, _, v_r = reloaded.policy_distribution(s3.unsqueeze(0), c3.unsqueeze(0), ids.unsqueeze(0), categories=cats, mask=mask)
            self.assertEqual(float((lp3 - lp_r).abs().max().item()), 0.0)
            self.assertEqual(float((v3 - v_r).abs().max().item()), 0.0)

    def test_r165_native_frame_schema_v3_load_and_features(self):
        """R165: native_arena.load_policy + quest_features.extract_semantic_features_from_frame support schema v3."""
        az1_path = Path(r"D:\temp\ws-d11-native-9bfda18\r164\az1_lookahead\r164_v3_AZ1.pt")
        if not az1_path.is_file():
            self.skipTest("R164_v3_AZ1 checkpoint not present")
        import hashlib
        import native_arena as na
        az1_sha = hashlib.sha256(az1_path.read_bytes()).hexdigest()
        pol = na.load_policy(az1_path, sync_a2=True, v2_sha256=az1_sha)
        self.assertEqual(pol.feature_schema_version, a.FEATURE_SCHEMA_V3)
        # Verify frame semantic extractor detects RestAndMoveToBackstage standing vs rested
        frame = {
            "t": "choose", "phase": "Attack", "meta": "选择1个角色横置并移动至后列",
            "me": {
                "hand": [], "level": [], "clock": [], "wr": [], "memory": [],
                "stage": [
                    {"id": "CPK/WE53-54", "instance": 101, "pos": "Stand"},
                    {"id": "CPK/WE53-01", "instance": 102, "pos": "Rest"},
                ],
            },
        }
        acts = [
            a.Action(0, {"id": "CPK/WE53-54"}, None, False, kind="choose", target=101),
            a.Action(1, {"id": "CPK/WE53-01"}, None, False, kind="choose", target=102),
            a.Action(2, None, None, True, kind="skip"),
        ]
        s_ext, c_ext = qf.extract_semantic_features_from_frame(frame, acts, self.db)
        self.assertEqual(s_ext[2], 1.0)
        self.assertEqual(c_ext[0][3], 1.0)
        self.assertEqual(c_ext[1][4], 1.0)
        self.assertEqual(c_ext[2][5], 1.0)


if __name__ == "__main__":
    unittest.main()
