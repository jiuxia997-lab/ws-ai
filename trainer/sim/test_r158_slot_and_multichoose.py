"""Unit tests for R158 opt-in slot_place & sequential multi-target choose takeover."""
import os
from pathlib import Path
import unittest
import torch

import arena
import cards
import training_gate as g


class TestR158SlotAndMultiChoose(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("WS_GAME_ROOT"), "requires WS_GAME_ROOT")
    def test_choose_multi_and_slot_place_takeover_and_backward_compat(self):
        root = Path(os.environ["WS_GAME_ROOT"])
        db = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
        decks = arena.load_decks(db, root, ["tuizi", "gay"])
        gs = g.ObservedState(db, [decks["tuizi"], decks["gay"]], seed=158001)
        gs.moves = []
        eng = g.StrictEngine(gs, 158001, deck_reorder=True)
        model = arena.ArenaNetV3(
            card_vocab=sorted({c for dk in decks.values() for c in dk}),
            action_encoding=2,
            feature_schema_version=2,
            policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
            independent_critic_encoder=True,
            yesno_mode="learned_v1",
        ).eval()

        # Populate player 1 hand with 5 cards so uid_map has valid cards
        p = gs.players[0]
        for _ in range(5):
            gs.move(p.deck.top, p.hand)
        uids = [c.uid for c in p.hand.cards]

        # 1. Multi-target choose (amt=2, opt=False): default SCOPE falls back to heuristic
        base_scope = {"level", "clock", "main_action", "climax_play", "attack_choice", "attack_mode", "yesno", "choose"}
        req_multi = {"t": "choose", "p": 1, "amt": 2, "opt": 0, "meta": "Discard 2",
                     "cards": [arena.encode.card_json(c, i) for i, c in enumerate(p.hand.cards)], "uids": uids}
        drv_base = arena.ArenaDriver(eng, model, torch.Generator().manual_seed(1), model_decisions=base_scope)
        ans_base = drv_base.answer(req_multi)
        self.assertIsInstance(ans_base, list)
        self.assertEqual(drv_base.decision_sources[("choose", "fallback")], 1)
        self.assertEqual(drv_base.decision_sources[("choose", "model")], 0)

        # 2. Opt-in "choose_multi" selects 2 distinct valid indices via ArenaNetV3
        multi_scope = set(base_scope) | {"choose_multi", "slot_place"}
        drv_multi = arena.ArenaDriver(eng, model, torch.Generator().manual_seed(2), greedy=True, model_decisions=multi_scope)
        ans_multi = drv_multi.answer(req_multi)
        self.assertEqual(len(ans_multi), 2)
        self.assertEqual(len(set(ans_multi)), 2)
        self.assertTrue(all(0 <= i < len(uids) for i in ans_multi))
        self.assertEqual(drv_multi.decision_sources[("choose", "model")], 1)

        # 3. Optional multi-target choose (amt=2, opt=1) returns 0..2 distinct valid indices
        req_opt = {"t": "choose", "p": 1, "amt": 2, "opt": 1, "meta": "Search up to 2", "uids": uids}
        ans_opt = drv_multi.answer(req_opt)
        self.assertLessEqual(len(ans_opt), 2)
        self.assertEqual(len(set(ans_opt)), len(ans_opt))

        # 4. slot_place with eng.slot_enabled=True uses ArenaNetV3
        eng.slot_enabled = True
        req_slot = {"t": "slot_place", "p": 1, "uid": uids[0], "slots": ["left", "mid", "right"],
                    "empty_slots": ["left", "mid", "right"]}
        ans_slot = drv_multi.answer(req_slot)
        self.assertIn(ans_slot, ["left", "mid", "right"])
        self.assertEqual(drv_multi.decision_sources[("slot_place", "model")], 1)


if __name__ == "__main__":
    unittest.main()
