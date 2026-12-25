"""Unit tests for R157 model-controlled mulligan and universal level CF pipeline."""
import os
from pathlib import Path
import unittest
import torch

import arena
import cards
import training_gate as g


class TestR157MulliganAndLevel(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("WS_GAME_ROOT"), "requires WS_GAME_ROOT")
    def test_mulligan_model_control_opt_in_and_backward_compat(self):
        root = Path(os.environ["WS_GAME_ROOT"])
        db = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
        decks = arena.load_decks(db, root, ["tuizi", "gay"])
        gs = g.ObservedState(db, [decks["tuizi"], decks["gay"]], seed=157001)
        gs.moves = []
        eng = g.StrictEngine(gs, 157001, deck_reorder=True)
        model = arena.ArenaNetV3(
            card_vocab=sorted({c for dk in decks.values() for c in dk}),
            action_encoding=2,
            feature_schema_version=2,
            policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
            independent_critic_encoder=True,
            yesno_mode="learned_v1",
        ).eval()

        # 1. Default SCOPE without "mulligan" still delegates mulligan to heuristic (100% backward compat)
        base_scope = {"level", "clock", "main_action", "climax_play", "attack_choice", "attack_mode", "yesno", "choose"}
        drv_base = arena.ArenaDriver(eng, model, torch.Generator().manual_seed(1), model_decisions=base_scope)
        game = eng.play_game(first_player=0)
        req = next(game)
        self.assertEqual(req["t"], "mulligan")
        ans_base = drv_base.answer(req)
        self.assertIsInstance(ans_base, list)
        self.assertEqual(drv_base.decision_sources[("mulligan", "fallback")], 1)
        self.assertEqual(drv_base.decision_sources[("mulligan", "model")], 0)

        # 2. Opt-in SCOPE with "mulligan" executes via ArenaNetV3 (0 fallback) and returns valid sorted distinct indices
        mull_scope = set(base_scope) | {"mulligan"}
        drv_mull = arena.ArenaDriver(eng, model, torch.Generator().manual_seed(2), greedy=True, model_decisions=mull_scope)
        ans_mull = drv_mull.answer(req)
        self.assertIsInstance(ans_mull, list)
        self.assertEqual(ans_mull, sorted(set(ans_mull)))
        self.assertTrue(all(0 <= i < len(req["uids"]) for i in ans_mull))
        self.assertEqual(drv_mull.decision_sources[("mulligan", "model")], 1)
        self.assertEqual(drv_mull.decision_sources[("mulligan", "fallback")], 0)


if __name__ == "__main__":
    unittest.main()
