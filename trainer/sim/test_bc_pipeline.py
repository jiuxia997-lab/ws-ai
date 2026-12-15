"""Unit tests for R45 BC pipeline (demonstration_rows isolation, loss, evaluator)."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).parent))

import arena
import bc_pipeline as bcp
import cards as cards_db
import training_gate as gate


class BCPipelineTests(unittest.TestCase):
    def test_collect_bc_episode_and_loss_on_real_decks(self):
        game_root = Path(os.environ.get("WS_GAME_ROOT", r"D:\temp\ws-d11-native-9bfda18\client"))
        cards_dir = game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards"
        if not cards_dir.exists():
            self.skipTest("CH-0.7 cards directory not present")
        db = cards_db.CardDB(cards_dir)
        decks = arena.load_decks(db, game_root, ["bd2", "xingta"])
        vocab = sorted({cid for d in decks.values() for cid in d})
        torch.manual_seed(45001)
        model = arena.ArenaNet(
            card_vocab=vocab,
            action_encoding=arena.ACTION_ENCODING_VERSION,
            feature_schema_version=arena.FEATURE_SCHEMA_V2,
            policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
        ).eval()
        ep = bcp.collect_bc_episode(
            "R45-unit-ep1", db, decks, ["bd2", "xingta"],
            seed=450001, first=1, card_lookup=model.card_lookup,
        )
        self.assertTrue(ep["admitted"], ep)
        self.assertGreater(ep["demo_count"], 10)
        self.assertEqual(ep["l1_failures"], {})
        self.assertEqual(ep["adj_loops"], 0)
        # Verify demonstration_rows schema & isolation
        required = {
            "episode_id", "seed", "seat", "step_index", "state", "action", "action_mask",
            "candidates", "decision_type", "teacher_version", "feature_schema_version",
            "policy_arch_version", "game_result", "source",
        }
        for row in ep["demonstration_rows"]:
            self.assertTrue(required.issubset(row.keys()))
            self.assertEqual(row["source"], "bc_teacher")
            self.assertIn(row["decision_type"], arena.LIVE_DECISIONS)
            self.assertTrue(row["action_mask"][row["action"]])

        # Verify loss & evaluation (no weight update!)
        w_before = gate.weights(model)
        batch = bcp.collate_bc_batch(ep["demonstration_rows"][:16])
        out = bcp.hierarchical_bc_loss(model, batch, ent_coef=0.05)
        self.assertTrue(torch.isfinite(out["loss"]).item())
        ev = bcp.evaluate_bc_dataset(model, ep["demonstration_rows"])
        self.assertEqual(ev["count"], ep["demo_count"])
        self.assertEqual(ev["legal_action_rate"], 1.0)
        self.assertEqual(gate.weights(model), w_before)


if __name__ == "__main__":
    unittest.main()
