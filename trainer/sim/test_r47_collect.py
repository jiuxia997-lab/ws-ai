"""Dedicated unit tests for R47-A collector fixes (P2-1, P2-2, P2-3) and 128-game stratified schedule."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
SIM_DIR = REPO_ROOT / "trainer" / "sim"
for _p in (str(SIM_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import r47_pilot_collect as r47c  # noqa: E402


class R47CollectorTests(unittest.TestCase):
    def test_p2_1_verify_episode_replay_explicit_status_no_default_true(self):
        admitted_rec = {"layered_v2": {"admitted": True}}
        rejected_rec = {"layered_v2": {"admitted": False}}

        # 1. Valid verifier dict with max_logp_err and max_prob_err -> explicit passed
        ok_out = r47c.verify_episode_replay(
            admitted_rec, {}, None, None, None,
            verifier_fn=lambda *a, **kw: {"max_logp_err": 1e-7, "max_prob_err": 2e-7},
        )
        self.assertTrue(ok_out["replay_success"])
        self.assertEqual(ok_out["replay_status"], "passed")
        self.assertAlmostEqual(ok_out["max_logp_err"], 1e-7)
        self.assertAlmostEqual(ok_out["max_prob_err"], 2e-7)
        self.assertIsNone(ok_out["replay_error"])

        # 2. Missing required fields in verifier dict MUST NOT default to True!
        bad_dict_out = r47c.verify_episode_replay(
            admitted_rec, {}, None, None, None,
            verifier_fn=lambda *a, **kw: {"max_logp_err": 1e-7},
        )
        self.assertFalse(bad_dict_out["replay_success"])
        self.assertEqual(bad_dict_out["replay_status"], "failed")
        self.assertIn("incomplete", bad_dict_out["replay_error"])

        # 3. Verifier raising ValueError -> failed with explicit error
        def _boom(*a, **kw):
            raise ValueError("L0 state chain mismatch")

        err_out = r47c.verify_episode_replay(admitted_rec, {}, None, None, None, verifier_fn=_boom)
        self.assertFalse(err_out["replay_success"])
        self.assertEqual(err_out["replay_status"], "failed")
        self.assertIn("L0 state chain mismatch", err_out["replay_error"])

        # 4. Rejected episode -> skipped_rejected
        rej_out = r47c.verify_episode_replay(rejected_rec, {}, None, None, None)
        self.assertFalse(rej_out["replay_success"])
        self.assertEqual(rej_out["replay_status"], "skipped_rejected")

    def test_p2_2_resolve_paths_cli_and_env_portability(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Missing WS_GAME_ROOT and --game-root must raise ValueError
            with self.assertRaises(ValueError):
                r47c.resolve_paths(game_root=None, checkpoint=td_p / "m.pt", out_dir=td_p / "o", env={})

            # WS_GAME_ROOT env var resolution works cleanly
            g, c, o = r47c.resolve_paths(
                game_root=None,
                checkpoint=td_p / "m.pt",
                out_dir=td_p / "o",
                env={"WS_GAME_ROOT": str(td_p / "client")},
            )
            self.assertEqual(g, (td_p / "client").resolve())
            self.assertEqual(c, (td_p / "m.pt").resolve())
            self.assertEqual(o, (td_p / "o").resolve())

            # Explicit CLI --game-root overrides env var
            g2, _, _ = r47c.resolve_paths(
                game_root=td_p / "override_client",
                checkpoint=td_p / "m.pt",
                out_dir=td_p / "o",
                env={"WS_GAME_ROOT": str(td_p / "client")},
            )
            self.assertEqual(g2, (td_p / "override_client").resolve())

    def test_p2_3_and_r47a_128_stratified_schedule_invariants(self):
        sched = r47c.build_r47a_128_schedule(base_seed=471001)
        self.assertEqual(len(sched), 128)
        # Unique episode IDs and seeds
        self.assertEqual(len({s["episode"] for s in sched}), 128)
        self.assertEqual(len({s["seed"] for s in sched}), 128)

        # Balanced 64 selfplay + 64 heuristic, 96 train + 32 validation
        self.assertEqual(sum(1 for s in sched if s["opponent_mode"] == "selfplay"), 64)
        self.assertEqual(sum(1 for s in sched if s["opponent_mode"] == "heuristic"), 64)
        train_eps = {s["episode"] for s in sched if s["split"] == "train"}
        val_eps = {s["episode"] for s in sched if s["split"] == "validation"}
        self.assertEqual(len(train_eps), 96)
        self.assertEqual(len(val_eps), 32)
        self.assertEqual(len(train_eps & val_eps), 0)

        # Every cell has exactly 12 train + 4 validation and valid seat/opponent_seat pairs
        for cell_id in range(1, 9):
            cell_rows = [s for s in sched if s["cell_id"] == cell_id]
            self.assertEqual(len(cell_rows), 16)
            self.assertEqual(sum(1 for s in cell_rows if s["split"] == "train"), 12)
            self.assertEqual(sum(1 for s in cell_rows if s["split"] == "validation"), 4)
            for s in cell_rows:
                self.assertEqual(s["seat"] + s["opponent_seat"], 3)
                self.assertIn(s["first"], (1, 2))


if __name__ == "__main__":
    unittest.main()
