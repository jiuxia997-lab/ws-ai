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

    def test_p2_a_act_four_class_semantics(self):
        # 1. Direct state change
        rows_direct = [
            {"index": 0, "mask": [True], "answer": {"kind": "use_act"}, "receipt": True, "before": "h1", "after": "h2"},
        ]
        self.assertEqual(r47c.classify_focus_execution(rows_direct, 0), "direct_state_change")

        # 2. Nested yesno/choose followup -> pending_followup (NOT execution_error!)
        for follow_t in ("yesno", "choose"):
            rows_follow = [
                {"index": 0, "mask": [True], "answer": {"kind": "use_act"}, "receipt": True, "before": "h1", "after": "h1"},
                {"t": follow_t, "source": "aux_teacher", "before": "h1", "after": "h2"},
            ]
            self.assertEqual(r47c.classify_focus_execution(rows_follow, 0), "pending_followup")

        # 3. Legal no-op (no valid targets, valid receipt, returns to main_action) -> legal_noop
        rows_noop = [
            {"index": 0, "mask": [True], "answer": {"kind": "use_act"}, "receipt": True, "before": "h1", "after": "h1"},
            {"t": "main_action", "source": "model", "before": "h1", "after": "h2"},
        ]
        self.assertEqual(r47c.classify_focus_execution(rows_noop, 0), "legal_noop")

        # 4. True execution error (receipt=False, missing answer, or masked-out action) -> execution_error
        rows_err1 = [{"index": 0, "mask": [True], "answer": {"kind": "use_act"}, "receipt": False, "before": "h1", "after": "h1"}]
        rows_err2 = [{"index": 0, "mask": [True], "answer": None, "receipt": True, "before": "h1", "after": "h1"}]
        rows_err3 = [{"index": 0, "mask": [False], "answer": {"kind": "use_act"}, "receipt": True, "before": "h1", "after": "h2"}]
        self.assertEqual(r47c.classify_focus_execution(rows_err1, 0), "execution_error")
        self.assertEqual(r47c.classify_focus_execution(rows_err2, 0), "execution_error")
        self.assertEqual(r47c.classify_focus_execution(rows_err3, 0), "execution_error")

    def test_r47b_independent_mc_return_ignores_old_gae_and_critic_values(self):
        import ppo_trainer as ppo
        import rl_contract as rlc

        meta = rlc.RLEpisodeMeta(
            episode_id="EP_MC_TEST", seat=1, model_sha256="a" * 16,
            policy_arch_version="hierarchical_v1", feature_schema_version=2,
            seed=1, opponent_id="selfplay:test", game_result=1, category_mix_eps=0.1,
        )
        # Deliberately plant garbage old value/return_value/advantage to prove MC return ignores them
        trs = []
        for step in range(3):
            trs.append(rlc.RLTransition(
                state=(0.0,) * 10, action=0, action_mask=(True,),
                behavior_log_prob=-0.1, value=-999.0, reward=0.0 if step < 2 else 1.0,
                next_state=(0.0,) * 10 if step < 2 else None,
                terminated=(step == 2), truncated=False,
                return_value=-888.0, advantage=-777.0,
                policy_version="hierarchical_v1:eps=0.1000:aaaaaaaaaaaaaaaa",
                decision_type="main_action", step_index=step, raw_seq=step * 2, interval_steps=2,
                candidates=((0.0,) * 4,), card_ids=(0,), categories=(0,),
                episode_id="EP_MC_TEST", seat=1, feature_schema_version=2,
                policy_arch_version="hierarchical_v1", category_mix_eps=0.1,
            ))
        traj = rlc.RLTrajectory(meta=meta, transitions=tuple(trs), gamma=0.99, lam=0.95, use_env_step_discount=False)
        mc = ppo.compute_mc_returns([traj], gamma=0.99)
        self.assertEqual(len(mc), 3)
        self.assertAlmostEqual(mc[0], 0.99 ** 2, places=9)
        self.assertAlmostEqual(mc[1], 0.99 ** 1, places=9)
        self.assertAlmostEqual(mc[2], 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
