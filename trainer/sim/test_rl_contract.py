"""R44 Phase 6 unit tests for PPO-Clip + GAE data contract, multi-seat intervals, and batch gate."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).parent))

import arena
import rl_contract as rlc
import training_gate as gate


class RLContractTests(unittest.TestCase):
    def _collect_hier_episode(self, ep_id: str, seed: int, seat: int = 1):
        db, decks = gate.synthetic_inputs()
        torch.manual_seed(44200)
        model = arena.ArenaNet(
            card_vocab=("SYNTHETIC/UNPLAYABLE",),
            action_encoding=arena.ACTION_ENCODING_VERSION,
            feature_schema_version=arena.FEATURE_SCHEMA_V2,
            policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
        ).eval()
        job = gate.layered_v2_job(
            ep_id, decks, ["fixture", "fixture"],
            seed=seed, seat=seat, first=1, opponent_mode="heuristic", model=model, db=db,
        )
        rec = gate.collect_layered_v2(job, db, decks, model)
        self.assertTrue(rec["layered_v2"]["admitted"], rec["layered_v2"])
        return rec, model

    def test_build_learner_trajectory_13_fields_and_multi_seat_intervals(self):
        rec, _ = self._collect_hier_episode("R44-rlc-1", seed=44201, seat=1)
        traj = rlc.build_learner_trajectory(rec, gamma=0.99, lam=0.95)
        self.assertGreater(len(traj.transitions), 0)
        # Verify all 13 mandatory row fields + 9 metadata fields on every transition
        for idx, tr in enumerate(traj.transitions):
            d = tr.to_dict(traj.meta)
            for k in rlc.REQUIRED_ROW_FIELDS:
                self.assertIn(k, d)
            for k in rlc.REQUIRED_META_FIELDS:
                self.assertIn(k, d)
            self.assertEqual(tr.step_index, idx)
            # Multi-seat/aux-teacher interval: next_state must match next learner decision state!
            if idx + 1 < len(traj.transitions):
                self.assertEqual(tr.next_state, traj.transitions[idx + 1].state)
                self.assertFalse(tr.terminated)
                self.assertEqual(tr.reward, 0.0)
            else:
                self.assertIsNone(tr.next_state)
                self.assertTrue(tr.terminated)
                self.assertEqual(tr.reward, float(traj.meta.game_result))
        # Confirm intermediate opponent/aux_teacher rows were spanned by interval_steps > 1
        self.assertTrue(any(tr.interval_steps > 1 for tr in traj.transitions))

    def test_gae_math_and_truncation_rejection(self):
        # Exact hand-checked GAE for 3-step sparse terminal reward +1
        rewards = [0.0, 0.0, 1.0]
        values = [0.2, 0.4, 0.5]
        term = [False, False, True]
        trunc = [False, False, False]
        gamma, lam = 0.99, 0.95
        adv, ret = rlc.compute_gae(rewards, values, term, trunc, gamma=gamma, lam=lam)
        d2 = 1.0 - 0.5
        a2 = d2
        d1 = 0.0 + gamma * 0.5 - 0.4
        a1 = d1 + gamma * lam * a2
        d0 = 0.0 + gamma * 0.4 - 0.2
        a0 = d0 + gamma * lam * a1
        self.assertAlmostEqual(adv[2], a2, places=6)
        self.assertAlmostEqual(adv[1], a1, places=6)
        self.assertAlmostEqual(adv[0], a0, places=6)
        self.assertAlmostEqual(ret[0], a0 + values[0], places=6)

        # Truncated trajectory MUST be rejected
        with self.assertRaisesRegex(ValueError, "truncated"):
            rlc.compute_gae(rewards, values, [False, False, False], [False, False, True])

    def test_ppo_clip_loss_math_no_weight_update(self):
        old_lp = torch.tensor([-1.0, -1.2, -0.8])
        new_lp = torch.tensor([-0.5, -1.5, -0.8])  # ratios: exp(0.5)=1.6487 (clipped!), exp(-0.3)=0.7408 (clipped!), 1.0
        adv = torch.tensor([1.0, -1.0, 0.5])
        vals = torch.tensor([0.2, -0.3, 0.4])
        rets = torch.tensor([1.0, -1.0, 1.0])
        out = rlc.ppo_clip_loss(new_lp, old_lp, adv, vals, rets, clip_eps=0.2)
        self.assertTrue(torch.isfinite(out["total_loss"]).item())
        self.assertAlmostEqual(float(out["clip_fraction"]), 2.0 / 3.0, places=5)
        # First two samples are clipped at 1.2 * 1.0 and 0.8 * (-1.0) -> min(1.6487, 1.2)=1.2, min(-0.7408, -0.8)=-0.8
        expected_policy_loss = -(1.2 + (-0.8) + 0.5) / 3.0
        self.assertAlmostEqual(float(out["policy_loss"]), expected_policy_loss, places=5)

    def test_ppo_batch_admission_gate_min_episodes_and_diagnostics(self):
        rec, _ = self._collect_hier_episode("R44-rlc-batch-0", seed=44210, seat=1)
        traj = rlc.build_learner_trajectory(rec)
        # Fewer than 64 episodes MUST fail default min_episodes=64 gate
        with self.assertRaisesRegex(ValueError, "insufficient complete episodes"):
            rlc.validate_ppo_batch([traj])
        # Build 64 distinct episode trajectories (varying episode_id & seed) to verify full batch diagnostics
        batch = []
        for i in range(64):
            meta = rlc.RLEpisodeMeta(
                episode_id=f"R44-ep-{i}",
                seat=traj.meta.seat,
                model_sha256=traj.meta.model_sha256,
                policy_arch_version=traj.meta.policy_arch_version,
                feature_schema_version=traj.meta.feature_schema_version,
                seed=44300 + i,
                opponent_id=traj.meta.opponent_id,
                game_result=1 if i % 2 == 0 else -1,
            )
            batch.append(rlc.RLTrajectory(meta=meta, transitions=traj.transitions, gamma=traj.gamma, lam=traj.lam))
        summary = rlc.validate_ppo_batch(batch, min_episodes=64, expected_policy_version=traj.transitions[0].policy_version)
        self.assertTrue(summary["admitted_for_ppo_contract"])
        self.assertEqual(summary["episode_count"], 64)
        self.assertEqual(summary["unique_seeds"], 64)
        self.assertEqual(summary["win_loss_distribution"], {"win": 32, "loss": 32})
        self.assertAlmostEqual(summary["episode_clustered_ess"], 64.0, places=2)

    def test_validate_ppo_batch_env_step_discount_mode(self):
        rec, _ = self._collect_hier_episode("R45-f1-env-disc", seed=44215, seat=1)
        traj_env = rlc.build_learner_trajectory(rec, gamma=0.99, lam=0.95, use_env_step_discount=True)
        self.assertTrue(traj_env.use_env_step_discount)
        summary = rlc.validate_ppo_batch([traj_env], min_episodes=1)
        self.assertTrue(summary["admitted_for_ppo_contract"])
        # Default mode (use_env_step_discount=False) still matches
        traj_dec = rlc.build_learner_trajectory(rec, gamma=0.99, lam=0.95, use_env_step_discount=False)
        self.assertFalse(traj_dec.use_env_step_discount)
        summary_dec = rlc.validate_ppo_batch([traj_dec], min_episodes=1)
        self.assertTrue(summary_dec["admitted_for_ppo_contract"])
        # Verify GAE differs when interval_steps > 1 exists
        if any(t.interval_steps > 1 for t in traj_env.transitions):
            self.assertNotAlmostEqual(traj_env.transitions[0].advantage, traj_dec.transitions[0].advantage, places=6)


if __name__ == "__main__":
    unittest.main()
