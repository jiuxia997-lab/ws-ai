"""Dedicated R47-C-Prep test suite covering P1-1, P1-2, P1-3, dual optimizers/schedulers,
auto-stop gates, pre-update atomic snapshot, full rollback, and formal checkpoint protection.

All optimizer/rollback tests run strictly on isolated synthetic in-memory ArenaNet models.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SIM_DIR = REPO_ROOT / "trainer" / "sim"
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(SIM_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import arena  # noqa: E402
import ppo_trainer as ppo  # noqa: E402
import r47_b3_release_critic as rel  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402


def _make_synthetic_indep_model(seed: int = 47401) -> arena.ArenaNet:
    torch.manual_seed(seed)
    return arena.ArenaNet(
        card_vocab=("CARD/001", "CARD/002", "CARD/003", "CARD/004"),
        action_encoding=arena.ACTION_ENCODING_VERSION,
        feature_schema_version=arena.FEATURE_SCHEMA_V2,
        policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
        independent_critic_encoder=True,
    ).eval()


def _make_synthetic_trajs(
    model: arena.ArenaNet,
    *,
    n_episodes: int = 4,
    steps_per_ep: int = 6,
    category_mix_eps: float = 0.10,
    seed: int = 47402,
) -> list[rlc.RLTrajectory]:
    rng = random.Random(seed)
    w_sha = gate.weights(model)
    pver = rlc.policy_version_tag(model.policy_arch_version, w_sha, category_mix_eps)
    trajs = []
    for ep_i in range(n_episodes):
        gr = 1 if (ep_i % 2 == 0) else -1
        meta = rlc.RLEpisodeMeta(
            episode_id=f"SYN-{ep_i:03d}",
            seat=1 if (ep_i % 2 == 0) else 2,
            model_sha256=w_sha,
            policy_arch_version=model.policy_arch_version,
            feature_schema_version=model.feature_schema_version,
            seed=474000 + ep_i,
            opponent_id="selfplay:syn",
            game_result=gr,
            category_mix_eps=category_mix_eps,
        )
        states = [tuple(rng.uniform(-1.0, 1.0) for _ in range(model.state_dim)) for _ in range(steps_per_ep)]
        cands_list = [
            tuple(tuple(rng.uniform(-1.0, 1.0) for _ in range(model.action_dim)) for _ in range(4))
            for _ in range(steps_per_ep)
        ]
        cids_list = [(0, 1, 2, 3) for _ in range(steps_per_ep)]
        cats_list = [(0, 1, 2, 3) for _ in range(steps_per_ep)]
        masks_list = [(True, True, True, False) for _ in range(steps_per_ep)]
        actions = [rng.choice([0, 1, 2]) for _ in range(steps_per_ep)]

        lps, vals = [], []
        with torch.inference_mode():
            for t in range(steps_per_ep):
                s = torch.tensor([states[t]], dtype=torch.float32)
                c = torch.tensor([cands_list[t]], dtype=torch.float32)
                ci = torch.tensor([cids_list[t]], dtype=torch.long)
                ca = torch.tensor([cats_list[t]], dtype=torch.long)
                mk = torch.tensor([masks_list[t]], dtype=torch.bool)
                lp_all, _, _, v = model.policy_distribution(
                    s, c, ci, categories=ca, mask=mk, category_mix_eps=category_mix_eps,
                )
                lps.append(float(lp_all[0, actions[t]].item()))
                vals.append(float(v[0].item()))

        rewards = [0.0] * (steps_per_ep - 1) + [float(gr)]
        term = [False] * (steps_per_ep - 1) + [True]
        trunc = [False] * steps_per_ep
        advs, rets = rlc.compute_gae(rewards, vals, term, trunc, gamma=0.99, lam=0.95)
        trs = []
        for t in range(steps_per_ep):
            trs.append(rlc.RLTransition(
                state=states[t],
                action=actions[t],
                action_mask=masks_list[t],
                behavior_log_prob=lps[t],
                value=vals[t],
                reward=rewards[t],
                next_state=states[t + 1] if t + 1 < steps_per_ep else None,
                terminated=term[t],
                truncated=False,
                return_value=rets[t],
                advantage=advs[t],
                policy_version=pver,
                decision_type="main_action",
                step_index=t,
                raw_seq=t * 2,
                interval_steps=2,
                candidates=cands_list[t],
                card_ids=cids_list[t],
                categories=cats_list[t],
                episode_id=meta.episode_id,
                seat=meta.seat,
                feature_schema_version=meta.feature_schema_version,
                policy_arch_version=meta.policy_arch_version,
                category_mix_eps=category_mix_eps,
            ))
        trajs.append(rlc.RLTrajectory(meta=meta, transitions=tuple(trs), gamma=0.99, lam=0.95, use_env_step_discount=False))
    return trajs


def _valid_formal_meta(deck_pool=("bd2", "xingta"), opp_pool=("selfplay", "heuristic")) -> dict:
    return {
        "model_version": "r47-c-test-v1",
        "architecture_version": arena.POLICY_ARCH_HIERARCHICAL_V1,
        "actor_checkpoint_sha256": "a" * 64,
        "critic_checkpoint_sha256": "b" * 64,
        "independent_critic_encoder": True,
        "model_role": "actor_critic_ppo",
        "policy_version": "hierarchical_v1:eps=0.1000:deadbeef00000000",
        "actor_parameter_fingerprint": "c" * 64,
        "behavior_policy_type": "hierarchical_category_uniform_mixture",
        "category_mix_eps": 0.10,
        "policy_config": {"clip_eps": 0.15, "ent_coef": 0.01},
        "rollout_manifest_sha256": "d" * 64,
        "episode_count": 512,
        "transition_count": 27000,
        "deck_pool": list(deck_pool),
        "opponent_pool": list(opp_pool),
        "training_data_split": "r47-c-fresh-512",
        "rollout_source": "R47-C-Prep/manifest.json",
        "parent_checkpoint_sha256": "e" * 64,
        "parent_git_sha": "581a43a851a0a3ab7ef7f838d0a0b998e4ffb9aa",
        "training_git_sha": "581a43a851a0a3ab7ef7f838d0a0b998e4ffb9aa",
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "optimizer_configuration": {"actor_lr": 5e-5, "critic_lr": 1e-4},
        "scheduler_configuration": {"type": "StepLR", "step_size": 1, "gamma": 0.99},
        "update_index": 1,
    }


class R47CPrepTests(unittest.TestCase):
    def test_01_dual_optimizer_parameter_isolation(self):
        model = _make_synthetic_indep_model()
        act_opt, cri_opt = ppo.build_dual_optimizers(model, actor_lr=5e-5, critic_lr=1e-4)
        info = ppo.validate_dual_optimizers(model, act_opt, cri_opt)
        self.assertEqual(info["actor_param_count"] + info["critic_param_count"], info["total_param_count"])

        # Overlap rejected
        bad_cri = torch.optim.Adam(list(model.parameters()), lr=1e-4)
        with self.assertRaisesRegex(ppo.PPOUpdateGateError, "share parameters"):
            ppo.validate_dual_optimizers(model, act_opt, bad_cri)

        # Swapped optimizers rejected
        with self.assertRaisesRegex(ppo.PPOUpdateGateError, "non-Actor"):
            ppo.validate_dual_optimizers(model, cri_opt, act_opt)

    def test_02_dual_scheduler_and_optimizer_full_rollback(self):
        model = _make_synthetic_indep_model()
        trajs = _make_synthetic_trajs(model, n_episodes=4, steps_per_ep=6)
        act_opt, cri_opt = ppo.build_dual_optimizers(model, actor_lr=5e-5, critic_lr=1e-4)
        act_sched = torch.optim.lr_scheduler.StepLR(act_opt, step_size=1, gamma=0.9)
        cri_sched = torch.optim.lr_scheduler.StepLR(cri_opt, step_size=1, gamma=0.8)

        sd_before = deepcopy(model.state_dict())
        ao_before = deepcopy(act_opt.state_dict())
        co_before = deepcopy(cri_opt.state_dict())
        as_before = deepcopy(act_sched.state_dict())
        cs_before = deepcopy(cri_sched.state_dict())

        updater = ppo.PPOUpdater(
            model,
            ppo.PPOConfig(min_episodes=4, ppo_epochs=2, batch_size=12, actor_max_grad_norm=0.5, critic_max_grad_norm=0.5),
        )
        with self.assertRaises(ppo.PPOUpdateGateError):
            updater.update(
                trajs,
                actor_optimizer=act_opt,
                critic_optimizer=cri_opt,
                actor_scheduler=act_sched,
                critic_scheduler=cri_sched,
                _inject_nan_after_step=1,
            )

        for k, v in sd_before.items():
            self.assertTrue(torch.equal(model.state_dict()[k], v))
        self.assertEqual(act_sched.state_dict(), as_before)
        self.assertEqual(cri_sched.state_dict(), cs_before)
        self.assertEqual(len(act_opt.state_dict()["state"]), len(ao_before["state"]))
        self.assertEqual(len(cri_opt.state_dict()["state"]), len(co_before["state"]))
        self.assertEqual(updater.total_updates_executed, 0)

    def test_03_independent_dual_grad_clipping_and_monitoring(self):
        model = _make_synthetic_indep_model()
        trajs = _make_synthetic_trajs(model, n_episodes=4, steps_per_ep=6)
        act_opt, cri_opt = ppo.build_dual_optimizers(model, actor_lr=5e-5, critic_lr=1e-4)
        act_sched = torch.optim.lr_scheduler.StepLR(act_opt, step_size=1, gamma=0.95)
        cri_sched = torch.optim.lr_scheduler.StepLR(cri_opt, step_size=1, gamma=0.95)

        updater = ppo.PPOUpdater(
            model,
            ppo.PPOConfig(
                min_episodes=4, ppo_epochs=1, batch_size=12,
                actor_max_grad_norm=0.25, critic_max_grad_norm=0.75,
                max_clip_fraction=0.5, ratio_min_bound=0.5, ratio_max_bound=2.0,
                max_value_loss=10.0, max_actor_grad_norm_gate=50.0, max_critic_grad_norm_gate=50.0,
                max_actor_param_delta=5.0, max_critic_param_delta=5.0,
                require_explicit_gates=True,
            ),
        )
        out = updater.update(
            trajs,
            actor_optimizer=act_opt,
            critic_optimizer=cri_opt,
            actor_scheduler=act_sched,
            critic_scheduler=cri_sched,
        )
        self.assertGreater(out["updates_executed"], 0)
        log0 = out["step_logs"][0]
        # Verify JSON serializability & all required monitoring keys
        json.dumps(out)
        for req_k in (
            "actor_loss", "policy_entropy", "approx_kl", "clip_fraction",
            "ratio_mean", "ratio_min", "ratio_max", "actor_grad_norm", "actor_param_delta", "actor_lr",
            "critic_loss", "explained_variance", "value_prediction_mean", "value_target_mean",
            "value_loss", "critic_grad_norm", "critic_param_delta", "critic_lr",
            "total_loss", "all_finite", "update_index", "minibatch_index", "episode_count", "transition_count",
        ):
            self.assertIn(req_k, log0)

    def test_04_formal_checkpoint_metadata_dynamic_and_strict(self):
        model = _make_synthetic_indep_model()
        meta1 = _valid_formal_meta(deck_pool=("bd2", "xingta"), opp_pool=("selfplay", "heuristic"))
        p1 = ppo.build_ppo_checkpoint_payload(model, deck_signature="sig1", save_metadata=meta1, formal_save=True)
        self.assertEqual(p1["deck_pool"], ["bd2", "xingta"])
        self.assertTrue(p1["independent_critic_encoder"])
        self.assertEqual(p1["ppo_checkpoint_metadata"]["opponent_pool"], ["selfplay", "heuristic"])

        meta2 = _valid_formal_meta(deck_pool=("airen", "tuizi"), opp_pool=("heuristic",))
        p2 = ppo.build_ppo_checkpoint_payload(model, deck_signature="sig2", save_metadata=meta2, formal_save=True)
        self.assertEqual(p2["deck_pool"], ["airen", "tuizi"])

        # Reject missing required field
        bad_missing = dict(meta1)
        del bad_missing["rollout_manifest_sha256"]
        with self.assertRaisesRegex(ppo.PPOUpdateGateError, "missing required fields"):
            ppo.build_ppo_checkpoint_payload(model, deck_signature="sig1", save_metadata=bad_missing, formal_save=True)

        # Reject hardcoded synthetic deck_pool in formal save
        bad_syn = dict(meta1, deck_pool=["synthetic"])
        with self.assertRaisesRegex(ppo.PPOUpdateGateError, "forbids hardcoded"):
            ppo.build_ppo_checkpoint_payload(model, deck_signature="sig1", save_metadata=bad_syn, formal_save=True)

    def test_05_rollout_policy_version_and_mixed_logp_and_old_value(self):
        model = _make_synthetic_indep_model()
        trajs = _make_synthetic_trajs(model, n_episodes=4, steps_per_ep=5, category_mix_eps=0.10)
        updater = ppo.PPOUpdater(model, ppo.PPOConfig(min_episodes=4, category_mix_eps=0.10))
        diag = updater.validate_update_inputs(trajs)
        self.assertLessEqual(diag["max_behavior_logp_err"], 1e-5)
        self.assertLessEqual(diag["max_old_value_err"], 1e-5)

        # Mutate Critic -> stale old_value & policy_version rejected, then recompute restores validity
        with torch.no_grad():
            model.critic[0].bias.add_(0.5)
        with self.assertRaises(ppo.PPOUpdateGateError):
            updater.validate_update_inputs(trajs)

        recomputed = [
            rlc.recompute_trajectory_values_and_gae(model, t, weights_sha=gate.weights(model))
            for t in trajs
        ]
        diag2 = updater.validate_update_inputs(recomputed)
        self.assertLessEqual(diag2["max_behavior_logp_err"], 1e-5)
        self.assertLessEqual(diag2["max_old_value_err"], 1e-5)

    def test_06_gae_independent_recomputation_and_no_cross_episode_leak(self):
        rewards = [0.0, 0.0, 0.0, 1.0]
        values = [0.1, 0.2, -0.1, 0.3]
        term = [False, False, False, True]
        trunc = [False, False, False, False]
        adv, ret = rlc.compute_gae(rewards, values, term, trunc, gamma=0.99, lam=0.95)
        # Independent reference
        g = 0.0
        ref_adv = [0.0] * 4
        for t in range(3, -1, -1):
            nv = 0.0 if term[t] else values[t + 1]
            nt = 0.0 if term[t] else 1.0
            delta = rewards[t] + 0.99 * nt * nv - values[t]
            g = delta + 0.99 * 0.95 * nt * g
            ref_adv[t] = g
        for a, ra, r, v in zip(adv, ref_adv, ret, values, strict=True):
            self.assertAlmostEqual(a, ra, places=12)
            self.assertAlmostEqual(r, ra + v, places=12)

    def test_07_all_auto_stop_gates_halt_and_rollback(self):
        base_model = _make_synthetic_indep_model()
        trajs = _make_synthetic_trajs(base_model, n_episodes=4, steps_per_ep=6)

        gate_cases = [
            ("ratio_min", {"ratio_min": 0.2}, dict(ratio_min_bound=0.5), "ratio_min below bound"),
            ("ratio_max", {"ratio_max": 3.5}, dict(ratio_max_bound=2.0), "ratio_max above bound"),
            ("clip_fraction", {"clip_fraction": 0.6}, dict(max_clip_fraction=0.35), "clip_fraction above bound"),
            ("value_loss", {"value_loss": 9.9}, dict(max_value_loss=2.0), "value_loss above bound"),
            ("actor_grad_norm", {"actor_grad_norm": 12.0}, dict(max_actor_grad_norm_gate=5.0), "actor_grad_norm above gate"),
            ("critic_grad_norm", {"critic_grad_norm": 12.0}, dict(max_critic_grad_norm_gate=5.0), "critic_grad_norm above gate"),
            ("actor_param_delta", {"actor_param_delta": 2.0}, dict(max_actor_param_delta=0.5), "actor_param_delta exceeded"),
            ("critic_param_delta", {"critic_param_delta": 2.0}, dict(max_critic_param_delta=0.5), "critic_param_delta exceeded"),
        ]
        for label, override, cfg_kw, err_pat in gate_cases:
            with self.subTest(gate=label):
                m = deepcopy(base_model)
                sd0 = deepcopy(m.state_dict())
                ao, co = ppo.build_dual_optimizers(m, actor_lr=5e-5, critic_lr=1e-4)
                upd = ppo.PPOUpdater(m, ppo.PPOConfig(min_episodes=4, ppo_epochs=1, batch_size=12, **cfg_kw))
                with self.assertRaisesRegex(ppo.PPOUpdateGateError, err_pat):
                    upd.update(trajs, actor_optimizer=ao, critic_optimizer=co, _inject_gate_override=override)
                for k, v in sd0.items():
                    self.assertTrue(torch.equal(m.state_dict()[k], v))
                self.assertEqual(upd.total_updates_executed, 0)

        # Explicit gates required check
        m2 = deepcopy(base_model)
        ao2, co2 = ppo.build_dual_optimizers(m2)
        upd2 = ppo.PPOUpdater(m2, ppo.PPOConfig(min_episodes=4, require_explicit_gates=True))
        with self.assertRaisesRegex(ppo.PPOUpdateGateError, "explicit stop-gate thresholds missing"):
            upd2.update(trajs, actor_optimizer=ao2, critic_optimizer=co2)

        # Checkpoint identity mismatch gate
        with self.assertRaisesRegex(ppo.PPOUpdateGateError, "checkpoint identity mismatch"):
            upd2.update(
                trajs, actor_optimizer=ao2, critic_optimizer=co2,
                expected_checkpoint_sha="a" * 64, actual_checkpoint_sha="b" * 64,
            )

        # KL early stop halts without further updates
        m3 = deepcopy(base_model)
        ao3, co3 = ppo.build_dual_optimizers(m3)
        upd3 = ppo.PPOUpdater(m3, ppo.PPOConfig(min_episodes=4, target_kl=0.01))
        out_kl = upd3.update(trajs, actor_optimizer=ao3, critic_optimizer=co3, _inject_gate_override={"approx_kl": 0.05})
        self.assertTrue(out_kl["early_stopped_kl"])
        self.assertEqual(out_kl["updates_executed"], 0)

    def test_08_pre_update_atomic_snapshot_restore_and_rng_recovery(self):
        model = _make_synthetic_indep_model()
        ao, co = ppo.build_dual_optimizers(model, actor_lr=5e-5, critic_lr=1e-4)
        asc = torch.optim.lr_scheduler.StepLR(ao, step_size=1, gamma=0.9)
        csc = torch.optim.lr_scheduler.StepLR(co, step_size=1, gamma=0.8)

        random.seed(12345)
        np.random.seed(12345)
        torch.manual_seed(12345)

        with tempfile.TemporaryDirectory() as td:
            snap_p = Path(td) / "pre_update_snapshot.pt"
            snap_sha = ppo.save_pre_update_snapshot(
                snap_p,
                model=model,
                actor_optimizer=ao,
                critic_optimizer=co,
                actor_scheduler=asc,
                critic_scheduler=csc,
                training_config={"actor_lr": 5e-5},
                rollout_manifest={"episodes": 512},
                git_sha="581a43a851a0a3ab7ef7f838d0a0b998e4ffb9aa",
                formal_model_sha256="7" * 64,
                actor_checkpoint_sha256="2" * 64,
            )
            self.assertEqual(len(snap_sha), 64)

            # Capture expected RNG draws right after snapshot
            exp_py = random.random()
            exp_np = float(np.random.rand())
            exp_th = float(torch.rand(1).item())
            sd_orig = deepcopy(model.state_dict())

            # Mutate everything
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(1.0)
            asc.step()
            csc.step()
            _ = random.random(), np.random.rand(), torch.rand(5)

            # Restore and verify exact tensor, scheduler, and RNG recovery
            ppo.restore_pre_update_snapshot(
                snap_p, model=model, actor_optimizer=ao, critic_optimizer=co,
                actor_scheduler=asc, critic_scheduler=csc,
            )
            for k, v in sd_orig.items():
                self.assertTrue(torch.equal(model.state_dict()[k], v))
            self.assertEqual(asc.last_epoch, 0)
            self.assertEqual(csc.last_epoch, 0)
            self.assertEqual(random.random(), exp_py)
            self.assertEqual(float(np.random.rand()), exp_np)
            self.assertEqual(float(torch.rand(1).item()), exp_th)

    def test_09_formal_and_historical_checkpoints_sha256_protected(self):
        temp_root = Path(r"D:\temp\ws-d11-native-9bfda18")
        b3_path = temp_root / "r47" / "R47-B3" / "model" / "r47_critic_independent_encoder.pt"
        if not b3_path.exists():
            self.skipTest("Formal checkpoints not present on this host")
        hist = rel.verify_historical_checkpoints(temp_root)
        self.assertEqual(len(hist), 5)
        self.assertTrue(all(v["unchanged"] for v in hist.values()))
        self.assertEqual(
            rel.sha256_file(b3_path),
            "749bb4eb5b14a93a1001880d0d8b651da0220bb5eb782a8f2f1943b33e94e607",
        )


if __name__ == "__main__":
    unittest.main()
