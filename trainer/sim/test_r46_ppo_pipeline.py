"""R46 comprehensive synthetic verification suite for P1-A, P1-B, P1-C, and isolated PPO-Clip + GAE."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).parent))

import arena
import ppo_trainer as ppo
import rl_contract as rlc
import training_gate as gate


def _make_synth_hier(seed: int = 46001, vocab=("SYNTHETIC/UNPLAYABLE",)):
    torch.manual_seed(seed)
    return arena.ArenaNet(
        card_vocab=vocab,
        action_encoding=arena.ACTION_ENCODING_VERSION,
        feature_schema_version=arena.FEATURE_SCHEMA_V2,
        policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
    ).eval()


def _make_synthetic_trajectories(
    model: arena.ArenaNet,
    n_episodes: int = 8,
    steps_per_ep: int = 4,
    *,
    category_mix_eps: float = 0.10,
    seed: int = 46100,
) -> list[rlc.RLTrajectory]:
    """Generate pure synthetic transitions with exact model behavior_log_prob and multi-seat rewards."""
    torch.manual_seed(seed)
    w_sha = gate.weights(model)
    pver = rlc.policy_version_tag(model.policy_arch_version, w_sha, category_mix_eps)
    trajs = []
    for ep_i in range(n_episodes):
        seat = 1 if ep_i % 2 == 0 else 2
        outcome = 1 if (ep_i // 2) % 2 == 0 else -1
        # Correlate first state feature with outcome so synthetic Critic Warm-up has a learnable signal
        states = [torch.randn(arena.STATE_DIM_V2) for _ in range(steps_per_ep)]
        for st in states:
            st[0] = float(outcome) * 2.0
        cands_list = [torch.randn(4, arena.ACTION_DIM_V2) for _ in range(steps_per_ep)]
        ids_list = [torch.zeros(4, dtype=torch.long) for _ in range(steps_per_ep)]
        cats_list = [
            torch.tensor([
                arena.CATEGORY_INDEX["main_play_char"],
                arena.CATEGORY_INDEX["main_move"],
                arena.CATEGORY_INDEX["main_move"],
                arena.CATEGORY_INDEX["main_pass"],
            ], dtype=torch.long)
            for _ in range(steps_per_ep)
        ]
        mask_list = [torch.tensor([True, True, True, True], dtype=torch.bool) for _ in range(steps_per_ep)]

        values, log_probs, chosen = [], [], []
        with torch.inference_mode():
            for t in range(steps_per_ep):
                lp, _, _, v = model.policy_distribution(
                    states[t][None], cands_list[t][None], ids_list[t][None],
                    categories=cats_list[t][None], mask=mask_list[t][None],
                    category_mix_eps=category_mix_eps,
                )
                act = t % 4
                chosen.append(act)
                log_probs.append(float(lp[0, act].item()))
                values.append(float(v[0].item()))

        rewards = [0.0] * (steps_per_ep - 1) + [float(outcome)]
        term = [t == steps_per_ep - 1 for t in range(steps_per_ep)]
        trunc = [False] * steps_per_ep
        advs, rets = rlc.compute_gae(rewards, values, term, trunc, gamma=0.99, lam=0.95)

        meta = rlc.RLEpisodeMeta(
            episode_id=f"synth-ep-{ep_i}",
            seat=seat,
            model_sha256=w_sha,
            policy_arch_version=model.policy_arch_version,
            feature_schema_version=model.feature_schema_version,
            seed=seed + ep_i,
            opponent_id="synthetic",
            game_result=outcome,
            category_mix_eps=category_mix_eps,
        )
        trs = []
        for t in range(steps_per_ep):
            tr = rlc.RLTransition(
                state=tuple(states[t].tolist()),
                action=chosen[t],
                action_mask=(True, True, True, True),
                behavior_log_prob=log_probs[t],
                value=values[t],
                reward=rewards[t],
                next_state=tuple(states[t + 1].tolist()) if t + 1 < steps_per_ep else None,
                terminated=term[t],
                truncated=False,
                return_value=rets[t],
                advantage=advs[t],
                policy_version=pver,
                decision_type="main_action",
                step_index=t,
                raw_seq=t * 2,
                interval_steps=2,
                candidates=tuple(tuple(row) for row in cands_list[t].tolist()),
                card_ids=(0, 0, 0, 0),
                categories=tuple(cats_list[t].tolist()),
                menu=(("play_char",), ("move", 1), ("move", 2), ("pass",)),
                episode_id=meta.episode_id,
                seat=seat,
                feature_schema_version=model.feature_schema_version,
                policy_arch_version=model.policy_arch_version,
                category_mix_eps=category_mix_eps,
            )
            rlc.validate_transition(tr, meta)
            trs.append(tr)
        trajs.append(rlc.RLTrajectory(meta=meta, transitions=tuple(trs), gamma=0.99, lam=0.95))
    return trajs


class R46PPOPipelineTests(unittest.TestCase):
    def test_01_p1a_legal_category_mixture_math_floor_and_backward(self):
        model = _make_synth_hier(46010).train()
        # Extreme negative logit for main_move (-50.0) to simulate severe BC suppression
        cat_logits = torch.tensor([[10.0, -50.0, -50.0, -50.0, 8.0] + [0.0] * (arena.NUM_ACTION_CATEGORIES - 5)], requires_grad=True)
        cand_logits = torch.tensor([[0.2, 0.5, -0.3, 0.1, 0.0]], requires_grad=True)
        cats = torch.tensor([[
            arena.CATEGORY_INDEX["main_play_char"],
            arena.CATEGORY_INDEX["main_move"],
            arena.CATEGORY_INDEX["main_move"],
            arena.CATEGORY_INDEX["main_pass"],
            arena.CATEGORY_INDEX["main_use_act"],
        ]], dtype=torch.long)
        # Mask out main_use_act (index 4) -> 3 active categories: play_char, move, pass
        mask = torch.tensor([[True, True, True, True, False]], dtype=torch.bool)
        eps = 0.10
        lp, clp, wlp = arena.hierarchical_log_probs(cat_logits, cand_logits, cats, mask, category_mix_eps=eps)
        probs = lp[0].exp()
        # 1. Sum of legal action probs == 1.0, illegal == 0.0, absent category == 0.0
        self.assertAlmostEqual(float(probs[:4].sum().item()), 1.0, places=5)
        self.assertEqual(float(probs[4].item()), 0.0)
        self.assertEqual(float(clp[0, arena.CATEGORY_INDEX["main_use_act"]].exp().item()), 0.0)
        # 2. Strict lower bound on suppressed main_move >= eps / 3 = 0.03333...
        p_move_cat = float(clp[0, arena.CATEGORY_INDEX["main_move"]].exp().item())
        self.assertGreaterEqual(p_move_cat, eps / 3.0 - 1e-6)
        self.assertAlmostEqual(float((probs[1] + probs[2]).item()), p_move_cat, places=5)
        # 3. Independent scalar recomputation: log P(a|s) = log P_mix(c|s) + log P(a|c,s)
        for i in range(4):
            cid = int(cats[0, i].item())
            re_lp = float(clp[0, cid].item()) + float(wlp[0, i].item())
            self.assertLessEqual(abs(float(lp[0, i].item()) - re_lp), 1e-5)
        # 4. Backward gradients through pi_mix must be 100% finite (no NaN!)
        loss = -lp[0, 1]
        loss.backward()
        self.assertTrue(torch.isfinite(cat_logits.grad).all().item())
        self.assertTrue(torch.isfinite(cand_logits.grad).all().item())

        # Flat model must reject category_mix_eps > 0
        flat = arena.ArenaNet().eval()
        with self.assertRaises(ValueError):
            flat.policy_distribution(
                torch.randn(1, arena.STATE_DIM), torch.randn(1, 2, arena.ACTION_DIM),
                category_mix_eps=0.10,
            )

    def test_02_p1a_layered_v2_deterministic_replay_with_mix_eps(self):
        db, decks = gate.synthetic_inputs()
        model = _make_synth_hier(46020)
        job = gate.layered_v2_job(
            "R46-mix-replay", decks, ["fixture", "fixture"],
            seed=46021, seat=1, first=1, opponent_mode="heuristic",
            model=model, db=db, category_mix_eps=0.10,
        )
        rec = gate.collect_layered_v2(job, db, decks, model)
        self.assertTrue(rec["layered_v2"]["admitted"], rec["layered_v2"])
        ver = gate.verify_layered_v2(rec, job, model, db, decks, replay=True)
        self.assertLessEqual(ver["max_logp_err"], 1e-5)
        # Build standalone RLTrajectory and verify standalone log_prob recomputation <= 1e-5
        traj = rlc.build_learner_trajectory(rec)
        self.assertAlmostEqual(traj.meta.category_mix_eps, 0.10)
        for tr in traj.transitions:
            re_lp, re_v = rlc.recompute_transition_log_prob(model, tr)
            self.assertLessEqual(abs(re_lp - tr.behavior_log_prob), 1e-5)
            self.assertLessEqual(abs(re_v - tr.value), 1e-5)
            # Serialization round-trip preserves all 20 required fields & exact recomputation
            d = tr.to_dict(traj.meta)
            for k in rlc.REQUIRED_ROW_FIELDS:
                self.assertIn(k, d)
            tr2 = rlc.RLTransition.from_dict(d)
            re_lp2, _ = rlc.recompute_transition_log_prob(model, tr2)
            self.assertLessEqual(abs(re_lp2 - tr2.behavior_log_prob), 1e-5)

    def test_03_p1b_critic_warmup_preserves_actor_identically(self):
        model = _make_synth_hier(46030)
        train_trajs = _make_synthetic_trajectories(model, n_episodes=16, steps_per_ep=4, seed=46300)
        val_trajs = _make_synthetic_trajectories(model, n_episodes=8, steps_per_ep=4, seed=46400)
        res = ppo.run_critic_warmup(
            model, train_trajs, val_trajectories=val_trajs,
            epochs=8, batch_size=16, lr=5e-3, max_updates=100, seed=46031,
        )
        self.assertEqual(res["actor_max_logp_delta"], 0.0)
        self.assertEqual(res["non_critic_max_weight_delta"], 0.0)
        self.assertLess(res["train_after"]["mse"], res["train_before"]["mse"])
        self.assertLess(res["val_after"]["mse"], res["val_before"]["mse"])
        self.assertGreater(res["val_after"]["pearson_corr"], 0.5)

    def test_04_ppo_updater_synthetic_update_whitelist_checkpoint_and_rollback(self):
        model = _make_synth_hier(46040)
        trajs = _make_synthetic_trajectories(model, n_episodes=8, steps_per_ep=4, category_mix_eps=0.10, seed=46500)

        # 1. Verify safety gate rejects insufficient episodes (< 64 default)
        cfg_strict = ppo.PPOConfig(category_mix_eps=0.10, min_episodes=64)
        with self.assertRaises(ppo.PPOUpdateGateError):
            ppo.PPOUpdater(model, cfg_strict).update(trajs)

        # 2. Verify safety gate rejects mismatched category_mix_eps
        cfg_bad_eps = ppo.PPOConfig(category_mix_eps=0.05, min_episodes=8)
        with self.assertRaises(ppo.PPOUpdateGateError):
            ppo.PPOUpdater(model, cfg_bad_eps).update(trajs)

        # 3. Verify automatic rollback on injected NaN gradient!
        w_before_nan = gate.weights(model)
        cfg_nan = ppo.PPOConfig(category_mix_eps=0.10, min_episodes=8, ppo_epochs=2, batch_size=16, max_updates=20)
        with self.assertRaisesRegex(ppo.PPOUpdateGateError, "non-finite gradient"):
            ppo.PPOUpdater(model, cfg_nan).update(trajs, _inject_nan_after_step=0)
        self.assertEqual(gate.weights(model), w_before_nan)

        # 4. Verify max_updates budget enforcement rolls back cleanly
        cfg_budget = ppo.PPOConfig(category_mix_eps=0.10, min_episodes=8, ppo_epochs=3, batch_size=8, max_updates=2)
        with self.assertRaisesRegex(ppo.PPOUpdateGateError, "budget exceeded"):
            ppo.PPOUpdater(model, cfg_budget).update(trajs)
        self.assertEqual(gate.weights(model), w_before_nan)

        # 5. Execute clean synthetic PPO update with parameter whitelist + checkpoint save/reload
        wl = ("category_head.weight", "category_head.bias", "critic.2.weight", "critic.2.bias")
        cfg_ok = ppo.PPOConfig(
            category_mix_eps=0.10, min_episodes=8, ppo_epochs=2, batch_size=16,
            lr=1e-3, max_updates=20, target_kl=0.5, param_whitelist=wl,
        )
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "synth_ppo.pt"
            res = ppo.PPOUpdater(model, cfg_ok).update(
                trajs, save_checkpoint_path=ckpt_p, deck_signature="synth-r46-sig"
            )
            self.assertGreater(res["updates_executed"], 0)
            self.assertLessEqual(res["batch_diagnostics"]["max_behavior_logp_err"], 1e-5)
            # Non-whitelisted params strictly unchanged; whitelisted params updated
            self.assertEqual(res["param_deltas"]["state_encoder.0.weight"], 0.0)
            self.assertGreater(res["param_deltas"]["critic.2.weight"], 0.0)
            # Verify separate action_entropy and category_entropy logged
            self.assertIn("action_entropy", res["step_logs"][0])
            self.assertIn("category_entropy", res["step_logs"][0])
            # Reload checkpoint & verify exact weights match
            loaded = arena.load_checkpoint(ckpt_p, deck_signature="synth-r46-sig")
            rebuilt = arena.build_model_from_checkpoint(loaded).eval()
            self.assertEqual(gate.weights(rebuilt), res["weights_after"])

        # 6. Formal arena.update() MUST remain permanently blocked!
        with self.assertRaises(PermissionError):
            arena.update(model, None, [], False, 0.01)

    def test_05_p1a_from_dict_rejects_missing_fields_and_alias_edge_cases(self):
        model = _make_synth_hier(46050)
        traj = _make_synthetic_trajectories(model, n_episodes=1, steps_per_ep=2, category_mix_eps=0.10, seed=46550)[0]
        full_d = traj.transitions[0].to_dict(traj.meta)

        # 1) Reject missing critical fields (NO silent defaults!)
        for req_field in (
            "episode_id", "seat", "feature_schema_version", "policy_arch_version",
            "category_mix_eps", "candidates", "card_ids", "categories", "policy_version",
        ):
            bad = dict(full_d)
            bad.pop(req_field)
            with self.assertRaises(ValueError, msg=f"should reject missing {req_field}"):
                rlc.RLTransition.from_dict(bad)

        # 2) behavior_log_prob-only (no old_log_prob) MUST succeed without KeyError!
        only_blp = dict(full_d)
        only_blp.pop("old_log_prob")
        only_blp.pop("old_value")
        tr_ok = rlc.RLTransition.from_dict(only_blp)
        self.assertAlmostEqual(tr_ok.behavior_log_prob, full_d["behavior_log_prob"], places=7)
        self.assertAlmostEqual(tr_ok.value, full_d["value"], places=7)

        # 3) old_log_prob-only (no behavior_log_prob) MUST succeed
        only_olp = dict(full_d)
        only_olp.pop("behavior_log_prob")
        only_olp.pop("value")
        tr_ok2 = rlc.RLTransition.from_dict(only_olp)
        self.assertAlmostEqual(tr_ok2.behavior_log_prob, full_d["old_log_prob"], places=7)

        # 4) Missing both aliases MUST fail
        no_lp = dict(full_d)
        no_lp.pop("behavior_log_prob")
        no_lp.pop("old_log_prob")
        with self.assertRaisesRegex(ValueError, "behavior_log_prob"):
            rlc.RLTransition.from_dict(no_lp)

        # 5) Conflicting aliases MUST fail
        conflict = dict(full_d, old_log_prob=full_d["behavior_log_prob"] - 0.1)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            rlc.RLTransition.from_dict(conflict)

    def test_06_p1b_full_rollback_restores_torch_rng_optimizer_and_update_count(self):
        import copy
        model = _make_synth_hier(46060)
        trajs = _make_synthetic_trajectories(model, n_episodes=8, steps_per_ep=4, category_mix_eps=0.10, seed=46600)
        ext_opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        updater = ppo.PPOUpdater(
            model, ppo.PPOConfig(category_mix_eps=0.10, min_episodes=8, ppo_epochs=2, batch_size=16, max_updates=20)
        )

        # Capture exact pre-failure state (weights, optimizer, RNG, expected next random draw, update counter)
        torch.manual_seed(77777)
        rng_snap = torch.get_rng_state().clone()
        expected_next_draw = torch.rand(4).clone()
        torch.set_rng_state(rng_snap)

        w_before = gate.weights(model)
        opt_before = copy.deepcopy(ext_opt.state_dict())
        cnt_before = updater.total_updates_executed

        # Inject NaN AFTER step 0 has already stepped optimizer & mutated weights/optimizer state!
        with self.assertRaisesRegex(ppo.PPOUpdateGateError, "non-finite gradient"):
            updater.update(trajs, optimizer=ext_opt, _inject_nan_after_step=1)

        # Verify ALL states rolled back cleanly
        self.assertEqual(gate.weights(model), w_before)
        self.assertEqual(updater.total_updates_executed, cnt_before)
        self.assertEqual(ext_opt.state_dict()["state"], opt_before["state"])
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_snap))
        # Subsequent random sequence matches pre-exception expected sequence bit-for-bit!
        actual_next_draw = torch.rand(4)
        self.assertTrue(torch.equal(actual_next_draw, expected_next_draw))

    def test_07_p1c_old_value_and_critic_warmup_version_consistency(self):
        model = _make_synth_hier(46070)
        trajs = _make_synthetic_trajectories(model, n_episodes=8, steps_per_ep=4, category_mix_eps=0.10, seed=46700)
        cfg = ppo.PPOConfig(category_mix_eps=0.10, min_episodes=8, ppo_epochs=1, batch_size=16, target_kl=0.5)

        # 1) Tampered old_value (with consistent GAE) MUST be rejected by validate_update_inputs!
        t0 = trajs[0].transitions[0]
        bad_vals = [t.value + (0.25 if i == 0 else 0.0) for i, t in enumerate(trajs[0].transitions)]
        bad_advs, bad_rets = rlc.compute_gae(
            [t.reward for t in trajs[0].transitions], bad_vals,
            [t.terminated for t in trajs[0].transitions], [t.truncated for t in trajs[0].transitions],
        )
        bad_trs = tuple(
            rlc.RLTransition(**{
                **t.__dict__, "value": v, "advantage": a, "return_value": r
            })
            for t, v, a, r in zip(trajs[0].transitions, bad_vals, bad_advs, bad_rets, strict=True)
        )
        tampered = [rlc.RLTrajectory(trajs[0].meta, bad_trs, trajs[0].gamma, trajs[0].lam)] + trajs[1:]
        with self.assertRaisesRegex(ppo.PPOUpdateGateError, "old_value"):
            ppo.PPOUpdater(model, cfg).validate_update_inputs(tampered)

        # 2) After Critic Warm-up, passing stale pre-warmup trajectories MUST be rejected!
        ppo.run_critic_warmup(model, trajs, epochs=4, batch_size=16, lr=5e-3, max_updates=50)
        with self.assertRaises(ppo.PPOUpdateGateError):
            ppo.PPOUpdater(model, cfg).validate_update_inputs(trajs)

        # 3) Explicit recomputation of Critic values & GAE binds trajectories cleanly to warmed-up model!
        w_after_cw = gate.weights(model)
        refreshed = [rlc.recompute_trajectory_values_and_gae(model, tr, weights_sha=w_after_cw) for tr in trajs]
        diag = ppo.PPOUpdater(model, cfg).validate_update_inputs(refreshed)
        self.assertLessEqual(diag["max_behavior_logp_err"], 1e-5)
        self.assertLessEqual(diag["max_old_value_err"], 1e-5)

    def test_08_kl_early_stop_triggers_and_preserves_valid_updates(self):
        model = _make_synth_hier(46080)
        trajs = _make_synthetic_trajectories(model, n_episodes=8, steps_per_ep=4, category_mix_eps=0.10, seed=46800)
        # Tight target_kl with large lr triggers KL early-stop after step 1 (since step 1 has KL=0)
        cfg = ppo.PPOConfig(
            category_mix_eps=0.10, min_episodes=8, ppo_epochs=5, batch_size=16,
            lr=5e-2, target_kl=1e-5, max_updates=50,
        )
        res = ppo.PPOUpdater(model, cfg).update(trajs)
        self.assertTrue(res["early_stopped_kl"])
        self.assertGreaterEqual(res["updates_executed"], 1)
        self.assertLess(res["updates_executed"], 5 * 2)  # stopped before all 10 mini-batches!

    def test_09_p1d_critic_warmup_transactional_rollback_all_failure_paths(self):
        from unittest.mock import patch
        import random
        import numpy as np

        # Helper to snapshot & verify full rollback across all 7 states
        def _snap_states(m):
            torch.manual_seed(91919)
            random.seed(91919)
            np.random.seed(91919)
            t_rng = torch.get_rng_state().clone()
            py_rng = random.getstate()
            np_rng = np.random.get_state()
            exp_torch = torch.rand(3).clone()
            exp_py = random.random()
            exp_np = float(np.random.rand())
            torch.set_rng_state(t_rng)
            random.setstate(py_rng)
            np.random.set_state(np_rng)
            return {
                "weights": gate.weights(m),
                "req_grad": {n: p.requires_grad for n, p in m.named_parameters()},
                "training": m.training,
                "t_rng": t_rng,
                "exp_torch": exp_torch,
                "exp_py": exp_py,
                "exp_np": exp_np,
            }

        def _assert_rolled_back(m, snap):
            self.assertEqual(gate.weights(m), snap["weights"])
            self.assertEqual({n: p.requires_grad for n, p in m.named_parameters()}, snap["req_grad"])
            self.assertEqual(m.training, snap["training"])
            self.assertTrue(torch.equal(torch.get_rng_state(), snap["t_rng"]))
            self.assertTrue(torch.equal(torch.rand(3), snap["exp_torch"]))
            self.assertEqual(random.random(), snap["exp_py"])
            self.assertEqual(float(np.random.rand()), snap["exp_np"])

        # Test A: Training-phase non-finite gradient after step 0 already updated Critic
        m_a = _make_synth_hier(46091).train()
        m_a.state_encoder[0].weight.requires_grad = False
        trajs_a = _make_synthetic_trajectories(m_a, n_episodes=8, steps_per_ep=4, seed=46910)
        snap_a = _snap_states(m_a)
        with self.assertRaisesRegex(ppo.PPOUpdateGateError, "non-finite Critic warm-up gradient"):
            ppo.run_critic_warmup(m_a, trajs_a, epochs=2, batch_size=16, lr=5e-3, _inject_nan_after_step=1)
        _assert_rolled_back(m_a, snap_a)

        # Test B: Post-training Actor consistency verification raises exception AFTER Critic updated
        m_b = _make_synth_hier(46092).train()
        trajs_b = _make_synthetic_trajectories(m_b, n_episodes=8, steps_per_ep=4, seed=46920)
        snap_b = _snap_states(m_b)
        orig_pd = m_b.policy_distribution
        call_count = {"n": 0}

        def _boom_on_second_pd(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 2:
                raise RuntimeError("injected post-train actor check failure")
            return orig_pd(*args, **kwargs)

        with patch.object(m_b, "policy_distribution", side_effect=_boom_on_second_pd):
            with self.assertRaisesRegex(RuntimeError, "injected post-train actor check failure"):
                ppo.run_critic_warmup(m_b, trajs_b, epochs=2, batch_size=16, lr=5e-3)
        _assert_rolled_back(m_b, snap_b)

        # Test C: Post-training evaluate_critic() raises exception AFTER Critic updated
        m_c = _make_synth_hier(46093).eval()
        trajs_c = _make_synthetic_trajectories(m_c, n_episodes=8, steps_per_ep=4, seed=46930)
        snap_c = _snap_states(m_c)
        orig_eval = ppo.evaluate_critic
        eval_calls = {"n": 0}

        def _boom_on_post_eval(*args, **kwargs):
            eval_calls["n"] += 1
            if eval_calls["n"] >= 2:
                raise RuntimeError("injected post-train evaluate_critic failure")
            return orig_eval(*args, **kwargs)

        with patch.object(ppo, "evaluate_critic", side_effect=_boom_on_post_eval):
            with self.assertRaisesRegex(RuntimeError, "injected post-train evaluate_critic failure"):
                ppo.run_critic_warmup(m_c, trajs_c, epochs=2, batch_size=16, lr=5e-3)
        _assert_rolled_back(m_c, snap_c)

        # Test D: Success path preserves original training mode, requires_grad, and Actor == 0.0 delta
        m_d = _make_synth_hier(46094).train()
        m_d.action_bias.weight.requires_grad = False
        orig_rg_d = {n: p.requires_grad for n, p in m_d.named_parameters()}
        trajs_d = _make_synthetic_trajectories(m_d, n_episodes=8, steps_per_ep=4, seed=46940)
        w_before_d = gate.weights(m_d)
        res_d = ppo.run_critic_warmup(m_d, trajs_d, epochs=3, batch_size=16, lr=5e-3)
        self.assertGreater(res_d["updates_executed"], 0)
        self.assertEqual(res_d["actor_max_logp_delta"], 0.0)
        self.assertEqual(res_d["non_critic_max_weight_delta"], 0.0)
        self.assertNotEqual(gate.weights(m_d), w_before_d)
        self.assertTrue(m_d.training)
        self.assertEqual({n: p.requires_grad for n, p in m_d.named_parameters()}, orig_rg_d)

    def test_10_p1e_from_dict_strict_type_validation_no_implicit_coercion(self):
        model = _make_synth_hier(46095)
        traj = _make_synthetic_trajectories(model, n_episodes=1, steps_per_ep=2, category_mix_eps=0.10, seed=46950)[0]
        base = traj.transitions[0].to_dict(traj.meta)

        # 1. "false" string must NOT be accepted as terminated/truncated
        for bfield in ("terminated", "truncated"):
            with self.assertRaises(ValueError, msg=f"string 'false' should fail for {bfield}"):
                rlc.RLTransition.from_dict(dict(base, **{bfield: "false"}))

        # 2. "false" string must NOT be accepted inside action_mask
        bad_mask = list(base["action_mask"])
        bad_mask[0] = "false"
        with self.assertRaises(ValueError):
            rlc.RLTransition.from_dict(dict(base, action_mask=bad_mask))

        # 3. Float action (1.9) must be rejected
        with self.assertRaises(ValueError):
            rlc.RLTransition.from_dict(dict(base, action=1.9))

        # 4. Bool action (True/False) must be rejected
        with self.assertRaises(ValueError):
            rlc.RLTransition.from_dict(dict(base, action=True))

        # 5. String numeric fields must be rejected
        for nfield in ("reward", "return", "advantage", "category_mix_eps"):
            with self.assertRaises(ValueError, msg=f"string number should fail for {nfield}"):
                rlc.RLTransition.from_dict(dict(base, **{nfield: "0.5"}))
        bad_state = list(base["state"])
        bad_state[0] = "1.0"
        with self.assertRaises(ValueError):
            rlc.RLTransition.from_dict(dict(base, state=bad_state))

        # 6. NaN and Infinity must be rejected
        for bad_num in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                rlc.RLTransition.from_dict(dict(base, reward=bad_num))
            bad_s = list(base["state"])
            bad_s[0] = bad_num
            with self.assertRaises(ValueError):
                rlc.RLTransition.from_dict(dict(base, state=bad_s))

        # 7. Bool inside integer fields (step_index, raw_seq, interval_steps, card_ids, categories) rejected
        with self.assertRaises(ValueError):
            rlc.RLTransition.from_dict(dict(base, step_index=False))
        with self.assertRaises(ValueError):
            rlc.RLTransition.from_dict(dict(base, interval_steps=0))
        with self.assertRaises(ValueError):
            rlc.RLTransition.from_dict(dict(base, card_ids=[True, 0, 0, 0]))

        # 8. Valid int & float numeric fields parse cleanly (including int reward=0, float reward=1.0)
        valid_mix = dict(base, reward=0, category_mix_eps=0)
        tr_ok = rlc.RLTransition.from_dict(valid_mix)
        self.assertEqual(tr_ok.reward, 0.0)
        self.assertEqual(tr_ok.category_mix_eps, 0.0)

    def test_11_r46_fix3_keyboard_interrupt_grads_and_submodule_modes(self):
        from unittest.mock import patch
        import random
        import numpy as np

        def _snap_full(m):
            torch.manual_seed(82828)
            random.seed(82828)
            np.random.seed(82828)
            t_rng = torch.get_rng_state().clone()
            py_rng = random.getstate()
            np_rng = np.random.get_state()
            exp_t = torch.rand(3).clone()
            exp_p = random.random()
            exp_n = float(np.random.rand())
            torch.set_rng_state(t_rng)
            random.setstate(py_rng)
            np.random.set_state(np_rng)
            return {
                "weights": gate.weights(m),
                "req_grad": {n: p.requires_grad for n, p in m.named_parameters()},
                "grads": {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in m.named_parameters()},
                "modes": [(mod, mod.training) for mod in m.modules()],
                "t_rng": t_rng,
                "exp_t": exp_t,
                "exp_p": exp_p,
                "exp_n": exp_n,
            }

        def _assert_full_rollback(m, snap):
            self.assertEqual(gate.weights(m), snap["weights"])
            self.assertEqual({n: p.requires_grad for n, p in m.named_parameters()}, snap["req_grad"])
            for n, p in m.named_parameters():
                exp_g = snap["grads"][n]
                if exp_g is None:
                    self.assertIsNone(p.grad, f"expected grad=None for {n}")
                else:
                    self.assertIsNotNone(p.grad, f"expected Tensor grad for {n}")
                    self.assertTrue(torch.equal(p.grad, exp_g), f"grad mismatch for {n}")
            self.assertEqual([(mod, mod.training) for mod in m.modules()], snap["modes"])
            self.assertTrue(torch.equal(torch.get_rng_state(), snap["t_rng"]))
            self.assertTrue(torch.equal(torch.rand(3), snap["exp_t"]))
            self.assertEqual(random.random(), snap["exp_p"])
            self.assertEqual(float(np.random.rand()), snap["exp_n"])

        # A + B + C (failure path): pre-set concrete grads & mixed submodule train/eval modes,
        # inject KeyboardInterrupt AFTER >= 1 Critic optimizer step -> verify complete rollback!
        m_ki = _make_synth_hier(46111)
        m_ki.train()
        m_ki.state_encoder.eval()
        m_ki.critic[0].eval()
        m_ki.critic[2].weight.grad = torch.full_like(m_ki.critic[2].weight, 0.25)
        m_ki.action_bias.weight.grad = torch.full_like(m_ki.action_bias.weight, -0.5)
        m_ki.critic[0].weight.grad = None
        trajs_ki = _make_synthetic_trajectories(m_ki, n_episodes=8, steps_per_ep=4, seed=46111)
        snap_ki = _snap_full(m_ki)

        orig_step = torch.optim.Adam.step
        step_calls = {"n": 0}

        def _ki_on_second_step(opt_self, *args, **kwargs):
            step_calls["n"] += 1
            if step_calls["n"] == 2:
                raise KeyboardInterrupt("simulated user Ctrl-C after step 1")
            return orig_step(opt_self, *args, **kwargs)

        with patch.object(torch.optim.Adam, "step", _ki_on_second_step):
            with self.assertRaises(KeyboardInterrupt):
                ppo.run_critic_warmup(m_ki, trajs_ki, epochs=2, batch_size=16, lr=5e-3)
        self.assertGreaterEqual(step_calls["n"], 2)
        _assert_full_rollback(m_ki, snap_ki)

        # C + D (success path): mixed submodule train/eval modes preserved AND zero residual Critic grads!
        m_ok = _make_synth_hier(46112)
        m_ok.train()
        m_ok.state_encoder.eval()
        m_ok.critic[0].eval()
        expected_modes = [(mod, mod.training) for mod in m_ok.modules()]
        trajs_ok = _make_synthetic_trajectories(m_ok, n_episodes=8, steps_per_ep=4, seed=46112)
        res_ok = ppo.run_critic_warmup(m_ok, trajs_ok, epochs=2, batch_size=16, lr=5e-3)
        self.assertGreater(res_ok["updates_executed"], 0)
        self.assertEqual(res_ok["actor_max_logp_delta"], 0.0)
        self.assertEqual([(mod, mod.training) for mod in m_ok.modules()], expected_modes)
        for n, p in m_ok.named_parameters():
            if n.startswith("critic."):
                self.assertIsNone(p.grad, f"residual warm-up grad found on {n}")

    def test_12_r46_fix4_ppo_keyboard_interrupt_full_transaction_rollback(self):
        from copy import deepcopy
        import random
        import numpy as np

        def _assert_opt_state_equal(actual_sd, expected_sd):
            self.assertEqual(actual_sd["param_groups"], expected_sd["param_groups"])
            self.assertEqual(set(actual_sd["state"].keys()), set(expected_sd["state"].keys()))
            for k in expected_sd["state"]:
                act_s = actual_sd["state"][k]
                exp_s = expected_sd["state"][k]
                self.assertEqual(set(act_s.keys()), set(exp_s.keys()))
                for sk in exp_s:
                    if isinstance(exp_s[sk], torch.Tensor):
                        self.assertTrue(torch.equal(act_s[sk], exp_s[sk]), f"opt state mismatch at {k}.{sk}")
                    else:
                        self.assertEqual(act_s[sk], exp_s[sk])

        # --- Test A + B + C: real Adam update on step 1, KeyboardInterrupt on step 2 ---
        model = _make_synth_hier(46121)
        trajs = _make_synthetic_trajectories(model, n_episodes=4, steps_per_ep=4, seed=46121)
        ext_opt = torch.optim.Adam(model.parameters(), lr=5e-3)

        # Mixed root & submodule train/eval modes + pre-set concrete & None .grad
        model.train()
        model.state_encoder.eval()
        model.critic[0].eval()
        model.critic[2].weight.grad = torch.full_like(model.critic[2].weight, 0.375)
        model.action_bias.weight.grad = torch.full_like(model.action_bias.weight, -0.625)
        model.critic[0].weight.grad = None

        cfg = ppo.PPOConfig(
            min_episodes=4,
            ppo_epochs=2,
            batch_size=8,
            lr=5e-3,
            max_updates=20,
            target_kl=10.0,
            category_mix_eps=0.10,
            seed=46121,
        )
        updater = ppo.PPOUpdater(model, cfg)
        updater.total_updates_executed = 7

        # Snapshot all 10 states + expected future RNG sequences
        torch.manual_seed(91919)
        random.seed(91919)
        np.random.seed(91919)
        saved_state = deepcopy(model.state_dict())
        saved_opt_state = deepcopy(ext_opt.state_dict())
        saved_req_grad = {n: p.requires_grad for n, p in model.named_parameters()}
        saved_grads = {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in model.named_parameters()}
        saved_modes = [(mod, mod.training) for mod in model.modules()]
        saved_torch_rng = torch.get_rng_state().clone()
        saved_cuda_rng = [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None
        saved_py_rng = random.getstate()
        saved_np_rng = np.random.get_state()

        exp_t = torch.rand(4).clone()
        exp_p = random.random()
        exp_n = float(np.random.rand())
        torch.set_rng_state(saved_torch_rng)
        random.setstate(saved_py_rng)
        np.random.set_state(saved_np_rng)

        orig_opt_step = ext_opt.step
        step_info = {
            "calls": 0,
            "step1_mutated_weights": False,
            "step1_opt_state_len": 0,
            "step1_py_rng_mutated": False,
            "step1_np_rng_mutated": False,
        }

        def _wrapped_step(*args, **kwargs):
            step_info["calls"] += 1
            if step_info["calls"] == 1:
                out = orig_opt_step(*args, **kwargs)
                # Actively consume global Python, NumPy, and (if available) CUDA RNGs
                _ = random.random()
                _ = float(np.random.rand())
                if torch.cuda.is_available():
                    _ = torch.rand(1, device="cuda")
                step_info["step1_py_rng_mutated"] = random.getstate() != saved_py_rng
                cur_np_mid = np.random.get_state()
                step_info["step1_np_rng_mutated"] = (
                    cur_np_mid[2] != saved_np_rng[2] or not np.array_equal(cur_np_mid[1], saved_np_rng[1])
                )
                # Prove real Adam step mutated weights & populated Adam state (momentum/variance)
                step_info["step1_mutated_weights"] = any(
                    not torch.equal(model.state_dict()[k], saved_state[k]) for k in saved_state
                )
                step_info["step1_opt_state_len"] = len(ext_opt.state_dict()["state"])
                return out
            raise KeyboardInterrupt("simulated user Ctrl-C on Adam step 2")

        ext_opt.step = _wrapped_step
        try:
            with self.assertRaises(KeyboardInterrupt):
                updater.update(trajs, optimizer=ext_opt)
        finally:
            ext_opt.step = orig_opt_step

        # Test A proof: >= 1 real Adam update executed AND global Python/NumPy RNGs consumed before interrupt
        self.assertEqual(step_info["calls"], 2)
        self.assertTrue(step_info["step1_mutated_weights"], "expected step 1 to mutate model weights")
        self.assertGreater(step_info["step1_opt_state_len"], 0, "expected step 1 to populate Adam state")
        self.assertTrue(step_info["step1_py_rng_mutated"], "expected step 1 to consume Python random RNG")
        self.assertTrue(step_info["step1_np_rng_mutated"], "expected step 1 to consume NumPy RNG")

        # Test B proof: all 10 states restored bit-for-bit
        cur_state = model.state_dict()
        self.assertEqual(set(cur_state.keys()), set(saved_state.keys()))
        for k in saved_state:
            self.assertTrue(torch.equal(cur_state[k], saved_state[k]), f"state_dict mismatch at {k}")
        _assert_opt_state_equal(ext_opt.state_dict(), saved_opt_state)
        self.assertEqual(updater.total_updates_executed, 7)
        self.assertEqual({n: p.requires_grad for n, p in model.named_parameters()}, saved_req_grad)
        for n, p in model.named_parameters():
            exp_g = saved_grads[n]
            if exp_g is None:
                self.assertIsNone(p.grad, f"expected grad=None for {n}")
            else:
                self.assertIsNotNone(p.grad, f"expected Tensor grad for {n}")
                self.assertTrue(torch.equal(p.grad, exp_g), f"grad mismatch for {n}")
        self.assertEqual([(mod, mod.training) for mod in model.modules()], saved_modes)
        self.assertTrue(torch.equal(torch.get_rng_state(), saved_torch_rng))
        if saved_cuda_rng is not None:
            for cur_s, exp_s in zip(torch.cuda.get_rng_state_all(), saved_cuda_rng):
                self.assertTrue(torch.equal(cur_s, exp_s))
        self.assertEqual(random.getstate(), saved_py_rng)
        cur_np_rng = np.random.get_state()
        self.assertEqual(cur_np_rng[0], saved_np_rng[0])
        self.assertTrue(np.array_equal(cur_np_rng[1], saved_np_rng[1]))
        self.assertEqual(cur_np_rng[2], saved_np_rng[2])
        self.assertEqual(cur_np_rng[3], saved_np_rng[3])
        self.assertEqual(cur_np_rng[4], saved_np_rng[4])

        # Test C proof: subsequent Torch, Python, NumPy random draws match pre-saved expectations
        self.assertTrue(torch.equal(torch.rand(4), exp_t))
        self.assertEqual(random.random(), exp_p)
        self.assertEqual(float(np.random.rand()), exp_n)

        # --- Test D: success path non-regression (whitelist + KL early stop) ---
        m_ok = _make_synth_hier(46122)
        trajs_ok = _make_synthetic_trajectories(m_ok, n_episodes=4, steps_per_ep=4, seed=46122)
        wl = ["category_head.weight", "category_head.bias", "critic.2.weight", "critic.2.bias"]
        cfg_ok = ppo.PPOConfig(
            min_episodes=4,
            ppo_epochs=2,
            batch_size=8,
            lr=1e-3,
            max_updates=20,
            target_kl=10.0,
            category_mix_eps=0.10,
            param_whitelist=wl,
            seed=46122,
        )
        upd_ok = ppo.PPOUpdater(m_ok, cfg_ok)
        res_ok = upd_ok.update(trajs_ok)
        self.assertEqual(res_ok["updates_executed"], 4)
        self.assertEqual(res_ok["total_updates_executed"], 4)
        self.assertFalse(res_ok["early_stopped_kl"])
        self.assertGreater(res_ok["param_deltas"]["category_head.weight"], 0.0)
        for name, delta in res_ok["param_deltas"].items():
            if name not in wl:
                self.assertEqual(delta, 0.0, f"non-whitelisted param mutated: {name}")

        # KL early-stop non-regression
        m_kl = _make_synth_hier(46123)
        trajs_kl = _make_synthetic_trajectories(m_kl, n_episodes=4, steps_per_ep=4, seed=46123)
        cfg_kl = ppo.PPOConfig(
            min_episodes=4,
            ppo_epochs=3,
            batch_size=8,
            lr=5e-2,
            max_updates=20,
            target_kl=1e-5,
            category_mix_eps=0.10,
            seed=46123,
        )
        res_kl = ppo.PPOUpdater(m_kl, cfg_kl).update(trajs_kl)
        self.assertTrue(res_kl["early_stopped_kl"])
        self.assertGreaterEqual(res_kl["updates_executed"], 1)
        self.assertLess(res_kl["updates_executed"], 6)

    def test_13_r46_fix5_checkpoint_atomic_write_failure_rollback(self):
        from copy import deepcopy
        import hashlib
        import os
        import random
        from unittest.mock import patch
        import numpy as np

        def _sha256_bytes(path: Path) -> tuple[str, bytes]:
            data = path.read_bytes()
            return hashlib.sha256(data).hexdigest(), data

        def _assert_opt_equal(actual_sd, expected_sd):
            self.assertEqual(actual_sd["param_groups"], expected_sd["param_groups"])
            self.assertEqual(set(actual_sd["state"].keys()), set(expected_sd["state"].keys()))
            for k in expected_sd["state"]:
                for sk, sv in expected_sd["state"][k].items():
                    av = actual_sd["state"][k][sk]
                    if isinstance(sv, torch.Tensor):
                        self.assertTrue(torch.equal(av, sv))
                    else:
                        self.assertEqual(av, sv)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # --- Test A: mid-write torch.save failure (existing target preserved + non-existent target not created) ---
            m_a = _make_synth_hier(46131)
            trajs_a = _make_synthetic_trajectories(m_a, n_episodes=4, steps_per_ep=4, seed=46131)
            opt_a = torch.optim.Adam(m_a.parameters(), lr=5e-3)
            cfg_a = ppo.PPOConfig(
                min_episodes=4, ppo_epochs=1, batch_size=8, lr=5e-3,
                max_updates=10, target_kl=10.0, category_mix_eps=0.10, seed=46131,
            )
            upd_a = ppo.PPOUpdater(m_a, cfg_a)
            upd_a.total_updates_executed = 3

            existing_ckpt = td_path / "existing_target.pt"
            existing_ckpt.write_bytes(b"ORIGINAL_VALID_CHECKPOINT_SENTINEL_CONTENT_V4")
            orig_hash_a, orig_bytes_a = _sha256_bytes(existing_ckpt)

            torch.manual_seed(77131)
            random.seed(77131)
            np.random.seed(77131)
            saved_state_a = deepcopy(m_a.state_dict())
            saved_opt_a = deepcopy(opt_a.state_dict())
            saved_t_rng_a = torch.get_rng_state().clone()
            saved_py_rng_a = random.getstate()
            saved_np_rng_a = np.random.get_state()

            step_counter_a = {"n": 0}
            orig_step_a = opt_a.step

            def _counting_step_a(*args, **kwargs):
                step_counter_a["n"] += 1
                _ = random.random()
                _ = float(np.random.rand())
                return orig_step_a(*args, **kwargs)

            def _failing_torch_save(obj, f, *args, **kwargs):
                # Write partial corrupt bytes into the temp file, then fail mid-write
                if hasattr(f, "write"):
                    f.write(b"PARTIAL_CORRUPT_DATA")
                    f.flush()
                raise OSError("simulated mid-write disk error")

            opt_a.step = _counting_step_a
            try:
                with patch.object(ppo.torch, "save", side_effect=_failing_torch_save):
                    with self.assertRaisesRegex(OSError, "simulated mid-write disk error"):
                        upd_a.update(
                            trajs_a, optimizer=opt_a,
                            save_checkpoint_path=existing_ckpt, deck_signature="sig_r46_fix5",
                        )
            finally:
                opt_a.step = orig_step_a

            self.assertGreaterEqual(step_counter_a["n"], 1)
            for k in saved_state_a:
                self.assertTrue(torch.equal(m_a.state_dict()[k], saved_state_a[k]))
            _assert_opt_equal(opt_a.state_dict(), saved_opt_a)
            self.assertEqual(upd_a.total_updates_executed, 3)
            self.assertTrue(torch.equal(torch.get_rng_state(), saved_t_rng_a))
            self.assertEqual(random.getstate(), saved_py_rng_a)
            self.assertTrue(np.array_equal(np.random.get_state()[1], saved_np_rng_a[1]))
            after_hash_a, after_bytes_a = _sha256_bytes(existing_ckpt)
            self.assertEqual(after_hash_a, orig_hash_a)
            self.assertEqual(after_bytes_a, orig_bytes_a)
            self.assertEqual([p.name for p in td_path.iterdir()], ["existing_target.pt"])

            # Non-existent target: mid-write failure must leave neither target nor temp file
            missing_ckpt = td_path / "never_created.pt"
            with patch.object(ppo.torch, "save", side_effect=_failing_torch_save):
                with self.assertRaisesRegex(OSError, "simulated mid-write disk error"):
                    upd_a.update(
                        trajs_a, optimizer=opt_a,
                        save_checkpoint_path=missing_ckpt, deck_signature="sig_r46_fix5",
                    )
            self.assertFalse(missing_ckpt.exists())
            self.assertEqual([p.name for p in td_path.iterdir()], ["existing_target.pt"])

            # --- Test B: os.replace atomic replacement failure ---
            m_b = _make_synth_hier(46132)
            trajs_b = _make_synthetic_trajectories(m_b, n_episodes=4, steps_per_ep=4, seed=46132)
            opt_b = torch.optim.Adam(m_b.parameters(), lr=5e-3)
            cfg_b = ppo.PPOConfig(
                min_episodes=4, ppo_epochs=1, batch_size=8, lr=5e-3,
                max_updates=10, target_kl=10.0, category_mix_eps=0.10, seed=46132,
            )
            upd_b = ppo.PPOUpdater(m_b, cfg_b)
            upd_b.total_updates_executed = 5

            torch.manual_seed(77132)
            random.seed(77132)
            np.random.seed(77132)
            saved_state_b = deepcopy(m_b.state_dict())
            saved_opt_b = deepcopy(opt_b.state_dict())
            saved_t_rng_b = torch.get_rng_state().clone()
            saved_py_rng_b = random.getstate()
            saved_np_rng_b = np.random.get_state()

            step_counter_b = {"n": 0}
            orig_step_b = opt_b.step

            def _counting_step_b(*args, **kwargs):
                step_counter_b["n"] += 1
                _ = random.random()
                _ = float(np.random.rand())
                return orig_step_b(*args, **kwargs)

            opt_b.step = _counting_step_b
            try:
                with patch.object(ppo.os, "replace", side_effect=OSError("simulated atomic replace failure")):
                    with self.assertRaisesRegex(OSError, "simulated atomic replace failure"):
                        upd_b.update(
                            trajs_b, optimizer=opt_b,
                            save_checkpoint_path=existing_ckpt, deck_signature="sig_r46_fix5",
                        )
            finally:
                opt_b.step = orig_step_b

            self.assertGreaterEqual(step_counter_b["n"], 1)
            for k in saved_state_b:
                self.assertTrue(torch.equal(m_b.state_dict()[k], saved_state_b[k]))
            _assert_opt_equal(opt_b.state_dict(), saved_opt_b)
            self.assertEqual(upd_b.total_updates_executed, 5)
            self.assertTrue(torch.equal(torch.get_rng_state(), saved_t_rng_b))
            self.assertEqual(random.getstate(), saved_py_rng_b)
            self.assertTrue(np.array_equal(np.random.get_state()[1], saved_np_rng_b[1]))
            after_hash_b, after_bytes_b = _sha256_bytes(existing_ckpt)
            self.assertEqual(after_hash_b, orig_hash_a)
            self.assertEqual(after_bytes_b, orig_bytes_a)
            self.assertEqual([p.name for p in td_path.iterdir()], ["existing_target.pt"])

            # --- Test C: success path atomic save + arena.load_checkpoint() compatibility ---
            m_ok = _make_synth_hier(46133)
            trajs_ok = _make_synthetic_trajectories(m_ok, n_episodes=4, steps_per_ep=4, seed=46133)
            cfg_ok = ppo.PPOConfig(
                min_episodes=4, ppo_epochs=1, batch_size=8, lr=2e-3,
                max_updates=10, target_kl=10.0, category_mix_eps=0.10, seed=46133,
            )
            upd_ok = ppo.PPOUpdater(m_ok, cfg_ok)
            res_ok = upd_ok.update(
                trajs_ok, save_checkpoint_path=existing_ckpt, deck_signature="sig_r46_fix5",
            )
            self.assertEqual(res_ok["updates_executed"], 2)
            self.assertEqual(res_ok["total_updates_executed"], 2)
            self.assertEqual([p.name for p in td_path.iterdir()], ["existing_target.pt"])

            loaded_ckpt = arena.load_checkpoint(existing_ckpt, deck_signature="sig_r46_fix5")
            self.assertEqual(loaded_ckpt["arena_version"], arena.HIERARCHICAL_FORMAT_VERSION)
            self.assertEqual(loaded_ckpt["policy_arch_version"], arena.POLICY_ARCH_HIERARCHICAL_V1)
            self.assertEqual(loaded_ckpt["feature_schema_version"], arena.FEATURE_SCHEMA_V2)
            self.assertEqual(loaded_ckpt["deck_signature"], "sig_r46_fix5")
            for k, v in m_ok.state_dict().items():
                self.assertTrue(torch.equal(loaded_ckpt["model"][k], v), f"loaded ckpt mismatch at {k}")


class CycleResumeTests(unittest.TestCase):
    def test_dual_adam_resume_preserves_moments_and_rejects_bad_state(self):
        from copy import deepcopy
        tools_dir = str(Path(__file__).resolve().parents[2] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import r47_c4_ppo_update as updater
        for role in ("actor", "critic"):
            param = torch.nn.Parameter(torch.zeros(3))
            opt = torch.optim.Adam([param], lr=7.5e-5)
            sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=1.0)
            state = opt.state_dict()
            state["state"][0] = dict(step=torch.tensor(5.), exp_avg=torch.ones(3),
                                     exp_avg_sq=torch.ones(3) * 2)
            clock = dict(sched.state_dict(), last_epoch=2, _step_count=3)
            key = role + "_optimizer_state_dict"
            saved = {key: state, role + "_scheduler_state_dict": clock}
            updater.restore_cycle_state(opt, sched, saved, role)
            self.assertEqual(sched.state_dict(), clock)
            updater._assert_optimizer_state_equal(opt.state_dict(), state, role)
            for field, value in (("step", torch.tensor(0.)), ("exp_avg", torch.ones(4)),
                                 ("exp_avg_sq", -torch.ones(3)), ("exp_avg", torch.full((3,), float("nan")))):
                bad = deepcopy(saved)
                bad[key]["state"][0][field] = value
                with self.assertRaises(ValueError):
                    updater.restore_cycle_state(opt, sched, bad, role)
            updater._assert_optimizer_state_equal(opt.state_dict(), state, role)


class ProductionAdmissionBindingTests(unittest.TestCase):
    """Verify production PPOUpdater call paths enforce admission binding before any parameter update."""

    def test_quarter_mirror_changes_only_opposing_deck(self):
        from collections import Counter
        tools_dir = str(Path(__file__).resolve().parents[2] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from r47_c4_collect import build_c4_1024_schedule as schedule
        opts = dict(games_per_cell=32, deck_names=["tuizi", "xingta"])
        a, b = schedule(**opts), schedule(**opts, mirror_quarter=True)
        mirrors = Counter()
        for left, right in zip(a, b, strict=True):
            self.assertNotEqual(*left["decks"])
            if left != right:
                deck = left["learner_deck"]
                self.assertEqual(right, dict(left, decks=[deck, deck], deck_assignment="mirror_" + deck))
                mirrors[right["cell_id"]] += 1
        self.assertEqual(mirrors, {cell: 8 for cell in range(1, 17)})
        for bad in (dict(games_per_cell=5), dict(deck_names=["x", "x"])):
            with self.assertRaises(ValueError):
                schedule(**bad, mirror_quarter=True)

    def test_require_explicit_gates_rejects_missing_or_legacy_manifest_without_mutating_weights(self):
        import copy
        import hashlib
        m = _make_synth_hier(46200)
        before = copy.deepcopy(m.state_dict())
        trajs = _make_synthetic_trajectories(m, n_episodes=4, steps_per_ep=4, seed=46200)
        cfg = ppo.PPOConfig(
            min_episodes=4, ppo_epochs=1, batch_size=8, lr=2e-3,
            max_updates=10, target_kl=10.0, category_mix_eps=0.10, seed=46200,
            max_clip_fraction=1.0, ratio_min_bound=0.0, ratio_max_bound=100.0,
            max_value_loss=100.0, max_actor_grad_norm_gate=100.0, max_critic_grad_norm_gate=100.0,
            max_actor_param_delta=1.0, max_critic_param_delta=1.0,
            require_explicit_gates=True,
        )
        upd = ppo.PPOUpdater(m, cfg)
        # 1. Production call omitting rollout_manifest_path -> blocked before update!
        with self.assertRaisesRegex(ppo.PPOUpdateGateError, "rollout manifest_path required"):
            upd.update(trajs)
        for k, v in m.state_dict().items():
            self.assertTrue(torch.equal(before[k], v))

        # 2. Dict bypass must not be accepted by formal PPOUpdater
        with self.assertRaises(TypeError):
            upd.update(trajs, rollout_manifest={"ppo_admissible": True})

        # 3. Legacy layered-v2 manifest without independent audit file -> blocked before update!
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "manifest.json"
            raw = json.dumps({"ppo_admissible": True, "gate_version": "layered-v2"}).encode()
            mp.write_bytes(raw)
            with self.assertRaisesRegex(ppo.PPOUpdateGateError, "independent audit_manifest_path required"):
                upd.update(trajs, rollout_manifest_path=mp)

            # 4. Positive + negative closed-loop: valid bound manifest + audit passes, relabeled old manifest fails!
            afp = gate.admission_fingerprint()
            good_raw = json.dumps({
                "ppo_admissible": True,
                "gate_version": gate.LAYERED_V2_VERSION,
                "audit_fingerprint": afp,
                "total_episodes": 4,
                "total_transitions": 16,
            }).encode()
            good_mp = Path(td) / "good_manifest.json"
            good_mp.write_bytes(good_raw)
            good_sha = hashlib.sha256(good_raw).hexdigest()
            aud_raw = json.dumps({
                "admitted": True,
                "replay_verified": True,
                "gate_version": gate.LAYERED_V2_VERSION,
                "audit_fingerprint": afp,
                "manifest_sha256": good_sha,
                "trajectories_digest": gate.trajectories_digest(trajs),
                "episodes": 4,
                "transitions": 16,
            }).encode()
            aud_p = Path(td) / "independent_audit_manifest.json"
            aud_p.write_bytes(aud_raw)
            aud_sha = hashlib.sha256(aud_raw).hexdigest()
            diag = upd.validate_update_inputs(
                trajs,
                rollout_manifest_path=good_mp,
                audit_manifest_path=aud_p,
                expected_audit_sha256=aud_sha,
                expected_audit_fingerprint=afp,
                require_admission_binding=True,
            )
            self.assertEqual(diag["total_transitions"], 16)

            # P0: replay_verified=False audit manifest MUST be rejected by PPOUpdater
            noreplay_raw = json.dumps({
                "admitted": True,
                "replay_verified": False,
                "gate_version": gate.LAYERED_V2_VERSION,
                "audit_fingerprint": afp,
                "manifest_sha256": good_sha,
                "trajectories_digest": gate.trajectories_digest(trajs),
                "episodes": 4,
                "transitions": 16,
            }).encode()
            noreplay_p = Path(td) / "noreplay_audit.json"
            noreplay_p.write_bytes(noreplay_raw)
            noreplay_sha = hashlib.sha256(noreplay_raw).hexdigest()
            with self.assertRaisesRegex(ppo.PPOUpdateGateError, "replay_verified must be True"):
                upd.validate_update_inputs(
                    trajs,
                    rollout_manifest_path=good_mp,
                    audit_manifest_path=noreplay_p,
                    expected_audit_sha256=noreplay_sha,
                    expected_audit_fingerprint=afp,
                    require_admission_binding=True,
                )

            # P1: Mutating trajectory seed (e.g. to 9123456) MUST fail trajectories_digest check
            mut_trajs = copy.deepcopy(trajs)
            mut_meta = rlc.RLEpisodeMeta(
                episode_id=mut_trajs[0].meta.episode_id,
                seat=mut_trajs[0].meta.seat,
                model_sha256=mut_trajs[0].meta.model_sha256,
                policy_arch_version=mut_trajs[0].meta.policy_arch_version,
                feature_schema_version=mut_trajs[0].meta.feature_schema_version,
                seed=9123456,
                opponent_id=mut_trajs[0].meta.opponent_id,
                game_result=mut_trajs[0].meta.game_result,
                category_mix_eps=mut_trajs[0].meta.category_mix_eps,
            )
            mut_trajs[0] = rlc.RLTrajectory(
                meta=mut_meta, transitions=mut_trajs[0].transitions,
                gamma=mut_trajs[0].gamma, lam=mut_trajs[0].lam,
                use_env_step_discount=mut_trajs[0].use_env_step_discount,
            )
            with self.assertRaisesRegex(ppo.PPOUpdateGateError, "trajectories_digest mismatch"):
                upd.validate_update_inputs(
                    mut_trajs,
                    rollout_manifest_path=good_mp,
                    audit_manifest_path=aud_p,
                    expected_audit_sha256=aud_sha,
                    expected_audit_fingerprint=afp,
                    require_admission_binding=True,
                )

            relabeled_mp = Path(td) / "relabeled_old_manifest.json"
            relabeled_mp.write_bytes(json.dumps({
                "ppo_admissible": True,
                "gate_version": gate.LAYERED_V2_VERSION,
                "audit_fingerprint": afp,
                "total_episodes": 1024,
                "total_transitions": 52896,
            }).encode())
            with self.assertRaisesRegex(ppo.PPOUpdateGateError, "rollout manifest sha256 mismatch"):
                upd.update(
                    trajs,
                    rollout_manifest_path=relabeled_mp,
                    audit_manifest_path=aud_p,
                    expected_audit_sha256=aud_sha,
                    expected_audit_fingerprint=afp,
                    require_admission_binding=True,
                )
        for k, v in m.state_dict().items():
            self.assertTrue(torch.equal(before[k], v))

    def test_full_optimizer_tensor_param_group_scheduler_and_counter_rollback(self):
        """Verify rollback restores non-empty Adam exp_avg/exp_avg_sq/step tensors, param_groups, schedulers & counter."""
        import copy
        import hashlib

        torch.manual_seed(46201)
        m = arena.ArenaNet(
            card_vocab=_make_synth_hier(46201).card_vocab,
            action_encoding=arena.ACTION_ENCODING_VERSION,
            feature_schema_version=arena.FEATURE_SCHEMA_V2,
            policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
            independent_critic_encoder=True,
        ).eval()
        trajs1 = _make_synthetic_trajectories(m, n_episodes=4, steps_per_ep=4, seed=46201)
        ao, co = ppo.build_dual_optimizers(m, actor_lr=1e-3, critic_lr=1e-3)
        asched = torch.optim.lr_scheduler.StepLR(ao, step_size=1, gamma=0.9)
        csched = torch.optim.lr_scheduler.StepLR(co, step_size=1, gamma=0.9)
        cfg = ppo.PPOConfig(
            min_episodes=4, ppo_epochs=1, batch_size=8,
            max_updates=10, target_kl=10.0, category_mix_eps=0.10, seed=46201,
            max_clip_fraction=1.0, ratio_min_bound=0.0, ratio_max_bound=100.0,
            max_value_loss=100.0, max_actor_grad_norm_gate=100.0, max_critic_grad_norm_gate=100.0,
            max_actor_param_delta=1.0, max_critic_param_delta=1.0,
            require_explicit_gates=True,
        )
        upd = ppo.PPOUpdater(m, cfg)

        def _write_bound(td_p: Path, tag: str, ts: list[rlc.RLTrajectory]):
            afp = gate.admission_fingerprint()
            mp = td_p / f"man_{tag}.json"
            mraw = json.dumps({
                "ppo_admissible": True,
                "gate_version": gate.LAYERED_V2_VERSION,
                "audit_fingerprint": afp,
                "total_episodes": len(ts),
                "total_transitions": sum(len(t.transitions) for t in ts),
            }).encode()
            mp.write_bytes(mraw)
            msha = hashlib.sha256(mraw).hexdigest()
            ap = td_p / f"aud_{tag}.json"
            araw = json.dumps({
                "admitted": True,
                "replay_verified": True,
                "gate_version": gate.LAYERED_V2_VERSION,
                "audit_fingerprint": afp,
                "manifest_sha256": msha,
                "trajectories_digest": gate.trajectories_digest(ts),
                "episodes": len(ts),
                "transitions": sum(len(t.transitions) for t in ts),
            }).encode()
            ap.write_bytes(araw)
            asha = hashlib.sha256(araw).hexdigest()
            return mp, ap, asha, afp

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # First real update to populate non-empty Adam exp_avg / exp_avg_sq / step tensors and scheduler state
            mp1, ap1, asha1, afp = _write_bound(td_p, "1", trajs1)
            res1 = upd.update(
                trajs1,
                actor_optimizer=ao, critic_optimizer=co,
                actor_scheduler=asched, critic_scheduler=csched,
                rollout_manifest_path=mp1, audit_manifest_path=ap1,
                expected_audit_sha256=asha1, expected_audit_fingerprint=afp,
                require_admission_binding=True,
            )
            self.assertGreater(res1["updates_executed"], 0)
            self.assertTrue(len(ao.state_dict()["state"]) > 0 and len(co.state_dict()["state"]) > 0)

            # Snapshot COMPLETE state AFTER update 1 (non-empty optimizer tensors, param_groups, schedulers, counter)
            sd_snap = copy.deepcopy(m.state_dict())
            ao_snap = copy.deepcopy(ao.state_dict())
            co_snap = copy.deepcopy(co.state_dict())
            asched_snap = copy.deepcopy(asched.state_dict())
            csched_snap = copy.deepcopy(csched.state_dict())
            updates_snap = upd.total_updates_executed

            # Second update on fresh trajectories for the updated model, injecting NaN after step 1
            trajs2 = _make_synthetic_trajectories(m, n_episodes=4, steps_per_ep=4, seed=46202)
            mp2, ap2, asha2, _ = _write_bound(td_p, "2", trajs2)
            with self.assertRaisesRegex(ppo.PPOUpdateGateError, "non-finite"):
                upd.update(
                    trajs2,
                    actor_optimizer=ao, critic_optimizer=co,
                    actor_scheduler=asched, critic_scheduler=csched,
                    rollout_manifest_path=mp2, audit_manifest_path=ap2,
                    expected_audit_sha256=asha2, expected_audit_fingerprint=afp,
                    require_admission_binding=True,
                    _inject_nan_after_step=1,
                )

            # Bitwise exact verification of model, EVERY optimizer state tensor, param_groups, schedulers, counter
            self.assertEqual(upd.total_updates_executed, updates_snap)
            self.assertEqual(set(m.state_dict().keys()), set(sd_snap.keys()))
            for k, v in sd_snap.items():
                self.assertTrue(torch.equal(m.state_dict()[k], v), f"model tensor mismatch: {k}")
            for name, opt, snap in (("actor_opt", ao, ao_snap), ("critic_opt", co, co_snap)):
                cur = opt.state_dict()
                self.assertEqual(cur["param_groups"], snap["param_groups"], f"{name} param_groups mismatch")
                self.assertEqual(set(cur["state"].keys()), set(snap["state"].keys()), f"{name} state keys mismatch")
                for pid, exp_entry in snap["state"].items():
                    act_entry = cur["state"][pid]
                    self.assertEqual(set(act_entry.keys()), set(exp_entry.keys()))
                    for sk, ev in exp_entry.items():
                        av = act_entry[sk]
                        if isinstance(ev, torch.Tensor):
                            self.assertTrue(torch.equal(av, ev), f"{name} state[{pid}][{sk}] tensor mismatch")
                        else:
                            self.assertEqual(av, ev, f"{name} state[{pid}][{sk}] value mismatch")
            self.assertEqual(asched.state_dict(), asched_snap)
            self.assertEqual(csched.state_dict(), csched_snap)

    def test_overwrite_protection_and_dynamic_metadata_helpers(self):
        """Verify all entry points refuse to overwrite existing outputs and compute dynamic config/embedding deltas."""
        import sys
        tools_dir = str(Path(__file__).resolve().parents[2] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import r47_c4_collect as c4c
        import r47_independent_rollout_audit as aud
        import r47_c4_ppo_update as c4u
        import r48_tx_heldout_eval as ev

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Clean dirs pass
            c4c.assert_clean_collect_out_dir(td_p / "c_clean")
            aud.assert_clean_audit_dir(td_p / "a_clean")
            c4u.assert_clean_update_out_dir(td_p / "u_clean", candidate_name="cand.pt", snapshot_name="snap.pt")
            ev.assert_clean_eval_dir(td_p / "e_clean")

            # Existing deliverables fail closed
            (td_p / "c_dirty").mkdir()
            (td_p / "c_dirty" / "manifest.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                c4c.assert_clean_collect_out_dir(td_p / "c_dirty")

            (td_p / "a_dirty").mkdir()
            (td_p / "a_dirty" / "independent_audit_manifest.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                aud.assert_clean_audit_dir(td_p / "a_dirty")

            (td_p / "u_dirty" / "checkpoints").mkdir(parents=True)
            (td_p / "u_dirty" / "checkpoints" / "cand.pt").write_bytes(b"x")
            with self.assertRaises(FileExistsError):
                c4u.assert_clean_update_out_dir(td_p / "u_dirty", candidate_name="cand.pt", snapshot_name="snap.pt")

            (td_p / "e_dirty").mkdir()
            (td_p / "e_dirty" / "eval-summary.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                ev.assert_clean_eval_dir(td_p / "e_dirty")

        # Dynamic config scales cleanly with actual transition count (not hardcoded 1024/52896/828)
        self.assertEqual(c4u.build_frozen_c4_config(100)["category_mix_eps"], 0.0)
        self.assertEqual(c4u.build_frozen_c4_config(100, category_mix_eps=0.05)["category_mix_eps"], 0.05)
        for bad in (-0.05, 0.5, float("nan")):
            with self.assertRaises(ValueError):
                c4u.build_frozen_c4_config(100, category_mix_eps=bad)
        cfg256 = c4u.build_frozen_c4_config(14000, seed=498501, stage="R48-TX-0001", update_cycle=1, source_label="tx_init")
        self.assertEqual(cfg256["stage"], "R48-TX-0001")
        self.assertEqual(cfg256["update_cycle"], 1)
        self.assertEqual(cfg256["expected_minibatches_per_epoch"], 110)
        self.assertEqual(cfg256["expected_total_minibatches"], 220)
        self.assertGreaterEqual(cfg256["max_updates"], 220)

        # Parent checkpoint provenance extraction must read from parent checkpoint, not rollout manifest
        m = _make_synth_hier(46299)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_mig = td_p / "mig.pt"
            pl = ppo.build_ppo_checkpoint_payload(m, deck_signature="sig_tx", formal_save=False)
            pl["cross_deck_migration"] = {
                "experiment_mode": "cross_deck_migration_init",
                "source_checkpoint_sha256": "a" * 64,
                "provenance": {"git_sha": "d3548d2047e6fb947e9f397ce5a12ce2154aaeb6"},
            }
            ppo.atomic_save_checkpoint(pl, p_mig)
            prov_mig = c4u.extract_parent_checkpoint_provenance(p_mig, "sig_tx")
            self.assertEqual(prov_mig["parent_git_sha"], "d3548d2047e6fb947e9f397ce5a12ce2154aaeb6")
            self.assertEqual(prov_mig["parent_git_sha_source"], "cross_deck_migration.provenance.git_sha")
            self.assertEqual(prov_mig["parent_update_index"], 0)

        # Eval summary separates model / forced / aux_teacher / unexpected_fallback cleanly
        sample_games = [{
            "terminated": True, "truncated": False, "exception": None, "l1_violations": 0,
            "win": 1, "total_rows": 100, "turns": 10, "learner_total_decisions": 50,
            "model_decisions": 20, "forced_decisions": 10, "aux_teacher_decisions": 20,
            "aux_teacher_by_type": {"mulligan": 1, "choose": 19}, "unexpected_fallback_count": 0,
            "repeated_states": 5, "main_total": 10, "main_move": 1, "main_play_event": 0,
            "main_use_act": 1, "main_pass": 3, "illegal_actions": 0, "learner_deck": "tuizi",
            "seat": 1, "turn_order": "first",
        }]
        st = ev.summarize_track(sample_games, ["tuizi", "xingta"])
        bd = st["decision_breakdown"]
        self.assertEqual(bd["learner_total_decisions"], 50)
        self.assertEqual(bd["model_decisions"], 20)
        self.assertEqual(bd["forced_decisions"], 10)
        self.assertEqual(bd["aux_teacher_decisions"], 20)
        self.assertEqual(bd["unexpected_fallback_count"], 0)
        self.assertEqual(bd["aux_teacher_by_type"], {"choose": 19, "mulligan": 1})


if __name__ == "__main__":
    unittest.main()
