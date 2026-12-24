"""R130 unit tests: ArenaNet v2 real-update full transactional rollback & dual-optimizer isolation."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

SIM_DIR = Path(__file__).resolve().parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import arena  # noqa: E402
import ppo_trainer as ppo  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402
from test_r46_ppo_pipeline import _make_synth_hier, _make_synthetic_trajectories  # noqa: E402


def _make_v2_model(seed: int = 130901) -> arena.ArenaNetV2:
    torch.manual_seed(seed)
    vocab = _make_synth_hier(seed).card_vocab
    return arena.ArenaNetV2(
        card_vocab=vocab,
        action_encoding=arena.ACTION_ENCODING_VERSION,
        feature_schema_version=arena.FEATURE_SCHEMA_V2,
        policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
        independent_critic_encoder=True,
        yesno_mode="learned_v1",
    ).eval()


def _write_bound_manifests(td_p: Path, tag: str, ts: list[rlc.RLTrajectory]):
    afp = gate.admission_fingerprint()
    pver = ts[0].transitions[0].policy_version
    mp = td_p / f"man_{tag}.json"
    mraw = json.dumps({
        "ppo_admissible": True,
        "gate_version": gate.LAYERED_V2_VERSION,
        "audit_fingerprint": afp,
        "policy_version": pver,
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
        "policy_version": pver,
        "manifest_sha256": msha,
        "trajectories_digest": gate.trajectories_digest(ts),
        "episodes": len(ts),
        "transitions": sum(len(t.transitions) for t in ts),
    }).encode()
    ap.write_bytes(araw)
    asha = hashlib.sha256(araw).hexdigest()
    return mp, ap, asha, afp


class TestR130ArenaNetV2RollbackAndIsolation(unittest.TestCase):
    def test_v2_dual_optimizer_partition_zero_overlap_zero_omission(self):
        m = _make_v2_model(130901)
        ao, co = ppo.build_dual_optimizers(m, actor_lr=1e-3, critic_lr=1e-3)
        actor_params = [p for g in ao.param_groups for p in g["params"]]
        critic_params = [p for g in co.param_groups for p in g["params"]]
        actor_ids = {id(p) for p in actor_params}
        critic_ids = {id(p) for p in critic_params}
        all_ids = {id(p) for p in m.parameters()}
        self.assertEqual(len(actor_ids & critic_ids), 0, "Actor and Critic params overlap")
        self.assertEqual(actor_ids | critic_ids, all_ids, "Actor/Critic partition omits params")
        # Critic-only step must leave every actor parameter bitwise unchanged
        actor_snap = {n: p.detach().clone() for n, p in m.named_parameters() if id(p) in actor_ids}
        opt_c = torch.optim.AdamW(critic_params, lr=1e-3, weight_decay=1e-2)
        s = torch.randn(4, m.state_dim)
        v = m.critic(m.encode_critic_state(s)).squeeze(-1)
        loss = (v - torch.ones_like(v)).pow(2).mean()
        opt_c.zero_grad()
        loss.backward()
        opt_c.step()
        for n, old_t in actor_snap.items():
            cur_t = dict(m.named_parameters())[n].detach()
            self.assertTrue(torch.equal(cur_t, old_t), f"Actor param mutated by critic step: {n}")

    def test_v2_real_update_and_fault_injection_full_bitwise_rollback(self):
        """Run a real PPO update on ArenaNetV2, populate Adam states/schedulers, then inject NaN and verify exact rollback."""
        m = _make_v2_model(130902)
        trajs1 = _make_synthetic_trajectories(m, n_episodes=4, steps_per_ep=4, seed=130902)
        ao, co = ppo.build_dual_optimizers(m, actor_lr=1e-3, critic_lr=1e-3)
        asched = torch.optim.lr_scheduler.StepLR(ao, step_size=1, gamma=0.9)
        csched = torch.optim.lr_scheduler.StepLR(co, step_size=1, gamma=0.9)
        cfg = ppo.PPOConfig(
            min_episodes=4, ppo_epochs=1, batch_size=8,
            max_updates=10, target_kl=10.0, category_mix_eps=0.10, seed=130902,
            max_clip_fraction=1.0, ratio_min_bound=0.0, ratio_max_bound=100.0,
            max_value_loss=100.0, max_actor_grad_norm_gate=100.0, max_critic_grad_norm_gate=100.0,
            max_actor_param_delta=1.0, max_critic_param_delta=1.0,
            require_explicit_gates=True,
        )
        upd = ppo.PPOUpdater(m, cfg)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mp1, ap1, asha1, afp = _write_bound_manifests(td_p, "1", trajs1)
            res1 = upd.update(
                trajs1,
                actor_optimizer=ao, critic_optimizer=co,
                actor_scheduler=asched, critic_scheduler=csched,
                rollout_manifest_path=mp1, audit_manifest_path=ap1,
                expected_audit_sha256=asha1, expected_audit_fingerprint=afp,
                require_admission_binding=True,
            )
            self.assertGreater(res1["updates_executed"], 0)
            self.assertGreater(len(ao.state_dict()["state"]), 0)
            self.assertGreater(len(co.state_dict()["state"]), 0)

            sd_snap = copy.deepcopy(m.state_dict())
            ao_snap = copy.deepcopy(ao.state_dict())
            co_snap = copy.deepcopy(co.state_dict())
            asched_snap = copy.deepcopy(asched.state_dict())
            csched_snap = copy.deepcopy(csched.state_dict())
            updates_snap = upd.total_updates_executed

            trajs2 = _make_synthetic_trajectories(m, n_episodes=4, steps_per_ep=4, seed=130903)
            mp2, ap2, asha2, _ = _write_bound_manifests(td_p, "2", trajs2)
            with self.assertRaisesRegex(ppo.PPOUpdateGateError, "non-finite") as cm:
                upd.update(
                    trajs2,
                    actor_optimizer=ao, critic_optimizer=co,
                    actor_scheduler=asched, critic_scheduler=csched,
                    rollout_manifest_path=mp2, audit_manifest_path=ap2,
                    expected_audit_sha256=asha2, expected_audit_fingerprint=afp,
                    require_admission_binding=True,
                    _inject_nan_after_step=1,
                )

            # R137: Verify pre-failure step_logs are preserved on both exception and updater
            self.assertGreaterEqual(len(getattr(cm.exception, "step_logs", [])), 1)
            self.assertEqual(cm.exception.step_logs, upd.last_step_logs)
            self.assertEqual(upd.total_updates_executed, updates_snap)
            self.assertEqual(set(m.state_dict().keys()), set(sd_snap.keys()))
            for k, v in sd_snap.items():
                self.assertTrue(torch.equal(m.state_dict()[k], v), f"v2 model tensor mismatch: {k}")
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
                            self.assertTrue(torch.equal(av, ev), f"{name} state[{pid}][{sk}] mismatch")
                        else:
                            self.assertEqual(av, ev, f"{name} state[{pid}][{sk}] value mismatch")
            self.assertEqual(asched.state_dict(), asched_snap)
            self.assertEqual(csched.state_dict(), csched_snap)

    def test_r138_fix_early_exception_preserves_original_error_and_clears_stale_logs(self):
        """P0-01: early exception before step loop must raise original PPOUpdateGateError, rollback cleanly, and clear stale last_step_logs."""
        m = _make_v2_model(138001)
        trajs = _make_synthetic_trajectories(m, n_episodes=4, steps_per_ep=4, seed=138001)
        ao, co = ppo.build_dual_optimizers(m, actor_lr=1e-3, critic_lr=1e-3)
        cfg = ppo.PPOConfig(
            min_episodes=4, ppo_epochs=1, batch_size=8,
            max_updates=10, target_kl=10.0, category_mix_eps=0.10, seed=138001,
            max_clip_fraction=1.0, ratio_min_bound=0.0, ratio_max_bound=100.0,
            max_value_loss=100.0, max_actor_grad_norm_gate=100.0, max_critic_grad_norm_gate=100.0,
            max_actor_param_delta=1.0, max_critic_param_delta=1.0,
            require_explicit_gates=True,
        )
        upd = ppo.PPOUpdater(m, cfg)
        sd0 = copy.deepcopy(m.state_dict())

        # Case 1: Pre-first-update failure (checkpoint identity mismatch) -> must NOT raise UnboundLocalError
        with self.assertRaisesRegex(ppo.PPOUpdateGateError, "checkpoint identity mismatch") as cm1:
            upd.update(
                trajs, actor_optimizer=ao, critic_optimizer=co,
                expected_checkpoint_sha="a" * 64, actual_checkpoint_sha="b" * 64,
            )
        self.assertEqual(getattr(cm1.exception, "step_logs", None), [])
        self.assertEqual(upd.last_step_logs, [])
        self.assertEqual(upd.total_updates_executed, 0)
        for k, v in sd0.items():
            self.assertTrue(torch.equal(m.state_dict()[k], v))

        # Case 2: Early failure AFTER prior history must clear stale last_step_logs
        upd.last_step_logs = [{"stale": True}]
        with self.assertRaisesRegex(ppo.PPOUpdateGateError, "checkpoint identity mismatch") as cm2:
            upd.update(
                trajs, actor_optimizer=ao, critic_optimizer=co,
                expected_checkpoint_sha="a" * 64, actual_checkpoint_sha="c" * 64,
            )
        self.assertEqual(getattr(cm2.exception, "step_logs", None), [])
        self.assertEqual(upd.last_step_logs, [])
        self.assertEqual(upd.total_updates_executed, 0)


if __name__ == "__main__":
    unittest.main()
