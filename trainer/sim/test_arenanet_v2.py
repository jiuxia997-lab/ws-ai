"""No optimizer steps, no Unity process and no historical weight writes."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import torch
import arena
import native_arena as wire
import native_active as active
import ppo_trainer as pp
from test_native_sync import fixture


class NetworkTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng():
            torch.manual_seed(129)
            self.m = arena.ArenaNetV2([str(i) for i in range(79)], feature_schema_version=2,
                                       policy_arch_version="hierarchical_v1",
                                       independent_critic_encoder=True, yesno_mode="learned_v1").eval()
        self.m.placement_mode = self.m.direct_clock_version = 1
        for name in ("placement_pin", "direct_clock_pin"):
            self.m.register_buffer(name, torch.tensor([1]))

    def test_padding_and_permutation(self):
        m = self.m
        rng = torch.Generator().manual_seed(21)
        s = torch.randn(2, m.state_dim, generator=rng)
        x = torch.randn(2, 7, m.action_dim, generator=rng)
        ids = torch.arange(1, 8).expand(2, -1)
        cats = ids % 3

        def output(x, ids, cats, mask, order):
            lp, cp, _, v = m.policy_distribution(s, x, ids, categories=cats, mask=mask)
            raw, _ = m(s, x, ids, mask=mask)
            return raw[:, order], lp[:, order], cp.exp(), v

        mask = torch.ones_like(ids, dtype=torch.bool)
        ref = output(x, ids, cats, mask, slice(None))
        perm = torch.tensor([6, 1, 0, 2, 3, 5, 4])
        other = output(x[:, perm], ids[:, perm], cats[:, perm], mask, perm.argsort())
        pad = torch.nn.functional.pad
        long = output(pad(x, (0, 0, 0, 11), value=float("nan")), pad(ids, (0, 11), value=999),
                      pad(cats, (0, 11), value=-9), pad(mask, (0, 11)), slice(7))
        mixed = torch.tensor([0, 8, 5, 3, 7, 6, 4, 1, 2])
        combined = output(pad(x, (0, 0, 0, 2), value=float("nan"))[:, mixed],
                          pad(ids, (0, 2), value=-1)[:, mixed], pad(cats, (0, 2))[:, mixed],
                          pad(mask, (0, 2))[:, mixed], mixed.argsort()[:7])
        for group in (long, other, combined):
            for lhs, rhs in zip(ref, group):
                torch.testing.assert_close(lhs, rhs, rtol=0, atol=9.99e-7)
        with self.assertRaises(ValueError):
            m(s, x, ids, mask=~mask)

    def test_dual_partition(self):
        ao, co = pp.build_dual_optimizers(self.m)
        a, c = [{id(p) for group in opt.param_groups for p in group["params"]} for opt in (ao, co)]
        self.assertFalse(a & c)
        self.assertEqual(a | c, set(map(id, self.m.parameters())))
        self.m.critic(self.m.encode_critic_state(torch.ones(1, self.m.state_dim))).sum().backward()
        self.assertEqual(c, {id(p) for p in self.m.parameters() if p.grad is not None})

    def test_snapshot_without_update(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "before.pt"
            ao, co = pp.build_dual_optimizers(self.m)
            pp.save_pre_update_snapshot(path, model=self.m, actor_optimizer=ao, critic_optimizer=co,
                                        actor_scheduler=None, critic_scheduler=None, training_config={},
                                        rollout_manifest={}, git_sha="fixture", formal_model_sha256="a"*64,
                                        actor_checkpoint_sha256="b"*64)
            clone = arena.build_model_from_checkpoint(
                pp.build_ppo_checkpoint_payload(self.m, deck_signature="fixture"))
            left, right = pp.build_dual_optimizers(clone, actor_lr=0.1)
            pp.restore_pre_update_snapshot(path, model=clone, actor_optimizer=left, critic_optimizer=right)
            self.assertEqual(left.state_dict(), ao.state_dict())
            self.assertEqual(right.state_dict(), co.state_dict())
            self.assertTrue(all(torch.equal(v, clone.state_dict()[k]) for k, v in self.m.state_dict().items()))

    def test_bridge(self):
        payload = pp.build_ppo_checkpoint_payload(self.m, deck_signature="fixture")
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "v2.pt"
            arena.save_checkpoint(path, payload)
            pin = hashlib.sha256(path.read_bytes()).hexdigest()
            for bad in (None, "0"*64):
                with self.assertRaises(ValueError):
                    wire.load_policy(path, sync_a2=True, v2_sha256=bad)
            model = wire.load_policy(path, sync_a2=True, v2_sha256=pin)
            frames, rows = [], []
            rng = torch.Generator().manual_seed(123)
            for i, (kind, lethal) in enumerate([("clock", False), ("main_action", False),
                                                ("yesno", False), ("yesno", True),
                                                ("choose", True), ("choose", False)], 1):
                f = fixture(kind, lethal=lethal)[2]
                f.update(decision=i)
                result = wire.infer(model, f)
                index = active.sample_sync(result, rng)
                result.update(index=index, action=f["actions"][index], logp=result["log_probs"][index],
                              policy_sha256=pin, version=wire.sync.VERSION, sample_seed=123)
                if lethal:
                    self.assertTrue(result["direct" if kind == "yesno" else "last"])
                frames.append(f)
                rows.append(result)
            self.assertEqual(active.verify_sync_predictions(model, frames, rows, 123, pin), 0.)
            del payload["model"]["query.weight"]
            with self.assertRaises(RuntimeError):
                arena.build_model_from_checkpoint(payload)
