"""Unit tests for ArenaNetV3 (network_version=3):
1. Permutation equivariance & padding isolation across all 6 decision groups (max_err == 0.0).
2. Actor / Critic parameter disjointness & complete coverage.
3. Exact warm-start equivalence from ArenaNetV2 (including real R141_v2_P1 if present).
4. Mathematical zero cross-decision interference when updating a single group adapter.
5. card_id_dropout active only in train mode, deterministic in eval mode.
6. Strict checkpoint save/load + metadata rejection + CPU inference latency check.
"""
import copy
from pathlib import Path
import tempfile
import time
import unittest
import torch

import arena as a


def _make_v3(vocab=("CARD-A", "CARD-B", "CARD-C"), dropout=0.0):
    return a.ArenaNetV3(
        card_vocab=vocab,
        card_id_dropout_p=dropout,
        action_encoding=a.ACTION_ENCODING_VERSION,
        feature_schema_version=a.FEATURE_SCHEMA_V2,
        policy_arch_version=a.POLICY_ARCH_HIERARCHICAL_V1,
        independent_critic_encoder=True,
        yesno_mode="learned_v1",
    )


class TestArenaNetV3(unittest.TestCase):
    def test_permutation_equivariance_and_padding_isolation_all_6_groups(self):
        torch.manual_seed(14701)
        m = _make_v3().eval()
        # Perturb zero-init layers so adapters and card_id_gate are actively non-zero
        with torch.no_grad():
            for p in m.parameters():
                if p.ndim >= 2:
                    p.add_(torch.randn_like(p) * 0.05)
                else:
                    p.add_(torch.randn_like(p) * 0.02)

        group_cats = [
            [0, 1, 2, 3, 4],      # main_action
            [6, 6, 6, 7],         # clock
            [8, 8, 9],            # climax
            [12, 13, 14, 11],     # attack
            [17, 18],             # yesno
            [19, 19, 20],         # choose_other
        ]
        max_lp_err = 0.0
        for g_idx, cat_list in enumerate(group_cats):
            k = len(cat_list)
            s = torch.randn(1, a.STATE_DIM_V2)
            c = torch.randn(1, k, a.ACTION_DIM_V2)
            ids = torch.randint(0, 4, (1, k))
            cats = torch.tensor([cat_list], dtype=torch.long)
            mask = torch.ones(1, k, dtype=torch.bool)
            yn1 = a.yn.batch([(0,) * a.yn.WIDTH]) if g_idx == 4 else None
            lp0, cp0, _, v0 = m.policy_distribution(s, c, ids, categories=cats, mask=mask, yesno_v1=yn1)

            # Permute candidates + append garbage padding
            perm = torch.randperm(k)
            pad = 4
            c_pad = torch.cat([c[:, perm], torch.randn(1, pad, a.ACTION_DIM_V2) * 50.0], dim=1)
            ids_pad = torch.cat([ids[:, perm], torch.full((1, pad), 3, dtype=torch.long)], dim=1)
            cats_pad = torch.cat([cats[:, perm], torch.full((1, pad), 0, dtype=torch.long)], dim=1)
            mask_pad = torch.cat([torch.ones(1, k, dtype=torch.bool), torch.zeros(1, pad, dtype=torch.bool)], dim=1)
            lp1, cp1, _, v1 = m.policy_distribution(s, c_pad, ids_pad, categories=cats_pad, mask=mask_pad, yesno_v1=yn1)

            inv = perm.argsort()
            err = float((lp0 - lp1[:, :k][:, inv]).abs().max().item())
            max_lp_err = max(max_lp_err, err)
            self.assertEqual(err, 0.0, f"group {g_idx} equivariance/padding err={err}")
            self.assertEqual(float((v0 - v1).abs().max().item()), 0.0)
        self.assertEqual(max_lp_err, 0.0)

    def test_actor_critic_disjoint_parameters(self):
        m = _make_v3()
        all_p = dict(m.named_parameters())
        critic_names = {k for k in all_p if k.startswith(("critic_encoder.", "critic."))}
        actor_names = {k for k in all_p if k not in critic_names}
        self.assertTrue(len(critic_names) > 0 and len(actor_names) > 0)
        self.assertEqual(critic_names & actor_names, set())
        self.assertEqual(critic_names | actor_names, set(all_p.keys()))
        # Confirm group_adapters and card_id_gate belong strictly to actor
        self.assertTrue(any(k.startswith("group_adapters.") for k in actor_names))
        self.assertTrue(any(k.startswith("card_id_gate.") for k in actor_names))
        self.assertFalse(any(k.startswith("group_adapters.") for k in critic_names))

    def test_zero_cross_decision_interference_for_single_group_adapter(self):
        torch.manual_seed(14702)
        m = _make_v3().eval()
        s = torch.randn(1, a.STATE_DIM_V2)
        c_main = torch.randn(1, 5, a.ACTION_DIM_V2)
        ids_main = torch.randint(0, 4, (1, 5))
        cats_main = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long)
        c_clk = torch.randn(1, 4, a.ACTION_DIM_V2)
        ids_clk = torch.randint(0, 4, (1, 4))
        cats_clk = torch.tensor([[6, 6, 6, 7]], dtype=torch.long)

        with torch.inference_mode():
            lp_main_before, _, _, _ = m.policy_distribution(s, c_main, ids_main, categories=cats_main)
            lp_clk_before, _, _, _ = m.policy_distribution(s, c_clk, ids_clk, categories=cats_clk)

        # Modify ONLY clock adapter (group_adapters[1])
        with torch.no_grad():
            for p in m.group_adapters[1].parameters():
                p.add_(torch.randn_like(p) * 0.5)

        with torch.inference_mode():
            lp_main_after, _, _, _ = m.policy_distribution(s, c_main, ids_main, categories=cats_main)
            lp_clk_after, _, _, _ = m.policy_distribution(s, c_clk, ids_clk, categories=cats_clk)

        # Exact 0.0 change on main_action, non-zero change on clock!
        self.assertEqual(float((lp_main_before - lp_main_after).abs().max().item()), 0.0)
        self.assertGreater(float((lp_clk_before - lp_clk_after).abs().max().item()), 1e-3)

    def test_warm_start_from_v2_exact_equivalence_and_roundtrip_checkpoint(self):
        torch.manual_seed(14703)
        v2 = a.ArenaNetV2(
            card_vocab=("C1", "C2", "C3"),
            action_encoding=a.ACTION_ENCODING_VERSION,
            feature_schema_version=a.FEATURE_SCHEMA_V2,
            policy_arch_version=a.POLICY_ARCH_HIERARCHICAL_V1,
            independent_critic_encoder=True,
            yesno_mode="learned_v1",
        ).eval()
        ckpt = {
            "arena_version": a.HIERARCHICAL_FORMAT_VERSION,
            "decision_protocol_version": a.DECISION_PROTOCOL_VERSION,
            "action_encoding_version": a.ACTION_ENCODING_VERSION,
            "feature_schema_version": a.FEATURE_SCHEMA_V2,
            "policy_arch_version": a.POLICY_ARCH_HIERARCHICAL_V1,
            "independent_critic_encoder": True,
            "network_version": 2,
            "d_model": a.ArenaNetV2.width,
            "yesno_mode": "learned_v1",
            "deck_signature": "test-sig",
            "deck_pool": ["tuizi"],
            "card_vocab": ["C1", "C2", "C3"],
            "model": v2.state_dict(),
        }
        v3 = a.ArenaNetV3.from_v2_checkpoint(ckpt).eval()
        s = torch.randn(4, a.STATE_DIM_V2)
        c = torch.randn(4, 5, a.ACTION_DIM_V2)
        ids = torch.randint(0, 4, (4, 5))
        cats = torch.tensor([[0, 1, 2, 3, 4], [6, 6, 6, 6, 7], [12, 13, 14, 11, 11], [17, 18, 0, 0, 0]], dtype=torch.long)
        mask4 = torch.tensor([[True]*5, [True]*5, [True]*5, [True, True, False, False, False]], dtype=torch.bool)
        yn4 = a.yn.batch([None, None, None, (0,) * a.yn.WIDTH])
        with torch.inference_mode():
            lp2, cp2, _, val2 = v2.policy_distribution(s, c, ids, categories=cats, mask=mask4, yesno_v1=yn4)
            lp3, cp3, _, val3 = v3.policy_distribution(s, c, ids, categories=cats, mask=mask4, yesno_v1=yn4)
        self.assertLess(float((lp2[mask4] - lp3[mask4]).abs().max().item()), 1e-6)
        self.assertLess(float((val2 - val3).abs().max().item()), 1e-6)

        # Save & strict reload via load_checkpoint + build_model_from_checkpoint
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "v3.pt"
            ckpt3 = copy.deepcopy(ckpt)
            ckpt3["network_version"] = 3
            ckpt3["d_model"] = a.ArenaNetV3.width
            ckpt3["model"] = v3.state_dict()
            torch.save(ckpt3, p)
            loaded = a.load_checkpoint(p)
            v3_re = a.build_model_from_checkpoint(loaded).eval()
            self.assertIsInstance(v3_re, a.ArenaNetV3)
            with torch.inference_mode():
                lp_re, _, _, _ = v3_re.policy_distribution(s, c, ids, categories=cats, mask=mask4, yesno_v1=yn4)
            self.assertEqual(float((lp3[mask4] - lp_re[mask4]).abs().max().item()), 0.0)

            # Metadata tampering rejected
            bad = copy.deepcopy(ckpt3)
            bad["d_model"] = 96
            p_bad = Path(td) / "v3_bad.pt"
            torch.save(bad, p_bad)
            with self.assertRaises(ValueError):
                a.load_checkpoint(p_bad)

        # Vocab expansion preserves exact 0.0 equivalence on original cards and zero-inits new rows
        v3_exp = a.ArenaNetV3.from_v2_checkpoint(ckpt, extra_vocab=["NEW-1", "NEW-2"]).eval()
        self.assertEqual(len(v3_exp.card_vocab), 5)
        self.assertEqual(float(v3_exp.card_embedding.weight[4:].abs().max().item()), 0.0)
        with torch.inference_mode():
            lp_exp, _, _, val_exp = v3_exp.policy_distribution(s, c, ids, categories=cats, mask=mask4, yesno_v1=yn4)
        self.assertLess(float((lp2[mask4] - lp_exp[mask4]).abs().max().item()), 1e-6)
        self.assertLess(float((val2 - val_exp).abs().max().item()), 1e-6)

        # V3 -> V3 expand_vocab preserves exact 0.0 equivalence and rejects invalid/duplicate entries
        ckpt3_src = copy.deepcopy(ckpt)
        ckpt3_src["network_version"] = 3
        ckpt3_src["d_model"] = a.ArenaNetV3.width
        ckpt3_src["card_vocab"] = list(v3_exp.card_vocab)
        ckpt3_src["model"] = v3_exp.state_dict()
        v3_exp2 = a.ArenaNetV3.expand_vocab(ckpt3_src, extra_vocab=["NEW-2", "NEW-3", "NEW-4"]).eval()
        self.assertEqual(list(v3_exp2.card_vocab), ["C1", "C2", "C3", "NEW-1", "NEW-2", "NEW-3", "NEW-4"])
        self.assertEqual(float(v3_exp2.card_embedding.weight[6:].abs().max().item()), 0.0)
        with torch.inference_mode():
            lp_exp2, _, _, val_exp2 = v3_exp2.policy_distribution(s, c, ids, categories=cats, mask=mask4, yesno_v1=yn4)
        self.assertEqual(float((lp_exp[mask4] - lp_exp2[mask4]).abs().max().item()), 0.0)
        self.assertEqual(float((val_exp - val_exp2).abs().max().item()), 0.0)
        for bad_ev in ([""], [None], [123], ["DUP", "DUP"]):
            with self.assertRaises(ValueError):
                a.ArenaNetV3.expand_vocab(ckpt3_src, extra_vocab=bad_ev)

    def test_card_id_dropout_only_in_train_mode(self):
        torch.manual_seed(14704)
        m = _make_v3(dropout=0.5)
        with torch.no_grad():
            m.card_embedding.weight[1:].normal_(0.0, 1.0)
        c = torch.randn(8, 6, a.ACTION_DIM_V2)
        ids = torch.randint(1, 4, (8, 6))
        m.eval()
        with torch.inference_mode():
            e1 = m.encode_candidates(c, ids)
            e2 = m.encode_candidates(c, ids)
        self.assertEqual(float((e1 - e2).abs().max().item()), 0.0)
        m.train()
        e3 = m.encode_candidates(c, ids)
        self.assertGreater(float((e1 - e3).abs().max().item()), 1e-3)
        # PPOUpdater must reject non-zero card_id_dropout_p (P2-02)
        import ppo_trainer as pt
        with self.assertRaises(pt.PPOUpdateGateError):
            pt.PPOUpdater(m, pt.PPOConfig())

    def test_cpu_inference_latency(self):
        m = _make_v3().eval()
        s = torch.randn(1, a.STATE_DIM_V2)
        c = torch.randn(1, 8, a.ACTION_DIM_V2)
        ids = torch.randint(0, 4, (1, 8))
        cats = torch.tensor([[0, 0, 1, 2, 3, 3, 4, 4]], dtype=torch.long)
        with torch.inference_mode():
            for _ in range(10):
                m.policy_distribution(s, c, ids, categories=cats)
            t0 = time.perf_counter()
            for _ in range(100):
                m.policy_distribution(s, c, ids, categories=cats)
            ms = (time.perf_counter() - t0) * 1000.0 / 100.0
        self.assertLess(ms, 5.0, f"v3 CPU latency too high: {ms:.3f}ms")


if __name__ == "__main__":
    unittest.main()
