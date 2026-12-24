"""Unit tests for R150 4-deck (tuizi + xingta + airen_v2 + hyj) ArenaNetV3 pipeline."""
from collections import Counter
from pathlib import Path
import sys
import unittest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))

import arena as a
import r139_3deck_ppo as r139
import r150_hyj_bc_kl_anchor as s1
import r150_4deck_ppo as s2
import r150_eval_4deck_holdout as s3
import r150_eval_ch07_4deck as s4


class TestR150FourDeckPipeline(unittest.TestCase):
    def test_1024_specs_exact_4x4_balance(self):
        specs, opp_map = s2.build_1024_specs_4deck("H1", 197310000)
        self.assertEqual(len(specs), 1024)
        self.assertEqual(len({sp[2] for sp in specs}), 1024)
        self.assertEqual(set(opp_map.keys()), {s2.P1_SHA, s2.B3_SHA, s2.A2_SHA})
        pairs = Counter(tuple(sp[5]) for sp in specs)
        self.assertEqual(len(pairs), 16)
        self.assertTrue(all(v == 64 for v in pairs.values()))
        buckets = Counter(sp[7] for sp in specs)
        self.assertEqual(buckets, Counter({"selfplay": 256, "P1": 256, "B3": 128, "A2": 128, "heuristic": 256}))
        seats = Counter(sp[3] for sp in specs)
        firsts = Counter(sp[4] for sp in specs)
        self.assertEqual(seats, Counter({1: 512, 2: 512}))
        self.assertEqual(firsts, Counter({1: 512, 2: 512}))

    def test_512_holdout_and_96_ch07_schedules(self):
        h512 = s3.build_512_specs_4x4(197400000)
        self.assertEqual(len(h512), 512)
        self.assertEqual(len({x[0] for x in h512}), 512)
        pairs = Counter(tuple(x[1]) for x in h512)
        self.assertEqual(len(pairs), 16)
        self.assertTrue(all(v == 32 for v in pairs.values()))

        ch96 = s4.build_schedule_96_4deck()
        self.assertEqual(len(ch96), 96)
        self.assertEqual(Counter(it["stratum"] for it in ch96), Counter({
            "hyj_mirror": 32, "airen_v2_mirror": 32, "tuizi_mirror": 16, "xingta_mirror": 16,
        }))

    def test_all_r150_seed_bands_disjoint(self):
        r139.verify_disjoint_seed_sets({
            "dev_holdout": set(range(193950001, 193950577)),
            "confirm_holdout": set(range(194400001, 194400577)),
            "r150_hyj_bc": set(range(197210001, 197210257)),
            "r150_seen3_kl": set(range(197220001, 197220145)),
            "r150_ppo_r1": set(range(197310001, 197311025)),
            "r150_ppo_r2": set(range(197320001, 197321025)),
            "r150_4deck_holdout": set(range(197400001, 197400513)),
        })

    def test_real_p1_vocab_expansion_79_to_101(self):
        if not s1.P1_PATH.is_file():
            self.skipTest("P1 checkpoint not present locally")
        ckpt = a.load_checkpoint(s1.P1_PATH)
        hyj_cards = sorted(set(
            l.strip() for l in (REPO / "decks/ch07/hyj.txt").read_text(encoding="utf-8").splitlines() if l.strip()
        ))
        v2 = a.build_model_from_checkpoint(ckpt).eval()
        v3 = a.ArenaNetV3.from_v2_checkpoint(ckpt, extra_vocab=hyj_cards).eval()
        self.assertEqual(len(v2.card_vocab), 79)
        self.assertEqual(len(v3.card_vocab), 101)
        self.assertEqual(float(v3.card_embedding.weight[80:].abs().max().item()), 0.0)
        # Verify exact 0.0 policy equivalence on original 79 cards
        torch.manual_seed(15099)
        s = torch.randn(2, a.STATE_DIM_V2)
        c = torch.randn(2, 5, a.ACTION_DIM_V2)
        ids = torch.randint(0, 80, (2, 5))
        cats = torch.tensor([[0, 1, 2, 3, 4], [6, 6, 6, 6, 7]], dtype=torch.long)
        with torch.inference_mode():
            lp2, _, _, val2 = v2.policy_distribution(s, c, ids, categories=cats)
            lp3, _, _, val3 = v3.policy_distribution(s, c, ids, categories=cats)
        self.assertLess(float((lp2 - lp3).abs().max().item()), 1e-6)
        self.assertLess(float((val2 - val3).abs().max().item()), 1e-6)

    def test_r150_ppo_and_eval_api_wiring(self):
        # Verify cross-module APIs and ArenaNetV3 PPOConfig + dual optimizers wire cleanly (zero training)
        for fn in (s2.load_manifests, s2.load_r129_val, s2.eval_critic, s2.save_failed_run_evidence,
                   s4.ev.run_batch, s4.ev.paired_mcnemar, s3.r139.run_holdout_3x3_576):
            self.assertTrue(callable(fn))
        self.assertIn("hyj", s4.ev.REF_DECKS)
        m = a.ArenaNetV3(
            card_vocab=["A", "B", "C"],
            action_encoding=a.ACTION_ENCODING_VERSION,
            feature_schema_version=a.FEATURE_SCHEMA_V2,
            policy_arch_version=a.POLICY_ARCH_HIERARCHICAL_V1,
            independent_critic_encoder=True,
            yesno_mode="learned_v1",
        )
        m.category_head.yesno_learned_v1.requires_grad_(False)
        ao, co = s2.ppo.build_dual_optimizers(m, actor_lr=1.0e-5, critic_lr=1.5e-5)
        cfg = s2.ppo.PPOConfig(
            min_episodes=1024, ppo_epochs=1, batch_size=256, clip_eps=0.15,
            target_kl=0.015, ent_coef=0.01, vf_coef=0.5, max_updates=2000,
            category_mix_eps=0.0, placement_mode=1, model_choose=True, model_yesno=True,
            seed=150101, max_actor_param_delta=0.50, max_critic_param_delta=0.50,
            max_clip_fraction=0.35, ratio_min_bound=0.10, ratio_max_bound=8.00,
            max_value_loss=10.0, max_actor_grad_norm_gate=20.0, max_critic_grad_norm_gate=20.0,
            require_explicit_gates=True,
        )
        upd = s2.ppo.PPOUpdater(m, cfg)
        self.assertEqual(upd.total_updates_executed, 0)
        self.assertTrue(s2.r139._state_dict_equal(ao.state_dict(), ao.state_dict()))
        self.assertTrue(s2.r139._state_dict_equal(co.state_dict(), co.state_dict()))


if __name__ == "__main__":
    unittest.main()
