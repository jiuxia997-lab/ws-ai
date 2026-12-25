"""Unit tests for R152 6-deck ArenaNetV3 pipeline (specs, seed disjointness, vocab expansion)."""
from collections import Counter
from pathlib import Path
import sys
import unittest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))

import arena as a  # noqa: E402
import r139_3deck_ppo as r139  # noqa: E402
from r152_6deck_bc_kl_anchor import DECK_POOL_6, compute_6deck_signature  # noqa: E402
from r152_6deck_ppo import build_1152_specs_6deck  # noqa: E402
from r152_eval_6deck_holdout import build_576_specs_6x6  # noqa: E402


class TestR152SixDeckPipeline(unittest.TestCase):
    def test_6deck_signature_deterministic(self):
        s1 = compute_6deck_signature()
        s2 = compute_6deck_signature()
        self.assertEqual(len(s1), 64)
        self.assertEqual(s1, s2)

    def test_1152_ppo_specs_balanced(self):
        specs, opp_map = build_1152_specs_6deck(
            "S1", 198210000,
            h2_path=Path("h2.pt"), h2_sha="a" * 64,
            p1_path=Path("p1.pt"), p1_sha="b" * 64,
        )
        self.assertEqual(len(specs), 1152)
        self.assertEqual(len(opp_map), 2)
        seeds = [s[2] for s in specs]
        self.assertEqual(len(set(seeds)), 1152)
        self.assertEqual(Counter(s[7] for s in specs), {"selfplay": 288, "H2": 288, "P1": 288, "heuristic": 288})
        self.assertEqual(Counter(tuple(s[5]) for s in specs), {(d1, d2): 32 for d1 in DECK_POOL_6 for d2 in DECK_POOL_6})
        self.assertEqual(Counter(s[3] for s in specs), {1: 576, 2: 576})
        self.assertEqual(Counter(s[4] for s in specs), {1: 576, 2: 576})

    def test_576_holdout_specs_balanced(self):
        specs = build_576_specs_6x6(198400000)
        self.assertEqual(len(specs), 576)
        self.assertEqual(len(set(s[0] for s in specs)), 576)
        self.assertEqual(Counter(tuple(s[1]) for s in specs), {(d1, d2): 16 for d1 in DECK_POOL_6 for d2 in DECK_POOL_6})
        self.assertEqual(Counter(s[1][s[2] - 1] for s in specs), {dk: 96 for dk in DECK_POOL_6})

    def test_r152_seed_bands_disjoint(self):
        r139.verify_disjoint_seed_sets({
            "dev_holdout": set(range(193950001, 193950577)),
            "confirm_holdout": set(range(194400001, 194400577)),
            "r150_4deck_holdout": set(range(197400001, 197400513)),
            "r152_new2_bc": set(range(198110001, 198110289)),
            "r152_seen4_kl": set(range(198120001, 198120193)),
            "r152_ppo_s1": set(range(198210001, 198211153)),
            "r152_ppo_s2": set(range(198220001, 198221153)),
            "r152_6deck_holdout": set(range(198400001, 198400577)),
        })

    def test_v3_expand_vocab_101_to_141_zero_drift(self):
        torch.manual_seed(15201)
        old_vocab = [f"OLD/{i:03d}" for i in range(101)]
        extra = [f"NEW/{i:03d}" for i in range(40)]
        m101 = a.ArenaNetV3(
            card_vocab=old_vocab,
            action_encoding=a.ACTION_ENCODING_VERSION,
            feature_schema_version=a.FEATURE_SCHEMA_V2,
            policy_arch_version=a.POLICY_ARCH_HIERARCHICAL_V1,
            independent_critic_encoder=True,
            yesno_mode="learned_v1",
        ).eval()
        ckpt = {
            "arena_version": a.HIERARCHICAL_FORMAT_VERSION,
            "network_version": 3,
            "d_model": a.ArenaNetV3.width,
            "action_encoding_version": a.ACTION_ENCODING_VERSION,
            "feature_schema_version": a.FEATURE_SCHEMA_V2,
            "policy_arch_version": a.POLICY_ARCH_HIERARCHICAL_V1,
            "independent_critic_encoder": True,
            "yesno_mode": "learned_v1",
            "card_vocab": old_vocab,
            "model": m101.state_dict(),
        }
        m141 = a.ArenaNetV3.expand_vocab(ckpt, extra_vocab=extra).eval()
        self.assertEqual(len(m141.card_vocab), 141)
        self.assertEqual(float(m141.card_embedding.weight[102:].abs().max().item()), 0.0)
        s = torch.randn(3, a.STATE_DIM_V2)
        c = torch.randn(3, 5, a.ACTION_DIM_V2)
        ids = torch.randint(0, 102, (3, 5))
        cats = torch.tensor([[0, 1, 2, 3, 4], [6, 6, 6, 6, 7], [12, 13, 14, 11, 11]], dtype=torch.long)
        mask = torch.ones(3, 5, dtype=torch.bool)
        yn = a.yn.batch([None, None, None])
        with torch.inference_mode():
            lp1, _, _, v1 = m101.policy_distribution(s, c, ids, categories=cats, mask=mask, yesno_v1=yn)
            lp2, _, _, v2 = m141.policy_distribution(s, c, ids, categories=cats, mask=mask, yesno_v1=yn)
        self.assertEqual(float((lp1 - lp2).abs().max().item()), 0.0)
        self.assertEqual(float((v1 - v2).abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
