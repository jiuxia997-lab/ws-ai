"""Unit tests for R153 8-deck ArenaNetV3 matrix pipeline (specs, seed disjointness, signature)."""
from collections import Counter
from pathlib import Path
import sys
import unittest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))

import r139_3deck_ppo as r139  # noqa: E402
from r153_8deck_bc_kl_anchor import DECK_POOL_8, compute_8deck_signature  # noqa: E402
from r153_8deck_ppo import build_1024_specs_8deck  # noqa: E402
from r153_eval_8deck_holdout import build_512_specs_8x8  # noqa: E402


class TestR153EightDeckPipeline(unittest.TestCase):
    def test_8deck_signature_deterministic(self):
        s1 = compute_8deck_signature()
        s2 = compute_8deck_signature()
        self.assertEqual(len(s1), 64)
        self.assertEqual(s1, s2)

    def test_1024_8x8_matrix_specs_balanced(self):
        specs, opp_map = build_1024_specs_8deck(
            "E1", 199210000,
            s2_path=Path("s2.pt"), s2_sha="a" * 64,
            p1_path=Path("p1.pt"), p1_sha="b" * 64,
        )
        self.assertEqual(len(specs), 1024)
        self.assertEqual(len(opp_map), 2)
        self.assertEqual(len(set(s[2] for s in specs)), 1024)
        self.assertEqual(Counter(s[7] for s in specs), {"selfplay": 256, "S2": 256, "P1": 256, "heuristic": 256})
        self.assertEqual(Counter(tuple(s[5]) for s in specs), {(d1, d2): 16 for d1 in DECK_POOL_8 for d2 in DECK_POOL_8})
        self.assertEqual(Counter(s[3] for s in specs), {1: 512, 2: 512})
        self.assertEqual(Counter(s[4] for s in specs), {1: 512, 2: 512})

    def test_512_8x8_holdout_specs_balanced(self):
        specs = build_512_specs_8x8(199400000)
        self.assertEqual(len(specs), 512)
        self.assertEqual(len(set(s[0] for s in specs)), 512)
        self.assertEqual(Counter(tuple(s[1]) for s in specs), {(d1, d2): 8 for d1 in DECK_POOL_8 for d2 in DECK_POOL_8})
        self.assertEqual(Counter(s[1][s[2] - 1] for s in specs), {dk: 64 for dk in DECK_POOL_8})

    def test_r153_seed_bands_disjoint(self):
        r139.verify_disjoint_seed_sets({
            "dev_holdout": set(range(193950001, 193950577)),
            "confirm_holdout": set(range(194400001, 194400577)),
            "r152_6deck_holdout": set(range(198400001, 198400577)),
            "r153_new2_bc": set(range(199110001, 199110257)),
            "r153_seen6_kl": set(range(199120001, 199120145)),
            "r153_ppo_e1": set(range(199210001, 199211025)),
            "r153_ppo_e2": set(range(199220001, 199221025)),
            "r153_8deck_holdout": set(range(199400001, 199400513)),
        })


if __name__ == "__main__":
    unittest.main()
