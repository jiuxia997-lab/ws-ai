"""Dedicated 12-case test suite for WS-AI R47-C-2-Data On-policy Rollout Collection."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SIM_DIR = REPO_ROOT / "trainer" / "sim"
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(SIM_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import arena  # noqa: E402
import cards  # noqa: E402
import r47_b3_release_critic as rel  # noqa: E402
import r47_c2_collect as c2c  # noqa: E402
import rl_contract as rlc  # noqa: E402

TEMP_ROOT = Path(r"D:\temp\ws-d11-native-9bfda18")
GAME_ROOT = Path(r"D:\CyberWS CH-0.7")
R47_0001_PATH = TEMP_ROOT / "r47" / "R47-C" / "checkpoints" / "r47_ppo_update_0001_candidate.pt"
C2_DATA_DIR = TEMP_ROOT / "r47" / "R47-C-2-Data"


class R47C2CollectTests(unittest.TestCase):
    def _require_host_artifacts(self) -> None:
        if not (R47_0001_PATH.exists() and (C2_DATA_DIR / "manifest.json").exists()):
            self.skipTest("R47-C-2-Data artifacts not present on this host")

    def _load_deck_sig(self) -> str:
        db = cards.CardDB(GAME_ROOT / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
        decks = arena.load_decks(db, GAME_ROOT, ["bd2", "xingta"])
        return arena.effect_fingerprint(db, decks)

    def test_01_wrong_model_identity_sha256_rejected(self):
        self._require_host_artifacts()
        deck_sig = self._load_deck_sig()
        with self.assertRaisesRegex(ValueError, "R47-0001 SHA256 mismatch"):
            c2c.verify_r47_0001_identity(R47_0001_PATH, deck_sig, expected_sha="0" * 64)

    def test_02_duplicate_and_historical_seed_overlap_rejected(self):
        sched = c2c.build_c2_512_schedule(base_seed=4770001)
        self.assertEqual(len(sched), 512)
        with self.assertRaisesRegex(ValueError, "Duplicate seeds"):
            c2c.validate_no_seed_overlap(sched + [sched[0]], set())
        with self.assertRaisesRegex(ValueError, "Seed collision"):
            c2c.validate_no_seed_overlap(sched, {4770001})

    def test_03_on_policy_policy_version_and_r47_0001_identity(self):
        self._require_host_artifacts()
        deck_sig = self._load_deck_sig()
        _, sha, _, pver = c2c.verify_r47_0001_identity(
            R47_0001_PATH, deck_sig, r47c_dir=TEMP_ROOT / "r47" / "R47-C",
        )
        self.assertEqual(sha, c2c.EXPECTED_R47_0001_SHA)
        self.assertEqual(pver, c2c.EXPECTED_R47_0001_POLICY_VER)

    def test_04_old_log_prob_independent_recomputation(self):
        self._require_host_artifacts()
        deck_sig = self._load_deck_sig()
        model, _, _, _ = c2c.verify_r47_0001_identity(R47_0001_PATH, deck_sig)
        obj = json.loads((C2_DATA_DIR / "dataset" / "train" / "R47C2-0001.json").read_text(encoding="utf-8"))
        for d in obj["transitions"][:20]:
            tr = rlc.RLTransition.from_dict(d)
            re_lp, _ = rlc.recompute_transition_log_prob(model, tr)
            self.assertLessEqual(abs(re_lp - tr.behavior_log_prob), 1e-5)

    def test_05_old_value_independent_recomputation_from_r47_0001_critic(self):
        self._require_host_artifacts()
        deck_sig = self._load_deck_sig()
        model, _, _, _ = c2c.verify_r47_0001_identity(R47_0001_PATH, deck_sig)
        obj = json.loads((C2_DATA_DIR / "dataset" / "train" / "R47C2-0001.json").read_text(encoding="utf-8"))
        for d in obj["transitions"][:20]:
            tr = rlc.RLTransition.from_dict(d)
            _, re_v = rlc.recompute_transition_log_prob(model, tr)
            self.assertLessEqual(abs(re_v - tr.value), 1e-5)
            self.assertEqual(d["critic_checkpoint_sha256"], c2c.EXPECTED_R47_0001_SHA)

    def test_06_gae_boundary_and_independent_reference_match(self):
        rewards = [0.0, 0.0, 0.0, -1.0]
        values = [0.2, -0.1, 0.05, -0.4]
        term = [False, False, False, True]
        trunc = [False, False, False, False]
        adv, ret = rlc.compute_gae(rewards, values, term, trunc, gamma=0.99, lam=0.95)
        ref_adv, ref_ret = c2c.independent_ref_gae(rewards, values, term, gamma=0.99, lam=0.95)
        for a, ra, r, rr in zip(adv, ref_adv, ret, ref_ret, strict=True):
            self.assertLessEqual(abs(a - ra), 1e-12)
            self.assertLessEqual(abs(r - rr), 1e-12)
        with self.assertRaisesRegex(ValueError, "truncated"):
            rlc.compute_gae(rewards, values, term, [False, False, False, True])

    def test_07_episode_ownership_and_no_cross_episode_pollution(self):
        self._require_host_artifacts()
        man = json.loads((C2_DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
        ep_ids = [e["spec"]["episode"] for e in man["episodes"]]
        seeds = [e["spec"]["seed"] for e in man["episodes"]]
        self.assertEqual(len(set(ep_ids)), 512)
        self.assertEqual(len(set(seeds)), 512)
        self.assertEqual(man["historical_seed_overlap"], 0)

    def test_08_learner_seat_ownership_and_opponent_rejection(self):
        self._require_host_artifacts()
        raw = json.loads((C2_DATA_DIR / "raw" / "R47C2-0001.json").read_text(encoding="utf-8"))
        seat = raw["job"]["seat"]
        for seq in raw["actor_rows"]:
            r = raw["rows"][seq]
            self.assertEqual(r["source"], "model")
            self.assertEqual(r["seat"], seat)
            self.assertEqual(r["seat_role"], "learner")
        # Inject opponent row -> build_learner_trajectory must reject
        bad = dict(raw)
        opp_seqs = [i for i, r in enumerate(raw["rows"]) if r.get("seat") != seat]
        if opp_seqs:
            bad["actor_rows"] = list(raw["actor_rows"]) + [opp_seqs[0]]
            with self.assertRaisesRegex(ValueError, "contaminated actor row"):
                rlc.build_learner_trajectory(bad)

    def test_09_failed_trajectory_raw_evidence_preserved(self):
        # Verify collector code always writes raw JSON before checking admitted/replay_success
        src = (REPO_ROOT / "tools" / "r47_c2_collect.py").read_text(encoding="utf-8")
        raw_write_pos = src.index('raw_path = _W_OUT_DIR / "raw"')
        adm_check_pos = src.index('if rec["layered_v2"]["admitted"] and ver["replay_success"]:')
        self.assertLess(raw_write_pos, adm_check_pos)

    def test_10_model_freeze_r47_0001_unchanged(self):
        self._require_host_artifacts()
        self.assertEqual(rel.sha256_file(R47_0001_PATH), c2c.EXPECTED_R47_0001_SHA)

    def test_11_historical_checkpoints_protected(self):
        self._require_host_artifacts()
        hist = rel.verify_historical_checkpoints(TEMP_ROOT)
        self.assertEqual(len(hist), 5)
        self.assertTrue(all(v["unchanged"] for v in hist.values()))
        b3_p = TEMP_ROOT / "r47" / "R47-B3" / "model" / "r47_critic_independent_encoder.pt"
        self.assertEqual(rel.sha256_file(b3_p), c2c.EXPECTED_B3_SHA)

    def test_12_dataset_manifest_completeness_and_integrity(self):
        self._require_host_artifacts()
        man = json.loads((C2_DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
        summ = json.loads((C2_DATA_DIR / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(len(man["episodes"]), 512)
        self.assertEqual(summ["games_terminated"], 512)
        self.assertEqual(summ["games_admitted"], 512)
        self.assertEqual(summ["games_replay_passed"], 512)
        self.assertEqual(summ["games_rl_passed"], 512)
        self.assertLessEqual(summ["max_rl_logp_err"], 1e-5)
        self.assertLessEqual(summ["max_rl_val_err"], 1e-5)
        self.assertLessEqual(summ["max_gae_adv_err"], 1e-12)
        self.assertLessEqual(summ["max_gae_ret_err"], 1e-12)


if __name__ == "__main__":
    unittest.main()
