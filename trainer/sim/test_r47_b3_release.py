"""Dedicated R47-B3 release verification tests for Independent Critic Encoder checkpoint."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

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
import r47b_critic_warmup as r47b  # noqa: E402

TEMP_ROOT = Path(r"D:\temp\ws-d11-native-9bfda18")
CANDIDATE_PATH = TEMP_ROOT / "r47" / "R47-A2-EXT" / "candidate" / "r47_critic_independent_encoder_candidate.pt"
RELEASE_PATH = TEMP_ROOT / "r47" / "R47-B3" / "model" / "r47_critic_independent_encoder.pt"
R45_PATH = TEMP_ROOT / "r45" / "r45_bc_best.pt"


class R47B3ReleaseTests(unittest.TestCase):
    def _require_release_artifacts(self) -> None:
        if not (CANDIDATE_PATH.exists() and RELEASE_PATH.exists() and R45_PATH.exists()):
            self.skipTest("R47-B3 release artifacts not present on this host")

    def test_01_candidate_identity_sha256_verification_and_mismatch_rejection(self):
        self._require_release_artifacts()
        self.assertEqual(rel.sha256_file(CANDIDATE_PATH), rel.EXPECTED_CANDIDATE_SHA)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "Candidate SHA256 mismatch"):
                rel.release_critic_checkpoint(
                    game_root=Path(r"D:\CyberWS CH-0.7"),
                    temp_root=TEMP_ROOT,
                    ext_dir=TEMP_ROOT / "r47" / "R47-A2-EXT",
                    candidate_path=CANDIDATE_PATH,
                    out_dir=Path(td),
                    expected_candidate_sha="0" * 64,
                )

    def test_02_formal_checkpoint_metadata_and_provenance_completeness(self):
        self._require_release_artifacts()
        ckpt = arena.load_checkpoint(RELEASE_PATH)
        self.assertTrue(ckpt.get("is_production_checkpoint") is True)
        self.assertTrue(ckpt.get("independent_critic_encoder") is True)
        rm = ckpt.get("release_metadata")
        self.assertIsInstance(rm, dict)
        self.assertEqual(rm["model_name"], "r47_critic_independent_encoder")
        self.assertEqual(rm["model_version"], "r47-b3-v1")
        self.assertEqual(rm["model_role"], "critic")
        self.assertEqual(rm["architecture_type"], "independent_critic_encoder")
        self.assertEqual(rm["release_status"], "released")
        self.assertTrue(rm["is_production_checkpoint"] is True)
        self.assertEqual(rm["candidate_sha256"], rel.EXPECTED_CANDIDATE_SHA)
        self.assertEqual(rm["verified_training_source_git_sha"], rel.VERIFIED_TRAINING_SOURCE_GIT_SHA)
        self.assertEqual(rm["original_candidate_git_sha"], rel.ORIGINAL_CANDIDATE_GIT_SHA)
        self.assertEqual(rm["independent_audit_verdict"], "PASS")
        self.assertEqual(rm["mc_return_config"], {"gamma": 0.99, "use_env_step_discount": False})
        self.assertIsNotNone(rm["dev_manifest_sha256"])
        self.assertIsNotNone(rm["mc_returns_manifest_sha256"])
        self.assertEqual(rm["best_epoch"], 2)

    def test_03_independent_critic_encoder_architecture_and_counts(self):
        self._require_release_artifacts()
        ckpt = arena.load_checkpoint(RELEASE_PATH)
        model = arena.build_model_from_checkpoint(ckpt).eval()
        arch = rel.inspect_model_architecture(model)
        self.assertTrue(arch["independent_critic_encoder"])
        self.assertTrue(arch["finite_ok"])
        self.assertEqual(arch["policy_arch_version"], arena.POLICY_ARCH_HIERARCHICAL_V1)
        self.assertEqual(arch["feature_schema_version"], arena.FEATURE_SCHEMA_V2)
        counts = arch["parameter_counts"]
        self.assertEqual(counts["actor_exclusive"], 20854)
        self.assertEqual(counts["state_encoder"], 11808)
        self.assertEqual(counts["critic_encoder"], 11808)
        self.assertEqual(counts["critic_head"], 6273)
        self.assertEqual(counts["total_parameters"], 50743)

    def test_04_atomic_save_preserves_existing_file_on_failure(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "formal.pt"
            ppo.atomic_save_checkpoint({"tag": "original"}, target)
            orig_sha = rel.sha256_file(target)

            with mock.patch("os.replace", side_effect=OSError("injected replace failure")):
                with self.assertRaises(OSError):
                    ppo.atomic_save_checkpoint({"tag": "corrupted"}, target)

            self.assertEqual(rel.sha256_file(target), orig_sha)
            leftovers = [p for p in Path(td).iterdir() if p.name != "formal.pt"]
            self.assertEqual(leftovers, [])

    def test_05_formal_checkpoint_strict_reload_zero_missing_unexpected(self):
        self._require_release_artifacts()
        ckpt = arena.load_checkpoint(RELEASE_PATH)
        model = arena.build_model_from_checkpoint(ckpt).eval()
        incompat = model.load_state_dict(ckpt["model"], strict=True)
        self.assertEqual(list(incompat.missing_keys), [])
        self.assertEqual(list(incompat.unexpected_keys), [])

    def test_06_tensor_by_tensor_exact_equivalence_all_params_and_buffers(self):
        self._require_release_artifacts()
        cand_model = arena.build_model_from_checkpoint(arena.load_checkpoint(CANDIDATE_PATH)).eval()
        rel_model = arena.build_model_from_checkpoint(arena.load_checkpoint(RELEASE_PATH)).eval()
        res = rel.compare_state_dicts_exact(cand_model.state_dict(), rel_model.state_dict())
        self.assertTrue(res["all_tensors_exact_equal"])
        self.assertGreater(res["tensor_count"], 10)

    def test_07_actor_strictly_frozen_params_and_outputs_vs_r45(self):
        self._require_release_artifacts()
        r45_model = arena.build_model_from_checkpoint(arena.load_checkpoint(R45_PATH)).eval()
        rel_model = arena.build_model_from_checkpoint(arena.load_checkpoint(RELEASE_PATH)).eval()
        fp_r45 = r47b.module_fingerprints(r45_model)
        fp_rel = r47b.module_fingerprints(rel_model)
        self.assertEqual(fp_r45["actor_exclusive_sha256"], fp_rel["actor_exclusive_sha256"])
        self.assertEqual(fp_r45["non_critic_buffers_sha256"], fp_rel["non_critic_buffers_sha256"])

        torch.manual_seed(473)
        st = torch.randn(1, rel_model.state_dim)
        cands = torch.randn(1, 4, rel_model.action_dim)
        cids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
        cats = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
        mask = torch.tensor([[True, True, True, False]], dtype=torch.bool)
        with torch.inference_mode():
            lp_r45, _, _, _ = r45_model.policy_distribution(
                st, cands, cids, categories=cats, mask=mask, category_mix_eps=0.10,
            )
            lp_rel, _, _, _ = rel_model.policy_distribution(
                st, cands, cids, categories=cats, mask=mask, category_mix_eps=0.10,
            )
            pr_r45 = torch.where(mask, lp_r45.exp(), torch.zeros_like(lp_r45))
            pr_rel = torch.where(mask, lp_rel.exp(), torch.zeros_like(lp_rel))
        self.assertEqual(float((lp_rel[mask] - lp_r45[mask]).abs().max().item()), 0.0)
        self.assertEqual(float((pr_rel - pr_r45).abs().max().item()), 0.0)

    def test_08_shared_encoder_strictly_frozen_vs_r45(self):
        self._require_release_artifacts()
        r45_model = arena.build_model_from_checkpoint(arena.load_checkpoint(R45_PATH)).eval()
        rel_model = arena.build_model_from_checkpoint(arena.load_checkpoint(RELEASE_PATH)).eval()
        fp_r45 = r47b.module_fingerprints(r45_model)
        fp_rel = r47b.module_fingerprints(rel_model)
        self.assertEqual(fp_r45["shared_encoder_sha256"], fp_rel["shared_encoder_sha256"])
        for name, p_r45 in r45_model.state_encoder.named_parameters():
            p_rel = dict(rel_model.state_encoder.named_parameters())[name]
            self.assertTrue(torch.equal(p_r45, p_rel), f"state_encoder.{name} diverged")

    def test_09_five_historical_checkpoints_unchanged(self):
        self._require_release_artifacts()
        res = rel.verify_historical_checkpoints(TEMP_ROOT)
        self.assertEqual(len(res), 5)
        self.assertTrue(all(v["unchanged"] for v in res.values()))

    def test_10_reject_wrong_corrupted_or_incompatible_model_loading(self):
        self._require_release_artifacts()
        ckpt = arena.load_checkpoint(RELEASE_PATH)

        # 1. Wrong deck_signature rejected
        with self.assertRaisesRegex(ValueError, "different deck or card data"):
            arena.load_checkpoint(RELEASE_PATH, deck_signature="wrong-signature-0000")

        with tempfile.TemporaryDirectory() as td:
            # 2. NaN tensor in weights rejected by load_checkpoint
            bad_nan = dict(ckpt)
            bad_model = {k: v.clone() for k, v in ckpt["model"].items()}
            bad_model["critic.0.weight"][0, 0] = float("nan")
            bad_nan["model"] = bad_model
            nan_path = Path(td) / "nan.pt"
            torch.save(bad_nan, nan_path)
            with self.assertRaisesRegex(ValueError, "finite tensors"):
                arena.load_checkpoint(nan_path)

            # 3. Missing critic_encoder key under strict=True rejected by build_model_from_checkpoint
            bad_missing = dict(ckpt)
            bad_missing["model"] = {k: v for k, v in ckpt["model"].items() if k != "critic_encoder.0.weight"}
            miss_path = Path(td) / "missing_ce.pt"
            torch.save(bad_missing, miss_path)
            loaded_miss = arena.load_checkpoint(miss_path)
            with self.assertRaises(RuntimeError):
                arena.build_model_from_checkpoint(loaded_miss)


if __name__ == "__main__":
    unittest.main()
