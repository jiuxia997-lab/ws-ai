"""Unit tests for R141 engineering hygiene fixes (resume validation, failure-evidence preservation, KL finiteness)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

import r139_3deck_ppo as r139  # noqa: E402
import r141_tactical_anchor as r141_s2  # noqa: E402


class TestR141Hygiene(unittest.TestCase):
    def test_validate_resume_round_accepts_exact_match(self):
        summ = {
            "output_sha256": "out123",
            "parent_sha256": "par456",
            "deck_signature": "sig789",
            "deck_pool": list(r139.DECK_POOL),
            "actor_lr": 1e-5,
            "critic_lr": 1.5e-5,
            "seed_range": [101, 1252],
            "ppo_seed": 42,
        }
        r139.validate_resume_round(
            summ,
            expected_parent_sha="par456",
            expected_output_sha="out123",
            expected_actor_lr=1e-5,
            expected_critic_lr=1.5e-5,
            expected_pool_sig="sig789",
            expected_seed_range=[101, 1252],
            expected_ppo_seed=42,
        )

    def test_validate_resume_round_rejects_mismatches_and_adversarial_types(self):
        base = {
            "output_sha256": "out123",
            "parent_sha256": "par456",
            "deck_signature": "sig789",
            "deck_pool": list(r139.DECK_POOL),
            "actor_lr": 1e-5,
            "critic_lr": 1.5e-5,
            "seed_range": [101, 1252],
            "ppo_seed": 42,
        }
        for key, bad in [
            ("output_sha256", "wrong"),
            ("parent_sha256", "wrong"),
            ("deck_signature", "wrong"),
            ("deck_pool", list(reversed(r139.DECK_POOL))),
            ("actor_lr", 1.6e-5),
            ("actor_lr", float("nan")),
            ("actor_lr", float("inf")),
            ("critic_lr", 2e-5),
            ("critic_lr", "NaN"),
            ("seed_range", [201, 1352]),
            ("seed_range", [101.0, 1252]),
            ("ppo_seed", 99),
            ("ppo_seed", 42.9),
            ("ppo_seed", True),
        ]:
            s = dict(base)
            s[key] = bad
            with self.assertRaises(ValueError, msg=f"Should reject {key}={bad!r}"):
                r139.validate_resume_round(
                    s,
                    expected_parent_sha="par456",
                    expected_output_sha="out123",
                    expected_actor_lr=1e-5,
                    expected_critic_lr=1.5e-5,
                    expected_pool_sig="sig789",
                    expected_seed_range=[101, 1252],
                    expected_ppo_seed=42,
                )
        # Missing required seed/pool fields must fail closed
        for missing_key in ("seed_range", "ppo_seed", "deck_pool"):
            s = dict(base)
            del s[missing_key]
            with self.assertRaises(ValueError, msg=f"Should reject missing {missing_key}"):
                r139.validate_resume_round(
                    s,
                    expected_parent_sha="par456",
                    expected_output_sha="out123",
                    expected_actor_lr=1e-5,
                    expected_critic_lr=1.5e-5,
                    expected_pool_sig="sig789",
                    expected_seed_range=[101, 1252],
                    expected_ppo_seed=42,
                )

    def test_verify_disjoint_seed_sets(self):
        r139.verify_disjoint_seed_sets({"a": {1, 2, 3}, "b": {4, 5, 6}, "c": {7, 8}})
        with self.assertRaises(ValueError):
            r139.verify_disjoint_seed_sets({"cf_branch": {10, 20, 30}, "anchor_sample": {30, 40}})

    def test_verify_init_gate_decision(self):
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "cand.pt"
            ckpt.write_bytes(b"fake")
            # No gate_decision.json -> allowed
            r139.verify_init_gate_decision(ckpt, "sha_ok")
            gd = Path(td) / "gate_decision.json"
            # Rejected candidate -> must fail closed
            gd.write_text(json.dumps({
                "candidate_sha256": "sha_ok",
                "admitted_for_downstream_ppo": False,
                "rejection_reasons": ["xingta_regression"],
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                r139.verify_init_gate_decision(ckpt, "sha_ok")
            # SHA mismatch -> must fail closed
            gd.write_text(json.dumps({
                "candidate_sha256": "sha_other",
                "admitted_for_downstream_ppo": True,
                "rejection_reasons": [],
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                r139.verify_init_gate_decision(ckpt, "sha_ok")
            # Matching SHA + admitted -> passes
            gd.write_text(json.dumps({
                "candidate_sha256": "sha_ok",
                "admitted_for_downstream_ppo": True,
                "rejection_reasons": [],
            }), encoding="utf-8")
            r139.verify_init_gate_decision(ckpt, "sha_ok")

    def test_check_round_dir_never_deletes_failed_run_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "T1"
            d.mkdir()
            ev = d / "failed_run_evidence.json"
            ev.write_text(json.dumps({"rollback_verified": True}), encoding="utf-8")
            with self.assertRaises(FileExistsError):
                r139.check_round_dir_safe_to_start(d)
            self.assertTrue(ev.is_file(), "failed_run_evidence.json must never be deleted")

    def test_check_round_dir_removes_truly_empty_dir_only(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "T2"
            d.mkdir()
            r139.check_round_dir_safe_to_start(d)
            self.assertFalse(d.exists())

    def test_strict_kl_loss_rejects_nonfinite_student_on_positive_teacher_prob(self):
        lp = torch.tensor([[-0.5, float("-inf")]], dtype=torch.float32)
        p_ref = torch.tensor([[0.6, 0.4]], dtype=torch.float32)
        mask = torch.tensor([[True, True]], dtype=torch.bool)
        w = torch.tensor([1.0], dtype=torch.float32)
        with self.assertRaises(FloatingPointError):
            r141_s2.strict_kl_loss(lp, p_ref, mask, w)

        # Tiny strictly-positive teacher prob (1e-13) with NaN student must ALSO be rejected
        lp_tiny = torch.tensor([[-0.5, float("nan")]], dtype=torch.float32)
        p_tiny = torch.tensor([[1.0 - 1e-13, 1e-13]], dtype=torch.float32)
        with self.assertRaises(FloatingPointError):
            r141_s2.strict_kl_loss(lp_tiny, p_tiny, mask, w)

        # NaN or unnormalized teacher prob must be rejected
        p_nan = torch.tensor([[0.5, float("nan")]], dtype=torch.float32)
        with self.assertRaises(FloatingPointError):
            r141_s2.strict_kl_loss(torch.tensor([[-0.5, -0.5]]), p_nan, mask, w)
        p_unnorm = torch.tensor([[0.5, 0.2]], dtype=torch.float32)
        with self.assertRaises(ValueError):
            r141_s2.strict_kl_loss(torch.tensor([[-0.5, -0.5]]), p_unnorm, mask, w)

    def test_strict_kl_loss_allows_masked_or_zero_teacher_prob(self):
        lp = torch.tensor([[-0.5, float("-inf")]], dtype=torch.float32)
        p_ref = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
        mask = torch.tensor([[True, True]], dtype=torch.bool)
        w = torch.tensor([1.5], dtype=torch.float32)
        val = r141_s2.strict_kl_loss(lp, p_ref, mask, w)
        self.assertTrue(torch.isfinite(val))
        self.assertAlmostEqual(float(val.item()), 0.5, places=5)


if __name__ == "__main__":
    unittest.main()
