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

    def test_validate_resume_round_rejects_mismatches(self):
        base = {
            "output_sha256": "out123",
            "parent_sha256": "par456",
            "deck_signature": "sig789",
            "actor_lr": 1e-5,
            "critic_lr": 1.5e-5,
            "seed_range": [101, 1252],
            "ppo_seed": 42,
        }
        for key, bad in [
            ("output_sha256", "wrong"),
            ("parent_sha256", "wrong"),
            ("deck_signature", "wrong"),
            ("actor_lr", 1.6e-5),
            ("critic_lr", 2e-5),
            ("seed_range", [201, 1352]),
            ("ppo_seed", 99),
        ]:
            s = dict(base)
            s[key] = bad
            with self.assertRaises(ValueError):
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
