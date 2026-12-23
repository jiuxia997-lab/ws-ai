"""End-to-end positive & negative tests for tools/r134_independent_audit.py (R134-Fix P0-1/P0-2/P1-3)."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SIM_DIR = REPO_ROOT / "trainer" / "sim"
TOOLS_DIR = REPO_ROOT / "tools"
for p in (str(SIM_DIR), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import arena  # noqa: E402
import cards  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402
import r134_independent_audit as ia  # noqa: E402


class IndependentAuditCLITests(unittest.TestCase):
    def test_failed_run_evidence_status_distinguishes_rollback_verified(self):
        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / "verified"
            p1 = ia.save_failed_run_evidence(d1, error=RuntimeError("ratio"), step_logs=[{"step": 1}], rollback_verified=True)
            j1 = json.loads(p1.read_text(encoding="utf-8"))
            self.assertEqual(j1["status"], "rolled_back")
            self.assertIs(j1["rollback_verified"], True)

            d2 = Path(td) / "unverified"
            p2 = ia.save_failed_run_evidence(d2, error=RuntimeError("crash"), step_logs=[], rollback_verified=False)
            j2 = json.loads(p2.read_text(encoding="utf-8"))
            self.assertEqual(j2["status"], "rollback_unverified")
            self.assertIs(j2["rollback_verified"], False)

    def test_end_to_end_cli_positive_and_trajectory_mismatch_rejection(self):
        ckpt = Path(r"D:\temp\ws-d11-native-9bfda18\r132\r132_v2_P3.pt")
        root = Path(os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
        if not (ckpt.is_file() and (root / "Weiss Schwarz_Data/StreamingAssets/Cards").is_dir()):
            self.skipTest("CH-0.7 card data or P3 checkpoint not present on disk")

        ckpt_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        db = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
        decks = arena.load_decks(db, root, ["tuizi", "xingta"])
        model = arena.build_model_from_checkpoint(arena.load_checkpoint(ckpt)).eval().requires_grad_(False)

        raw_records = []
        trajectories = []
        for idx, (seed, seat, first, pair) in enumerate((
            (193499001, 1, 1, ["tuizi", "xingta"]),
            (193499002, 2, 2, ["xingta", "tuizi"]),
        ), start=1):
            job = gate.layered_v2_job(
                f"R134-TEST-{idx:02d}", decks, pair,
                seed=seed, seat=seat, first=first,
                opponent_mode="heuristic", model=model, db=db,
                checkpoint_sha=ckpt_sha, category_mix_eps=0.0,
                model_yesno=True, model_choose=True,
            )
            rec = gate.collect_layered_v2(job, db, decks, model)
            traj = rlc.build_learner_trajectory(rec, gamma=0.99, lam=0.95)
            raw_records.append(rec)
            trajectories.append(traj)

        pver = trajectories[0].transitions[0].policy_version
        afp = gate.admission_fingerprint()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            man_p = td_p / "rollout_manifest.json"
            man_p.write_text(json.dumps({
                "ppo_admissible": True,
                "gate_version": gate.LAYERED_V2_VERSION,
                "audit_fingerprint": afp,
                "model_sha256": ckpt_sha,
                "policy_version": pver,
                "model_yesno": True,
                "model_choose": True,
                "total_episodes": len(trajectories),
                "total_transitions": sum(len(t.transitions) for t in trajectories),
            }, indent=2), encoding="utf-8")

            traj_p = td_p / "trajectories.pt"
            torch.save({"raw_records": raw_records, "trajectories": trajectories}, traj_p)
            aud_p = td_p / "audit_manifest.json"

            # 1. Real subprocess CLI execution (independent process boundary)
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1", WS_GAME_ROOT=str(root))
            proc = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "r134_independent_audit.py"),
                 "--manifest", str(man_p),
                 "--trajectories", str(traj_p),
                 "--checkpoint", str(ckpt),
                 "--policy-version", pver,
                 "--output", str(aud_p)],
                capture_output=True, text=True, env=env, check=False,
            )
            self.assertEqual(proc.returncode, 0, f"CLI failed: stdout={proc.stdout} stderr={proc.stderr}")
            self.assertTrue(aud_p.is_file())
            out_info = json.loads(proc.stdout.strip())
            binding = gate.validate_ppo_admission_binding(
                manifest_path=man_p,
                audit_manifest_path=aud_p,
                expected_audit_sha256=out_info["audit_sha256"],
                expected_episodes=len(trajectories),
                expected_transitions=sum(len(t.transitions) for t in trajectories),
                expected_policy_version=pver,
                expected_checkpoint_sha256=ckpt_sha,
                expected_trajectories_digest=gate.trajectories_digest(trajectories),
                model_yesno=True,
                model_choose=True,
                require_identity_fields=True,
            )
            self.assertEqual(binding["audit_manifest"]["self_certified"], False)

            # 2. P0-2 Negative: Swapping trajectories order against raw_records must fail closed AND leave no audit file
            bad_swap_p = td_p / "bad_swap.pt"
            torch.save({"raw_records": raw_records, "trajectories": list(reversed(trajectories))}, bad_swap_p)
            bad_aud_1 = td_p / "bad_audit_1.json"
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                ia.audit_persisted_rollout(
                    rollout_manifest_path=man_p,
                    trajectories_pt_path=bad_swap_p,
                    checkpoint_path=ckpt,
                    expected_policy_version=pver,
                    audit_output_path=bad_aud_1,
                    game_root=root,
                )
            self.assertFalse(bad_aud_1.exists(), "Failed audit must not leave audit file on disk")

            # 3. P0-2 Negative: Mutating transition content inside trajectories while keeping raw_records valid must fail closed
            from dataclasses import replace as dc_replace
            bad_trajs = copy.deepcopy(trajectories)
            t0_mut = list(bad_trajs[0].transitions)
            t0_mut[0] = dc_replace(t0_mut[0], reward=99.0)
            bad_trajs[0] = dc_replace(bad_trajs[0], transitions=tuple(t0_mut))
            bad_mut_p = td_p / "bad_mut.pt"
            torch.save({"raw_records": raw_records, "trajectories": bad_trajs}, bad_mut_p)
            bad_aud_2 = td_p / "bad_audit_2.json"
            with self.assertRaisesRegex(ValueError, "content digest mismatch"):
                ia.audit_persisted_rollout(
                    rollout_manifest_path=man_p,
                    trajectories_pt_path=bad_mut_p,
                    checkpoint_path=ckpt,
                    expected_policy_version=pver,
                    audit_output_path=bad_aud_2,
                    game_root=root,
                )
            self.assertFalse(bad_aud_2.exists(), "Failed audit must not leave audit file on disk")

            # 4. R134-Fix2 / R135 P1: Mutating transition identity/version fields (keeping meta intact) must fail closed
            for field_name, bad_val in (
                ("seat", 2 if trajectories[0].meta.seat == 1 else 1),
                ("episode_id", "FORGED-EP"),
                ("feature_schema_version", 99),
                ("policy_arch_version", "forged_arch"),
            ):
                bad_id_trajs = copy.deepcopy(trajectories)
                t0_list = list(bad_id_trajs[0].transitions)
                t0_list[0] = dc_replace(t0_list[0], **{field_name: bad_val})
                bad_id_trajs[0] = dc_replace(bad_id_trajs[0], transitions=tuple(t0_list))
                with self.assertRaises(ValueError):
                    gate.trajectory_digest(bad_id_trajs[0])
                bad_id_p = td_p / f"bad_{field_name}.pt"
                torch.save({"raw_records": raw_records, "trajectories": bad_id_trajs}, bad_id_p)
                bad_aud_id = td_p / f"bad_aud_{field_name}.json"
                with self.assertRaises(ValueError):
                    ia.audit_persisted_rollout(
                        rollout_manifest_path=man_p,
                        trajectories_pt_path=bad_id_p,
                        checkpoint_path=ckpt,
                        expected_policy_version=pver,
                        audit_output_path=bad_aud_id,
                        game_root=root,
                    )
                self.assertFalse(bad_aud_id.exists())

    def test_end_to_end_cli_history_train_and_mirror_selfplay(self):
        """R134-Fix2 P0: Real subprocess CLI audit for P3 vs A2 (history_train), P3 vs P6 (history_train), and P3 mirror selfplay."""
        p3 = Path(r"D:\temp\ws-d11-native-9bfda18\r132\r132_v2_P3.pt")
        p6 = Path(r"D:\temp\ws-d11-native-9bfda18\r133\r132_v2_P6.pt")
        a2 = Path(r"D:\temp\ws-d11-native-9bfda18\r113\guarded.pt")
        root = Path(os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
        if not (p3.is_file() and p6.is_file() and a2.is_file()
                and (root / "Weiss Schwarz_Data/StreamingAssets/Cards").is_dir()):
            self.skipTest("CH-0.7 card data or P3/P6/A2 checkpoints not present on disk")

        p3_sha = hashlib.sha256(p3.read_bytes()).hexdigest()
        p6_sha = hashlib.sha256(p6.read_bytes()).hexdigest()
        a2_sha = hashlib.sha256(a2.read_bytes()).hexdigest()
        db = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
        decks = arena.load_decks(db, root, ["tuizi", "xingta"])
        m_p3 = arena.build_model_from_checkpoint(arena.load_checkpoint(p3)).eval().requires_grad_(False)
        m_p6 = arena.build_model_from_checkpoint(arena.load_checkpoint(p6)).eval().requires_grad_(False)
        m_a2 = arena.build_model_from_checkpoint(arena.load_checkpoint(a2)).eval().requires_grad_(False)

        specs = [
            ("R134-HIST-A2", 193499101, 1, 1, ["tuizi", "tuizi"], "history_train", m_a2, a2_sha),
            ("R134-HIST-P6", 193499102, 2, 1, ["xingta", "xingta"], "history_train", m_p6, p6_sha),
            ("R134-MIR-SP", 193499103, 1, 2, ["tuizi", "tuizi"], "selfplay", None, None),
        ]
        raw_records, trajectories = [], []
        for ep_id, seed, seat, first, pair, mode, opp_m, opp_sha in specs:
            job = gate.layered_v2_job(
                ep_id, decks, pair,
                seed=seed, seat=seat, first=first,
                opponent_mode=mode, model=m_p3, db=db,
                checkpoint_sha=p3_sha, category_mix_eps=0.0,
                model_yesno=True, model_choose=True,
                opponent_model=opp_m, opponent_sha=opp_sha,
            )
            rec = gate.collect_layered_v2(job, db, decks, m_p3, opponent_model=opp_m)
            traj = rlc.build_learner_trajectory(
                rec, gamma=0.99, lam=0.95,
                history_sha=opp_sha if mode == "history_train" else None,
            )
            raw_records.append(rec)
            trajectories.append(traj)

        pver = trajectories[0].transitions[0].policy_version
        afp = gate.admission_fingerprint()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            man_p = td_p / "rollout_manifest.json"
            man_p.write_text(json.dumps({
                "ppo_admissible": True,
                "gate_version": gate.LAYERED_V2_VERSION,
                "audit_fingerprint": afp,
                "model_sha256": p3_sha,
                "policy_version": pver,
                "model_yesno": True,
                "model_choose": True,
                "total_episodes": len(trajectories),
                "total_transitions": sum(len(t.transitions) for t in trajectories),
            }, indent=2), encoding="utf-8")
            traj_p = td_p / "trajectories.pt"
            torch.save({"raw_records": raw_records, "trajectories": trajectories}, traj_p)
            aud_p = td_p / "audit_manifest.json"

            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1", WS_GAME_ROOT=str(root))
            # 1. Missing --opponent-checkpoint must fail closed
            proc_fail = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "r134_independent_audit.py"),
                 "--manifest", str(man_p), "--trajectories", str(traj_p),
                 "--checkpoint", str(p3), "--policy-version", pver, "--output", str(aud_p)],
                capture_output=True, text=True, env=env, check=False,
            )
            self.assertNotEqual(proc_fail.returncode, 0)
            self.assertFalse(aud_p.exists())

            # 2. Providing --opponent-checkpoint mappings succeeds end-to-end
            proc_ok = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "r134_independent_audit.py"),
                 "--manifest", str(man_p), "--trajectories", str(traj_p),
                 "--checkpoint", str(p3), "--policy-version", pver, "--output", str(aud_p),
                 "--opponent-checkpoint", f"{a2_sha}={a2}",
                 "--opponent-checkpoint", f"{p6_sha}={p6}"],
                capture_output=True, text=True, env=env, check=False,
            )
            self.assertEqual(proc_ok.returncode, 0, f"CLI failed: stdout={proc_ok.stdout} stderr={proc_ok.stderr}")
            self.assertTrue(aud_p.is_file())
            out_info = json.loads(proc_ok.stdout.strip())
            gate.validate_ppo_admission_binding(
                manifest_path=man_p,
                audit_manifest_path=aud_p,
                expected_audit_sha256=out_info["audit_sha256"],
                expected_episodes=len(trajectories),
                expected_transitions=sum(len(t.transitions) for t in trajectories),
                expected_policy_version=pver,
                expected_checkpoint_sha256=p3_sha,
                expected_trajectories_digest=gate.trajectories_digest(trajectories),
                model_yesno=True,
                model_choose=True,
                require_identity_fields=True,
            )


if __name__ == "__main__":
    unittest.main()
