"""Dedicated 14-case test suite for WS-AI R47-C-2 Second Controlled PPO Update."""
from __future__ import annotations

from copy import deepcopy
import json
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
import cards  # noqa: E402
import ppo_trainer as ppo  # noqa: E402
import r47_b3_release_critic as rel  # noqa: E402
import r47_c2_collect as c2c  # noqa: E402
import r47_c2_ppo_update as c2u  # noqa: E402
import test_r47_c_prep as cprep_t  # noqa: E402
import training_gate as gate  # noqa: E402

TEMP_ROOT = Path(r"D:\temp\ws-d11-native-9bfda18")
GAME_ROOT = Path(r"D:\CyberWS CH-0.7")
C1_PATH = TEMP_ROOT / "r47" / "R47-C" / "checkpoints" / "r47_ppo_update_0001_candidate.pt"
C2_DIR = TEMP_ROOT / "r47" / "R47-C-2"
C2_PATH = C2_DIR / "checkpoints" / "r47_ppo_update_0002_candidate.pt"
C2_DATA_DIR = TEMP_ROOT / "r47" / "R47-C-2-Data"


class R47C2PPOUpdateTests(unittest.TestCase):
    def _require_artifacts(self) -> None:
        if not (C1_PATH.exists() and C2_PATH.exists() and (C2_DIR / "summary.json").exists()):
            self.skipTest("R47-C-2 artifacts not present on this host")

    def _deck_sig(self) -> str:
        db = cards.CardDB(GAME_ROOT / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
        decks = arena.load_decks(db, GAME_ROOT, ["bd2", "xingta"])
        return arena.effect_fingerprint(db, decks)

    def test_01_r47_0001_starting_model_identity(self):
        self._require_artifacts()
        _, sha, _, pver = c2c.verify_r47_0001_identity(C1_PATH, self._deck_sig())
        self.assertEqual(sha, c2u.EXPECTED_R47_0001_SHA)
        self.assertEqual(pver, c2u.EXPECTED_R47_0001_POLICY_VER)

    def test_02_512_game_data_identity_and_26757_transitions(self):
        self._require_artifacts()
        man = json.loads((C2_DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
        summ = json.loads((C2_DATA_DIR / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(len(man["episodes"]), 512)
        self.assertEqual(summ["total_transitions"], 26757)
        self.assertEqual(man["historical_seed_overlap"], 0)

    def test_03_scheme_b_dual_optimizer_init_preserves_weights(self):
        model = cprep_t._make_synthetic_indep_model()
        w0 = gate.weights(model)
        ao, co = ppo.build_dual_optimizers(model, actor_lr=5e-5, critic_lr=1e-4)
        info = ppo.validate_dual_optimizers(model, ao, co)
        self.assertEqual(gate.weights(model), w0)
        self.assertEqual(info["actor_param_count"] + info["critic_param_count"], info["total_param_count"])

    def test_04_actor_critic_gradient_isolation(self):
        model = cprep_t._make_synthetic_indep_model()
        trajs = cprep_t._make_synthetic_trajs(model, n_episodes=4, steps_per_ep=4)
        batch = ppo._collate_transitions([t for tr in trajs for t in tr.transitions][:16])
        model.zero_grad(set_to_none=True)
        lp, _, _, v = model.policy_distribution(
            batch["states"], batch["candidates"], batch["ids"],
            categories=batch["categories"], mask=batch["mask"], category_mix_eps=0.10,
        )
        (-lp.gather(1, batch["actions"][:, None]).mean()).backward()
        self.assertTrue(all(p.grad is None for n, p in model.named_parameters() if n.startswith(("critic_encoder.", "critic."))))

        model.zero_grad(set_to_none=True)
        _, _, _, v2 = model.policy_distribution(
            batch["states"], batch["candidates"], batch["ids"],
            categories=batch["categories"], mask=batch["mask"], category_mix_eps=0.10,
        )
        (v2.pow(2).mean()).backward()
        self.assertTrue(all(p.grad is None for n, p in model.named_parameters() if not n.startswith(("critic_encoder.", "critic."))))

    def test_05_dual_scheduler_state_saved_and_reloadable(self):
        self._require_artifacts()
        raw = torch.load(C2_PATH, map_location="cpu", weights_only=False)
        self.assertIn("actor_scheduler_state_dict", raw)
        self.assertIn("critic_scheduler_state_dict", raw)
        self.assertEqual(raw["actor_scheduler_state_dict"]["last_epoch"], 1)
        self.assertEqual(raw["critic_scheduler_state_dict"]["last_epoch"], 1)

    def test_06_pre_update_snapshot_reload_exact(self):
        self._require_artifacts()
        snap_p = C2_DIR / "r47c2_pre_update_snapshot.pt"
        self.assertTrue(snap_p.exists())
        snap = torch.load(snap_p, map_location="cpu", weights_only=False)
        c1_m = arena.build_model_from_checkpoint(arena.load_checkpoint(C1_PATH, deck_signature=self._deck_sig())).eval()
        for k, v in c1_m.state_dict().items():
            self.assertTrue(torch.equal(snap["model_state_dict"][k], v))

    def test_07_auto_stop_gates_active(self):
        model = cprep_t._make_synthetic_indep_model()
        trajs = cprep_t._make_synthetic_trajs(model, n_episodes=4, steps_per_ep=4)
        ao, co = ppo.build_dual_optimizers(model, actor_lr=5e-5, critic_lr=1e-4)
        upd = ppo.PPOUpdater(model, ppo.PPOConfig(min_episodes=4, ppo_epochs=1, max_clip_fraction=0.35))
        with self.assertRaisesRegex(ppo.PPOUpdateGateError, "clip_fraction above bound"):
            upd.update(trajs, actor_optimizer=ao, critic_optimizer=co, _inject_gate_override={"clip_fraction": 0.50})

    def test_08_base_exception_rollback_integrity(self):
        model = cprep_t._make_synthetic_indep_model()
        sd0 = deepcopy(model.state_dict())
        trajs = cprep_t._make_synthetic_trajs(model, n_episodes=4, steps_per_ep=6)
        ao, co = ppo.build_dual_optimizers(model, actor_lr=5e-5, critic_lr=1e-4)
        upd = ppo.PPOUpdater(model, ppo.PPOConfig(min_episodes=4, ppo_epochs=1, batch_size=8))
        orig_step = ao.step
        calls = {"n": 0}
        def _boom(*a, **kw):
            calls["n"] += 1
            if calls["n"] == 2:
                raise KeyboardInterrupt("injected")
            return orig_step(*a, **kw)
        ao.step = _boom
        with self.assertRaises(KeyboardInterrupt):
            upd.update(trajs, actor_optimizer=ao, critic_optimizer=co)
        for k, v in sd0.items():
            self.assertTrue(torch.equal(model.state_dict()[k], v))

    def test_09_parameter_change_budgets_respected(self):
        self._require_artifacts()
        summ = json.loads((C2_DIR / "summary.json").read_text(encoding="utf-8"))
        self.assertLessEqual(summ["actor_delta_overview"]["total_l2_delta"], 0.50)
        self.assertLessEqual(summ["critic_delta_overview"]["total_l2_delta"], 0.50)

    def test_10_r47_0002_checkpoint_metadata_complete_and_non_production(self):
        self._require_artifacts()
        raw = torch.load(C2_PATH, map_location="cpu", weights_only=False)
        self.assertIs(raw["is_production_checkpoint"], False)
        meta = raw["ppo_checkpoint_metadata"]
        ppo.validate_formal_checkpoint_metadata(meta)
        self.assertEqual(meta["update_index"], 2)
        self.assertEqual(meta["parent_checkpoint_sha256"], c2u.EXPECTED_R47_0001_SHA)
        self.assertEqual(meta["deck_pool"], ["bd2", "xingta"])
        self.assertIn("independent_audit_sha256", meta)

    def test_11_atomic_save_verified(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "cand.pt"
            ppo.atomic_save_checkpoint({"ok": 1}, target)
            h0 = rel.sha256_file(target)
            with mock.patch("os.replace", side_effect=OSError("fail")):
                with self.assertRaises(OSError):
                    ppo.atomic_save_checkpoint({"ok": 2}, target)
            self.assertEqual(rel.sha256_file(target), h0)

    def test_12_strict_reload_and_distinct_policy_version(self):
        self._require_artifacts()
        deck_sig = self._deck_sig()
        ckpt = arena.load_checkpoint(C2_PATH, deck_signature=deck_sig)
        m = arena.build_model_from_checkpoint(ckpt).eval()
        incompat = m.load_state_dict(ckpt["model"], strict=True)
        self.assertEqual(list(incompat.missing_keys), [])
        self.assertEqual(list(incompat.unexpected_keys), [])
        new_pver = ckpt["ppo_checkpoint_metadata"]["policy_version"]
        self.assertNotEqual(new_pver, c2u.EXPECTED_R47_0001_POLICY_VER)

    def test_13_all_7_historical_and_parent_checkpoints_unchanged(self):
        self._require_artifacts()
        hist = rel.verify_historical_checkpoints(TEMP_ROOT)
        self.assertEqual(len(hist), 5)
        self.assertEqual(rel.sha256_file(C1_PATH), c2u.EXPECTED_R47_0001_SHA)
        b3_p = TEMP_ROOT / "r47" / "R47-B3" / "model" / "r47_critic_independent_encoder.pt"
        self.assertEqual(rel.sha256_file(b3_p), c2u.EXPECTED_B3_SHA)

    def test_14_epoch_limit_hard_constraint_enforced(self):
        cfg = c2u.build_frozen_c2_config(26757)
        c2u.validate_epoch_limit(cfg)
        with self.assertRaisesRegex(ValueError, "ppo_epochs must be 1"):
            c2u.validate_epoch_limit({**cfg, "ppo_epochs": 2})


if __name__ == "__main__":
    unittest.main()
