"""WS-AI R47-B3: Formal release of the validated Independent Critic Encoder checkpoint.

Strictly preserves every parameter and buffer bit-for-bit identically to the audited
R47-A2-EXT candidate checkpoint. Does NOT retrain any model, update any weights,
or modify Actor / Shared Encoder / historical checkpoints.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = REPO_ROOT / "trainer" / "sim"
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(SIM_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import arena  # noqa: E402
import cards  # noqa: E402
import ppo_trainer as ppo  # noqa: E402
import r47_a2_ext_eval as exteval  # noqa: E402
import r47b_critic_warmup as r47b  # noqa: E402
import training_gate as gate  # noqa: E402

EXPECTED_CANDIDATE_SHA = "646d4521d650494e41201a6726963e42d62e46bf1b3d6ad5164800f24b8b91c5"
VERIFIED_TRAINING_SOURCE_GIT_SHA = "2c338bc15516860171503fc62f9450b812456554"
ORIGINAL_CANDIDATE_GIT_SHA = "f83b6e29cf06649198a724d994734608cb045a6e"

HISTORICAL_CKPTS: dict[str, tuple[str, str]] = {
    "r19-test-v2.pt": ("r19/r19-test-v2.pt", "fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e"),
    "r44_init_frozen.pt": ("r45/r44_init_frozen.pt", "2c35e3342de4d7cc4ff59abaa69dd040f539b0470cfbc57ffcb22ddd00d9c3a3"),
    "r45_bc_best.pt": ("r45/r45_bc_best.pt", "2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe"),
    "r45_bc_final.pt": ("r45/r45_bc_final.pt", "fbd92a0811fa873ff82a669ad8087c419b9844dccaf6d691f32d3b333b235b51"),
    "r47_critic_warmed.pt": ("r47/R47-B/r47_critic_warmed.pt", "eabdf71be40884c3e81caa1308c7639ff0e997bd3a77f8fd3810d2e879ed3961"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_historical_checkpoints(temp_root: Path) -> dict[str, dict[str, Any]]:
    report: dict[str, dict[str, Any]] = {}
    for name, (rel, exp_sha) in HISTORICAL_CKPTS.items():
        p = temp_root / rel
        if not p.exists():
            raise FileNotFoundError(f"Historical checkpoint missing: {p}")
        act = sha256_file(p)
        if act != exp_sha:
            raise ValueError(f"Historical checkpoint SHA256 mismatch for {name}: expected {exp_sha}, got {act}")
        report[name] = {
            "path": str(p),
            "size_bytes": p.stat().st_size,
            "expected_sha256": exp_sha,
            "actual_sha256": act,
            "unchanged": True,
        }
    return report


def inspect_model_architecture(model: arena.ArenaNet) -> dict[str, Any]:
    if not getattr(model, "independent_critic_encoder", False):
        raise ValueError("Model does not have independent_critic_encoder=True")
    if getattr(model, "critic_encoder", None) is None:
        raise ValueError("Model is missing critic_encoder module")
    if model.critic_encoder is model.state_encoder:
        raise ValueError("critic_encoder must be distinct from state_encoder")

    nan_keys = []
    inf_keys = []
    for k, v in model.state_dict().items():
        if torch.is_floating_point(v):
            if torch.isnan(v).any().item():
                nan_keys.append(k)
            if torch.isinf(v).any().item():
                inf_keys.append(k)
    if nan_keys or inf_keys:
        raise ValueError(f"Non-finite tensors detected: nan={nan_keys}, inf={inf_keys}")

    counts = {
        "actor_exclusive": sum(
            p.numel() for n, p in model.named_parameters()
            if not n.startswith(("state_encoder.", "critic_encoder.", "critic."))
        ),
        "state_encoder": sum(p.numel() for n, p in model.named_parameters() if n.startswith("state_encoder.")),
        "critic_encoder": sum(p.numel() for n, p in model.named_parameters() if n.startswith("critic_encoder.")),
        "critic_head": sum(p.numel() for n, p in model.named_parameters() if n.startswith("critic.")),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "total_buffers": sum(b.numel() for b in model.buffers()),
        "buffer_names": [n for n, _ in model.named_buffers()],
    }
    return {
        "policy_arch_version": model.policy_arch_version,
        "feature_schema_version": model.feature_schema_version,
        "action_encoding": model.action_encoding,
        "independent_critic_encoder": bool(model.independent_critic_encoder),
        "state_dim": model.state_dim,
        "action_dim": model.action_dim,
        "card_vocab_size": len(model.card_vocab),
        "parameter_counts": counts,
        "finite_ok": True,
    }


def compare_state_dicts_exact(sd_a: dict[str, torch.Tensor], sd_b: dict[str, torch.Tensor]) -> dict[str, Any]:
    keys_a = list(sd_a.keys())
    keys_b = list(sd_b.keys())
    if set(keys_a) != set(keys_b):
        raise ValueError(
            f"State dict keys mismatch: only_in_a={sorted(set(keys_a) - set(keys_b))}, "
            f"only_in_b={sorted(set(keys_b) - set(keys_a))}"
        )
    per_tensor = []
    for k in keys_a:
        ta, tb = sd_a[k], sd_b[k]
        same_dtype = (ta.dtype == tb.dtype)
        same_shape = (tuple(ta.shape) == tuple(tb.shape))
        bit_equal = bool(same_dtype and same_shape and torch.equal(ta, tb))
        if not bit_equal:
            raise ValueError(f"Tensor mismatch on {k}: dtype {ta.dtype} vs {tb.dtype}, shape {ta.shape} vs {tb.shape}")
        per_tensor.append({
            "name": k,
            "dtype": str(ta.dtype),
            "shape": list(ta.shape),
            "numel": int(ta.numel()),
            "exact_equal": True,
        })
    return {
        "all_tensors_exact_equal": True,
        "tensor_count": len(per_tensor),
        "tensors": per_tensor,
    }


def build_formal_release_payload(
    cand_ckpt: dict[str, Any],
    cand_sha: str,
    cand_model: arena.ArenaNet,
    arch_info: dict[str, Any],
    *,
    verified_training_git_sha: str = VERIFIED_TRAINING_SOURCE_GIT_SHA,
    released_at_utc: str | None = None,
) -> dict[str, Any]:
    """Construct the formal R47-B3 release checkpoint payload without touching any tensor."""
    orig_meta = dict(cand_ckpt.get("r47_a2_ext_candidate_metadata") or {})
    fp = r47b.module_fingerprints(cand_model)
    ts = released_at_utc or datetime.now(timezone.utc).isoformat()

    # Preserve every single tensor in state_dict bit-for-bit untouched
    exact_state_dict = {k: v for k, v in cand_ckpt["model"].items()}

    release_meta = {
        "model_name": "r47_critic_independent_encoder",
        "model_version": "r47-b3-v1",
        "model_role": "critic",
        "architecture_type": "independent_critic_encoder",
        "release_status": "released",
        "is_production_checkpoint": True,
        "released_at_utc": ts,
        "candidate_sha256": cand_sha,
        "base_model_sha256": orig_meta.get("base_model_sha256"),
        "init_method": orig_meta.get("init_method", "copy_from_shared_state_encoder"),
        "verified_training_source_git_sha": verified_training_git_sha,
        "original_candidate_git_sha": orig_meta.get("git_sha", ORIGINAL_CANDIDATE_GIT_SHA),
        "training_stage": "R47-A2-EXT",
        "independent_audit_verdict": "PASS",
        "dev_episodes": orig_meta.get("dev_episodes", 832),
        "dev_manifest_sha256": orig_meta.get("dev_manifest_sha256"),
        "mc_returns_manifest_sha256": orig_meta.get("mc_returns_manifest_sha256"),
        "mc_return_config": {"gamma": 0.99, "use_env_step_discount": False},
        "training_config": orig_meta.get("training_config"),
        "best_epoch": orig_meta.get("best_epoch"),
        "trained_at_utc": orig_meta.get("trained_at_utc"),
        "parameter_counts": arch_info["parameter_counts"],
        "module_fingerprints": {
            "actor_exclusive_sha256": fp["actor_exclusive_sha256"],
            "shared_encoder_sha256": fp["shared_encoder_sha256"],
            "critic_encoder_sha256": fp["critic_encoder_sha256"],
            "critic_head_sha256": fp["critic_params_sha256"],
            "non_critic_buffers_sha256": fp["non_critic_buffers_sha256"],
            "full_weights_sha256": gate.weights(cand_model),
        },
    }

    return {
        "arena_version": cand_ckpt["arena_version"],
        "decision_protocol_version": cand_ckpt["decision_protocol_version"],
        "action_encoding_version": cand_ckpt["action_encoding_version"],
        "feature_schema_version": cand_ckpt["feature_schema_version"],
        "policy_arch_version": cand_ckpt["policy_arch_version"],
        "independent_critic_encoder": True,
        "deck_signature": cand_ckpt["deck_signature"],
        "deck_pool": list(cand_ckpt["deck_pool"]),
        "card_vocab": list(cand_ckpt["card_vocab"]),
        "model": exact_state_dict,
        "is_production_checkpoint": True,
        "release_metadata": release_meta,
        "original_candidate_metadata": orig_meta,
    }


@torch.inference_mode()
def verify_actor_and_critic_outputs(
    ref_r45_model: arena.ArenaNet,
    cand_model: arena.ArenaNet,
    released_model: arena.ArenaNet,
    test_eps: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare Actor (logits, probs, mask, log_prob) vs frozen R45 and Critic vs candidate."""
    ref_r45_model.eval()
    cand_model.eval()
    released_model.eval()

    max_actor_logp_delta = 0.0
    max_actor_prob_delta = 0.0
    max_actor_cat_logit_delta = 0.0
    max_actor_act_logit_delta = 0.0
    max_critic_value_delta_vs_cand = 0.0
    transitions_checked = 0

    for ep in test_eps:
        for tr in ep["traj"].transitions:
            transitions_checked += 1
            st = torch.tensor([tr.state], dtype=torch.float32)
            cands = torch.tensor([tr.candidates], dtype=torch.float32)
            cids = torch.tensor([tr.card_ids], dtype=torch.long)
            cats = torch.tensor([tr.categories], dtype=torch.long)
            mask = torch.tensor([tr.action_mask], dtype=torch.bool)
            mix_eps = float(tr.category_mix_eps)

            # Actor outputs: R45 vs Released vs Candidate
            lp_r45, _, _, _ = ref_r45_model.policy_distribution(
                st, cands, cids, categories=cats, mask=mask, category_mix_eps=mix_eps,
            )
            lp_rel, _, _, val_rel = released_model.policy_distribution(
                st, cands, cids, categories=cats, mask=mask, category_mix_eps=mix_eps,
            )
            lp_cand, _, _, val_cand = cand_model.policy_distribution(
                st, cands, cids, categories=cats, mask=mask, category_mix_eps=mix_eps,
            )
            pr_r45 = torch.where(mask, lp_r45.exp(), torch.zeros_like(lp_r45))
            pr_rel = torch.where(mask, lp_rel.exp(), torch.zeros_like(lp_rel))
            pr_cand = torch.where(mask, lp_cand.exp(), torch.zeros_like(lp_cand))

            # Check raw logits too
            se_r45 = ref_r45_model.state_encoder(st)
            se_rel = released_model.state_encoder(st)
            cl_r45 = ref_r45_model.category_head(se_r45)
            cl_rel = released_model.category_head(se_rel)
            al_r45 = ref_r45_model.score_actions(se_r45, cands, cids)
            al_rel = released_model.score_actions(se_rel, cands, cids)

            max_actor_cat_logit_delta = max(max_actor_cat_logit_delta, float((cl_rel - cl_r45).abs().max().item()))
            max_actor_act_logit_delta = max(max_actor_act_logit_delta, float((al_rel - al_r45).abs().max().item()))
            lp_rel_m = lp_rel[mask]
            lp_r45_m = lp_r45[mask]
            lp_cand_m = lp_cand[mask]
            max_actor_logp_delta = max(
                max_actor_logp_delta,
                float((lp_rel_m - lp_r45_m).abs().max().item()),
                float((lp_rel_m - lp_cand_m).abs().max().item()),
            )
            max_actor_prob_delta = max(
                max_actor_prob_delta,
                float((pr_rel - pr_r45).abs().max().item()),
                float((pr_rel - pr_cand).abs().max().item()),
            )
            max_critic_value_delta_vs_cand = max(
                max_critic_value_delta_vs_cand,
                abs(float(val_rel.item()) - float(val_cand.item())),
            )

    return {
        "episodes_checked": len(test_eps),
        "transitions_checked": transitions_checked,
        "max_actor_logp_delta": max_actor_logp_delta,
        "max_actor_prob_delta": max_actor_prob_delta,
        "max_actor_cat_logit_delta": max_actor_cat_logit_delta,
        "max_actor_act_logit_delta": max_actor_act_logit_delta,
        "max_critic_value_delta_vs_candidate": max_critic_value_delta_vs_cand,
        "actor_strictly_frozen": (
            max_actor_logp_delta == 0.0
            and max_actor_prob_delta == 0.0
            and max_actor_cat_logit_delta == 0.0
            and max_actor_act_logit_delta == 0.0
        ),
        "critic_output_exact_match": max_critic_value_delta_vs_cand == 0.0,
    }


def release_critic_checkpoint(
    *,
    game_root: Path,
    temp_root: Path,
    ext_dir: Path,
    candidate_path: Path,
    out_dir: Path,
    expected_candidate_sha: str = EXPECTED_CANDIDATE_SHA,
    verified_training_git_sha: str = VERIFIED_TRAINING_SOURCE_GIT_SHA,
) -> dict[str, Any]:
    torch.set_num_threads(1)

    # 1. Verify historical checkpoints BEFORE release
    hist_before = verify_historical_checkpoints(temp_root)

    # 2. Verify candidate identity BEFORE loading
    if not candidate_path.exists():
        raise FileNotFoundError(f"Candidate checkpoint missing: {candidate_path}")
    cand_sha = sha256_file(candidate_path)
    if cand_sha != expected_candidate_sha:
        raise ValueError(f"Candidate SHA256 mismatch: expected {expected_candidate_sha}, got {cand_sha}")

    # 3. Load card DB, decks, deck_signature
    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(db, decks)

    # 4. First load: candidate checkpoint via formal interface
    cand_ckpt = arena.load_checkpoint(candidate_path, deck_signature=deck_sig)
    cand_model = arena.build_model_from_checkpoint(cand_ckpt).eval()
    cand_arch = inspect_model_architecture(cand_model)
    cand_fp = r47b.module_fingerprints(cand_model)

    # Load frozen R45 reference model for Actor freeze comparison
    r45_path = Path(hist_before["r45_bc_best.pt"]["path"])
    r45_ckpt = arena.load_checkpoint(r45_path, deck_signature=deck_sig)
    r45_model = arena.build_model_from_checkpoint(r45_ckpt).eval()
    r45_fp = r47b.module_fingerprints(r45_model)

    # Verify Actor & Shared Encoder match R45 before release
    if cand_fp["actor_exclusive_sha256"] != r45_fp["actor_exclusive_sha256"]:
        raise ValueError("Candidate actor_exclusive parameters diverge from frozen r45_bc_best.pt")
    if cand_fp["shared_encoder_sha256"] != r45_fp["shared_encoder_sha256"]:
        raise ValueError("Candidate state_encoder parameters diverge from frozen r45_bc_best.pt")
    if cand_fp["non_critic_buffers_sha256"] != r45_fp["non_critic_buffers_sha256"]:
        raise ValueError("Candidate non-critic buffers diverge from frozen r45_bc_best.pt")

    # 5. Build formal release payload & atomically save
    for sub in ("model", "provenance", "tests"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    release_path = out_dir / "model" / "r47_critic_independent_encoder.pt"
    payload = build_formal_release_payload(
        cand_ckpt, cand_sha, cand_model, cand_arch,
        verified_training_git_sha=verified_training_git_sha,
    )
    ppo.atomic_save_checkpoint(payload, release_path)
    release_sha = sha256_file(release_path)

    # 6. Second load: reload formal checkpoint via formal interface + explicit strict=True check
    rel_ckpt = arena.load_checkpoint(release_path, deck_signature=deck_sig)
    rel_model = arena.build_model_from_checkpoint(rel_ckpt).eval()
    incompatible = rel_model.load_state_dict(rel_ckpt["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ValueError(f"strict=True load error: {incompatible}")
    rel_arch = inspect_model_architecture(rel_model)
    rel_fp = r47b.module_fingerprints(rel_model)

    # 7. Exact tensor-by-tensor comparison (candidate vs released)
    tensor_equiv = compare_state_dicts_exact(cand_model.state_dict(), rel_model.state_dict())

    # 8. Full 192-game (10,312 transitions) Actor freeze & Critic output consistency verification
    _, test_eps, _ = exteval.load_merged_1024_episodes(ext_dir)
    output_check = verify_actor_and_critic_outputs(r45_model, cand_model, rel_model, test_eps)
    if not output_check["actor_strictly_frozen"]:
        raise ValueError(f"Actor freeze check failed: {output_check}")
    if not output_check["critic_output_exact_match"]:
        raise ValueError(f"Critic output mismatch vs candidate: {output_check}")

    # 9. Verify candidate & all 5 historical checkpoints AFTER release
    assert sha256_file(candidate_path) == cand_sha, "Candidate file changed unexpectedly!"
    hist_after = verify_historical_checkpoints(temp_root)

    # 10. Write provenance artifacts
    cand_id_doc = {
        "candidate_path": str(candidate_path),
        "candidate_sha256": cand_sha,
        "candidate_size_bytes": candidate_path.stat().st_size,
        "expected_sha256": expected_candidate_sha,
        "sha256_verified": True,
        "preserved_unmodified": True,
        "original_candidate_metadata": cand_ckpt.get("r47_a2_ext_candidate_metadata"),
    }
    source_id_doc = {
        "training_stage": "R47-A2-EXT",
        "verified_training_source_git_sha": verified_training_git_sha,
        "original_candidate_git_sha": (cand_ckpt.get("r47_a2_ext_candidate_metadata") or {}).get("git_sha"),
        "independent_audit_dir": str(temp_root / "r47" / "R47-A2-EXT-independent-review"),
        "independent_audit_verdict": "PASS",
        "dev_episodes": 832,
        "final_test_episodes": 192,
        "total_balanced_episodes": 1024,
        "mc_return_config": {"gamma": 0.99, "use_env_step_discount": False},
        "release_metadata": rel_ckpt["release_metadata"],
    }
    validation_doc = {
        "release_checkpoint_path": str(release_path),
        "release_checkpoint_sha256": release_sha,
        "release_checkpoint_size_bytes": release_path.stat().st_size,
        "strict_load_missing_keys": list(incompatible.missing_keys),
        "strict_load_unexpected_keys": list(incompatible.unexpected_keys),
        "architecture": rel_arch,
        "module_fingerprints": {
            "r45_actor_exclusive_sha256": r45_fp["actor_exclusive_sha256"],
            "released_actor_exclusive_sha256": rel_fp["actor_exclusive_sha256"],
            "r45_shared_encoder_sha256": r45_fp["shared_encoder_sha256"],
            "released_shared_encoder_sha256": rel_fp["shared_encoder_sha256"],
            "candidate_critic_encoder_sha256": cand_fp["critic_encoder_sha256"],
            "released_critic_encoder_sha256": rel_fp["critic_encoder_sha256"],
            "candidate_critic_head_sha256": cand_fp["critic_params_sha256"],
            "released_critic_head_sha256": rel_fp["critic_params_sha256"],
            "r45_non_critic_buffers_sha256": r45_fp["non_critic_buffers_sha256"],
            "released_non_critic_buffers_sha256": rel_fp["non_critic_buffers_sha256"],
        },
        "output_verification": output_check,
        "historical_checkpoints_before": hist_before,
        "historical_checkpoints_after": hist_after,
    }

    (out_dir / "provenance" / "candidate-identity.json").write_text(json.dumps(cand_id_doc, indent=2), encoding="utf-8")
    (out_dir / "provenance" / "source-identity.json").write_text(json.dumps(source_id_doc, indent=2), encoding="utf-8")
    (out_dir / "provenance" / "tensor-equivalence.json").write_text(json.dumps(tensor_equiv, indent=2), encoding="utf-8")
    (out_dir / "provenance" / "checkpoint-validation.json").write_text(json.dumps(validation_doc, indent=2), encoding="utf-8")

    (out_dir / "actor-freeze-proof.md").write_text(
        f"""# R47-B3 Actor 与 Shared Encoder 完全冻结证明

- **冻结基准模型**：`r45_bc_best.pt`（SHA256：`{hist_after['r45_bc_best.pt']['actual_sha256']}`）
- **正式发布模型**：`r47_critic_independent_encoder.pt`（SHA256：`{release_sha}`）
- **验证数据**：R47-A2-EXT 全新 192 局最终测试集全部 `{output_check['transitions_checked']}` 条转移

## 一、参数与 Buffer 哈希逐模块对照
| 模块 | `r45_bc_best.pt` SHA256 | `r47_critic_independent_encoder.pt` SHA256 | 一致 |
|---|---|---|---|
| `actor_exclusive` (20,854 参) | `{r45_fp['actor_exclusive_sha256']}` | `{rel_fp['actor_exclusive_sha256']}` | **EXACT MATCH** |
| `state_encoder` (11,808 参) | `{r45_fp['shared_encoder_sha256']}` | `{rel_fp['shared_encoder_sha256']}` | **EXACT MATCH** |
| `non_critic_buffers` | `{r45_fp['non_critic_buffers_sha256']}` | `{rel_fp['non_critic_buffers_sha256']}` | **EXACT MATCH** |

## 二、10,312 条固定验证输入逐项输出比对
- `max_actor_logp_delta = {output_check['max_actor_logp_delta']}`
- `max_actor_prob_delta = {output_check['max_actor_prob_delta']}`
- `max_actor_cat_logit_delta = {output_check['max_actor_cat_logit_delta']}`
- `max_actor_act_logit_delta = {output_check['max_actor_act_logit_delta']}`
- `max_critic_value_delta_vs_candidate = {output_check['max_critic_value_delta_vs_candidate']}`
- **结论**：Actor 与 Shared Encoder 在参数、Buffer、logits、概率分布及 log_prob 层面均实现 **零误差完全冻结**。
""",
        encoding="utf-8",
    )

    hist_rows = "\n".join(
        f"| `{n}` | `{hist_before[n]['actual_sha256']}` | `{hist_after[n]['actual_sha256']}` | **UNCHANGED** |"
        for n in HISTORICAL_CKPTS
    )
    (out_dir / "historical-checkpoint-protection.md").write_text(
        f"""# R47-B3 五份历史 Checkpoint 与原始候选模型保护记录

| 模型 | 发布前 SHA256 | 发布后 SHA256 | 状态 |
|---|---|---|---|
{hist_rows}
| `r47_critic_independent_encoder_candidate.pt` | `{cand_sha}` | `{sha256_file(candidate_path)}` | **UNCHANGED** |

- **结论**：5/5 历史 Checkpoint 与原始候选模型 SHA256 全部零变动。
""",
        encoding="utf-8",
    )

    return {
        "release_path": str(release_path),
        "release_sha256": release_sha,
        "release_size_bytes": release_path.stat().st_size,
        "candidate_sha256": cand_sha,
        "tensor_count": tensor_equiv["tensor_count"],
        "architecture": rel_arch,
        "output_verification": output_check,
        "module_fingerprints": validation_doc["module_fingerprints"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="WS-AI R47-B3 Formal Critic Checkpoint Release")
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
    ap.add_argument("--temp-root", default=r"D:\temp\ws-d11-native-9bfda18")
    ap.add_argument("--ext-dir", default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-A2-EXT")
    ap.add_argument(
        "--candidate",
        default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-A2-EXT\candidate\r47_critic_independent_encoder_candidate.pt",
    )
    ap.add_argument("--out-dir", default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-B3")
    args = ap.parse_args()

    res = release_critic_checkpoint(
        game_root=Path(args.game_root).resolve(),
        temp_root=Path(args.temp_root).resolve(),
        ext_dir=Path(args.ext_dir).resolve(),
        candidate_path=Path(args.candidate).resolve(),
        out_dir=Path(args.out_dir).resolve(),
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
