"""WS-AI Official Cross-Deck Model Initialization Tool.

Creates an independent, auditable target-deck initialization checkpoint from a verified source
checkpoint WITHOUT modifying weights, architecture, or historical checkpoints, and WITHOUT
inheriting incompatible optimizer, scheduler, or update-history state.

Strictly enforces:
  1. Source checkpoint loads with strict=True against its ORIGINAL source deck_signature.
  2. Every unique card in target decks exists in model.card_vocab (zero silent OOV collapse).
  3. Dense feature schema, action encoding, hierarchical_v1 architecture, and Independent Critic
     compatibility are verified.
  4. All legacy optimizer/scheduler/update-log states are stripped.
  5. Full migration provenance (source SHA, source/target deck pools & signatures, vocab &
     embedding audit) is embedded in the new checkpoint and written to cross-deck-init-manifest.json.
  6. Reloads the new checkpoint with target deck_signature (must PASS) and verifies source
     deck_signature is REJECTED (strict isolation between original continuation and migration).

Strictly ZERO training, ZERO backward(), ZERO optimizer.step().
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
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
import r47_b3_release_critic as rel  # noqa: E402
import r47_c2_eval as c2e  # noqa: E402
import r47b_critic_warmup as r47b  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_deck_pair(spec: str) -> list[str]:
    names = [x.strip() for x in spec.split(",") if x.strip()]
    if len(names) != 2 or names[0] == names[1]:
        raise ValueError(f"Expected exactly 2 distinct deck names (e.g. 'tuizi,xingta'), got: {spec!r}")
    return names


def git_provenance() -> dict[str, Any]:
    sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True).strip()
    return {
        "git_branch": branch,
        "git_sha": sha,
        "git_dirty": bool(status),
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
    }


@torch.inference_mode()
def create_cross_deck_init_checkpoint(
    *,
    source_checkpoint: Path,
    source_decks: list[str],
    target_decks: list[str],
    out_dir: Path,
    out_name: str,
    game_root: Path,
    expected_source_sha256: str | None = None,
) -> dict[str, Any]:
    source_checkpoint = Path(source_checkpoint).resolve()
    out_dir = Path(out_dir).resolve()
    game_root = Path(game_root).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if sorted(source_decks) == sorted(target_decks):
        raise ValueError(
            f"source_decks {source_decks} == target_decks {target_decks}; "
            "use original continuation instead of cross-deck migration"
        )

    source_sha = sha256_file(source_checkpoint)
    if expected_source_sha256 is not None and source_sha != expected_source_sha256.lower():
        raise ValueError(f"Source checkpoint SHA256 mismatch: expected {expected_source_sha256}, got {source_sha}")

    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    src_deck_map = arena.load_decks(db, game_root, source_decks)
    tgt_deck_map = arena.load_decks(db, game_root, target_decks)
    src_sig = arena.effect_fingerprint(db, src_deck_map)
    tgt_sig = arena.effect_fingerprint(db, tgt_deck_map)
    if src_sig == tgt_sig:
        raise ValueError("Source and target deck signatures are unexpectedly identical")

    # 1. Strictly load source checkpoint against its ORIGINAL deck_signature
    model, src_ckpt = c2e.strict_load_model(source_checkpoint, src_sig)
    model.eval()
    rel.inspect_model_architecture(model)
    assert model.policy_arch_version == arena.POLICY_ARCH_HIERARCHICAL_V1
    assert model.feature_schema_version == arena.FEATURE_SCHEMA_V2
    assert model.action_encoding == arena.ACTION_ENCODING_VERSION
    assert getattr(model, "independent_critic_encoder", False) is True
    assert all(torch.isfinite(p).all().item() for p in model.parameters())

    # 2. Verify EVERY unique card in target decks exists in model.card_vocab (ZERO OOV allowed!)
    vocab = tuple(model.card_vocab)
    vocab_set = set(vocab)
    emb = model.card_embedding.weight.detach().cpu()
    vocab_coverage: dict[str, Any] = {}
    embedding_audit: dict[str, Any] = {
        "embedding_shape": list(emb.shape),
        "pad0_norm": round(float(emb[0].norm().item()), 6),
        "per_deck": {},
    }
    for dname in target_decks:
        uniq = sorted(set(tgt_deck_map[dname]))
        missing = [cid for cid in uniq if cid not in vocab_set]
        if missing:
            raise ValueError(
                f"Target deck {dname!r} has {len(missing)} card(s) missing from model.card_vocab: {missing}. "
                "Silent OOV collapse is forbidden; explicit vocab/architecture update authorization required."
            )
        idxs = [vocab.index(cid) + 1 for cid in uniq]
        norms = [float(emb[i].norm().item()) for i in idxs]
        distinct_vecs = len(set(tuple(emb[i].tolist()) for i in idxs))
        vocab_coverage[dname] = {
            "unique_cards": len(uniq),
            "in_vocab": len(idxs),
            "missing": 0,
            "oov_count": 0,
        }
        embedding_audit["per_deck"][dname] = {
            "vocab_indices_min": min(idxs),
            "vocab_indices_max": max(idxs),
            "distinct_vectors": distinct_vecs,
            "min_norm": round(min(norms), 6),
            "max_norm": round(max(norms), 6),
            "all_zero_residual_init": all(n == 0.0 for n in norms),
        }

    # 3. Build clean independent experiment init checkpoint (NO optimizer/scheduler/history inherited!)
    fp = r47b.module_fingerprints(model)
    w_sha = gate.weights(model)
    pver_eps0 = rlc.policy_version_tag(model.policy_arch_version, w_sha, 0.0)
    now_utc = datetime.now(timezone.utc).isoformat()
    prov = git_provenance()

    migration_record = {
        "schema_version": "cross_deck_init_v1",
        "experiment_mode": "cross_deck_migration_init",
        "source_checkpoint_path": str(source_checkpoint),
        "source_checkpoint_sha256": source_sha,
        "source_deck_pool": list(source_decks),
        "source_deck_signature": src_sig,
        "target_deck_pool": list(target_decks),
        "target_deck_signature": tgt_sig,
        "policy_arch_version": model.policy_arch_version,
        "feature_schema_version": model.feature_schema_version,
        "action_encoding_version": model.action_encoding,
        "independent_critic_encoder": True,
        "vocab_size": len(vocab),
        "vocab_coverage": vocab_coverage,
        "embedding_audit": embedding_audit,
        "weights_sha256": w_sha,
        "policy_version_eps0": pver_eps0,
        "module_fingerprints": fp,
        "optimizers_stripped": True,
        "schedulers_stripped": True,
        "history_update_state_stripped": True,
        "weights_bitwise_identical_to_source": True,
        "architecture_modified": False,
        "parameters_reinitialized": False,
        "migrated_at_utc": now_utc,
        "provenance": prov,
    }

    payload = ppo.build_ppo_checkpoint_payload(
        model,
        deck_signature=tgt_sig,
        deck_pool=list(target_decks),
        save_metadata=None,
        formal_save=False,
    )
    payload["is_production_checkpoint"] = False
    payload["cross_deck_migration"] = migration_record
    payload["module_fingerprints"] = fp
    # Explicitly guarantee zero legacy optimizer/scheduler/update keys
    for forbidden_key in (
        "actor_optimizer_state_dict", "critic_optimizer_state_dict",
        "actor_scheduler_state_dict", "critic_scheduler_state_dict",
        "update_log_sha256", "pre_update_snapshot_sha256",
    ):
        assert forbidden_key not in payload, f"Legacy state leaked into cross-deck init: {forbidden_key}"

    out_ckpt_p = out_dir / out_name
    ppo.atomic_save_checkpoint(payload, out_ckpt_p)
    out_ckpt_sha = sha256_file(out_ckpt_p)

    # 4. Strict verification: target deck_sig MUST pass, source deck_sig MUST fail, weights bitwise identical
    reloaded, _ = c2e.strict_load_model(out_ckpt_p, tgt_sig)
    assert all(torch.equal(reloaded.state_dict()[k], model.state_dict()[k]) for k in model.state_dict())
    rejected_old_sig = False
    try:
        c2e.strict_load_model(out_ckpt_p, src_sig)
    except ValueError:
        rejected_old_sig = True
    assert rejected_old_sig, "Migrated checkpoint must reject source deck_signature!"
    assert sha256_file(source_checkpoint) == source_sha, "Source checkpoint was unexpectedly modified!"

    manifest_doc = {
        **migration_record,
        "output_checkpoint_path": str(out_ckpt_p),
        "output_checkpoint_sha256": out_ckpt_sha,
        "output_checkpoint_size_bytes": out_ckpt_p.stat().st_size,
        "strict_reload_target_sig_passed": True,
        "strict_reject_source_sig_passed": rejected_old_sig,
    }
    man_p = out_dir / "cross-deck-init-manifest.json"
    man_bytes = (json.dumps(manifest_doc, indent=2) + "\n").encode("utf-8")
    man_p.write_bytes(man_bytes)
    man_sha = hashlib.sha256(man_bytes).hexdigest()

    sums_p = out_dir / "SHA256SUMS.txt"
    sums_bytes = (
        f"{out_ckpt_sha}  {out_name}\n"
        f"{man_sha}  cross-deck-init-manifest.json\n"
    ).encode("utf-8")
    sums_p.write_bytes(sums_bytes)
    sums_sha = hashlib.sha256(sums_bytes).hexdigest()

    return {
        "status": "PASS",
        "output_checkpoint_path": str(out_ckpt_p),
        "output_checkpoint_sha256": out_ckpt_sha,
        "manifest_path": str(man_p),
        "manifest_sha256": man_sha,
        "sha256sums_path": str(sums_p),
        "sha256sums_sha256": sums_sha,
        "source_checkpoint_sha256": source_sha,
        "source_deck_signature": src_sig,
        "target_deck_signature": tgt_sig,
        "policy_version_eps0": pver_eps0,
        "vocab_coverage": vocab_coverage,
        "embedding_audit": embedding_audit,
        "optimizers_stripped": True,
        "strict_reject_source_sig_passed": rejected_old_sig,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="WS-AI Official Cross-Deck Model Initialization")
    ap.add_argument("--source-checkpoint", required=True)
    ap.add_argument("--source-decks", default="bd2,xingta")
    ap.add_argument("--target-decks", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-name", required=True)
    ap.add_argument("--expected-source-sha256", default=None)
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
    args = ap.parse_args()

    res = create_cross_deck_init_checkpoint(
        source_checkpoint=Path(args.source_checkpoint),
        source_decks=parse_deck_pair(args.source_decks),
        target_decks=parse_deck_pair(args.target_decks),
        out_dir=Path(args.out_dir),
        out_name=args.out_name,
        game_root=Path(args.game_root),
        expected_source_sha256=args.expected_source_sha256,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
