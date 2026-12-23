"""Independent standalone PPO rollout auditor & failed-run snapshot helper (R134-Fix P0-1/P0-2/P1-3).

Runs as a separate process from rollout collection and PPO training, reads persisted per-episode
artifacts from disk, calls training_gate.verify_layered_v2(..., replay=True) with the real
production signature, reconstructs every RLTrajectory from each verified replay record to bind
raw replays 1-to-1 against training trajectories, validates via validate_ppo_admission_binding()
in a temporary directory, and only then atomically publishes audit_manifest.json.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "trainer" / "sim"))

import arena  # noqa: E402
import cards  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_publish_new_bytes(target: Path, data: bytes) -> None:
    """Write data to a same-directory temp file with fsync, then atomically hardlink to target (never overwrites)."""
    target = Path(target)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.link(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def audit_persisted_rollout(
    *,
    rollout_manifest_path: Path,
    trajectories_pt_path: Path,
    checkpoint_path: Path,
    expected_policy_version: str,
    audit_output_path: Path,
    game_root: Path | None = None,
    deck_names: list[str] | None = None,
    opponent_checkpoints: dict[str, Path] | None = None,
    gamma: float = 0.99,
    lam: float = 0.95,
    model_yesno: bool = True,
    model_choose: bool = True,
) -> tuple[dict, str]:
    """Independently verify persisted rollout manifest + raw records + trajectories and atomically publish audit_manifest.json."""
    rollout_manifest_path = Path(rollout_manifest_path)
    trajectories_pt_path = Path(trajectories_pt_path)
    checkpoint_path = Path(checkpoint_path)
    audit_output_path = Path(audit_output_path)

    if audit_output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit manifest: {audit_output_path}")

    man_bytes = rollout_manifest_path.read_bytes()
    man_sha = hashlib.sha256(man_bytes).hexdigest()
    manifest = json.loads(man_bytes.decode("utf-8"))
    ckpt_sha = _sha256_file(checkpoint_path)

    if manifest.get("model_sha256") != ckpt_sha:
        raise ValueError("rollout manifest model_sha256 does not match checkpoint")
    if manifest.get("policy_version") != expected_policy_version:
        raise ValueError("rollout manifest policy_version mismatch")

    payload = torch.load(trajectories_pt_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("persisted trajectories payload must be a dict with raw_records and trajectories")
    trajectories = payload.get("trajectories")
    raw_records = payload.get("raw_records")

    if not isinstance(trajectories, list) or not trajectories:
        raise ValueError("persisted trajectories empty or invalid")
    if not isinstance(raw_records, list) or len(raw_records) != len(trajectories):
        raise ValueError("persisted raw_records missing or length mismatch for replay verification")

    root = Path(game_root) if game_root is not None else Path(os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
    db = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    if deck_names is None:
        inferred = set()
        for rec in raw_records:
            j = rec.get("job") if isinstance(rec, dict) else None
            if isinstance(j, dict) and isinstance(j.get("decks"), (list, tuple)):
                inferred.update(j["decks"])
        deck_names = sorted(inferred) if inferred else ["tuizi", "xingta"]
    decks = arena.load_decks(db, root, list(deck_names))

    model = arena.build_model_from_checkpoint(arena.load_checkpoint(checkpoint_path)).eval().requires_grad_(False)
    model_weights = gate.weights(model)

    opp_models_by_sha = {}
    for sha_key, opp_path in (opponent_checkpoints or {}).items():
        opp_p = Path(opp_path)
        actual_opp_sha = _sha256_file(opp_p)
        if actual_opp_sha != sha_key:
            raise ValueError(f"opponent checkpoint sha mismatch for {opp_p}")
        opp_models_by_sha[sha_key] = arena.build_model_from_checkpoint(
            arena.load_checkpoint(opp_p)
        ).eval().requires_grad_(False)

    rebuilt_trajectories = []
    max_prob_err = 0.0
    max_logp_err = 0.0
    for idx, (rec, traj) in enumerate(zip(raw_records, trajectories, strict=True)):
        if not isinstance(rec, dict) or not isinstance(rec.get("job"), dict):
            raise ValueError(f"raw_records[{idx}] missing job dict")
        job = rec["job"]
        if job.get("policy") != ckpt_sha or job.get("weights") != model_weights:
            raise ValueError(f"raw_records[{idx}] checkpoint/weights binding mismatch")
        if bool(job.get("model_yesno", False)) is not model_yesno or bool(job.get("model_choose", False)) is not model_choose:
            raise ValueError(f"raw_records[{idx}] model_yesno/model_choose scope mismatch")

        opp_sha = job.get("opponent_policy")
        opp_model = None
        if opp_sha is not None:
            if opp_sha not in opp_models_by_sha:
                raise ValueError(f"raw_records[{idx}] missing opponent checkpoint for sha={opp_sha}")
            opp_model = opp_models_by_sha[opp_sha]

        audit = gate.verify_layered_v2(
            rec, job, model, db, decks, replay=True, opponent_model=opp_model,
        )
        if not isinstance(audit, dict) or audit.get("actor_count", 0) <= 0:
            raise ValueError(f"raw_records[{idx}] verify_layered_v2 returned invalid actor_count: {audit}")
        if audit.get("training_eligible") is not False:
            raise ValueError(f"raw_records[{idx}] unexpected training_eligible flag")
        if audit.get("max_prob_err", 1.0) > 1e-5 or audit.get("max_logp_err", 1.0) > 1e-5:
            raise ValueError(f"raw_records[{idx}] replay probability/logp error exceeded threshold: {audit}")
        max_prob_err = max(max_prob_err, float(audit["max_prob_err"]))
        max_logp_err = max(max_logp_err, float(audit["max_logp_err"]))

        # P0-2: Reconstruct RLTrajectory from the verified replay record (with history_sha for history_train) and bind 1-to-1
        history_sha = opp_sha if job.get("opponent_mode") == "history_train" else None
        rebuilt = rlc.build_learner_trajectory(rec, gamma=gamma, lam=lam, history_sha=history_sha)
        if (traj.meta.episode_id != rebuilt.meta.episode_id
                or traj.meta.episode_id != job["episode"]
                or traj.meta.seed != rebuilt.meta.seed
                or traj.meta.seed != job["seed"]
                or traj.meta.seat != rebuilt.meta.seat
                or traj.meta.seat != job["seat"]
                or traj.meta.model_sha256 != ckpt_sha
                or len(traj.transitions) != len(rebuilt.transitions)):
            raise ValueError(f"trajectory[{idx}] identity mismatch against verified raw record")
        for step_i, (tr, rtr) in enumerate(zip(traj.transitions, rebuilt.transitions, strict=True)):
            if tr.episode_id != rtr.episode_id or tr.seat != rtr.seat:
                raise ValueError(f"trajectory[{idx}].transitions[{step_i}] identity field mismatch")
        if gate.trajectory_digest(traj) != gate.trajectory_digest(rebuilt):
            raise ValueError(f"trajectory[{idx}] content digest mismatch against reconstructed replay trajectory")
        if not traj.transitions or any(tr.policy_version != expected_policy_version for tr in traj.transitions):
            raise ValueError(f"trajectory[{idx}] transition policy_version mismatch")
        rebuilt_trajectories.append(rebuilt)

    traj_digest = gate.trajectories_digest(rebuilt_trajectories)
    if traj_digest != gate.trajectories_digest(trajectories):
        raise ValueError("aggregate trajectories_digest mismatch against reconstructed trajectories")

    total_eps = len(rebuilt_trajectories)
    total_trs = sum(len(t.transitions) for t in rebuilt_trajectories)
    if manifest.get("total_episodes") != total_eps or manifest.get("total_transitions") != total_trs:
        raise ValueError("manifest episode/transition counts disagree with persisted trajectories")

    audit_manifest = {
        "auditor": "tools/r134_independent_audit.py",
        "self_certified": False,
        "admitted": True,
        "replay_verified": True,
        "gate_version": gate.LAYERED_V2_VERSION,
        "audit_fingerprint": gate.admission_fingerprint(),
        "manifest_sha256": man_sha,
        "trajectories_file_sha256": _sha256_file(trajectories_pt_path),
        "trajectories_digest": traj_digest,
        "episodes": total_eps,
        "transitions": total_trs,
        "policy_version": expected_policy_version,
        "checkpoint_sha256": ckpt_sha,
        "model_yesno": model_yesno,
        "model_choose": model_choose,
        "max_prob_err": max_prob_err,
        "max_logp_err": max_logp_err,
    }
    raw_out = json.dumps(audit_manifest, indent=2, sort_keys=True).encode("utf-8")
    audit_sha = hashlib.sha256(raw_out).hexdigest()

    # P1-3: Validate in a temporary directory BEFORE atomically publishing the final audit file.
    with tempfile.TemporaryDirectory() as td:
        tmp_audit = Path(td) / "audit_manifest.json"
        tmp_audit.write_bytes(raw_out)
        gate.validate_ppo_admission_binding(
            manifest_path=rollout_manifest_path,
            audit_manifest_path=tmp_audit,
            expected_audit_sha256=audit_sha,
            expected_episodes=total_eps,
            expected_transitions=total_trs,
            expected_policy_version=expected_policy_version,
            expected_checkpoint_sha256=ckpt_sha,
            expected_trajectories_digest=traj_digest,
            model_yesno=model_yesno,
            model_choose=model_choose,
            require_identity_fields=True,
        )

    _atomic_publish_new_bytes(audit_output_path, raw_out)
    return audit_manifest, audit_sha


def save_failed_run_evidence(
    out_dir: Path,
    *,
    error: BaseException,
    step_logs: list[dict],
    rollback_verified: bool,
    extra: dict | None = None,
) -> Path:
    """Persist failed PPO run exception, step logs, and rollback verification atomically without overwriting."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "failed_run_evidence.json"
    verified = bool(rollback_verified)
    record = {
        "status": "rolled_back" if verified else "rollback_unverified",
        "error_type": type(error).__name__,
        "error_message": str(error),
        "rollback_verified": verified,
        "completed_steps": len(step_logs),
        "last_step": step_logs[-1] if step_logs else None,
        "step_logs": step_logs,
        "extra": extra or {},
    }
    _atomic_publish_new_bytes(target, json.dumps(record, indent=2, ensure_ascii=False).encode("utf-8"))
    return target


def main():
    p = argparse.ArgumentParser(description="Independent PPO rollout auditor (R134-Fix2)")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--trajectories", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--policy-version", type=str, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--game-root", type=Path, default=None)
    p.add_argument("--decks", nargs="+", default=None)
    p.add_argument("--opponent-checkpoint", action="append", default=[],
                   help="Repeatable SHA256=PATH mapping for frozen historical opponent models (history_train/frozen_eval)")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--no-model-yesno", action="store_true")
    p.add_argument("--no-model-choose", action="store_true")
    args = p.parse_args()
    opp_map: dict[str, Path] = {}
    for entry in args.opponent_checkpoint:
        if "=" not in entry:
            raise ValueError(f"invalid --opponent-checkpoint format (expected SHA=PATH): {entry}")
        sha_k, path_v = entry.split("=", 1)
        opp_map[sha_k.strip()] = Path(path_v.strip())
    _, sha = audit_persisted_rollout(
        rollout_manifest_path=args.manifest,
        trajectories_pt_path=args.trajectories,
        checkpoint_path=args.checkpoint,
        expected_policy_version=args.policy_version,
        audit_output_path=args.output,
        game_root=args.game_root,
        deck_names=args.decks,
        opponent_checkpoints=opp_map or None,
        gamma=args.gamma,
        lam=args.lam,
        model_yesno=not args.no_model_yesno,
        model_choose=not args.no_model_choose,
    )
    print(json.dumps({"audit_manifest": str(args.output), "audit_sha256": sha}))


if __name__ == "__main__":
    main()
