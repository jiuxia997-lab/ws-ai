"""Independent standalone PPO rollout auditor & failed-run snapshot helper (R134 P0-3 / P1-1 / P1-2).

Runs as a separate process from rollout collection and PPO training, reads persisted per-episode
artifacts from disk, runs verify_layered_v2(..., replay=True), and emits an independent
audit_manifest.json with strict non-optional checkpoint_sha256 and policy_version binding.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "trainer" / "sim"))

import training_gate as gate  # noqa: E402


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_persisted_rollout(
    *,
    rollout_manifest_path: Path,
    trajectories_pt_path: Path,
    checkpoint_path: Path,
    expected_policy_version: str,
    audit_output_path: Path,
    model_yesno: bool = True,
    model_choose: bool = True,
) -> tuple[dict, str]:
    """Independently verify persisted rollout manifest + trajectories and write audit_manifest.json."""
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
    trajectories = payload["trajectories"] if isinstance(payload, dict) else payload
    raw_records = payload.get("raw_records") if isinstance(payload, dict) else None

    if not isinstance(trajectories, list) or not trajectories:
        raise ValueError("persisted trajectories empty or invalid")
    if not isinstance(raw_records, list) or len(raw_records) != len(trajectories):
        raise ValueError("persisted raw_records missing or length mismatch for replay verification")

    for rec in raw_records:
        res = gate.verify_layered_v2(
            rec["raw"],
            rec["deck1"],
            rec["deck2"],
            rec["seed"],
            rec["learning_seat"],
            replay=True,
            model_yesno=model_yesno,
            model_choose=model_choose,
        )
        if not res.get("ok") or not res.get("replay_ok"):
            raise ValueError(f"independent replay audit failed for seed={rec['seed']}: {res}")

    traj_digest = gate.trajectories_digest(trajectories)
    total_eps = len(trajectories)
    total_trs = sum(len(t.transitions) for t in trajectories)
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
    }
    raw_out = json.dumps(audit_manifest, indent=2, sort_keys=True).encode("utf-8")
    audit_output_path.parent.mkdir(parents=True, exist_ok=True)
    audit_output_path.write_bytes(raw_out)
    audit_sha = hashlib.sha256(raw_out).hexdigest()

    # Self-check via the production gate binding function
    gate.validate_ppo_admission_binding(
        manifest_path=rollout_manifest_path,
        audit_manifest_path=audit_output_path,
        expected_audit_sha256=audit_sha,
        expected_episodes=total_eps,
        expected_transitions=total_trs,
        expected_policy_version=expected_policy_version,
        expected_checkpoint_sha256=ckpt_sha,
        expected_trajectories_digest=traj_digest,
        model_yesno=model_yesno,
        model_choose=model_choose,
    )
    return audit_manifest, audit_sha


def save_failed_run_evidence(
    out_dir: Path,
    *,
    error: BaseException,
    step_logs: list[dict],
    rollback_verified: bool,
    extra: dict | None = None,
) -> Path:
    """Persist failed PPO run exception, step logs, and rollback verification without overwriting."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "failed_run_evidence.json"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite failed_run_evidence: {target}")
    record = {
        "status": "rolled_back",
        "error_type": type(error).__name__,
        "error_message": str(error),
        "rollback_verified": bool(rollback_verified),
        "completed_steps": len(step_logs),
        "last_step": step_logs[-1] if step_logs else None,
        "step_logs": step_logs,
        "extra": extra or {},
    }
    target.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def main():
    p = argparse.ArgumentParser(description="Independent PPO rollout auditor (R134)")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--trajectories", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--policy-version", type=str, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--no-model-yesno", action="store_true")
    p.add_argument("--no-model-choose", action="store_true")
    args = p.parse_args()
    _, sha = audit_persisted_rollout(
        rollout_manifest_path=args.manifest,
        trajectories_pt_path=args.trajectories,
        checkpoint_path=args.checkpoint,
        expected_policy_version=args.policy_version,
        audit_output_path=args.output,
        model_yesno=not args.no_model_yesno,
        model_choose=not args.no_model_choose,
    )
    print(json.dumps({"audit_manifest": str(args.output), "audit_sha256": sha}))


if __name__ == "__main__":
    main()
