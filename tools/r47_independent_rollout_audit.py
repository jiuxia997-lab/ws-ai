"""WS-AI Independent Rollout Auditor — Production Admission Closed-Loop Generator.

Independently audits a collected rollout directory (manifest.json, raw/*.json, dataset/*.json)
against the frozen behavior checkpoint, Layered-v2.1 L0/L1/L2 rules, command-window RevealUpTo
boundaries, deterministic replay, old_log_prob / old_value / pure-Python GAE recomputation,
and RLTransition contract.

NEVER trusts self-reported flags in manifest.json.
Writes:
  - <audit_dir>/independent_audit_manifest.json
  - <audit_dir>/independent-audit-report.md
  - <audit_dir>/SHA256SUMS.txt

Strictly read-only on data_dir and checkpoint (ZERO backward(), ZERO optimizer.step()).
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
import time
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
import r47_c2_collect as c2c  # noqa: E402
import r47_c2_eval as c2e  # noqa: E402
import r47_cross_deck_init as cdi  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_provenance() -> dict[str, Any]:
    sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True).strip()
    return {
        "auditor_git_branch": branch,
        "auditor_git_sha": sha,
        "git_dirty": bool(status),
        "auditor_script_path": str(Path(__file__).resolve()),
        "auditor_script_sha256": sha256_file(Path(__file__).resolve()),
    }


def _atomic_write_bytes(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def assert_clean_audit_dir(audit_dir: Path) -> None:
    """Fail closed if audit_dir already contains existing audit deliverables."""
    existing = [
        str(audit_dir / fn)
        for fn in ("independent_audit_manifest.json", "independent-audit-report.md", "SHA256SUMS.txt")
        if (audit_dir / fn).exists()
    ]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing audit outputs: {existing}")


@torch.inference_mode()
def audit_rollout_directory(
    *,
    data_dir: Path,
    audit_dir: Path,
    checkpoint_path: Path,
    game_root: Path,
    deck_names: list[str] | None = None,
    category_mix_eps: float = 0.0,
    replay: bool = True,
    model_yesno: bool = False,
    model_choose: bool = False,
    history_path: Path | None = None, history_sha: str | None = None,
    allow_overwrite: bool = False,
    db: Any = None,
    decks: Any = None,
    model: arena.ArenaNet | None = None,
) -> dict[str, Any]:
    """Independently audit all episodes in data_dir and emit signed audit deliverables to audit_dir."""
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    deck_names = list(deck_names) if deck_names is not None else ["bd2", "xingta"]
    data_dir = Path(data_dir).resolve()
    audit_dir = Path(audit_dir).resolve()
    checkpoint_path = Path(checkpoint_path).resolve()
    game_root = Path(game_root).resolve()
    if not allow_overwrite:
        assert_clean_audit_dir(audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)

    if db is None:
        db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    if decks is None:
        decks = arena.load_decks(db, game_root, deck_names)
    deck_sig = arena.effect_fingerprint(db, decks)

    ckpt_sha = sha256_file(checkpoint_path)
    if model is None:
        model, _ = c2e.strict_load_model(checkpoint_path, deck_sig)
    model.eval()
    history = None
    if history_path is not None or history_sha is not None:
        if not history_path or sha256_file(history_path) != history_sha or history_sha == ckpt_sha:
            raise ValueError("historical opponent pin mismatch")
        history = c2e.strict_load_model(history_path, deck_sig)[0].eval().requires_grad_(False)
    expected_pver = rlc.policy_version_tag(
        model.policy_arch_version, gate.weights(model), float(category_mix_eps),
    )
    expected_afp = gate.admission_fingerprint()
    prov = git_provenance()

    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing rollout manifest: {manifest_path}")
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes.decode("utf-8"))

    failures: list[dict[str, Any]] = []

    def fail(scope: str, reason: str) -> None:
        failures.append({"scope": scope, "reason": reason})

    if not isinstance(manifest, dict):
        fail("manifest", "manifest root is not a JSON object")
        manifest = {}

    if manifest.get("history_sha") != history_sha:
        fail("manifest", "historical opponent pin mismatch")
    if type(model_choose) is not bool or manifest.get("model_choose", False) is not model_choose:
        fail("manifest", "choose scope mismatch")
    if type(model_yesno) is not bool or manifest.get("model_yesno", False) is not model_yesno:
        fail("manifest", "yesno scope mismatch")
    if manifest.get("ppo_admissible") is not True:
        fail("manifest", f"manifest ppo_admissible is not True: {manifest.get('ppo_admissible')!r}")
    if manifest.get("gate_version") != gate.LAYERED_V2_VERSION:
        fail("manifest", f"gate_version mismatch: {manifest.get('gate_version')!r} != {gate.LAYERED_V2_VERSION!r}")
    if manifest.get("audit_fingerprint") != expected_afp:
        fail("manifest", f"audit_fingerprint mismatch: {manifest.get('audit_fingerprint')!r} != {expected_afp!r}")
    if manifest.get("model_sha256") != ckpt_sha:
        fail("manifest", f"model_sha256 mismatch: {manifest.get('model_sha256')!r} != {ckpt_sha!r}")
    if manifest.get("policy_version") != expected_pver:
        fail("manifest", f"policy_version mismatch: {manifest.get('policy_version')!r} != {expected_pver!r}")
    if "deck_pool" in manifest and list(manifest.get("deck_pool") or []) != deck_names:
        fail("manifest", f"deck_pool mismatch: {manifest.get('deck_pool')!r} != {deck_names!r}")
    if "deck_signature" in manifest and manifest.get("deck_signature") != deck_sig:
        fail("manifest", f"deck_signature mismatch: {manifest.get('deck_signature')!r} != {deck_sig!r}")
    if abs(float(manifest.get("category_mix_eps", -1.0)) - float(category_mix_eps)) > 1e-12:
        fail("manifest", f"category_mix_eps mismatch: {manifest.get('category_mix_eps')!r} != {category_mix_eps!r}")
    if manifest.get("historical_seed_overlap") != 0:
        fail("manifest", f"historical_seed_overlap != 0: {manifest.get('historical_seed_overlap')!r}")

    entries = manifest.get("episodes")
    if not isinstance(entries, list) or not entries:
        fail("manifest", "manifest episodes list is empty or invalid")
        entries = []

    if not replay:
        fail("replay", "replay_verified is False (--no-replay diagnostic mode cannot grant formal admission)")

    verified_episodes = 0
    verified_transitions = 0
    max_lp_err = 0.0
    max_val_err = 0.0
    max_gae_adv_err = 0.0
    max_gae_ret_err = 0.0
    max_replay_logp_err = 0.0
    seen_ep_ids: set[str] = set()
    seen_seeds: set[int] = set()
    seen_raw_paths: set[str] = set()
    seen_ds_paths: set[str] = set()
    seen_raw_shas: set[str] = set()
    seen_ds_shas: set[str] = set()
    ep_hash_records: list[list[str]] = []
    verified_trajs: list[rlc.RLTrajectory] = []

    if history is not None and (len(entries) % 4 or not entries or
            sum(e.get("opponent_mode") == "history_train" for e in entries) != len(entries) // 4):
        fail("manifest", "historical opponent count mismatch")
    for idx, entry in enumerate(entries):
        ep_id = str(entry.get("episode_id", f"index:{idx}"))
        ep_errs: list[str] = []
        if ep_id in seen_ep_ids:
            ep_errs.append("duplicate episode_id")
        seen_ep_ids.add(ep_id)

        seed = entry.get("seed")
        if type(seed) is not int or seed in seen_seeds:
            ep_errs.append("invalid or duplicate seed")
        else:
            seen_seeds.add(seed)

        entry_seat = entry.get("seat")
        if type(entry_seat) is not int or entry_seat not in (1, 2):
            ep_errs.append("invalid manifest seat")

        raw_rel = entry.get("raw_path")
        ds_rel = entry.get("dataset_path")
        raw_p = (data_dir / str(raw_rel)).resolve() if raw_rel else None
        ds_p = (data_dir / str(ds_rel)).resolve() if ds_rel else None
        if raw_p is None or not raw_p.is_file():
            ep_errs.append("missing raw file")
        else:
            raw_key = str(raw_p).lower()
            if raw_key in seen_raw_paths:
                ep_errs.append("duplicate raw_path reference")
            seen_raw_paths.add(raw_key)
        if ds_p is None or not ds_p.is_file():
            ep_errs.append("missing dataset file")
        else:
            ds_key = str(ds_p).lower()
            if ds_key in seen_ds_paths:
                ep_errs.append("duplicate dataset_path reference")
            seen_ds_paths.add(ds_key)

        if ep_errs:
            fail(ep_id, "; ".join(ep_errs))
            continue

        actual_raw_sha = sha256_file(raw_p)
        actual_ds_sha = sha256_file(ds_p)
        if actual_raw_sha in seen_raw_shas:
            ep_errs.append("duplicate raw_sha256 content across episodes")
        seen_raw_shas.add(actual_raw_sha)
        if actual_ds_sha in seen_ds_shas:
            ep_errs.append("duplicate dataset_sha256 content across episodes")
        seen_ds_shas.add(actual_ds_sha)
        if actual_raw_sha != entry.get("raw_sha256"):
            ep_errs.append("raw_sha256 mismatch")
        if actual_ds_sha != entry.get("dataset_sha256"):
            ep_errs.append("dataset_sha256 mismatch")
        ep_hash_records.append([ep_id, actual_raw_sha, actual_ds_sha])

        try:
            raw_rec = json.loads(raw_p.read_text(encoding="utf-8"))
            ds_obj = json.loads(ds_p.read_text(encoding="utf-8"))
        except Exception as exc:
            fail(ep_id, f"json parse error: {exc}")
            continue

        # 1. Zero-tolerance L1 rule/program/row audit (catches RevealUpTo bugs even on relabeled legacy data)
        l1_bad = gate.l1_violations(raw_rec.get("rules"), raw_rec.get("programs"), raw_rec.get("rows"))
        if l1_bad:
            ep_errs.append("L1 violations: " + ", ".join(sorted(l1_bad)))

        # 2. Full independent L0/L1/L2 verification + deterministic replay + strict identity binding
        expected_history = history_sha if entry.get("opponent_mode") == "history_train" else None
        job = raw_rec.get("job")
        if not isinstance(job, dict):
            ep_errs.append("missing raw job")
        else:
            if history is not None:
                expected_mode = ("selfplay" if idx < len(entries) // 2 else
                                 "history_train" if idx % 2 else "heuristic")
                if job.get("opponent_mode") != expected_mode:
                    ep_errs.append("historical opponent schedule mismatch")
            if (job.get("opponent_mode") != entry.get("opponent_mode", job.get("opponent_mode"))
                    or job.get("opponent_policy") != expected_history):
                ep_errs.append("opponent identity mismatch")
            if job.get("model_choose", False) is not model_choose:
                ep_errs.append("choose job scope mismatch")
            if job.get("model_yesno", False) is not model_yesno:
                ep_errs.append("yesno job scope mismatch")
            if job.get("episode") != ep_id:
                ep_errs.append(f"raw job episode mismatch: {job.get('episode')!r} != {ep_id!r}")
            if job.get("seed") != seed:
                ep_errs.append(f"raw job seed mismatch: {job.get('seed')!r} != {seed!r}")
            if job.get("seat") != entry_seat:
                ep_errs.append(f"raw job seat mismatch: {job.get('seat')!r} != {entry_seat!r}")
            if job.get("gate_version") != gate.LAYERED_V2_VERSION:
                ep_errs.append(f"raw job gate_version mismatch: {job.get('gate_version')!r}")
            if job.get("policy") not in (ckpt_sha, gate.weights(model)):
                ep_errs.append("raw job policy checkpoint mismatch")
            try:
                ver = gate.verify_layered_v2(raw_rec, job, model, db, decks, replay=replay,
                                              opponent_model=history if expected_history else None)
                max_replay_logp_err = max(max_replay_logp_err, float(ver["max_logp_err"]))
            except Exception as exc:
                ep_errs.append(f"verify_layered_v2 failed: {exc}")

        # 3. Independent RLTrajectory / dataset transition contract + GAE + logp + value audit
        ds_traj = None
        try:
            expected_traj = rlc.build_learner_trajectory(
                raw_rec, history_sha=expected_history, gamma=0.99, lam=0.95, use_env_step_discount=False,
            )
            em = ds_obj.get("meta") or {}
            ds_meta = rlc.RLEpisodeMeta(
                episode_id=em["episode_id"],
                seat=int(em["seat"]),
                model_sha256=em["model_sha256"],
                policy_arch_version=em["policy_arch_version"],
                feature_schema_version=int(em["feature_schema_version"]),
                seed=int(em["seed"]),
                opponent_id=em["opponent_id"],
                game_result=int(em["game_result"]),
                category_mix_eps=float(em["category_mix_eps"]),
            )
            if ds_meta.episode_id != ep_id:
                ep_errs.append(f"dataset meta episode_id mismatch: {ds_meta.episode_id!r} != {ep_id!r}")
            if ds_meta.seed != seed:
                ep_errs.append(f"dataset meta seed mismatch: {ds_meta.seed!r} != {seed!r}")
            if ds_meta.seat != entry_seat:
                ep_errs.append(f"dataset meta seat mismatch: {ds_meta.seat!r} != {entry_seat!r}")
            if ds_meta.model_sha256 != ckpt_sha:
                ep_errs.append("dataset meta model_sha256 mismatch")
            ds_trs = tuple(rlc.RLTransition.from_dict(d) for d in ds_obj["transitions"])
            if len(ds_trs) == 0 or len(ds_trs) != len(expected_traj.transitions):
                ep_errs.append(f"transition count mismatch: dataset={len(ds_trs)} raw={len(expected_traj.transitions)}")
            elif ds_meta != expected_traj.meta:
                ep_errs.append("dataset meta does not match raw trajectory meta")
            else:
                if em.get("policy_version") != expected_pver:
                    ep_errs.append("dataset policy_version mismatch")
                rewards, values, dones = [], [], []
                for tr_i, (tr_ds, tr_raw) in enumerate(zip(ds_trs, expected_traj.transitions)):
                    rlc.validate_transition(tr_ds, ds_meta)
                    if tr_ds != tr_raw:
                        ep_errs.append(f"transition[{tr_i}] diverges from raw trajectory")
                        break
                    re_lp, re_v = rlc.recompute_transition_log_prob(model, tr_ds)
                    lp_e = max(abs(re_lp - tr_ds.behavior_log_prob), abs(re_lp - tr_ds.old_log_prob))
                    v_e = abs(re_v - tr_ds.value)
                    max_lp_err = max(max_lp_err, lp_e)
                    max_val_err = max(max_val_err, v_e)
                    if lp_e > 1e-5:
                        ep_errs.append(f"transition[{tr_i}] logp err {lp_e:.2e} > 1e-5")
                        break
                    if v_e > 1e-5:
                        ep_errs.append(f"transition[{tr_i}] value err {v_e:.2e} > 1e-5")
                        break
                    rewards.append(float(tr_ds.reward))
                    values.append(float(tr_ds.value))
                    dones.append(bool(tr_ds.terminated))
                if not ep_errs:
                    ref_adv, ref_ret = c2c.independent_ref_gae(rewards, values, dones, gamma=0.99, lam=0.95)
                    adv_e = max(abs(ds_trs[i].advantage - ref_adv[i]) for i in range(len(ds_trs)))
                    ret_e = max(abs(ds_trs[i].return_value - ref_ret[i]) for i in range(len(ds_trs)))
                    max_gae_adv_err = max(max_gae_adv_err, adv_e)
                    max_gae_ret_err = max(max_gae_ret_err, ret_e)
                    if adv_e > 1e-12 or ret_e > 1e-12:
                        ep_errs.append(f"GAE mismatch adv={adv_e:.2e} ret={ret_e:.2e}")
                    else:
                        ds_traj = rlc.RLTrajectory(
                            meta=ds_meta,
                            transitions=ds_trs,
                            gamma=float(em["gamma"]),
                            lam=float(em["lam"]),
                            use_env_step_discount=bool(em["use_env_step_discount"]),
                        )
        except Exception as exc:
            ep_errs.append(f"dataset/RL audit error: {exc}")

        if ep_errs:
            fail(ep_id, "; ".join(ep_errs))
        else:
            verified_episodes += 1
            verified_transitions += len(ds_trs)
            if ds_traj is not None:
                verified_trajs.append(ds_traj)

    if manifest.get("total_episodes") != len(entries):
        fail("manifest", f"total_episodes mismatch: {manifest.get('total_episodes')} != {len(entries)}")
    if manifest.get("total_transitions") != verified_transitions and not failures:
        fail("manifest", f"total_transitions mismatch: {manifest.get('total_transitions')} != {verified_transitions}")

    admitted = (
        bool(replay)
        and len(failures) == 0
        and verified_episodes == len(entries)
        and verified_episodes > 0
        and verified_transitions > 0
        and len(verified_trajs) == verified_episodes
    )

    episodes_digest = gate.digest(sorted(ep_hash_records))
    trajs_digest = gate.trajectories_digest(verified_trajs) if admitted else ""
    now_utc = datetime.now(timezone.utc).isoformat()
    elapsed_sec = round(time.perf_counter() - t0, 2)

    audit_manifest = {
        "model_choose": model_choose, "history_sha": history_sha,
        "model_yesno": model_yesno,
        "schema_version": "independent_audit_manifest_v1",
        "admitted": admitted,
        "gate_version": gate.LAYERED_V2_VERSION,
        "audit_fingerprint": expected_afp,
        "manifest_sha256": manifest_sha,
        "episodes": verified_episodes if admitted else len(entries),
        "verified_episodes": verified_episodes,
        "transitions": verified_transitions,
        "checkpoint_sha256": ckpt_sha,
        "policy_version": expected_pver,
        "deck_pool": list(deck_names),
        "deck_signature": deck_sig,
        "category_mix_eps": float(category_mix_eps),
        "replay_verified": bool(replay),
        "episodes_digest": episodes_digest,
        "trajectories_digest": trajs_digest,
        "max_lp_err": max_lp_err,
        "max_val_err": max_val_err,
        "max_gae_adv_err": max_gae_adv_err,
        "max_gae_ret_err": max_gae_ret_err,
        "max_replay_logp_err": max_replay_logp_err,
        "failures_count": len(failures),
        "failures": failures[:50],
        "data_dir": str(data_dir),
        "audited_at_utc": now_utc,
        "elapsed_sec": elapsed_sec,
        "provenance": prov,
    }
    audit_manifest_bytes = (json.dumps(audit_manifest, indent=2) + "\n").encode("utf-8")
    audit_manifest_p = audit_dir / "independent_audit_manifest.json"
    audit_manifest_sha = _atomic_write_bytes(audit_manifest_p, audit_manifest_bytes)

    report_lines = [
        "# WS-AI Independent Rollout Admission Audit Report",
        "",
        f"- **Verdict**: **`{'PASS (ADMITTED)' if admitted else 'FAIL (REJECTED)'}`**",
        f"- **Audited At (UTC)**: `{now_utc}` (`{elapsed_sec} s`)",
        f"- **Gate Version**: `{gate.LAYERED_V2_VERSION}`",
        f"- **Audit Fingerprint**: `{expected_afp}`",
        f"- **Rollout Manifest SHA256**: `{manifest_sha}`",
        f"- **Independent Audit Manifest SHA256**: `{audit_manifest_sha}`",
        f"- **Checkpoint SHA256**: `{ckpt_sha}`",
        f"- **Policy Version**: `{expected_pver}`",
        f"- **Verified Episodes / Total**: `{verified_episodes} / {len(entries)}`",
        f"- **Verified Transitions**: `{verified_transitions}`",
        f"- **Max LogP / Value / Replay LogP Err**: `{max_lp_err:.2e}` / `{max_val_err:.2e}` / `{max_replay_logp_err:.2e}`",
        f"- **Max GAE Adv / Return Err**: `{max_gae_adv_err:.2e}` / `{max_gae_ret_err:.2e}`",
        f"- **Failures Count**: `{len(failures)}`",
    ]
    if failures:
        report_lines.append("")
        report_lines.append("## Failures (first 20)")
        for f_item in failures[:20]:
            report_lines.append(f"- `{f_item['scope']}`: {f_item['reason']}")
    report_p = audit_dir / "independent-audit-report.md"
    report_sha = _atomic_write_bytes(report_p, ("\n".join(report_lines) + "\n").encode("utf-8"))

    sums_text = (
        f"{audit_manifest_sha}  independent_audit_manifest.json\n"
        f"{report_sha}  independent-audit-report.md\n"
    ).encode("utf-8")
    sums_p = audit_dir / "SHA256SUMS.txt"
    sums_sha = _atomic_write_bytes(sums_p, sums_text)

    return {
        "admitted": admitted,
        "audit_dir": str(audit_dir),
        "independent_audit_manifest_path": str(audit_manifest_p),
        "independent_audit_manifest_sha256": audit_manifest_sha,
        "sha256sums_path": str(sums_p),
        "sha256sums_sha256": sums_sha,
        "manifest_sha256": manifest_sha,
        "episodes": verified_episodes,
        "transitions": verified_transitions,
        "failures_count": len(failures),
        "failures": failures[:20],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="WS-AI Independent Rollout Auditor")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--audit-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--decks", default="bd2,xingta", help="Comma-separated 2-deck pair, e.g. bd2,xingta or tuizi,xingta")
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
    ap.add_argument("--history-path", type=Path)
    ap.add_argument("--history-sha")
    ap.add_argument("--model-choose", action="store_true", help="Model owns verified single choices only")
    ap.add_argument("--model-yesno", action="store_true", help="Opt in to model-owned binary prompts")
    ap.add_argument("--category-mix-eps", type=float, default=0.0)
    ap.add_argument("--no-replay", action="store_true", help="Skip full re-simulation (diagnostics only)")
    args = ap.parse_args()

    res = audit_rollout_directory(
        data_dir=Path(args.data_dir),
        audit_dir=Path(args.audit_dir),
        checkpoint_path=Path(args.checkpoint),
        game_root=Path(args.game_root),
        deck_names=cdi.parse_deck_pair(args.decks),
        category_mix_eps=args.category_mix_eps,
        history_path=args.history_path, history_sha=args.history_sha,
        replay=not args.no_replay, model_yesno=args.model_yesno, model_choose=args.model_choose,
    )
    print(json.dumps(res, indent=2))
    if not res["admitted"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
