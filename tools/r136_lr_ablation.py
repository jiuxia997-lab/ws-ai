"""WS-AI R136: Controlled Actor Step-Size Ablation from Frozen P3 (Arm B: 1.6e-5, Arm C: 2.4e-5) + 4-Stratum 512-Pair Holdout.

Fixes all three R135 Codex P1 engineering items:
- P1-1: Never reuses or self-hashes local audit_manifest.json; every round runs independent subprocess CLI audit.
- P1-2: Recomputes actual_checkpoint_sha from disk immediately before upd.update(), verifies full model+optimizer
        rollback on any exception, and persists complete failure evidence.
- P1-3: Fixed Python holdout ACT telemetry using rec['rows'] selected[0] == 'use_act' across 4-stratum (mirror+cross) 512-pair holdout.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import torch

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONUTF8"] = "1"
os.environ["WS_GAME_ROOT"] = r"D:\CyberWS CH-0.7"
torch.set_num_threads(1)

REPO = Path(__file__).resolve().parent.parent
TOOLS = REPO / "tools"
BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
R136 = BASE / "r136"

for p in (str(REPO / "trainer" / "sim"), str(TOOLS), str(BASE / "r130")):
    if p not in sys.path:
        sys.path.insert(0, p)

import arena as a  # noqa: E402
import cards  # noqa: E402
import ppo_trainer as ppo  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as g  # noqa: E402
from r134_independent_audit import save_failed_run_evidence  # noqa: E402
from critic_study_v2 import load_manifests, load_r129_val, eval_critic  # noqa: E402

P3_PATH = BASE / "r132" / "r132_v2_P3.pt"
P3_SHA = "9bfeed13c684b2b7caba3718741b57eb0f55b05addec7f5aab85d6835b4360bb"
P6_PATH = BASE / "r133" / "r132_v2_P6.pt"
P6_SHA = "5e05d6770ea509bd491d7e2002ed56e0eb5aa4b5b0495ce5067b4b754e403af4"
A2_PATH = BASE / "r113" / "guarded.pt"
A2_SHA = "cc75b2c3bb790f13db5039518be48cb75371855205a084720a77dfe71cbef525"
M3_PATH = BASE / "r135" / "r135_v2_M3.pt"
M3_SHA = "7941cfa022001798de9d795492d800c49dd443ccb1ad3c5f0f0956efce5b953b"

_DB = None
_DECKS = None
_MODEL = None
_CSHA = None
_OPP_MODELS = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n <= 0:
        return 1.0
    m = min(b, c)
    return round(min(1.0, float(2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(0, m + 1)))), 6)


def _state_dict_equal(sd1: dict, sd2: dict) -> bool:
    if sd1.keys() != sd2.keys():
        return False
    for k in sd1:
        v1, v2 = sd1[k], sd2[k]
        if isinstance(v1, torch.Tensor):
            if not (isinstance(v2, torch.Tensor) and torch.equal(v1, v2)):
                return False
        elif isinstance(v1, dict):
            if not (isinstance(v2, dict) and _state_dict_equal(v1, v2)):
                return False
        elif v1 != v2:
            return False
    return True


def _init_collect_worker(ckpt_path_str: str, expected_sha: str, opp_items: list[tuple[str, str]]):
    global _DB, _DECKS, _MODEL, _CSHA, _OPP_MODELS
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, ["tuizi", "xingta"])
    p = Path(ckpt_path_str)
    _CSHA = sha(p)
    assert _CSHA == expected_sha
    _MODEL = a.build_model_from_checkpoint(a.load_checkpoint(p)).eval().requires_grad_(False)
    _OPP_MODELS = {
        sha_k: a.build_model_from_checkpoint(a.load_checkpoint(Path(p_str))).eval().requires_grad_(False)
        for sha_k, p_str in opp_items
    }


@torch.no_grad()
def _collect_one(spec):
    tag, idx, seed, seat, first, pair, opp_mode, opp_tag, opp_sha = spec
    ep_id = f"R136-{tag}-{idx:04d}"
    opp_model = _OPP_MODELS[opp_sha] if opp_sha is not None else None
    job = g.layered_v2_job(
        ep_id, _DECKS, pair,
        seed=seed, seat=seat, first=first,
        opponent_mode=opp_mode, model=_MODEL, db=_DB,
        checkpoint_sha=_CSHA, category_mix_eps=0.0,
        model_yesno=True, model_choose=True,
        opponent_model=opp_model, opponent_sha=opp_sha,
    )
    rec = g.collect_layered_v2(job, _DB, _DECKS, _MODEL, opponent_model=opp_model)
    traj = rlc.build_learner_trajectory(
        rec, gamma=0.99, lam=0.95,
        history_sha=opp_sha if opp_mode == "history_train" else None,
    )
    return {"ep_id": ep_id, "opp_tag": opp_tag, "won": rec["reward"] == 1, "rec": rec, "traj": traj}


def build_1024_specs(tag: str, seed_base: int, include_frozen_p3: bool) -> tuple[list, dict[str, Path]]:
    deck_pairs = [["tuizi", "tuizi"], ["xingta", "xingta"], ["tuizi", "xingta"], ["xingta", "tuizi"]]
    if not include_frozen_p3:
        opp_buckets = [
            ("selfplay", "selfplay", None, 256),
            ("history_train", "P6", P6_SHA, 256),
            ("history_train", "A2", A2_SHA, 256),
            ("heuristic", "heuristic", None, 256),
        ]
        opp_map = {P6_SHA: P6_PATH, A2_SHA: A2_PATH}
    else:
        opp_buckets = [
            ("selfplay", "selfplay", None, 256),
            ("history_train", "P6", P6_SHA, 256),
            ("history_train", "P3", P3_SHA, 128),
            ("history_train", "A2", A2_SHA, 128),
            ("heuristic", "heuristic", None, 256),
        ]
        opp_map = {P6_SHA: P6_PATH, P3_SHA: P3_PATH, A2_SHA: A2_PATH}

    specs = []
    idx = 0
    for opp_mode, opp_tag, opp_sha, total_n in opp_buckets:
        assert total_n % 16 == 0
        per_cell = total_n // 16
        for pair in deck_pairs:
            for seat in (1, 2):
                for first in (1, 2):
                    for _ in range(per_cell):
                        idx += 1
                        specs.append((tag, idx, seed_base + idx, seat, first, pair, opp_mode, opp_tag, opp_sha))
    assert len(specs) == 1024
    return specs, opp_map


def run_ppo_round(
    arm_dir: Path,
    tag: str,
    parent_path: Path,
    parent_sha: str,
    seed_base: int,
    ppo_seed: int,
    actor_lr: float,
    critic_lr: float,
    include_frozen_p3: bool,
    r113_data,
    r129_val,
) -> tuple[Path, str, dict]:
    t0 = time.perf_counter()
    out_dir = arm_dir / tag
    dest_ckpt = arm_dir / f"r136_v2_{tag}.pt"
    if out_dir.exists() or dest_ckpt.exists():
        raise FileExistsError(f"Refusing to overwrite existing round outputs: {out_dir} / {dest_ckpt}")
    assert sha(parent_path) == parent_sha

    specs, opp_map = build_1024_specs(tag, seed_base, include_frozen_p3)
    for osha, opath in opp_map.items():
        assert sha(opath) == osha

    out_dir.mkdir(parents=True, exist_ok=False)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=False)
    print(f"[{tag}] Collecting 1,024 games (actor_lr={actor_lr}, seeds {seed_base+1}..{seed_base+1024}) from {parent_path.name}...", flush=True)

    shard_raw, shard_trajs, trajs = [], [], []
    shard_idx = 0
    bucket_stats: dict[str, list[int]] = {}
    opp_items = [(k, str(v)) for k, v in opp_map.items()]
    with ProcessPoolExecutor(12, initializer=_init_collect_worker, initargs=(str(parent_path), parent_sha, opp_items)) as pool:
        for k, item in enumerate(pool.map(_collect_one, specs), start=1):
            shard_raw.append(item["rec"])
            shard_trajs.append(item["traj"])
            trajs.append(item["traj"])
            st = bucket_stats.setdefault(item["opp_tag"], [0, 0])
            st[0] += int(item["won"])
            st[1] += 1
            if len(shard_raw) == 32 or k == len(specs):
                torch.save({"raw_records": shard_raw, "trajectories": shard_trajs}, shards_dir / f"shard_{shard_idx:03d}.pt")
                shard_idx += 1
                shard_raw.clear()
                shard_trajs.clear()
            if k % 256 == 0:
                print(f"  [{tag}] {k}/1024 collected ({sum(len(t.transitions) for t in trajs)} trans, {time.perf_counter()-t0:.1f}s)", flush=True)

    n_trans = sum(len(t.transitions) for t in trajs)
    pver = trajs[0].transitions[0].policy_version
    collect_sec = round(time.perf_counter() - t0, 2)
    b_str = ", ".join(f"{k}={v[0]}/{v[1]} ({v[0]/v[1]:.3f})" for k, v in sorted(bucket_stats.items()))
    print(f"[{tag}] Collection DONE in {collect_sec}s: 1024 eps, {n_trans} trans ({shard_idx} shards); {b_str}", flush=True)

    afp = g.admission_fingerprint()
    rollout_mp = out_dir / "rollout_manifest.json"
    rollout_mp.write_bytes(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "ppo_admissible": True,
        "gate_version": g.LAYERED_V2_VERSION,
        "audit_fingerprint": afp,
        "model_sha256": parent_sha,
        "policy_version": pver,
        "seed_range": [seed_base + 1, seed_base + len(trajs)],
        "total_episodes": len(trajs),
        "total_transitions": n_trans,
        "model_choose": True,
        "model_yesno": True,
        "placement_mode": 1,
    }, indent=2).encode("utf-8"))

    # P1-1: Always run independent subprocess CLI audit; never self-hash local audit file
    audit_mp = out_dir / "audit_manifest.json"
    t_aud = time.perf_counter()
    cmd = [
        sys.executable, str(TOOLS / "r134_independent_audit.py"),
        "--manifest", str(rollout_mp),
        "--trajectories", str(shards_dir),
        "--checkpoint", str(parent_path),
        "--policy-version", pver,
        "--output", str(audit_mp),
        "--decks", "tuizi", "xingta",
        "--workers", "8",
    ]
    for osha, opath in opp_map.items():
        cmd.extend(["--opponent-checkpoint", f"{osha}={opath}"])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"[{tag}] Independent audit CLI failed: stdout={proc.stdout} stderr={proc.stderr}")
    audit_sha = json.loads(proc.stdout.strip())["audit_sha256"]
    audit_sec = round(time.perf_counter() - t_aud, 2)
    print(f"[{tag}] Independent subprocess audit PASSED in {audit_sec}s: audit_sha={audit_sha[:16]}...", flush=True)

    # P1-2: Recompute actual_checkpoint_sha from disk immediately before update & snapshot full state for rollback check
    actual_sha_now = sha(parent_path)
    ckpt = a.load_checkpoint(parent_path)
    m0 = a.build_model_from_checkpoint(ckpt).eval()
    m = a.build_model_from_checkpoint(ckpt)
    m.category_head.yesno_learned_v1.requires_grad_(False)
    ao, co = ppo.build_dual_optimizers(m, actor_lr=actor_lr, critic_lr=critic_lr)
    ao_snap = copy.deepcopy(ao.state_dict())
    co_snap = copy.deepcopy(co.state_dict())
    cfg = ppo.PPOConfig(
        min_episodes=1024,
        ppo_epochs=1,
        batch_size=256,
        clip_eps=0.15,
        target_kl=0.015,
        ent_coef=0.01,
        vf_coef=0.5,
        max_updates=2000,
        category_mix_eps=0.0,
        placement_mode=1,
        model_choose=True,
        model_yesno=True,
        seed=ppo_seed,
        max_actor_param_delta=0.50,
        max_critic_param_delta=0.50,
        max_clip_fraction=0.35,
        ratio_min_bound=0.10,
        ratio_max_bound=8.00,
        max_value_loss=10.0,
        max_actor_grad_norm_gate=20.0,
        max_critic_grad_norm_gate=20.0,
        require_explicit_gates=True,
    )
    upd = ppo.PPOUpdater(m, cfg)
    pre_updates = upd.total_updates_executed
    t_ppo = time.perf_counter()
    try:
        res = upd.update(
            trajs,
            actor_optimizer=ao,
            critic_optimizer=co,
            rollout_manifest_path=rollout_mp,
            audit_manifest_path=audit_mp,
            expected_audit_sha256=audit_sha,
            expected_audit_fingerprint=afp,
            expected_checkpoint_sha=parent_sha,
            actual_checkpoint_sha=actual_sha_now,
            require_admission_binding=True,
            save_checkpoint_path=dest_ckpt,
            deck_signature=ckpt["deck_signature"],
            deck_pool=["tuizi", "xingta"],
            save_metadata=None,
            formal_save=False,
        )
    except Exception as exc:
        params_ok = all(torch.equal(p0.detach(), p1.detach()) for p0, p1 in zip(m0.parameters(), m.parameters()))
        ao_ok = _state_dict_equal(ao_snap, ao.state_dict())
        co_ok = _state_dict_equal(co_snap, co.state_dict())
        cnt_ok = (upd.total_updates_executed == pre_updates)
        rb_ok = bool(params_ok and ao_ok and co_ok and cnt_ok and not dest_ckpt.exists())
        partial_logs = getattr(exc, "step_logs", None) or getattr(upd, "last_step_logs", None) or []
        save_failed_run_evidence(
            out_dir, error=exc, step_logs=list(partial_logs), rollback_verified=rb_ok,
            extra={
                "tag": tag, "actor_lr": actor_lr, "critic_lr": critic_lr,
                "parent_sha256": parent_sha, "actual_sha_now": actual_sha_now, "audit_sha256": audit_sha,
                "pre_updates": pre_updates, "post_updates": upd.total_updates_executed,
                "rollback_checks": {"params": params_ok, "actor_opt": ao_ok, "critic_opt": co_ok, "update_count": cnt_ok, "no_dest_ckpt": not dest_ckpt.exists()},
            },
        )
        raise

    ppo_sec = round(time.perf_counter() - t_ppo, 2)
    out_sha = sha(dest_ckpt)
    act_d2, cri_d2 = 0.0, 0.0
    for (n, p0), (_, p1) in zip(m0.named_parameters(), m.named_parameters()):
        d2 = float((p1.detach() - p0.detach()).pow(2).sum())
        if n.startswith("critic_encoder.") or n.startswith("critic."):
            cri_d2 += d2
        else:
            act_d2 += d2
    logs = res.get("step_logs") or []

    def _stat(k):
        vals = [x[k] for x in logs if k in x]
        return {"mean": round(statistics.mean(vals), 5), "min": round(min(vals), 5), "max": round(max(vals), 5)} if vals else None

    c_eval = eval_critic(m.eval(), r113_data, r129_val)
    summary = {
        "tag": tag,
        "actor_lr": actor_lr,
        "critic_lr": critic_lr,
        "parent_sha256": parent_sha,
        "output_checkpoint": str(dest_ckpt),
        "output_sha256": out_sha,
        "audit_sha256": audit_sha,
        "collect_sec": collect_sec,
        "audit_sec": audit_sec,
        "ppo_sec": ppo_sec,
        "episodes": len(trajs),
        "transitions": n_trans,
        "rollout_buckets": {k: f"{v[0]}/{v[1]} ({v[0]/v[1]:.4f})" for k, v in sorted(bucket_stats.items())},
        "updates_executed": res["updates_executed"],
        "early_stopped_kl": res.get("early_stopped_kl"),
        "approx_kl": _stat("approx_kl"),
        "clip_fraction": _stat("clip_fraction"),
        "ratio_min": _stat("ratio_min"),
        "ratio_max": _stat("ratio_max"),
        "actor_l2_delta": round(act_d2 ** 0.5, 5),
        "critic_l2_delta": round(cri_d2 ** 0.5, 5),
        "post_ppo_critic_r113": c_eval["r113_512ep_term"]["all"],
        "post_ppo_critic_tuizi_ev": c_eval["r113_512ep_term"]["tuizi"]["ev"],
        "post_ppo_critic_xingta_ev": c_eval["r113_512ep_term"]["xingta"]["ev"],
        "post_ppo_critic_mc_ev": c_eval["r113_512ep_mc"]["all"]["ev"],
    }
    (out_dir / "ppo_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "ppo_step_logs.json").write_text(json.dumps(logs, indent=2) + "\n", encoding="utf-8")
    print(f"[{tag}] PPO DONE in {ppo_sec}s: sha={out_sha[:16]}... updates={summary['updates_executed']} kl={summary['approx_kl']['mean']} (max={summary['approx_kl']['max']}) d_act={summary['actor_l2_delta']} d_cri={summary['critic_l2_delta']} R113_EV={summary['post_ppo_critic_r113']['ev']}", flush=True)
    return dest_ckpt, out_sha, summary


# --- 4-Stratum (Mirror + Cross) Python 512-Pair Independent Holdout (Fixed ACT counter) ---
_H_DB = None
_H_DECKS = None
_H_MODELS = None
_H_SHAS = None


def _init_holdout_worker(model_items: list[tuple[str, str, str]]):
    global _H_DB, _H_DECKS, _H_MODELS, _H_SHAS
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _H_DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _H_DECKS = a.load_decks(_H_DB, root, ["tuizi", "xingta"])
    _H_MODELS, _H_SHAS = {}, {}
    for tag, p_str, exp_sha in model_items:
        p = Path(p_str)
        assert sha(p) == exp_sha
        _H_SHAS[tag] = exp_sha
        _H_MODELS[tag] = a.build_model_from_checkpoint(a.load_checkpoint(p)).eval().requires_grad_(False)


@torch.no_grad()
def _eval_holdout_one(task):
    tag, idx, stratum, seed, seat, first, pair = task
    m = _H_MODELS[tag]
    msha = _H_SHAS[tag]
    job = g.layered_v2_job(
        f"R136-HO-{tag}-{idx:04d}", _H_DECKS, pair,
        seed=seed, seat=seat, first=first,
        opponent_mode="heuristic", model=m, db=_H_DB,
        checkpoint_sha=msha, category_mix_eps=0.0,
        model_yesno=True, model_choose=True,
    )
    rec = g.collect_layered_v2(job, _H_DB, _H_DECKS, m)
    audit = g.verify_layered_v2(rec, job, m, _H_DB, _H_DECKS, replay=True)
    # P1-3 FIXED: Layered-v2 records store executed action kind at row["selected"][0]
    act_used = sum(
        1 for r in rec["rows"]
        if r.get("source") == "model" and r.get("seat") == seat
        and isinstance(r.get("selected"), (list, tuple)) and r["selected"]
        and r["selected"][0] == "use_act"
    )
    return {
        "tag": tag, "idx": idx, "stratum": stratum, "seed": seed, "seat": seat, "first": first,
        "model_deck": pair[seat - 1], "opp_deck": pair[2 - seat],
        "won": rec["reward"] == 1, "replay_ok": bool(audit and audit.get("actor_count", 0) > 0),
        "act_used": act_used,
    }


def run_holdout_4stratum_512(model_specs: list[tuple[str, Path, str]], out_dir: Path, seed_base: int) -> dict:
    """512 matched pairs across ALL 4 strata (128 tuizi_mirror, 128 xingta_mirror, 128 tuizi_vs_xingta, 128 xingta_vs_tuizi)."""
    t0 = time.perf_counter()
    strata_defs = [
        ("tuizi_mirror", "tuizi", "tuizi"),
        ("xingta_mirror", "xingta", "xingta"),
        ("tuizi_vs_xingta", "tuizi", "xingta"),
        ("xingta_vs_tuizi", "xingta", "tuizi"),
    ]
    tasks = []
    idx = 0
    for stratum, m_dk, o_dk in strata_defs:
        for seat in (1, 2):
            pair = [m_dk, o_dk] if seat == 1 else [o_dk, m_dk]
            for first in (1, 2):
                for _ in range(32):
                    idx += 1
                    seed = seed_base + idx
                    for tag, _, _ in model_specs:
                        tasks.append((tag, idx, stratum, seed, seat, first, pair))
    assert idx == 512

    model_items = [(tag, str(p), s) for tag, p, s in model_specs]
    rows_by_tag: dict[str, dict[int, dict]] = {tag: {} for tag, _, _ in model_specs}
    jsonl_p = out_dir / "holdout512_4stratum.jsonl"
    with ProcessPoolExecutor(12, initializer=_init_holdout_worker, initargs=(model_items,)) as pool, jsonl_p.open("x", encoding="utf-8") as fh:
        for r in pool.map(_eval_holdout_one, tasks):
            assert r["replay_ok"], f"holdout replay failed: {r}"
            rows_by_tag[r["tag"]][r["idx"]] = r
            fh.write(json.dumps(r) + "\n")

    summary = {"elapsed_sec": round(time.perf_counter() - t0, 2), "seed_range": [seed_base + 1, seed_base + 512], "models": {}, "paired_vs_P3": {}}
    for tag, _, msha in model_specs:
        rs = [rows_by_tag[tag][i] for i in range(1, 513)]
        w = sum(1 for r in rs if r["won"])
        strata_stats = {}
        for s_name, _, _ in strata_defs:
            sub = [r for r in rs if r["stratum"] == s_name]
            sw = sum(1 for r in sub if r["won"])
            strata_stats[s_name] = f"{sw}/{len(sub)} ({sw/len(sub):.4f})"
        summary["models"][tag] = {
            "sha256": msha,
            "wins": w, "n": 512, "wr": round(w / 512, 4), "ci95": wilson_ci(w, 512),
            "strata": strata_stats,
            "act_used_total": sum(r["act_used"] for r in rs),
            "act_games": sum(1 for r in rs if r["act_used"] > 0),
        }
    for tag, _, _ in model_specs:
        if tag == "P3":
            continue
        b_over_a = sum(1 for i in range(1, 513) if rows_by_tag[tag][i]["won"] and not rows_by_tag["P3"][i]["won"])
        a_over_b = sum(1 for i in range(1, 513) if rows_by_tag["P3"][i]["won"] and not rows_by_tag[tag][i]["won"])
        summary["paired_vs_P3"][tag] = {
            "diff_pp": round(100.0 * (b_over_a - a_over_b) / 512, 2),
            "b_over_a": b_over_a, "a_over_b": a_over_b,
            "mcnemar_p": exact_mcnemar_p(b_over_a, a_over_b),
        }
    (out_dir / "holdout512_4stratum_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== R136 4-STRATUM PYTHON 512-PAIR HOLDOUT SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("B", "C"), required=True)
    p.add_argument("--skip-holdout", action="store_true")
    args = p.parse_args()

    R136.mkdir(parents=True, exist_ok=True)
    arm_cfg = {
        "B": {"actor_lr": 1.6e-5, "critic_lr": 1.5e-5, "seed_bases": [193610000, 193620000, 193630000], "ppo_seeds": [136101, 136102, 136103], "ho_seed": 193650000},
        "C": {"actor_lr": 2.4e-5, "critic_lr": 1.5e-5, "seed_bases": [193660000, 193670000, 193680000], "ppo_seeds": [136201, 136202, 136203], "ho_seed": 193650000},
    }[args.arm]
    arm_dir = R136 / f"arm_{args.arm}"
    arm_dir.mkdir(parents=True, exist_ok=False)

    t_all = time.perf_counter()
    r113_data = load_manifests(["r113/shared/data"])
    r129_val = load_r129_val()

    parent_p, parent_s = P3_PATH, P3_SHA
    round_summaries = {}
    checkpoints = []
    for k in range(1, 4):
        tag = f"{args.arm}{k}"
        parent_p, parent_s, summ = run_ppo_round(
            arm_dir, tag, parent_p, parent_s,
            seed_base=arm_cfg["seed_bases"][k - 1],
            ppo_seed=arm_cfg["ppo_seeds"][k - 1],
            actor_lr=arm_cfg["actor_lr"],
            critic_lr=arm_cfg["critic_lr"],
            include_frozen_p3=(k >= 2),
            r113_data=r113_data,
            r129_val=r129_val,
        )
        round_summaries[tag] = summ
        checkpoints.append((tag, parent_p, parent_s))

    ho = None
    if not args.skip_holdout:
        if args.arm == "C":
            b3_p = R136 / "arm_B" / "r136_v2_B3.pt"
            specs = [("P3", P3_PATH, P3_SHA), ("B3", b3_p, sha(b3_p))] + checkpoints
        else:
            specs = [("P3", P3_PATH, P3_SHA), ("P6", P6_PATH, P6_SHA), ("M3", M3_PATH, M3_SHA)] + checkpoints
        ho = run_holdout_4stratum_512(specs, arm_dir, arm_cfg["ho_seed"])

    (arm_dir / f"arm_{args.arm}_summary.json").write_text(json.dumps({
        "arm": args.arm,
        "actor_lr": arm_cfg["actor_lr"],
        "critic_lr": arm_cfg["critic_lr"],
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "rounds": round_summaries,
        "holdout512_4stratum": ho,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"=== R136 ARM {args.arm} COMPLETE in {time.perf_counter()-t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
