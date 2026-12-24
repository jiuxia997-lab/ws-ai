"""WS-AI R135: Strong Opponent Pool + Mirror Self-Play Controlled PPO (P3 -> M1 -> M2 -> M3) + 512-Pair Holdout.

Strictly enforces Codex's R134-Fix2 execution conditions:
1. Persists full per-episode raw_records + trajectories.pt to disk.
2. Invokes tools/r134_independent_audit.py in a separate subprocess with --opponent-checkpoint SHA=PATH.
3. Calls PPOUpdater.update(..., expected_checkpoint_sha=parent_sha, require_admission_binding=True).
4. Uses selfplay (not history_train vs P3) in Round 1 when learner == P3; adds frozen P3 into history_train in Rounds 2-3.
5. Atomically persists failed-run rollback evidence if any gate triggers; never relaxes any gate.
"""
from concurrent.futures import ProcessPoolExecutor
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
R135 = BASE / "r135"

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
    ep_id = f"R135-{tag}-{idx:04d}"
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
    return {
        "ep_id": ep_id,
        "opp_tag": opp_tag,
        "won": rec["reward"] == 1,
        "rec": rec,
        "traj": traj,
    }


def build_1024_specs(tag: str, seed_base: int, include_frozen_p3: bool) -> tuple[list, dict[str, Path]]:
    """Build 1,024 balanced games across 4 deck strata (50% mirror + 50% cross) and 4 opponent buckets."""
    deck_pairs = [
        ["tuizi", "tuizi"],
        ["xingta", "xingta"],
        ["tuizi", "xingta"],
        ["xingta", "tuizi"],
    ]
    if not include_frozen_p3:
        # Round 1 (learner == P3): 256 selfplay, 256 vs P6, 256 vs A2, 256 vs Heuristic
        opp_buckets = [
            ("selfplay", "selfplay", None, 256),
            ("history_train", "P6", P6_SHA, 256),
            ("history_train", "A2", A2_SHA, 256),
            ("heuristic", "heuristic", None, 256),
        ]
        opp_map = {P6_SHA: P6_PATH, A2_SHA: A2_PATH}
    else:
        # Rounds 2-3 (learner != P3): 256 selfplay, 256 vs P6, 128 vs P3, 128 vs A2, 256 vs Heuristic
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
    tag: str,
    parent_path: Path,
    parent_sha: str,
    seed_base: int,
    ppo_seed: int,
    include_frozen_p3: bool,
    r113_data,
    r129_val,
) -> tuple[Path, str, dict]:
    t0 = time.perf_counter()
    out_dir = R135 / tag
    dest_ckpt = R135 / f"r135_v2_{tag}.pt"
    assert not dest_ckpt.exists(), f"Refusing to overwrite existing checkpoint: {dest_ckpt}"
    assert sha(parent_path) == parent_sha

    specs, opp_map = build_1024_specs(tag, seed_base, include_frozen_p3)
    for osha, opath in opp_map.items():
        assert sha(opath) == osha

    shards_dir = out_dir / "shards"
    rollout_mp = out_dir / "rollout_manifest.json"
    audit_mp = out_dir / "audit_manifest.json"
    afp = g.admission_fingerprint()
    bucket_stats: dict[str, list[int]] = {}

    if audit_mp.is_file() or out_dir.exists():
        raise FileExistsError(f"Refusing to reuse or overwrite existing round dir {out_dir} (P1-1: never self-hash local audit_manifest)")
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"[{tag}] Collecting 1,024 strong-pool + mirror games from {parent_path.name} (seeds {seed_base+1}..{seed_base+1024})...", flush=True)
    shards_dir.mkdir(parents=True, exist_ok=False)
    shard_raw = []
    shard_trajs = []
    shard_idx = 0
    trajs = []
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

    rollout_raw = json.dumps({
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
    }, indent=2).encode("utf-8")
    rollout_mp.write_bytes(rollout_raw)

    # Independent subprocess CLI audit over sharded directory (low peak RAM, strict trust boundary)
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
    aud_info = json.loads(proc.stdout.strip())
    audit_sha = aud_info["audit_sha256"]
    audit_sec = round(time.perf_counter() - t_aud, 2)
    print(f"[{tag}] Independent subprocess audit PASSED in {audit_sec}s: audit_sha={audit_sha[:16]}...", flush=True)

    # Controlled 1-Epoch PPO update with strict identity binding
    ckpt = a.load_checkpoint(parent_path)
    m0 = a.build_model_from_checkpoint(ckpt).eval()
    m = a.build_model_from_checkpoint(ckpt)
    m.category_head.yesno_learned_v1.requires_grad_(False)
    ao, co = ppo.build_dual_optimizers(m, actor_lr=8.0e-6, critic_lr=1.5e-5)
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
    actual_sha_now = sha(parent_path)
    import copy as _copy
    ao_snap = _copy.deepcopy(ao.state_dict())
    co_snap = _copy.deepcopy(co.state_dict())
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
        def _sd_eq(a_obj, b_obj):
            if type(a_obj) is not type(b_obj):
                return False
            if isinstance(a_obj, torch.Tensor):
                return torch.equal(a_obj, b_obj)
            if isinstance(a_obj, dict):
                return a_obj.keys() == b_obj.keys() and all(_sd_eq(a_obj[k], b_obj[k]) for k in a_obj)
            if isinstance(a_obj, (list, tuple)):
                return len(a_obj) == len(b_obj) and all(_sd_eq(x, y) for x, y in zip(a_obj, b_obj))
            return a_obj == b_obj

        params_ok = all(torch.equal(p0.detach(), p1.detach()) for p0, p1 in zip(m0.parameters(), m.parameters()))
        ao_ok = _sd_eq(ao_snap, ao.state_dict())
        co_ok = _sd_eq(co_snap, co.state_dict())
        cnt_ok = (upd.total_updates_executed == pre_updates)
        rb_ok = bool(params_ok and ao_ok and co_ok and cnt_ok and not dest_ckpt.exists())
        partial_logs = getattr(exc, "step_logs", None) or getattr(upd, "last_step_logs", None) or []
        save_failed_run_evidence(
            out_dir, error=exc, step_logs=list(partial_logs), rollback_verified=rb_ok,
            extra={
                "tag": tag, "parent_sha256": parent_sha, "actual_sha_now": actual_sha_now, "audit_sha256": audit_sha,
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
    print(f"[{tag}] PPO DONE in {ppo_sec}s: sha={out_sha[:16]}... updates={summary['updates_executed']} kl={summary['approx_kl']['mean']} d_act={summary['actor_l2_delta']} d_cri={summary['critic_l2_delta']} R113_EV={summary['post_ppo_critic_r113']['ev']}", flush=True)
    return dest_ckpt, out_sha, summary


# --- Python 512-pair independent holdout ---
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
    _H_MODELS = {}
    _H_SHAS = {}
    for tag, p_str, exp_sha in model_items:
        p = Path(p_str)
        assert sha(p) == exp_sha
        _H_SHAS[tag] = exp_sha
        _H_MODELS[tag] = a.build_model_from_checkpoint(a.load_checkpoint(p)).eval().requires_grad_(False)


@torch.no_grad()
def _eval_holdout_one(task):
    tag, idx, seed, seat, first, pair = task
    m = _H_MODELS[tag]
    msha = _H_SHAS[tag]
    job = g.layered_v2_job(
        f"R135-HO-{tag}-{idx:04d}", _H_DECKS, pair,
        seed=seed, seat=seat, first=first,
        opponent_mode="heuristic", model=m, db=_H_DB,
        checkpoint_sha=msha, category_mix_eps=0.0,
        model_yesno=True, model_choose=True,
    )
    rec = g.collect_layered_v2(job, _H_DB, _H_DECKS, m)
    audit = g.verify_layered_v2(rec, job, m, _H_DB, _H_DECKS, replay=True)
    act_used = sum(
        1 for r in rec["rows"]
        if r.get("source") == "model" and r.get("seat") == seat
        and isinstance(r.get("selected"), (list, tuple)) and r["selected"]
        and r["selected"][0] == "use_act"
    )
    return {
        "tag": tag, "idx": idx, "seed": seed, "seat": seat, "first": first,
        "model_deck": pair[seat - 1], "opp_deck": pair[2 - seat],
        "won": rec["reward"] == 1, "replay_ok": bool(audit and audit.get("actor_count", 0) > 0),
        "act_used": act_used,
    }


def run_holdout_512(model_specs: list[tuple[str, Path, str]]) -> dict:
    """512 matched pairs (8 cross cells x 64) on fresh seeds 193550001..193550512."""
    t0 = time.perf_counter()
    tasks = []
    idx = 0
    for pair in (["tuizi", "xingta"], ["xingta", "tuizi"]):
        for seat in (1, 2):
            for first in (1, 2):
                for _ in range(64):
                    idx += 1
                    seed = 193550000 + idx
                    for tag, _, _ in model_specs:
                        tasks.append((tag, idx, seed, seat, first, pair))
    assert idx == 512

    model_items = [(tag, str(p), s) for tag, p, s in model_specs]
    rows_by_tag: dict[str, dict[int, dict]] = {tag: {} for tag, _, _ in model_specs}
    jsonl_p = R135 / "holdout512.jsonl"
    with ProcessPoolExecutor(12, initializer=_init_holdout_worker, initargs=(model_items,)) as pool, jsonl_p.open("x", encoding="utf-8") as fh:
        for r in pool.map(_eval_holdout_one, tasks):
            assert r["replay_ok"], f"holdout replay failed: {r}"
            rows_by_tag[r["tag"]][r["idx"]] = r
            fh.write(json.dumps(r) + "\n")

    summary = {"elapsed_sec": round(time.perf_counter() - t0, 2), "models": {}, "paired_vs_P3": {}}
    for tag, _, msha in model_specs:
        rs = [rows_by_tag[tag][i] for i in range(1, 513)]
        w = sum(1 for r in rs if r["won"])
        tw = sum(1 for r in rs if r["model_deck"] == "tuizi" and r["won"])
        xw = sum(1 for r in rs if r["model_deck"] == "xingta" and r["won"])
        summary["models"][tag] = {
            "sha256": msha,
            "wins": w, "n": 512, "wr": round(w / 512, 4), "ci95": wilson_ci(w, 512),
            "tuizi": f"{tw}/256 ({tw/256:.4f})", "xingta": f"{xw}/256 ({xw/256:.4f})",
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
    (R135 / "holdout512_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== R135 PYTHON 512-PAIR HOLDOUT SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    R135.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    r113_data = load_manifests(["r113/shared/data"])
    r129_val = load_r129_val()

    m1_path, m1_sha, s_m1 = run_ppo_round("M1", P3_PATH, P3_SHA, 193510000, 135001, False, r113_data, r129_val)
    m2_path, m2_sha, s_m2 = run_ppo_round("M2", m1_path, m1_sha, 193520000, 135002, True, r113_data, r129_val)
    m3_path, m3_sha, s_m3 = run_ppo_round("M3", m2_path, m2_sha, 193530000, 135003, True, r113_data, r129_val)

    ho = run_holdout_512([
        ("P3", P3_PATH, P3_SHA),
        ("P6", P6_PATH, P6_SHA),
        ("M1", m1_path, m1_sha),
        ("M2", m2_path, m2_sha),
        ("M3", m3_path, m3_sha),
    ])
    (R135 / "r135_ppo_chain_summary.json").write_text(json.dumps({
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "M1": s_m1, "M2": s_m2, "M3": s_m3, "holdout512": ho,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"=== R135 STRONG-POOL PPO CHAIN + HOLDOUT COMPLETE in {time.perf_counter()-t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
