"""WS-AI R139: 3-Deck Mixed Controlled PPO (tuizi + xingta + airen_v2) from Frozen R136_v2_B3.

Approved R139 configuration:
- Initializer: frozen R136_v2_B3 (d21f3090..., 0/50 OOV on airen_v2, encoding v2, B3 vocab)
- Decks: tuizi, xingta, airen_v2 (9 ordered matchups: 3 mirrors + 6 crosses; bd2 excluded)
- 3 rounds (B3 -> T1 -> T2 -> T3), 1,152 episodes/round (9 matchups x 128 balanced games, 36 shards x 32 eps)
- Actor LR = 1.6e-5, Critic LR = 1.5e-5, 1-Epoch, full explicit stop-gates + dual-optimizer rollback evidence
- Every round audited via independent subprocess CLI (--decks tuizi xingta airen_v2, require_admission_binding=True)
- Followed by 3x3 576-game paired Python holdout (9 matchups x 64 games, fresh seeds, B3 vs T1/T2/T3)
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
R139 = BASE / "r139"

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

DECK_POOL = ["tuizi", "xingta", "airen_v2"]
B3_PATH = BASE / "r136" / "arm_B" / "r136_v2_B3.pt"
B3_SHA = "d21f3090368920874b0e1e8cfc383b4fae5fc132cc767811c726649a75419454"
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


def compute_pool_signature() -> str:
    root = Path(os.environ["WS_GAME_ROOT"])
    db = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    decks = a.load_decks(db, root, DECK_POOL)
    sigs = [(name, a.deck_fingerprint(db, deck)) for name, deck in decks.items()]
    return hashlib.sha256(repr(sigs).encode("utf-8")).hexdigest()


def _init_collect_worker(ckpt_path_str: str, expected_sha: str, opp_items: list[tuple[str, str]]):
    global _DB, _DECKS, _MODEL, _CSHA, _OPP_MODELS
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL)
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
    ep_id = f"R139-{tag}-{idx:04d}"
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
    return {"ep_id": ep_id, "opp_tag": opp_tag, "model_deck": pair[seat - 1], "won": rec["reward"] == 1, "rec": rec, "traj": traj}


def build_1152_specs(tag: str, seed_base: int, include_frozen_b3: bool) -> tuple[list, dict[str, Path]]:
    """1,152 episodes = 9 ordered matchups x 128 balanced games (36 cells x 32 eps)."""
    deck_pairs = [[d1, d2] for d1 in DECK_POOL for d2 in DECK_POOL]
    assert len(deck_pairs) == 9
    # 36 cells = 9 ordered pairs x 2 seats x 2 first-players. Every bucket is a multiple of 36.
    if not include_frozen_b3:
        # T1: B3 is itself the learner, so use selfplay (504) + P6 (144) + A2 (144) + heuristic (360) = 1152
        opp_buckets = [
            ("selfplay", "selfplay", None, 504),
            ("history_train", "P6", P6_SHA, 144),
            ("history_train", "A2", A2_SHA, 144),
            ("heuristic", "heuristic", None, 360),
        ]
        opp_map = {P6_SHA: P6_PATH, A2_SHA: A2_PATH}
    else:
        # T2, T3: selfplay (288) + frozen B3 (288) + P6 (144) + A2 (144) + heuristic (288) = 1152
        opp_buckets = [
            ("selfplay", "selfplay", None, 288),
            ("history_train", "B3", B3_SHA, 288),
            ("history_train", "P6", P6_SHA, 144),
            ("history_train", "A2", A2_SHA, 144),
            ("heuristic", "heuristic", None, 288),
        ]
        opp_map = {B3_SHA: B3_PATH, P6_SHA: P6_PATH, A2_SHA: A2_PATH}

    specs = []
    idx = 0
    for opp_mode, opp_tag, opp_sha, total_n in opp_buckets:
        assert total_n % 36 == 0
        per_cell = total_n // 36
        for pair in deck_pairs:
            for seat in (1, 2):
                for first in (1, 2):
                    for _ in range(per_cell):
                        idx += 1
                        specs.append((tag, idx, seed_base + idx, seat, first, pair, opp_mode, opp_tag, opp_sha))
    assert len(specs) == 1152
    return specs, opp_map


def run_ppo_round(
    run_dir: Path,
    tag: str,
    parent_path: Path,
    parent_sha: str,
    pool_sig: str,
    seed_base: int,
    ppo_seed: int,
    actor_lr: float,
    critic_lr: float,
    include_frozen_b3: bool,
    r113_data,
    r129_val,
    reuse_shards_dir: Path | None = None,
) -> tuple[Path, str, dict]:
    t0 = time.perf_counter()
    out_dir = run_dir / tag
    dest_ckpt = run_dir / f"r139_v2_{tag}.pt"
    if out_dir.exists() or dest_ckpt.exists():
        raise FileExistsError(f"Refusing to overwrite existing round outputs: {out_dir} / {dest_ckpt}")
    assert sha(parent_path) == parent_sha

    specs, opp_map = build_1152_specs(tag, seed_base, include_frozen_b3)
    for osha, opath in opp_map.items():
        assert sha(opath) == osha

    out_dir.mkdir(parents=True, exist_ok=False)
    bucket_stats: dict[str, list[int]] = {}
    deck_stats: dict[str, list[int]] = {}
    trajs = []
    if reuse_shards_dir is not None:
        shards_dir = reuse_shards_dir
        print(f"[{tag}] Reusing pre-collected shards from {shards_dir} (will run fresh independent CLI audit)...", flush=True)
        raw_rewards = []
        for sp in sorted(shards_dir.glob("shard_*.pt")):
            d = torch.load(sp, map_location="cpu", weights_only=False)
            trajs.extend(d["trajectories"])
            raw_rewards.extend(r["reward"] == 1 for r in d["raw_records"])
        assert len(trajs) == len(specs) == len(raw_rewards)
        for spec, won in zip(specs, raw_rewards, strict=True):
            _, _, _, seat, _, pair, _, opp_tag, _ = spec
            st = bucket_stats.setdefault(opp_tag, [0, 0])
            st[0] += int(won)
            st[1] += 1
            ds = deck_stats.setdefault(pair[seat - 1], [0, 0])
            ds[0] += int(won)
            ds[1] += 1
        shard_idx = len(list(shards_dir.glob("shard_*.pt")))
    else:
        shards_dir = out_dir / "shards"
        shards_dir.mkdir(parents=True, exist_ok=False)
        print(f"[{tag}] Collecting 1,152 games (3x3 decks, actor_lr={actor_lr}, seeds {seed_base+1}..{seed_base+1152}) from {parent_path.name}...", flush=True)

        shard_raw, shard_trajs = [], []
        shard_idx = 0
        opp_items = [(k, str(v)) for k, v in opp_map.items()]
        with ProcessPoolExecutor(12, initializer=_init_collect_worker, initargs=(str(parent_path), parent_sha, opp_items)) as pool:
            for k, item in enumerate(pool.map(_collect_one, specs), start=1):
                shard_raw.append(item["rec"])
                shard_trajs.append(item["traj"])
                trajs.append(item["traj"])
                st = bucket_stats.setdefault(item["opp_tag"], [0, 0])
                st[0] += int(item["won"])
                st[1] += 1
                ds = deck_stats.setdefault(item["model_deck"], [0, 0])
                ds[0] += int(item["won"])
                ds[1] += 1
                if len(shard_raw) == 32 or k == len(specs):
                    torch.save({"raw_records": shard_raw, "trajectories": shard_trajs}, shards_dir / f"shard_{shard_idx:03d}.pt")
                    shard_idx += 1
                    shard_raw.clear()
                    shard_trajs.clear()
                if k % 288 == 0:
                    print(f"  [{tag}] {k}/1152 collected ({sum(len(t.transitions) for t in trajs)} trans, {time.perf_counter()-t0:.1f}s)", flush=True)

    n_trans = sum(len(t.transitions) for t in trajs)
    pver = trajs[0].transitions[0].policy_version
    collect_sec = round(time.perf_counter() - t0, 2)
    b_str = ", ".join(f"{k}={v[0]}/{v[1]} ({v[0]/v[1]:.3f})" for k, v in sorted(bucket_stats.items()))
    d_str = ", ".join(f"{k}={v[0]}/{v[1]} ({v[0]/v[1]:.3f})" for k, v in sorted(deck_stats.items()))
    print(f"[{tag}] Collection DONE in {collect_sec}s: 1152 eps, {n_trans} trans ({shard_idx} shards); {b_str} | {d_str}", flush=True)

    afp = g.admission_fingerprint()
    rollout_mp = out_dir / "rollout_manifest.json"
    rollout_mp.write_bytes(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "ppo_admissible": True,
        "gate_version": g.LAYERED_V2_VERSION,
        "audit_fingerprint": afp,
        "model_sha256": parent_sha,
        "policy_version": pver,
        "deck_pool": DECK_POOL,
        "deck_signature": pool_sig,
        "seed_range": [seed_base + 1, seed_base + len(trajs)],
        "total_episodes": len(trajs),
        "total_transitions": n_trans,
        "model_choose": True,
        "model_yesno": True,
        "placement_mode": 1,
    }, indent=2).encode("utf-8"))

    audit_mp = out_dir / "audit_manifest.json"
    t_aud = time.perf_counter()
    cmd = [
        sys.executable, str(TOOLS / "r134_independent_audit.py"),
        "--manifest", str(rollout_mp),
        "--trajectories", str(shards_dir),
        "--checkpoint", str(parent_path),
        "--policy-version", pver,
        "--output", str(audit_mp),
        "--decks", *DECK_POOL,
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

    actual_sha_now = sha(parent_path)
    ckpt = a.load_checkpoint(parent_path)
    m0 = a.build_model_from_checkpoint(ckpt).eval()
    m = a.build_model_from_checkpoint(ckpt)
    m.category_head.yesno_learned_v1.requires_grad_(False)
    ao, co = ppo.build_dual_optimizers(m, actor_lr=actor_lr, critic_lr=critic_lr)
    ao_snap = copy.deepcopy(ao.state_dict())
    co_snap = copy.deepcopy(co.state_dict())
    cfg = ppo.PPOConfig(
        min_episodes=1152,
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
            deck_signature=pool_sig,
            deck_pool=list(DECK_POOL),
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
        "deck_pool": DECK_POOL,
        "deck_signature": pool_sig,
        "seed_range": [seed_base + 1, seed_base + len(trajs)],
        "ppo_seed": ppo_seed,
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
        "rollout_by_deck": {k: f"{v[0]}/{v[1]} ({v[0]/v[1]:.4f})" for k, v in sorted(deck_stats.items())},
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


# --- 3x3 Python 576-Pair Independent Holdout ---
_H_DB = None
_H_DECKS = None
_H_MODELS = None
_H_SHAS = None


def _init_holdout_worker(model_items: list[tuple[str, str, str]]):
    global _H_DB, _H_DECKS, _H_MODELS, _H_SHAS
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _H_DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _H_DECKS = a.load_decks(_H_DB, root, DECK_POOL)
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
        f"R139-HO-{tag}-{idx:04d}", _H_DECKS, pair,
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
        "tag": tag, "idx": idx, "stratum": stratum, "seed": seed, "seat": seat, "first": first,
        "model_deck": pair[seat - 1], "opp_deck": pair[2 - seat],
        "won": rec["reward"] == 1, "replay_ok": bool(audit and audit.get("actor_count", 0) > 0),
        "act_used": act_used,
    }


def run_holdout_3x3_576(
    model_specs: list[tuple[str, Path, str]],
    out_dir: Path,
    seed_base: int,
    *,
    file_prefix: str = "holdout576_3x3",
) -> dict:
    """576 matched pairs across ALL 9 ordered matchups (9 x 64 games, balanced seat & first)."""
    t0 = time.perf_counter()
    strata_defs = [(f"{m_dk}_vs_{o_dk}" if m_dk != o_dk else f"{m_dk}_mirror", m_dk, o_dk)
                   for m_dk in DECK_POOL for o_dk in DECK_POOL]
    tasks = []
    idx = 0
    for stratum, m_dk, o_dk in strata_defs:
        for seat in (1, 2):
            pair = [m_dk, o_dk] if seat == 1 else [o_dk, m_dk]
            for first in (1, 2):
                for _ in range(16):
                    idx += 1
                    seed = seed_base + idx
                    for tag, _, _ in model_specs:
                        tasks.append((tag, idx, stratum, seed, seat, first, pair))
    assert idx == 576

    model_items = [(tag, str(p), s) for tag, p, s in model_specs]
    rows_by_tag: dict[str, dict[int, dict]] = {tag: {} for tag, _, _ in model_specs}
    jsonl_p = out_dir / f"{file_prefix}.jsonl"
    with ProcessPoolExecutor(12, initializer=_init_holdout_worker, initargs=(model_items,)) as pool, jsonl_p.open("x", encoding="utf-8") as fh:
        for r in pool.map(_eval_holdout_one, tasks):
            assert r["replay_ok"], f"holdout replay failed: {r}"
            rows_by_tag[r["tag"]][r["idx"]] = r
            fh.write(json.dumps(r) + "\n")

    def _agg_sub(rs):
        w = sum(1 for r in rs if r["won"])
        return {"wins": w, "n": len(rs), "wr": round(w / len(rs), 4) if rs else 0.0, "ci95": wilson_ci(w, len(rs))}

    summary = {"elapsed_sec": round(time.perf_counter() - t0, 2), "seed_range": [seed_base + 1, seed_base + 576], "models": {}, "paired_vs_B3": {}}
    for tag, _, msha in model_specs:
        rs = [rows_by_tag[tag][i] for i in range(1, 577)]
        strata_stats = {s_name: f"{sum(r['won'] for r in rs if r['stratum']==s_name)}/64 ({sum(r['won'] for r in rs if r['stratum']==s_name)/64:.4f})"
                        for s_name, _, _ in strata_defs}
        summary["models"][tag] = {
            "sha256": msha,
            "overall": _agg_sub(rs),
            "tuizi_all": _agg_sub([r for r in rs if r["model_deck"] == "tuizi"]),
            "xingta_all": _agg_sub([r for r in rs if r["model_deck"] == "xingta"]),
            "airen_v2_all": _agg_sub([r for r in rs if r["model_deck"] == "airen_v2"]),
            "mirrors_all": _agg_sub([r for r in rs if r["stratum"].endswith("_mirror")]),
            "strata": strata_stats,
            "act_used_total": sum(r["act_used"] for r in rs),
            "act_games": sum(1 for r in rs if r["act_used"] > 0),
        }
    base_tags = [t for t in ("B3", "A2") if t in rows_by_tag]
    for base_tag in base_tags:
        key = f"paired_vs_{base_tag}"
        summary[key] = {}
        for tag, _, _ in model_specs:
            if tag == base_tag:
                continue
            def _pair(flt=None, _base=base_tag, _tag=tag):
                ids = [i for i in range(1, 577) if flt is None or flt(rows_by_tag[_base][i])]
                b_over_a = sum(1 for i in ids if rows_by_tag[_tag][i]["won"] and not rows_by_tag[_base][i]["won"])
                a_over_b = sum(1 for i in ids if rows_by_tag[_base][i]["won"] and not rows_by_tag[_tag][i]["won"])
                return {
                    "pairs": len(ids),
                    "diff_pp": round(100.0 * (b_over_a - a_over_b) / len(ids), 2),
                    "b_over_a": b_over_a, "a_over_b": a_over_b,
                    "mcnemar_p": exact_mcnemar_p(b_over_a, a_over_b),
                }
            summary[key][tag] = {
                "overall": _pair(),
                "tuizi": _pair(lambda r: r["model_deck"] == "tuizi"),
                "xingta": _pair(lambda r: r["model_deck"] == "xingta"),
                "airen_v2": _pair(lambda r: r["model_deck"] == "airen_v2"),
                "airen_v2_mirror": _pair(lambda r: r["stratum"] == "airen_v2_mirror"),
            }
    (out_dir / f"{file_prefix}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== 3x3 PYTHON 576-PAIR HOLDOUT ({file_prefix}) SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def _is_strict_int(val) -> bool:
    return type(val) is int


def _is_finite_number(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def verify_disjoint_seed_sets(named_seed_sets: dict[str, set[int]]) -> None:
    """Fail-closed pairwise disjointness check over expanded RNG seed sets."""
    names = list(named_seed_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_name, b_name = names[i], names[j]
            overlap = named_seed_sets[a_name].intersection(named_seed_sets[b_name])
            if overlap:
                sample = sorted(overlap)[:5]
                raise ValueError(
                    f"seed overlap between {a_name} and {b_name}: {len(overlap)} collisions (e.g. {sample})"
                )


def validate_resume_round(
    summ: dict,
    *,
    expected_parent_sha: str,
    expected_output_sha: str,
    expected_actor_lr: float,
    expected_critic_lr: float,
    expected_pool_sig: str,
    expected_seed_range: list[int],
    expected_ppo_seed: int,
    expected_deck_pool: list[str] | None = None,
) -> None:
    """Fail-closed validation before reusing an already-completed round directory."""
    if summ.get("output_sha256") != expected_output_sha:
        raise ValueError(f"resume mismatch: output_sha256 {summ.get('output_sha256')} != {expected_output_sha}")
    if summ.get("parent_sha256") != expected_parent_sha:
        raise ValueError(f"resume mismatch: parent_sha256 {summ.get('parent_sha256')} != {expected_parent_sha}")
    if summ.get("deck_signature") != expected_pool_sig:
        raise ValueError(f"resume mismatch: deck_signature {summ.get('deck_signature')} != {expected_pool_sig}")
    exp_pool = list(DECK_POOL if expected_deck_pool is None else expected_deck_pool)
    if not isinstance(summ.get("deck_pool"), list) or summ.get("deck_pool") != exp_pool:
        raise ValueError(f"resume mismatch: deck_pool {summ.get('deck_pool')} != {exp_pool}")

    alr = summ.get("actor_lr")
    clr = summ.get("critic_lr")
    if not _is_finite_number(alr) or not _is_finite_number(expected_actor_lr):
        raise ValueError(f"resume invalid non-finite actor_lr: {alr!r}")
    if abs(float(alr) - float(expected_actor_lr)) > 1e-12:
        raise ValueError(f"resume mismatch: actor_lr {alr} != {expected_actor_lr}")
    if not _is_finite_number(clr) or not _is_finite_number(expected_critic_lr):
        raise ValueError(f"resume invalid non-finite critic_lr: {clr!r}")
    if abs(float(clr) - float(expected_critic_lr)) > 1e-12:
        raise ValueError(f"resume mismatch: critic_lr {clr} != {expected_critic_lr}")

    sr = summ.get("seed_range")
    if (
        not isinstance(sr, list)
        or len(sr) != 2
        or not _is_strict_int(sr[0])
        or not _is_strict_int(sr[1])
        or not _is_strict_int(expected_seed_range[0])
        or not _is_strict_int(expected_seed_range[1])
    ):
        raise ValueError(f"resume invalid or missing seed_range: {sr!r}")
    if sr != list(expected_seed_range):
        raise ValueError(f"resume mismatch: seed_range {sr} != {expected_seed_range}")

    ps = summ.get("ppo_seed")
    if not _is_strict_int(ps) or not _is_strict_int(expected_ppo_seed):
        raise ValueError(f"resume invalid or missing ppo_seed: {ps!r}")
    if ps != expected_ppo_seed:
        raise ValueError(f"resume mismatch: ppo_seed {ps} != {expected_ppo_seed}")


def check_round_dir_safe_to_start(round_dir: Path) -> None:
    """Never delete or overwrite a round directory containing failure evidence or existing artifacts."""
    if not round_dir.exists():
        return
    if (round_dir / "failed_run_evidence.json").exists():
        raise FileExistsError(f"Refusing to touch directory with failed_run_evidence.json: {round_dir}")
    entries = list(round_dir.iterdir())
    if entries:
        raise FileExistsError(f"Refusing to overwrite non-empty incomplete round directory: {round_dir}")
    round_dir.rmdir()


def verify_init_gate_decision(init_ckpt: Path, init_sha: str) -> None:
    """If a sibling gate_decision.json exists alongside --init-ckpt, enforce admitted_for_downstream_ppo=True."""
    gd_path = init_ckpt.parent / "gate_decision.json"
    if not gd_path.is_file():
        return
    gd = json.loads(gd_path.read_text(encoding="utf-8"))
    if gd.get("candidate_sha256") != init_sha:
        raise ValueError(f"gate_decision.json sha mismatch: {gd.get('candidate_sha256')} != {init_sha}")
    if gd.get("admitted_for_downstream_ppo") is not True:
        raise ValueError(f"Refusing PPO from gate-rejected checkpoint {init_ckpt.name}: {gd.get('rejection_reasons')}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-holdout", action="store_true")
    p.add_argument("--actor-lr", type=float, default=1.6e-5)
    p.add_argument("--run-name", type=str, default="ppo_3deck")
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--reuse-t1-shards", type=str, default=None)
    p.add_argument("--init-ckpt", type=str, default=None)
    p.add_argument("--tag-prefix", type=str, default="T")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--out-base", type=str, default=None)
    args = p.parse_args()

    out_base = Path(args.out_base) if args.out_base else R139
    out_base.mkdir(parents=True, exist_ok=True)
    run_dir = out_base / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    pool_sig = compute_pool_signature()

    t_all = time.perf_counter()
    r113_data = load_manifests(["r113/shared/data"])
    r129_val = load_r129_val()

    seed_bases = [193910000 + args.seed_offset + 10000 * i for i in range(args.rounds)]
    ppo_seeds = [139101 + (args.seed_offset % 1000) + i for i in range(args.rounds)]
    seed_sets = {
        "dev_holdout": set(range(193950001, 193950577)),
        "confirm_holdout": set(range(194400001, 194400577)),
    }
    for i, sb in enumerate(seed_bases, start=1):
        seed_sets[f"round_{i}_rollout"] = set(range(sb + 1, sb + 1153))
    verify_disjoint_seed_sets(seed_sets)
    if args.init_ckpt:
        parent_p = Path(args.init_ckpt)
        parent_s = sha(parent_p)
        verify_init_gate_decision(parent_p, parent_s)
    else:
        parent_p, parent_s = B3_PATH, B3_SHA
    round_summaries = {}
    checkpoints = []
    for k in range(1, args.rounds + 1):
        tag = f"{args.tag_prefix}{k}"
        dest_ckpt = run_dir / f"r139_v2_{tag}.pt"
        summ_p = run_dir / tag / "ppo_summary.json"
        if dest_ckpt.is_file() and summ_p.is_file():
            summ = json.loads(summ_p.read_text(encoding="utf-8"))
            actual_out_sha = sha(dest_ckpt)
            validate_resume_round(
                summ,
                expected_parent_sha=parent_s,
                expected_output_sha=actual_out_sha,
                expected_actor_lr=args.actor_lr,
                expected_critic_lr=1.5e-5,
                expected_pool_sig=pool_sig,
                expected_seed_range=[seed_bases[k - 1] + 1, seed_bases[k - 1] + 1152],
                expected_ppo_seed=ppo_seeds[k - 1],
            )
            parent_p, parent_s = dest_ckpt, actual_out_sha
            round_summaries[tag] = summ
            checkpoints.append((tag, parent_p, parent_s))
            print(f"[{tag}] LOADED ALREADY-COMPLETED ROUND READ-ONLY: sha={parent_s[:16]}...", flush=True)
            continue
        check_round_dir_safe_to_start(run_dir / tag)
        parent_p, parent_s, summ = run_ppo_round(
            run_dir, tag, parent_p, parent_s, pool_sig,
            seed_base=seed_bases[k - 1],
            ppo_seed=ppo_seeds[k - 1],
            actor_lr=args.actor_lr,
            critic_lr=1.5e-5,
            include_frozen_b3=(k >= 2 or bool(args.init_ckpt)),
            r113_data=r113_data,
            r129_val=r129_val,
            reuse_shards_dir=(Path(args.reuse_t1_shards) if k == 1 and args.reuse_t1_shards else None),
        )
        round_summaries[tag] = summ
        checkpoints.append((tag, parent_p, parent_s))

    ho = None
    if not args.skip_holdout:
        specs = [("B3", B3_PATH, B3_SHA)]
        if args.init_ckpt:
            specs.append((f"{args.tag_prefix}0", Path(args.init_ckpt), sha(Path(args.init_ckpt))))
        specs += checkpoints
        ho = run_holdout_3x3_576(specs, run_dir, 193950000)

    (run_dir / "r139_3deck_summary.json").write_text(json.dumps({
        "run_name": args.run_name,
        "deck_pool": DECK_POOL,
        "deck_signature": pool_sig,
        "actor_lr": args.actor_lr,
        "critic_lr": 1.5e-5,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "rounds": round_summaries,
        "holdout576_3x3": ho,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"=== R139 3-DECK PPO ({args.run_name}, actor_lr={args.actor_lr}) COMPLETE in {time.perf_counter()-t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
