"""WS-AI R152 Stage 2: 6-Deck (tuizi+xingta+airen_v2+hyj+mxd+8yfc) 6x6 Balanced Controlled PPO.

- 1,152 episodes/round = 36 ordered 6x6 matchups x 32 balanced games (144 cells x 8 eps).
- Strong opponent pool: selfplay (288) + frozen H2_141 (288) + frozen P1_141 (288) + heuristic (288).
- 36 shards/round, independent subprocess CLI audit (tools/r134_independent_audit.py),
  strict require_admission_binding=True, verify_disjoint_seed_sets, validate_resume_round,
  check_round_dir_safe_to_start, verify_init_gate_decision, and full 5-item rollback verification.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import datetime, timezone
import hashlib
import json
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
BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
R152 = BASE / "r152"
STAGE1_SUMMARY = R152 / "stage1_6deck_anchor" / "stage1_6deck_anchor_summary.json"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import ppo_trainer as ppo  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as g  # noqa: E402
import r139_3deck_ppo as r139  # noqa: E402
from critic_study_v2 import load_manifests, load_r129_val, eval_critic  # noqa: E402
from r134_independent_audit import save_failed_run_evidence  # noqa: E402
from r152_6deck_bc_kl_anchor import DECK_POOL_6, compute_6deck_signature  # noqa: E402

_DB = None
_DECKS = None
_MODEL = None
_CSHA = None
_OPP_MODELS = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_stage1_mirrors(summary_path: Path = STAGE1_SUMMARY) -> dict[str, tuple[Path, str]]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    out = {}
    for tag in ("H2", "P1"):
        entry = data["opponent_mirrors"][tag]
        p = Path(entry["path"])
        s = entry["sha256"]
        assert sha(p) == s, f"mirror {tag} sha mismatch"
        out[tag] = (p, s)
    return out


def build_1152_specs_6deck(
    tag: str, seed_base: int, *, h2_path: Path, h2_sha: str, p1_path: Path, p1_sha: str
) -> tuple[list, dict[str, Path]]:
    """1,152 episodes = 36 ordered 6x6 matchups x 32 balanced games (144 cells x 8 eps)."""
    deck_pairs = [[d1, d2] for d1 in DECK_POOL_6 for d2 in DECK_POOL_6]
    assert len(deck_pairs) == 36
    # 144 cells = 36 ordered pairs x 2 seats x 2 first-players. Every bucket is a multiple of 144.
    opp_buckets = [
        ("selfplay", "selfplay", None, 288),
        ("history_train", "H2", h2_sha, 288),
        ("history_train", "P1", p1_sha, 288),
        ("heuristic", "heuristic", None, 288),
    ]
    opp_map = {h2_sha: h2_path, p1_sha: p1_path}
    specs = []
    idx = 0
    for opp_mode, opp_tag, opp_sha, count in opp_buckets:
        assert count % 144 == 0
        reps = count // 144
        for pair in deck_pairs:
            for seat in (1, 2):
                for first in (1, 2):
                    for _ in range(reps):
                        idx += 1
                        specs.append((tag, idx, seed_base + idx, seat, first, pair, opp_mode, opp_tag, opp_sha))
    assert len(specs) == 1152
    return specs, opp_map


def _init_worker(ckpt_path_str: str, expected_sha: str, opp_items: list[tuple[str, str]]):
    global _DB, _DECKS, _MODEL, _CSHA, _OPP_MODELS
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL_6)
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
    ep_id = f"R152-{tag}-{idx:04d}"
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
        "ep_id": ep_id, "opp_tag": opp_tag, "model_deck": pair[seat - 1],
        "won": rec["reward"] == 1, "rec": rec, "traj": traj,
    }


def run_ppo_round_6deck(
    run_dir: Path, tag: str, parent_path: Path, parent_sha: str, pool_sig: str,
    mirrors: dict[str, tuple[Path, str]],
    *, seed_base: int, ppo_seed: int, actor_lr: float, critic_lr: float,
    r113_data, r129_val,
):
    round_dir = run_dir / tag
    shards_dir = round_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=False)
    h2_p, h2_s = mirrors["H2"]
    p1_p, p1_s = mirrors["P1"]
    specs, opp_map = build_1152_specs_6deck(
        tag, seed_base, h2_path=h2_p, h2_sha=h2_s, p1_path=p1_p, p1_sha=p1_s
    )
    opp_items = [(k, str(v)) for k, v in opp_map.items()]

    t0 = time.perf_counter()
    print(f"[{tag}] Collecting 1,152 6x6 games (actor_lr={actor_lr}, seeds {seed_base+1}..{seed_base+1152}) from {parent_path.name}...", flush=True)
    all_trajs = []
    bucket_w, bucket_n = {}, {}
    deck_w, deck_n = {}, {}
    shard_recs, shard_trajs = [], []
    shard_idx = 0
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(str(parent_path), parent_sha, opp_items)) as pool:
        for k, item in enumerate(pool.map(_collect_one, specs, chunksize=4), start=1):
            ot, dk, w = item["opp_tag"], item["model_deck"], int(item["won"])
            bucket_w[ot] = bucket_w.get(ot, 0) + w
            bucket_n[ot] = bucket_n.get(ot, 0) + 1
            deck_w[dk] = deck_w.get(dk, 0) + w
            deck_n[dk] = deck_n.get(dk, 0) + 1
            all_trajs.append(item["traj"])
            shard_recs.append(item["rec"])
            shard_trajs.append(item["traj"])
            if len(shard_recs) == 32:
                shard_idx += 1
                torch.save({"raw_records": shard_recs, "trajectories": shard_trajs}, shards_dir / f"shard_{shard_idx:02d}.pt")
                shard_recs, shard_trajs = [], []
            if k % 288 == 0:
                print(f"  [{tag}] {k}/1152 collected ({sum(len(t.transitions) for t in all_trajs)} trans, {time.perf_counter()-t0:.1f}s)", flush=True)
    assert not shard_recs and shard_idx == 36
    n_trans = sum(len(t.transitions) for t in all_trajs)
    pver = all_trajs[0].transitions[0].policy_version
    collect_sec = round(time.perf_counter() - t0, 2)

    afp = g.admission_fingerprint()
    rollout_manifest = round_dir / "rollout_manifest.json"
    rollout_manifest.write_bytes(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "ppo_admissible": True,
        "gate_version": g.LAYERED_V2_VERSION,
        "audit_fingerprint": afp,
        "model_sha256": parent_sha,
        "policy_version": pver,
        "deck_pool": list(DECK_POOL_6),
        "deck_signature": pool_sig,
        "seed_range": [seed_base + 1, seed_base + len(all_trajs)],
        "total_episodes": len(all_trajs),
        "total_transitions": n_trans,
        "model_choose": True,
        "model_yesno": True,
        "placement_mode": 1,
    }, indent=2).encode("utf-8"))

    # Independent subprocess CLI audit on all 36 shards
    t_aud = time.perf_counter()
    audit_path = round_dir / "audit_manifest.json"
    cmd = [
        sys.executable, str(REPO / "tools" / "r134_independent_audit.py"),
        "--manifest", str(rollout_manifest),
        "--trajectories", str(shards_dir),
        "--checkpoint", str(parent_path),
        "--policy-version", pver,
        "--output", str(audit_path),
        "--decks", *DECK_POOL_6,
        "--workers", "8",
    ]
    for sh, op in opp_map.items():
        cmd += ["--opponent-checkpoint", f"{sh}={op}"]
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"[{tag}] Independent audit FAILED:\n{proc.stdout}\n{proc.stderr}")
    audit_sha = json.loads(proc.stdout.strip())["audit_sha256"]
    audit_sec = round(time.perf_counter() - t_aud, 2)
    print(f"[{tag}] Independent subprocess audit PASSED in {audit_sec}s: audit_sha={audit_sha[:16]}...", flush=True)

    # PPO update with strict binding and full 5-item rollback verification
    actual_parent_sha = sha(parent_path)
    assert actual_parent_sha == parent_sha
    ckpt = a.load_checkpoint(parent_path)
    m0 = a.build_model_from_checkpoint(ckpt).eval()
    model = a.build_model_from_checkpoint(ckpt)
    model.category_head.yesno_learned_v1.requires_grad_(False)
    ao, co = ppo.build_dual_optimizers(model, actor_lr=actor_lr, critic_lr=critic_lr)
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
    upd = ppo.PPOUpdater(model, cfg)
    pre_updates = upd.total_updates_executed
    dest_ckpt = run_dir / f"r152_v3_{tag}.pt"
    t_ppo = time.perf_counter()
    try:
        res = upd.update(
            all_trajs,
            actor_optimizer=ao,
            critic_optimizer=co,
            rollout_manifest_path=rollout_manifest,
            audit_manifest_path=audit_path,
            expected_audit_sha256=audit_sha,
            expected_audit_fingerprint=afp,
            expected_checkpoint_sha=parent_sha,
            actual_checkpoint_sha=actual_parent_sha,
            require_admission_binding=True,
            save_checkpoint_path=dest_ckpt,
            deck_signature=pool_sig,
            deck_pool=list(DECK_POOL_6),
            save_metadata=None,
            formal_save=False,
        )
    except Exception as exc:
        params_ok = all(torch.equal(p0.detach(), p1.detach()) for p0, p1 in zip(m0.parameters(), model.parameters()))
        ao_ok = r139._state_dict_equal(ao_snap, ao.state_dict())
        co_ok = r139._state_dict_equal(co_snap, co.state_dict())
        cnt_ok = (upd.total_updates_executed == pre_updates)
        rb_ok = bool(params_ok and ao_ok and co_ok and cnt_ok and not dest_ckpt.exists())
        partial_logs = getattr(exc, "step_logs", None) or getattr(upd, "last_step_logs", None) or []
        save_failed_run_evidence(
            round_dir, error=exc, step_logs=list(partial_logs), rollback_verified=rb_ok,
            extra={
                "tag": tag, "actor_lr": actor_lr, "critic_lr": critic_lr,
                "ppo_seed": ppo_seed, "seed_range": [seed_base + 1, seed_base + len(all_trajs)],
                "parent_sha256": parent_sha, "actual_sha_now": actual_parent_sha, "audit_sha256": audit_sha,
                "pre_updates": pre_updates, "post_updates": upd.total_updates_executed,
                "rollback_checks": {
                    "params": params_ok, "actor_opt": ao_ok, "critic_opt": co_ok,
                    "update_count": cnt_ok, "no_dest_ckpt": not dest_ckpt.exists(),
                },
            },
        )
        raise

    ppo_sec = round(time.perf_counter() - t_ppo, 2)
    out_sha = sha(dest_ckpt)
    act_d2, cri_d2 = 0.0, 0.0
    for (n, p0), (_, p1) in zip(m0.named_parameters(), model.named_parameters()):
        d2 = float((p1.detach() - p0.detach()).pow(2).sum())
        if n.startswith("critic_encoder.") or n.startswith("critic."):
            cri_d2 += d2
        else:
            act_d2 += d2
    logs = res.get("step_logs") or []

    def _stat(k):
        vals = [x[k] for x in logs if k in x]
        return {"mean": round(statistics.mean(vals), 5), "min": round(min(vals), 5), "max": round(max(vals), 5)} if vals else None

    c_eval = eval_critic(model.eval(), r113_data, r129_val)
    summ = {
        "tag": tag, "deck_pool": list(DECK_POOL_6), "deck_signature": pool_sig,
        "seed_range": [seed_base + 1, seed_base + len(all_trajs)], "ppo_seed": ppo_seed,
        "actor_lr": actor_lr, "critic_lr": critic_lr,
        "parent_sha256": parent_sha, "output_checkpoint": str(dest_ckpt),
        "output_sha256": out_sha, "audit_sha256": audit_sha,
        "episodes": len(all_trajs), "transitions": n_trans,
        "collect_sec": collect_sec, "audit_sec": audit_sec, "ppo_sec": ppo_sec,
        "rollout_buckets": {k: f"{bucket_w[k]}/{bucket_n[k]} ({bucket_w[k]/bucket_n[k]:.4f})" for k in sorted(bucket_n)},
        "rollout_by_deck": {k: f"{deck_w[k]}/{deck_n[k]} ({deck_w[k]/deck_n[k]:.4f})" for k in sorted(deck_n)},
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
    (round_dir / "ppo_summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
    (round_dir / "ppo_step_logs.json").write_text(json.dumps(logs, indent=2) + "\n", encoding="utf-8")
    print(f"[{tag}] 6-DECK PPO DONE in {ppo_sec}s: sha={out_sha[:16]}... updates={summ['updates_executed']} kl={summ['approx_kl']['mean']} (max={summ['approx_kl']['max']}) R113_EV={summ['post_ppo_critic_r113']['ev']}", flush=True)
    return dest_ckpt, out_sha, summ


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init-ckpt", type=str, required=True)
    p.add_argument("--actor-lr", type=float, default=1.0e-5)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--tag-prefix", type=str, default="S")
    p.add_argument("--run-name", type=str, default="ppo_6deck_v3")
    p.add_argument("--seed-offset", type=int, default=0)
    args = p.parse_args()

    run_dir = R152 / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    pool_sig = compute_6deck_signature()
    mirrors = load_stage1_mirrors()

    seed_bases = [198210000 + args.seed_offset + 10000 * i for i in range(args.rounds)]
    ppo_seeds = [152101 + (args.seed_offset % 1000) + i for i in range(args.rounds)]
    seed_sets = {
        "dev_holdout": set(range(193950001, 193950577)),
        "confirm_holdout": set(range(194400001, 194400577)),
        "r150_4deck_holdout": set(range(197400001, 197400513)),
        "r152_new2_bc": set(range(198110001, 198110289)),
        "r152_seen4_kl": set(range(198120001, 198120193)),
        "r152_6deck_holdout": set(range(198400001, 198400577)),
    }
    for i, sb in enumerate(seed_bases, start=1):
        seed_sets[f"round_{i}_6deck_rollout"] = set(range(sb + 1, sb + 1153))
    r139.verify_disjoint_seed_sets(seed_sets)

    parent_p = Path(args.init_ckpt)
    parent_s = sha(parent_p)
    r139.verify_init_gate_decision(parent_p, parent_s)
    r113_data = load_manifests(["r113/shared/data"])
    r129_val = load_r129_val()

    summaries = {}
    for k in range(1, args.rounds + 1):
        tag = f"{args.tag_prefix}{k}"
        dest_ckpt = run_dir / f"r152_v3_{tag}.pt"
        summ_p = run_dir / tag / "ppo_summary.json"
        if dest_ckpt.is_file() and summ_p.is_file():
            summ = json.loads(summ_p.read_text(encoding="utf-8"))
            actual_out_sha = sha(dest_ckpt)
            r139.validate_resume_round(
                summ,
                expected_parent_sha=parent_s,
                expected_output_sha=actual_out_sha,
                expected_actor_lr=args.actor_lr,
                expected_critic_lr=1.5e-5,
                expected_pool_sig=pool_sig,
                expected_seed_range=[seed_bases[k - 1] + 1, seed_bases[k - 1] + 1152],
                expected_ppo_seed=ppo_seeds[k - 1],
                expected_deck_pool=DECK_POOL_6,
            )
            parent_p, parent_s = dest_ckpt, actual_out_sha
            summaries[tag] = summ
            continue
        r139.check_round_dir_safe_to_start(run_dir / tag)
        parent_p, parent_s, summ = run_ppo_round_6deck(
            run_dir, tag, parent_p, parent_s, pool_sig, mirrors,
            seed_base=seed_bases[k - 1], ppo_seed=ppo_seeds[k - 1],
            actor_lr=args.actor_lr, critic_lr=1.5e-5,
            r113_data=r113_data, r129_val=r129_val,
        )
        summaries[tag] = summ

    (run_dir / "r152_6deck_ppo_summary.json").write_text(json.dumps({
        "run_name": args.run_name, "deck_pool": DECK_POOL_6,
        "deck_signature": pool_sig, "rounds": summaries,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
