"""WS-AI R150 Stage 2: 4-Deck (tuizi + xingta + airen_v2 + hyj) 4x4 Balanced Controlled PPO.

- 1,024 episodes/round = 16 ordered 4x4 matchups x 64 balanced games (64 cells x 16 eps).
- Strong opponent pool: selfplay (256) + frozen P1 (256) + frozen B3 (128) + frozen A2 (128) + heuristic (256).
- 32 shards/round, independent subprocess CLI audit (tools/r134_independent_audit.py),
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
R150 = BASE / "r150"
P1_PATH = R150 / "stage1_hyj_anchor" / "r150_opp_P1_101.pt"
P1_SHA = "1bd3985cc138cdf92cb1015c866bebc6ea1c7538e6fcf425ba5c65f39b07d7d7"
B3_PATH = R150 / "stage1_hyj_anchor" / "r150_opp_B3_101.pt"
B3_SHA = "515a34b31776314d0d2309cffb5ce5fc0c5a10acf6652c0498d2b55bf288518d"
A2_PATH = R150 / "stage1_hyj_anchor" / "r150_opp_A2_101.pt"
A2_SHA = "be69f9fbf6558cc198e7391501b8cbb9021237f7c0b51ab576a2ea9eedcf9e90"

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
from r150_hyj_bc_kl_anchor import DECK_POOL_4, compute_4deck_signature  # noqa: E402

_DB = None
_DECKS = None
_MODEL = None
_CSHA = None
_OPP_MODELS = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_1024_specs_4deck(tag: str, seed_base: int) -> tuple[list, dict[str, Path]]:
    """1,024 episodes = 16 ordered 4x4 matchups x 64 balanced games (64 cells x 16 eps)."""
    deck_pairs = [[d1, d2] for d1 in DECK_POOL_4 for d2 in DECK_POOL_4]
    assert len(deck_pairs) == 16
    # 64 cells = 16 ordered pairs x 2 seats x 2 first-players. Every bucket is a multiple of 64.
    opp_buckets = [
        ("selfplay", "selfplay", None, 256),
        ("history_train", "P1", P1_SHA, 256),
        ("history_train", "B3", B3_SHA, 128),
        ("history_train", "A2", A2_SHA, 128),
        ("heuristic", "heuristic", None, 256),
    ]
    opp_map = {P1_SHA: P1_PATH, B3_SHA: B3_PATH, A2_SHA: A2_PATH}
    specs = []
    idx = 0
    for opp_mode, opp_tag, opp_sha, count in opp_buckets:
        assert count % 64 == 0
        reps = count // 64
        for pair in deck_pairs:
            for seat in (1, 2):
                for first in (1, 2):
                    for _ in range(reps):
                        idx += 1
                        specs.append((tag, idx, seed_base + idx, seat, first, pair, opp_mode, opp_tag, opp_sha))
    assert len(specs) == 1024
    return specs, opp_map


def _init_worker(ckpt_path_str: str, expected_sha: str, opp_items: list[tuple[str, str]]):
    global _DB, _DECKS, _MODEL, _CSHA, _OPP_MODELS
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL_4)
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
    ep_id = f"R150-{tag}-{idx:04d}"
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


def run_ppo_round_4deck(
    run_dir: Path, tag: str, parent_path: Path, parent_sha: str, pool_sig: str,
    *, seed_base: int, ppo_seed: int, actor_lr: float, critic_lr: float,
    r113_data, r129_val,
):
    round_dir = run_dir / tag
    shards_dir = round_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=False)
    specs, opp_map = build_1024_specs_4deck(tag, seed_base)
    opp_items = [(k, str(v)) for k, v in opp_map.items()]

    t0 = time.perf_counter()
    print(f"[{tag}] Collecting 1,024 4x4 games (actor_lr={actor_lr}, seeds {seed_base+1}..{seed_base+1024}) from {parent_path.name}...", flush=True)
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
            if k % 256 == 0:
                print(f"  [{tag}] {k}/1024 collected ({sum(len(t.transitions) for t in all_trajs)} trans, {time.perf_counter()-t0:.1f}s)", flush=True)
    assert not shard_recs and shard_idx == 32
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
        "deck_pool": list(DECK_POOL_4),
        "deck_signature": pool_sig,
        "seed_range": [seed_base + 1, seed_base + len(all_trajs)],
        "total_episodes": len(all_trajs),
        "total_transitions": n_trans,
        "model_choose": True,
        "model_yesno": True,
        "placement_mode": 1,
    }, indent=2).encode("utf-8"))

    # Independent subprocess CLI audit on all 32 shards
    t_aud = time.perf_counter()
    audit_path = round_dir / "audit_manifest.json"
    cmd = [
        sys.executable, str(REPO / "tools" / "r134_independent_audit.py"),
        "--manifest", str(rollout_manifest),
        "--trajectories", str(shards_dir),
        "--checkpoint", str(parent_path),
        "--policy-version", pver,
        "--output", str(audit_path),
        "--decks", *DECK_POOL_4,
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
    upd = ppo.PPOUpdater(model, cfg)
    pre_updates = upd.total_updates_executed
    dest_ckpt = run_dir / f"r150_v3_{tag}.pt"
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
            deck_pool=list(DECK_POOL_4),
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
        "tag": tag, "deck_pool": list(DECK_POOL_4), "deck_signature": pool_sig,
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
    print(f"[{tag}] 4-DECK PPO DONE in {ppo_sec}s: sha={out_sha[:16]}... updates={summ['updates_executed']} kl={summ['approx_kl']['mean']} (max={summ['approx_kl']['max']}) R113_EV={summ['post_ppo_critic_r113']['ev']}", flush=True)
    return dest_ckpt, out_sha, summ


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init-ckpt", type=str, required=True)
    p.add_argument("--actor-lr", type=float, default=1.0e-5)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--tag-prefix", type=str, default="H")
    p.add_argument("--run-name", type=str, default="ppo_4deck_v3")
    p.add_argument("--seed-offset", type=int, default=0)
    args = p.parse_args()

    out_base = R150
    run_dir = out_base / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    pool_sig = compute_4deck_signature()

    seed_bases = [197310000 + args.seed_offset + 10000 * i for i in range(args.rounds)]
    ppo_seeds = [150101 + (args.seed_offset % 1000) + i for i in range(args.rounds)]
    seed_sets = {
        "dev_holdout": set(range(193950001, 193950577)),
        "confirm_holdout": set(range(194400001, 194400577)),
        "r150_hyj_bc": set(range(197210001, 197210257)),
        "r150_seen3_kl": set(range(197220001, 197220145)),
        "r150_4deck_holdout": set(range(197400001, 197400513)),
    }
    for i, sb in enumerate(seed_bases, start=1):
        seed_sets[f"round_{i}_4deck_rollout"] = set(range(sb + 1, sb + 1025))
    r139.verify_disjoint_seed_sets(seed_sets)

    parent_p = Path(args.init_ckpt)
    parent_s = sha(parent_p)
    r139.verify_init_gate_decision(parent_p, parent_s)
    r113_data = load_manifests(["r113/shared/data"])
    r129_val = load_r129_val()

    summaries = {}
    for k in range(1, args.rounds + 1):
        tag = f"{args.tag_prefix}{k}"
        dest_ckpt = run_dir / f"r150_v3_{tag}.pt"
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
                expected_seed_range=[seed_bases[k - 1] + 1, seed_bases[k - 1] + 1024],
                expected_ppo_seed=ppo_seeds[k - 1],
                expected_deck_pool=DECK_POOL_4,
            )
            parent_p, parent_s = dest_ckpt, actual_out_sha
            summaries[tag] = summ
            continue
        r139.check_round_dir_safe_to_start(run_dir / tag)
        parent_p, parent_s, summ = run_ppo_round_4deck(
            run_dir, tag, parent_p, parent_s, pool_sig,
            seed_base=seed_bases[k - 1], ppo_seed=ppo_seeds[k - 1],
            actor_lr=args.actor_lr, critic_lr=1.5e-5,
            r113_data=r113_data, r129_val=r129_val,
        )
        summaries[tag] = summ

    (run_dir / "r150_4deck_ppo_summary.json").write_text(json.dumps({
        "run_name": args.run_name, "deck_pool": DECK_POOL_4,
        "deck_signature": pool_sig, "rounds": summaries,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
