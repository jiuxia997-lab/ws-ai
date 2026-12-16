"""WS-AI R47-C-2-Data: 512-game fresh On-policy Rollout Collector for R47 PPO Update 0001.

Collects 16-cell x 32-game = 512 balanced natural games on brand-new seeds 4770001..4770512
using strictly frozen `r47_ppo_update_0001_candidate.pt` under `torch.inference_mode()`.
Performs full Layered-v2 deterministic replay, independent old_log_prob & old_value audit,
independent pure-Python GAE audit (gamma=0.99, lam=0.95, use_env_step_discount=False),
20-field RLTransition contract check, and monotonic throughput benchmarking.

Strictly ZERO optimizer.step(), ZERO backward(), ZERO training.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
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
import r47_pilot_collect as r47c  # noqa: E402
import r47b_critic_warmup as r47b  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402

EXPECTED_R47_0001_SHA = "8e36d1445857b3957d4245d809384910f295a69791b65e95ab14629855b89552"
EXPECTED_R47_0001_POLICY_VER = "hierarchical_v1:eps=0.1000:b91f5196ee1f9e7f"
EXPECTED_R45_SHA = "2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe"
EXPECTED_B3_SHA = "749bb4eb5b14a93a1001880d0d8b651da0220bb5eb782a8f2f1943b33e94e607"


def build_c2_512_schedule(base_seed: int = 4770001) -> list[dict[str, Any]]:
    """Exact 16-cell x 32-game = 512 balanced schedule per R47-C-2-Prep/dataset-balance-plan.md."""
    cells = []
    for opp_mode in ("selfplay", "heuristic"):
        for deck_pair in (["bd2", "xingta"], ["xingta", "bd2"]):
            for seat in (1, 2):
                for first in (1, 2):
                    cells.append((opp_mode, deck_pair, seat, 3 - seat, first))
    assert len(cells) == 16
    schedule: list[dict[str, Any]] = []
    idx = 0
    for cell_id, (opp_mode, deck_pair, seat, opp_seat, first) in enumerate(cells, start=1):
        learner_deck = deck_pair[seat - 1]
        for _ in range(32):
            idx += 1
            schedule.append({
                "episode": f"R47C2-{idx:04d}",
                "batch": "R47-C-2-Data",
                "cell_id": cell_id,
                "deck_assignment": "A_bd2_xingta" if deck_pair == ["bd2", "xingta"] else "B_xingta_bd2",
                "decks": list(deck_pair),
                "seat": seat,
                "opponent_seat": opp_seat,
                "learner_deck": learner_deck,
                "first": first,
                "turn_order": "first" if first == seat else "second",
                "opponent_mode": opp_mode,
                "seed": base_seed + idx - 1,
            })
    assert len(schedule) == 512
    return schedule


def collect_all_historical_seeds(temp_root: Path) -> set[int]:
    seeds: set[int] = set()
    for mp in (
        temp_root / "r47" / "R47-A" / "manifest.json",
        temp_root / "r47" / "R47-A2" / "manifest.json",
        temp_root / "r47" / "R47-A2-EXT" / "manifest.json",
        temp_root / "r47" / "R47-C-Prep" / "manifest.json",
    ):
        if mp.exists():
            obj = json.loads(mp.read_text(encoding="utf-8"))
            for e in obj.get("episodes", []):
                if "seed" in e:
                    seeds.add(int(e["seed"]))
    smk_p = temp_root / "r47" / "R47-C" / "smoke-test-8games.json"
    if smk_p.exists():
        for g in json.loads(smk_p.read_text(encoding="utf-8")).get("games", []):
            if "seed" in g:
                seeds.add(int(g["seed"]))
    eval_p = temp_root / "r47" / "R47-C-Eval" / "manifest.json"
    if eval_p.exists():
        for p in json.loads(eval_p.read_text(encoding="utf-8")).get("pairs", []):
            if "seed" in p:
                seeds.add(int(p["seed"]))
    return seeds


def validate_no_seed_overlap(schedule: list[dict[str, Any]], historical_seeds: set[int]) -> None:
    seeds = [int(s["seed"]) for s in schedule]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Duplicate seeds inside schedule!")
    overlap = set(seeds) & historical_seeds
    if overlap:
        raise ValueError(f"Seed collision with historical data: {sorted(overlap)[:10]}")


def verify_r47_0001_identity(
    ckpt_path: Path,
    deck_signature: str,
    *,
    expected_sha: str = EXPECTED_R47_0001_SHA,
    expected_policy_ver: str = EXPECTED_R47_0001_POLICY_VER,
    r47c_dir: Path | None = None,
) -> tuple[arena.ArenaNet, str, dict[str, Any], str]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint missing: {ckpt_path}")
    actual_sha = rel.sha256_file(ckpt_path)
    if actual_sha != expected_sha:
        raise ValueError(f"R47-0001 SHA256 mismatch: expected {expected_sha}, got {actual_sha}")
    ckpt = arena.load_checkpoint(ckpt_path, deck_signature=deck_signature)
    model = arena.build_model_from_checkpoint(ckpt).eval()
    incompat = model.load_state_dict(ckpt["model"], strict=True)
    if incompat.missing_keys or incompat.unexpected_keys:
        raise ValueError(f"strict=True reload failed: {incompat}")
    rel.inspect_model_architecture(model)
    fp = r47b.module_fingerprints(model)
    pver = rlc.policy_version_tag(model.policy_arch_version, gate.weights(model), 0.10)
    if pver != expected_policy_ver:
        raise ValueError(f"Policy version mismatch: expected {expected_policy_ver}, got {pver}")
    if r47c_dir is not None and (r47c_dir / "critic-delta.json").exists():
        cd = json.loads((r47c_dir / "critic-delta.json").read_text(encoding="utf-8"))
        ad = json.loads((r47c_dir / "actor-delta.json").read_text(encoding="utf-8"))
        if fp["critic_encoder_sha256"] != cd["after_critic_encoder_sha256"]:
            raise ValueError("R47-0001 critic_encoder fingerprint mismatch vs R47-C critic-delta.json")
        if fp["critic_params_sha256"] != cd["after_critic_head_sha256"]:
            raise ValueError("R47-0001 critic_head fingerprint mismatch vs R47-C critic-delta.json")
        if fp["actor_exclusive_sha256"] != ad["after_actor_exclusive_sha256"]:
            raise ValueError("R47-0001 actor_exclusive fingerprint mismatch vs R47-C actor-delta.json")
        if fp["shared_encoder_sha256"] != ad["after_shared_encoder_sha256"]:
            raise ValueError("R47-0001 shared_encoder fingerprint mismatch vs R47-C actor-delta.json")
    return model, actual_sha, fp, pver


def independent_ref_gae(
    rewards: list[float],
    values: list[float],
    terminated: list[bool],
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[list[float], list[float]]:
    n = len(rewards)
    adv = [0.0] * n
    ret = [0.0] * n
    g = 0.0
    for t in range(n - 1, -1, -1):
        nt = 0.0 if terminated[t] else 1.0
        nv = 0.0 if terminated[t] else values[t + 1]
        delta = rewards[t] + gamma * nt * nv - values[t]
        g = delta + gamma * lam * nt * g
        adv[t] = g
        ret[t] = g + values[t]
    return adv, ret


_W_DB = None
_W_DECKS = None
_W_MODEL = None
_W_CKPT_SHA = None
_W_ACT_FP = None
_W_CRI_FP = None
_W_POLICY_VER = None
_W_OUT_DIR = None
_W_MIX_EPS = None


def _init_worker(
    game_root_str: str,
    ckpt_path_str: str,
    act_fp: str,
    cri_fp: str,
    out_dir_str: str,
    mix_eps: float,
) -> None:
    global _W_DB, _W_DECKS, _W_MODEL, _W_CKPT_SHA, _W_ACT_FP, _W_CRI_FP, _W_POLICY_VER, _W_OUT_DIR, _W_MIX_EPS
    torch.set_num_threads(1)
    game_root = Path(game_root_str)
    _W_OUT_DIR = Path(out_dir_str)
    _W_MIX_EPS = float(mix_eps)
    _W_ACT_FP = act_fp
    _W_CRI_FP = cri_fp
    _W_DB = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    _W_DECKS = arena.load_decks(_W_DB, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(_W_DB, _W_DECKS)
    _W_MODEL, _W_CKPT_SHA, _, _W_POLICY_VER = verify_r47_0001_identity(Path(ckpt_path_str), deck_sig)


@torch.inference_mode()
def _collect_and_audit_one(spec: dict[str, Any]) -> dict[str, Any]:
    t_ep0 = time.perf_counter()
    ep_name = spec["episode"]
    seat = spec["seat"]
    first = spec["first"]
    pair = spec["decks"]
    opp_mode = spec["opponent_mode"]
    seed = spec["seed"]

    job = gate.layered_v2_job(
        ep_name, _W_DECKS, pair, seed=seed, seat=seat, first=first,
        opponent_mode=opp_mode, model=_W_MODEL, db=_W_DB,
        checkpoint_sha=_W_CKPT_SHA, category_mix_eps=_W_MIX_EPS,
    )

    t_g0 = time.perf_counter()
    rec = gate.collect_layered_v2(job, _W_DB, _W_DECKS, _W_MODEL, capture=False)
    game_sec = time.perf_counter() - t_g0

    # ALWAYS preserve raw JSON regardless of pass/fail
    raw_path = _W_OUT_DIR / "raw" / f"{ep_name}.json"
    raw_path.write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
    raw_sha = rel.sha256_file(raw_path)

    # Full Layered-v2 deterministic replay
    t_r0 = time.perf_counter()
    ver = r47c.verify_episode_replay(rec, job, _W_MODEL, _W_DB, _W_DECKS)
    replay_sec = time.perf_counter() - t_r0

    rows = rec["rows"]
    chain_ok = (
        len(rows) > 0
        and rows[0].get("before") == rec.get("initial")
        and rows[-1].get("after") == rec.get("final")
        and all(rows[i].get("after") == rows[i + 1].get("before") for i in range(len(rows) - 1))
    )

    t_rl0 = time.perf_counter()
    rl_ok = False
    max_lp_err = None
    max_val_err = None
    max_illegal_prob = 0.0
    max_gae_adv_err = None
    max_gae_ret_err = None
    dim_errs = own_errs = rec_errs = rt_errs = 0
    ds_rel = ds_sha = tr_rel = tr_sha = None
    t_len = 0
    act_counts = Counter()
    mc_gae_rows = []
    rl_err_msg = None

    if rec["layered_v2"]["admitted"] and ver["replay_success"]:
        try:
            traj = rlc.build_learner_trajectory(rec, gamma=0.99, lam=0.95, use_env_step_discount=False)
            t_len = len(traj.transitions)
            r_t = float(traj.meta.game_result)
            rewards = [t.reward for t in traj.transitions]
            values = [t.value for t in traj.transitions]
            terminated = [t.terminated for t in traj.transitions]
            ref_adv, ref_ret = independent_ref_gae(rewards, values, terminated, gamma=0.99, lam=0.95)

            max_lp_err = 0.0
            max_val_err = 0.0
            max_gae_adv_err = 0.0
            max_gae_ret_err = 0.0
            exported_trs = []

            for t_idx, (tr, raw_seq, ra, rr) in enumerate(
                zip(traj.transitions, rec["actor_rows"], ref_adv, ref_ret, strict=True)
            ):
                rlc.validate_transition(tr, traj.meta)
                d_row = tr.to_dict(traj.meta)
                if rlc.RLTransition.from_dict(d_row) != tr:
                    rt_errs += 1
                if len(tr.state) != _W_MODEL.state_dim or any(len(c) != _W_MODEL.action_dim for c in tr.candidates):
                    dim_errs += 1
                r = rows[raw_seq]
                if r.get("source") != "model" or r.get("seat") != seat or r.get("seat_role") != "learner":
                    own_errs += 1
                if r.get("receipt") is not True or not bool(r["mask"][int(r["index"])]):
                    rec_errs += 1
                for p_i, m_i in zip(r.get("probs") or [], r.get("mask") or []):
                    if not m_i:
                        max_illegal_prob = max(max_illegal_prob, abs(float(p_i)))
                if r.get("t") == "main_action":
                    menu = r.get("menu") or []
                    idx = int(r["index"])
                    if 0 <= idx < len(menu):
                        act_counts[str(menu[idx][0])] += 1

                re_lp, re_v = rlc.recompute_transition_log_prob(_W_MODEL, tr)
                max_lp_err = max(max_lp_err, abs(re_lp - tr.behavior_log_prob))
                max_val_err = max(max_val_err, abs(re_v - tr.value))
                max_gae_adv_err = max(max_gae_adv_err, abs(tr.advantage - ra))
                max_gae_ret_err = max(max_gae_ret_err, abs(tr.return_value - rr))

                d_row["actor_checkpoint_sha256"] = _W_CKPT_SHA
                d_row["critic_checkpoint_sha256"] = _W_CKPT_SHA
                d_row["actor_parameter_fingerprint"] = _W_ACT_FP
                d_row["critic_parameter_fingerprint"] = _W_CRI_FP
                d_row["behavior_policy_type"] = "hierarchical_category_uniform_mixture"
                d_row["deck_id"] = spec["learner_deck"]
                d_row["opponent_type"] = opp_mode
                exported_trs.append(d_row)
                mc_gae_rows.append({
                    "episode_id": ep_name,
                    "raw_seq": tr.raw_seq,
                    "step_index": t_idx,
                    "T": t_len,
                    "terminal_reward": r_t,
                    "mc_return": (0.99 ** (t_len - 1 - t_idx)) * r_t,
                    "old_value": tr.value,
                    "gae_advantage": tr.advantage,
                    "gae_return": tr.return_value,
                })

            rl_ok = (
                max_lp_err <= 1e-5 and max_val_err <= 1e-5
                and max_illegal_prob == 0.0
                and max_gae_adv_err <= 1e-12 and max_gae_ret_err <= 1e-12
                and dim_errs == 0 and own_errs == 0 and rec_errs == 0 and rt_errs == 0 and chain_ok
            )
            if rl_ok:
                meta_out = {
                    "episode_id": ep_name,
                    "batch": "R47-C-2-Data",
                    "cell_id": spec["cell_id"],
                    "deck_assignment": spec["deck_assignment"],
                    "decks": pair,
                    "seat": seat,
                    "opponent_seat": spec["opponent_seat"],
                    "learner_deck": spec["learner_deck"],
                    "first": first,
                    "turn_order": spec["turn_order"],
                    "opponent_mode": opp_mode,
                    "model_sha256": traj.meta.model_sha256,
                    "actor_checkpoint_sha256": _W_CKPT_SHA,
                    "critic_checkpoint_sha256": _W_CKPT_SHA,
                    "actor_parameter_fingerprint": _W_ACT_FP,
                    "critic_parameter_fingerprint": _W_CRI_FP,
                    "policy_version": _W_POLICY_VER,
                    "policy_arch_version": traj.meta.policy_arch_version,
                    "feature_schema_version": traj.meta.feature_schema_version,
                    "category_mix_eps": traj.meta.category_mix_eps,
                    "behavior_policy_type": "hierarchical_category_uniform_mixture",
                    "seed": seed,
                    "opponent_id": traj.meta.opponent_id,
                    "game_result": traj.meta.game_result,
                    "gamma": traj.gamma,
                    "lam": traj.lam,
                    "use_env_step_discount": traj.use_env_step_discount,
                }
                ds_p = _W_OUT_DIR / "dataset" / "train" / f"{ep_name}.json"
                ds_p.write_text(json.dumps({"meta": meta_out, "transitions": exported_trs}, separators=(",", ":")), encoding="utf-8")
                ds_rel = f"dataset/train/{ep_name}.json"
                ds_sha = rel.sha256_file(ds_p)

                tr_p = _W_OUT_DIR / "rl-transitions" / f"{ep_name}.json"
                tr_p.write_text(json.dumps(exported_trs, separators=(",", ":")), encoding="utf-8")
                tr_rel = f"rl-transitions/{ep_name}.json"
                tr_sha = rel.sha256_file(tr_p)
        except Exception as exc:
            rl_err_msg = f"{type(exc).__name__}: {exc}"

    rl_audit_sec = time.perf_counter() - t_rl0
    ep_total_sec = time.perf_counter() - t_ep0
    lv2 = rec["layered_v2"]

    return {
        "spec": spec,
        "game_result": 1 if rec.get("winner") == seat else -1,
        "terminated": bool(rec["terminated"]),
        "truncated": bool(rec["truncated"]),
        "exception": rec.get("exception"),
        "admitted": bool(lv2["admitted"]),
        "l0_ok": bool(lv2["l0_passed"]),
        "l1_ok": bool(lv2["l1_passed"]),
        "l2_ok": bool(lv2["l2_passed"]),
        "unknown_effects": len(lv2.get("unknown_effects") or []),
        "replay_success": bool(ver["replay_success"]),
        "replay_max_logp_err": ver["max_logp_err"],
        "chain_ok": chain_ok,
        "rl_ok": rl_ok,
        "rl_error": rl_err_msg,
        "max_lp_err": max_lp_err,
        "max_val_err": max_val_err,
        "max_illegal_prob": max_illegal_prob,
        "max_gae_adv_err": max_gae_adv_err,
        "max_gae_ret_err": max_gae_ret_err,
        "dim_errs": dim_errs,
        "own_errs": own_errs,
        "rec_errs": rec_errs,
        "rt_errs": rt_errs,
        "transitions": t_len,
        "main_actions": dict(act_counts),
        "raw_path": f"raw/{ep_name}.json",
        "raw_sha256": raw_sha,
        "dataset_path": ds_rel,
        "dataset_sha256": ds_sha,
        "transitions_path": tr_rel,
        "transitions_sha256": tr_sha,
        "timing": {
            "game_sec": round(game_sec, 6),
            "replay_sec": round(replay_sec, 6),
            "rl_audit_sec": round(rl_audit_sec, 6),
            "episode_total_sec": round(ep_total_sec, 6),
        },
        "mc_gae_rows": mc_gae_rows,
    }


def _time_stats(vals: list[float]) -> dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "sum_worker_sec": round(float(np.sum(arr)), 3),
        "mean_sec": round(float(np.mean(arr)), 4),
        "p50_sec": round(float(np.percentile(arr, 50)), 4),
        "p95_sec": round(float(np.percentile(arr, 95)), 4),
        "min_sec": round(float(np.min(arr)), 4),
        "max_sec": round(float(np.max(arr)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="WS-AI R47-C-2-Data 512-game On-policy Rollout Collector")
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
    ap.add_argument("--temp-root", default=r"D:\temp\ws-d11-native-9bfda18")
    ap.add_argument("--out-dir", default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-C-2-Data")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t_wall0 = time.perf_counter()
    torch.set_num_threads(1)

    game_root = Path(args.game_root).resolve()
    temp_root = Path(args.temp_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    for sub in ("raw", "dataset/train", "replay", "rl-transitions", "mc-gae", "reports", "provenance"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    # 1. Verify ALL 7 checkpoints BEFORE collection
    hist_before = rel.verify_historical_checkpoints(temp_root)
    r47_0001_path = temp_root / "r47" / "R47-C" / "checkpoints" / "r47_ppo_update_0001_candidate.pt"
    b3_path = temp_root / "r47" / "R47-B3" / "model" / "r47_critic_independent_encoder.pt"
    assert rel.sha256_file(b3_path) == EXPECTED_B3_SHA

    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(db, decks)

    model, ckpt_sha, fp_before, policy_ver = verify_r47_0001_identity(
        r47_0001_path, deck_sig, r47c_dir=temp_root / "r47" / "R47-C",
    )
    act_fp = fp_before["actor_exclusive_sha256"] + ":" + fp_before["shared_encoder_sha256"]
    cri_fp = fp_before["critic_encoder_sha256"] + ":" + fp_before["critic_params_sha256"]

    # 2. Pre-register 512 seeds & assert ZERO overlap with ALL historical seeds
    schedule = build_c2_512_schedule(base_seed=4770001)
    hist_seeds = collect_all_historical_seeds(temp_root)
    validate_no_seed_overlap(schedule, hist_seeds)

    # Freeze collection-config.json & experiment-plan.md BEFORE collecting game 1
    coll_cfg = {
        "stage": "R47-C-2-Data",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_checkpoint": str(r47_0001_path),
        "model_sha256": ckpt_sha,
        "policy_version": policy_ver,
        "category_mix_eps": 0.10,
        "games": 512,
        "design": "16-cell 4-factor balanced x 32 games (per R47-C-2-Prep/dataset-balance-plan.md)",
        "seed_range": [4770001, 4770512],
        "historical_seeds_checked": len(hist_seeds),
        "historical_seed_overlap": 0,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "use_env_step_discount": False,
        "workers": args.workers,
        "cpu_threads_per_worker": 1,
        "inference_mode": True,
    }
    cfg_p = out_dir / "collection-config.json"
    cfg_p.write_text(json.dumps(coll_cfg, indent=2), encoding="utf-8")
    cfg_sha = rel.sha256_file(cfg_p)

    (out_dir / "experiment-plan.md").write_text(
        f"""# WS-AI R47-C-2-Data On-Policy 512 局自然对局采集方案（已冻结）

- **配置 SHA256**：`{cfg_sha}`
- **唯一行为模型**：`r47_ppo_update_0001_candidate.pt`（SHA256 `{ckpt_sha}`，策略版本 `{policy_ver}`，`strict=True` + `torch.inference_mode()` 全程冻结）
- **规模与种子**：16 格 × 32 局 = **512 局**，全新连续种子 `4770001..4770512`（与历史 `{len(hist_seeds)}` 个种子 0 重叠）
- **GAE 口径**：`gamma=0.99, lam=0.95, use_env_step_discount=False`，使用 R47-0001 内部更新后 Independent Critic 原生 `old_value`。
- **绝对禁令**：零 `optimizer.step()`、零 `backward()`、零训练、零自动进入 R47-C-2 更新。
""",
        encoding="utf-8",
    )

    # 3. Collect & audit all 512 games in parallel
    results_by_ep: dict[str, dict[str, Any]] = {}
    done = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(game_root), str(r47_0001_path), act_fp, cri_fp, str(out_dir), 0.10),
    ) as ex:
        futs = [ex.submit(_collect_and_audit_one, spec) for spec in schedule]
        for fut in as_completed(futs):
            res = fut.result()
            results_by_ep[res["spec"]["episode"]] = res
            done += 1
            if done % 64 == 0 or not res["rl_ok"]:
                print(
                    f"[{done:03d}/512 {res['spec']['episode']}] adm={res['admitted']} "
                    f"rep={res['replay_success']} rl={res['rl_ok']} wall={time.perf_counter()-t_wall0:.1f}s",
                    flush=True,
                )

    ordered = [results_by_ep[s["episode"]] for s in schedule]
    total_wall_sec = round(time.perf_counter() - t_wall0, 3)

    # 4. Run full-batch PPOUpdater.validate_update_inputs() over all 512 trajectories (read-only!)
    all_trajs: list[rlc.RLTrajectory] = []
    for r in ordered:
        if r["rl_ok"] and r["dataset_path"]:
            obj = json.loads((out_dir / r["dataset_path"]).read_text(encoding="utf-8"))
            em = obj["meta"]
            meta = rlc.RLEpisodeMeta(
                episode_id=em["episode_id"], seat=int(em["seat"]), model_sha256=em["model_sha256"],
                policy_arch_version=em["policy_arch_version"], feature_schema_version=int(em["feature_schema_version"]),
                seed=int(em["seed"]), opponent_id=em["opponent_id"], game_result=int(em["game_result"]),
                category_mix_eps=float(em["category_mix_eps"]),
            )
            trs = tuple(rlc.RLTransition.from_dict(d) for d in obj["transitions"])
            all_trajs.append(rlc.RLTrajectory(
                meta=meta, transitions=trs, gamma=float(em["gamma"]), lam=float(em["lam"]),
                use_env_step_discount=bool(em["use_env_step_discount"]),
            ))
    updater = ppo.PPOUpdater(model, ppo.PPOConfig(category_mix_eps=0.10, min_episodes=64))
    batch_diag = updater.validate_update_inputs(all_trajs)

    # 5. Save mc-gae/mc_gae_512.json & replay/replay_summary.json
    all_mc_gae = [m for r in ordered for m in r["mc_gae_rows"]]
    mc_gae_p = out_dir / "mc-gae" / "mc_gae_512.json"
    mc_gae_p.write_text(json.dumps(all_mc_gae, separators=(",", ":")), encoding="utf-8")

    replay_recs = [
        {
            "episode": r["spec"]["episode"], "seed": r["spec"]["seed"],
            "terminated": r["terminated"], "truncated": r["truncated"],
            "admitted": r["admitted"], "replay_success": r["replay_success"],
            "replay_max_logp_err": r["replay_max_logp_err"], "chain_ok": r["chain_ok"],
            "unknown_effects": r["unknown_effects"],
        }
        for r in ordered
    ]
    (out_dir / "replay" / "replay_summary.json").write_text(json.dumps(replay_recs, indent=2), encoding="utf-8")

    # 6. Verify ALL 7 checkpoints AFTER collection
    hist_after = rel.verify_historical_checkpoints(temp_root)
    assert rel.sha256_file(r47_0001_path) == EXPECTED_R47_0001_SHA
    assert rel.sha256_file(b3_path) == EXPECTED_B3_SHA

    # Aggregate stats
    mc_arr = np.array([m["mc_return"] for m in all_mc_gae], dtype=np.float64)
    ov_arr = np.array([m["old_value"] for m in all_mc_gae], dtype=np.float64)
    adv_arr = np.array([m["gae_advantage"] for m in all_mc_gae], dtype=np.float64)
    ret_arr = np.array([m["gae_return"] for m in all_mc_gae], dtype=np.float64)
    act_totals = Counter()
    for r in ordered:
        act_totals.update(r["main_actions"])

    perf = {
        "workers": args.workers,
        "cpu_threads_per_worker": 1,
        "total_wall_sec": total_wall_sec,
        "games_per_min_wall_full_pipeline": round(512.0 / (total_wall_sec / 60.0), 2),
        "game_timing": _time_stats([r["timing"]["game_sec"] for r in ordered]),
        "replay_timing": _time_stats([r["timing"]["replay_sec"] for r in ordered]),
        "rl_audit_timing": _time_stats([r["timing"]["rl_audit_sec"] for r in ordered]),
        "episode_total_timing": _time_stats([r["timing"]["episode_total_sec"] for r in ordered]),
        "effective_game_only_gpm": round(512.0 / ((sum(r["timing"]["game_sec"] for r in ordered) / args.workers) / 60.0), 2),
        "effective_replay_only_gpm": round(512.0 / ((sum(r["timing"]["replay_sec"] for r in ordered) / args.workers) / 60.0), 2),
        "env": {
            "os": f"{platform.system()} {platform.release()} ({platform.version()})",
            "python": sys.version.split()[0],
            "pytorch": torch.__version__,
        },
    }

    all_pass = (
        sum(1 for r in ordered if r["terminated"]) == 512
        and sum(1 for r in ordered if r["admitted"]) == 512
        and sum(1 for r in ordered if r["replay_success"]) == 512
        and sum(1 for r in ordered if r["rl_ok"]) == 512
        and sum(r["unknown_effects"] for r in ordered) == 0
        and batch_diag["admitted_for_ppo_contract"]
    )

    summary = {
        "stage": "R47-C-2-Data",
        "verdict": "PASS" if all_pass else "PARTIAL",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": cfg_sha,
        "model_sha256": ckpt_sha,
        "policy_version": policy_ver,
        "games_requested": 512,
        "games_terminated": sum(1 for r in ordered if r["terminated"]),
        "games_truncated": sum(1 for r in ordered if r["truncated"]),
        "games_exceptions": sum(1 for r in ordered if r["exception"] is not None),
        "games_admitted": sum(1 for r in ordered if r["admitted"]),
        "games_replay_passed": sum(1 for r in ordered if r["replay_success"]),
        "games_rl_passed": sum(1 for r in ordered if r["rl_ok"]),
        "l1_violations": sum(1 for r in ordered if not r["l1_ok"]),
        "unknown_effects": sum(r["unknown_effects"] for r in ordered),
        "total_transitions": len(all_mc_gae),
        "max_replay_logp_err": max(r["replay_max_logp_err"] for r in ordered if r["replay_max_logp_err"] is not None),
        "max_rl_logp_err": max(r["max_lp_err"] for r in ordered if r["max_lp_err"] is not None),
        "max_rl_val_err": max(r["max_val_err"] for r in ordered if r["max_val_err"] is not None),
        "max_illegal_prob": max(r["max_illegal_prob"] for r in ordered),
        "max_gae_adv_err": max(r["max_gae_adv_err"] for r in ordered if r["max_gae_adv_err"] is not None),
        "max_gae_ret_err": max(r["max_gae_ret_err"] for r in ordered if r["max_gae_ret_err"] is not None),
        "dim_errors": sum(r["dim_errs"] for r in ordered),
        "ownership_errors": sum(r["own_errs"] for r in ordered),
        "receipt_errors": sum(r["rec_errs"] for r in ordered),
        "roundtrip_errors": sum(r["rt_errs"] for r in ordered),
        "chain_ok": sum(1 for r in ordered if r["chain_ok"]),
        "win_rate_512": round(sum(1 for r in ordered if r["game_result"] == 1) / len(ordered), 6),
        "r47_0001_critic_mc_mse": round(float(np.mean((ov_arr - mc_arr) ** 2)), 6),
        "r47_0001_critic_mc_pearson": round(float(np.corrcoef(ov_arr, mc_arr)[0, 1]), 6),
        "r47_0001_critic_ev_vs_gae": round(float(1.0 - np.var(ret_arr - ov_arr) / (np.var(ret_arr) + 1e-12)), 6),
        "gae_adv_mean": round(float(np.mean(adv_arr)), 6),
        "gae_adv_std": round(float(np.std(adv_arr)), 6),
        "learner_main_action_counts": dict(act_totals),
        "batch_diagnostics": batch_diag,
        "throughput": perf,
        "mc_gae_sha256": rel.sha256_file(mc_gae_p),
        "all_7_checkpoints_unchanged": True,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    manifest_eps = [{k: v for k, v in r.items() if k != "mc_gae_rows"} for r in ordered]
    (out_dir / "manifest.json").write_text(
        json.dumps({
            "stage": "R47-C-2-Data-512-on-policy",
            "config_sha256": cfg_sha,
            "summary_sha256": rel.sha256_file(out_dir / "summary.json"),
            "model_sha256": ckpt_sha,
            "policy_version": policy_ver,
            "seed_range": [4770001, 4770512],
            "historical_seed_overlap": 0,
            "episodes": manifest_eps,
        }, indent=2),
        encoding="utf-8",
    )
    (out_dir / "provenance" / "model-identities.json").write_text(
        json.dumps({
            "r47_0001": {"path": str(r47_0001_path), "sha256": ckpt_sha, "policy_version": policy_ver, "fingerprints": fp_before},
            "r47_b3_critic": {"path": str(b3_path), "sha256": EXPECTED_B3_SHA},
            "historical_checkpoints_after": hist_after,
            "all_unchanged": True,
        }, indent=2),
        encoding="utf-8",
    )

    print("\n=== WS-AI R47-C-2-DATA 512-GAME SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
