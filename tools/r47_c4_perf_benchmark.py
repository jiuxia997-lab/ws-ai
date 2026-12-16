"""WS-AI R47-C-4-Performance: Reproducible Multi-Process Scaling Benchmark Harness.

Benchmarks 4/8/12/16 workers (3 repeats each) on dedicated isolated performance seeds
(4900001..4900128, 16-cell balanced), strictly disjoint from all historical and R47-C-4
reserved seeds. Zero training, zero backward(), zero optimizer.step(), eps=0.0.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
import psutil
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
import r47_pilot_collect as r47c  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402


def build_perf_schedule(n_per_cell: int = 8, base_seed: int = 4900001) -> list[dict[str, Any]]:
    cells = []
    for opp_mode in ("selfplay", "heuristic"):
        for deck_pair in (["bd2", "xingta"], ["xingta", "bd2"]):
            for seat in (1, 2):
                for first in (1, 2):
                    cells.append((opp_mode, deck_pair, seat, 3 - seat, first))
    sched = []
    idx = 0
    for cid, (opp_mode, deck_pair, seat, opp_seat, first) in enumerate(cells, start=1):
        for _ in range(n_per_cell):
            idx += 1
            sched.append({
                "episode": f"PERF-{idx:04d}",
                "cell_id": cid,
                "decks": list(deck_pair),
                "seat": seat,
                "opponent_seat": opp_seat,
                "learner_deck": deck_pair[seat - 1],
                "first": first,
                "opponent_mode": opp_mode,
                "seed": base_seed + idx - 1,
            })
    return sched


_W_DB = None
_W_DECKS = None
_W_MODEL = None
_W_CKPT_SHA = None
_W_POLICY_VER = None
_W_OUT_DIR = None


def _init_worker(game_root_str: str, ckpt_path_str: str, out_dir_str: str) -> None:
    global _W_DB, _W_DECKS, _W_MODEL, _W_CKPT_SHA, _W_POLICY_VER, _W_OUT_DIR
    torch.set_num_threads(1)
    game_root = Path(game_root_str)
    ckpt_path = Path(ckpt_path_str)
    _W_OUT_DIR = Path(out_dir_str)
    _W_DB = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    _W_DECKS = arena.load_decks(_W_DB, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(_W_DB, _W_DECKS)
    _W_CKPT_SHA = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    _W_MODEL, _ = c2e.strict_load_model(ckpt_path, deck_sig)
    _W_MODEL.eval()
    _W_POLICY_VER = rlc.policy_version_tag(_W_MODEL.policy_arch_version, gate.weights(_W_MODEL), 0.0)


def _ping(_x: int) -> int:
    return os.getpid()


@torch.inference_mode()
def _run_episode(spec: dict[str, Any]) -> dict[str, Any]:
    ep_id = spec["episode"]
    seat = int(spec["seat"])
    job = gate.layered_v2_job(
        ep_id, _W_DECKS, spec["decks"],
        seed=int(spec["seed"]), seat=seat, first=int(spec["first"]),
        opponent_mode=spec["opponent_mode"], model=_W_MODEL, db=_W_DB,
        checkpoint_sha=_W_CKPT_SHA, category_mix_eps=0.0,
    )
    rec = gate.collect_layered_v2(job, _W_DB, _W_DECKS, _W_MODEL, capture=False)
    raw_bytes = json.dumps(rec, separators=(",", ":")).encode("utf-8")
    raw_path = _W_OUT_DIR / "raw" / f"{ep_id}.json"
    raw_path.write_bytes(raw_bytes)
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()

    ver = r47c.verify_episode_replay(rec, job, _W_MODEL, _W_DB, _W_DECKS)
    traj = rlc.build_learner_trajectory(rec, gamma=0.99, lam=0.95, use_env_step_discount=False)
    n_tr = len(traj.transitions)

    tr_dicts = []
    rewards, values, dones = [], [], []
    max_lp_err = 0.0
    max_val_err = 0.0
    for tr in traj.transitions:
        rlc.validate_transition(tr, traj.meta)
        d_row = tr.to_dict(traj.meta)
        assert rlc.RLTransition.from_dict(d_row) == tr
        tr_dicts.append(d_row)
        re_lp, re_v = rlc.recompute_transition_log_prob(_W_MODEL, tr)
        max_lp_err = max(max_lp_err, abs(re_lp - tr.behavior_log_prob))
        max_val_err = max(max_val_err, abs(re_v - tr.value))
        rewards.append(float(tr.reward))
        values.append(float(tr.value))
        dones.append(bool(tr.terminated))

    ref_adv, ref_ret = c2c.independent_ref_gae(rewards, values, dones, gamma=0.99, lam=0.95)
    max_gae_err = max(
        max(abs(traj.transitions[i].advantage - ref_adv[i]), abs(traj.transitions[i].return_value - ref_ret[i]))
        for i in range(n_tr)
    )

    ds_obj = {"meta": {"episode_id": ep_id, "policy_version": _W_POLICY_VER}, "transitions": tr_dicts}
    ds_bytes = json.dumps(ds_obj, separators=(",", ":")).encode("utf-8")
    ds_path = _W_OUT_DIR / "dataset" / f"{ep_id}.json"
    ds_path.write_bytes(ds_bytes)
    ds_sha = hashlib.sha256(ds_bytes).hexdigest()

    return {
        "episode_id": ep_id,
        "game_result": int(traj.meta.game_result),
        "transitions": n_tr,
        "replay_success": bool(ver["replay_success"]),
        "max_lp_err": max_lp_err,
        "max_val_err": max_val_err,
        "max_gae_err": max_gae_err,
        "raw_sha256": raw_sha,
        "ds_sha256": ds_sha,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="WS-AI R47-C-4-Performance benchmark harness")
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
    ap.add_argument("--ckpt", default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-C-3\checkpoints\r47_ppo_update_0003_candidate.pt")
    ap.add_argument("--out-dir", default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-C-4-Performance\manual_run")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n-per-cell", type=int, default=8)
    ap.add_argument("--base-seed", type=int, default=4900001)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    (out_dir / "dataset").mkdir(parents=True, exist_ok=True)
    sched = build_perf_schedule(n_per_cell=args.n_per_cell, base_seed=args.base_seed)

    t0 = time.perf_counter()
    results = {}
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(args.game_root, args.ckpt, str(out_dir)),
    ) as ex:
        list(ex.map(_ping, range(args.workers * 2)))
        t_steady0 = time.perf_counter()
        futs = [ex.submit(_run_episode, spec) for spec in sched]
        for fut in as_completed(futs):
            r = fut.result()
            results[r["episode_id"]] = r
        steady_sec = time.perf_counter() - t_steady0
    init_sec = t_steady0 - t0
    gps = len(results) / steady_sec
    print(json.dumps({
        "workers": args.workers,
        "episodes": len(results),
        "pool_init_sec": round(init_sec, 3),
        "steady_sec": round(steady_sec, 3),
        "steady_games_per_sec": round(gps, 3),
        "projected_1024_sec": round(init_sec + 1024.0 / gps, 1),
    }, indent=2))


if __name__ == "__main__":
    main()
