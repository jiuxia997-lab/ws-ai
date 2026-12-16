"""WS-AI R47-C-2-Eval: 2,048 Paired Conditions (6,144 Natural Games) Independent Competitive Evaluation.

Compares three frozen models under strictly identical 4-factor 16-cell balanced conditions:
  - Model A: R45 BC (`r45_bc_best.pt`)
  - Model B: R47-0001 (`r47_ppo_update_0001_candidate.pt`)
  - Model C: R47-0002 (`r47_ppo_update_0002_candidate.pt`)

Pure frozen inference (`torch.inference_mode()`). ZERO training, ZERO optimizer.step(), ZERO backward().
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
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
import r47_b3_release_critic as rel  # noqa: E402
import r47_pilot_collect as r47c  # noqa: E402
import r47b_critic_warmup as r47b  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402

EXPECTED_MODELS = {
    "R45": {
        "rel_path": Path("r45") / "r45_bc_best.pt",
        "expected_sha256": "2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe",
    },
    "R47_0001": {
        "rel_path": Path("r47") / "R47-C" / "checkpoints" / "r47_ppo_update_0001_candidate.pt",
        "expected_sha256": "8e36d1445857b3957d4245d809384910f295a69791b65e95ab14629855b89552",
    },
    "R47_0002": {
        "rel_path": Path("r47") / "R47-C-2" / "checkpoints" / "r47_ppo_update_0002_candidate.pt",
        "expected_sha256": "db62414ec5fdb4b72c861386419e4b04eff3543be01fb4fb624325ed75e9e39c",
    },
}

ALL_HISTORICAL_CHECKPOINTS = {
    "r19-test-v2.pt": (Path("r19") / "r19-test-v2.pt", "fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e"),
    "r44_init_frozen.pt": (Path("r45") / "r44_init_frozen.pt", "2c35e3342de4d7cc4ff59abaa69dd040f539b0470cfbc57ffcb22ddd00d9c3a3"),
    "r45_bc_best.pt": (Path("r45") / "r45_bc_best.pt", "2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe"),
    "r45_bc_final.pt": (Path("r45") / "r45_bc_final.pt", "fbd92a0811fa873ff82a669ad8087c419b9844dccaf6d691f32d3b333b235b51"),
    "r47_critic_warmed.pt": (Path("r47") / "R47-B" / "r47_critic_warmed.pt", "eabdf71be40884c3e81caa1308c7639ff0e997bd3a77f8fd3810d2e879ed3961"),
    "r47_critic_independent_encoder.pt": (Path("r47") / "R47-B3" / "model" / "r47_critic_independent_encoder.pt", "749bb4eb5b14a93a1001880d0d8b651da0220bb5eb782a8f2f1943b33e94e607"),
    "r47_ppo_update_0001_candidate.pt": (Path("r47") / "R47-C" / "checkpoints" / "r47_ppo_update_0001_candidate.pt", "8e36d1445857b3957d4245d809384910f295a69791b65e95ab14629855b89552"),
    "r47_ppo_update_0002_candidate.pt": (Path("r47") / "R47-C-2" / "checkpoints" / "r47_ppo_update_0002_candidate.pt", "db62414ec5fdb4b72c861386419e4b04eff3543be01fb4fb624325ed75e9e39c"),
}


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
        "runner_git_branch": branch,
        "runner_git_sha": sha,
        "git_dirty": bool(status),
        "runner_script_path": str(Path(__file__).resolve()),
        "runner_script_sha256": sha256_file(Path(__file__).resolve()),
    }


def build_paired_2048_schedule(base_seed: int = 4780001) -> list[dict[str, Any]]:
    """4-factor 16-cell completely balanced design x 128 pairs = 2,048 paired conditions.

    Factors:
      1. deck_assignment: ["bd2", "xingta"] vs ["xingta", "bd2"] -> 1,024 bd2 / 1,024 xingta
      2. seat: P1 (1) vs P2 (2) -> 1,024 each
      3. first: P1 first (1) vs P2 first (2) -> 1,024 first / 1,024 second
      4. opponent_mode: "selfplay" vs "heuristic" -> 1,024 each
    """
    cells = []
    for deck_pair in (["bd2", "xingta"], ["xingta", "bd2"]):
        for seat in (1, 2):
            for first in (1, 2):
                for opp_mode in ("selfplay", "heuristic"):
                    cells.append((deck_pair, seat, 3 - seat, first, opp_mode))
    assert len(cells) == 16

    schedule: list[dict[str, Any]] = []
    idx = 0
    for cell_id, (deck_pair, seat, opp_seat, first, opp_mode) in enumerate(cells, start=1):
        learner_deck = deck_pair[seat - 1]
        for _ in range(128):
            idx += 1
            schedule.append({
                "pair_id": f"PAIR-{idx:04d}",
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
    assert len(schedule) == 2048
    return schedule


def collect_historical_seed_registry(temp_root: Path) -> tuple[set[int], dict[str, Any]]:
    sources: dict[str, Any] = {}
    all_seeds: set[int] = set()

    def _scan_manifest(label: str, path: Path) -> None:
        if not path.exists():
            return
        obj = json.loads(path.read_text(encoding="utf-8"))
        found: set[int] = set()
        for key in ("episodes", "pairs", "games"):
            for item in obj.get(key, []):
                if isinstance(item, dict) and "seed" in item:
                    found.add(int(item["seed"]))
        if found:
            sources[label] = {
                "path": str(path),
                "count": len(found),
                "min_seed": min(found),
                "max_seed": max(found),
            }
            all_seeds.update(found)

    r47_root = temp_root / "r47"
    candidates = [
        ("R47-pilot8", r47_root / "pilot_8" / "manifest.json"),
        ("R47-A", r47_root / "R47-A" / "manifest.json"),
        ("R47-A2", r47_root / "R47-A2" / "manifest.json"),
        ("R47-A2-EXT", r47_root / "R47-A2-EXT" / "manifest.json"),
        ("R47-C-Prep", r47_root / "R47-C-Prep" / "manifest.json"),
        ("R47-C-smoke8", r47_root / "R47-C" / "smoke-test-8games.json"),
        ("R47-C-Eval", r47_root / "R47-C-Eval" / "manifest.json"),
        ("R47-C-2-Data", r47_root / "R47-C-2-Data" / "manifest.json"),
    ]
    for label, mp in candidates:
        _scan_manifest(label, mp)
    return all_seeds, sources


def verify_all_checkpoints(temp_root: Path) -> dict[str, Any]:
    out = {}
    all_ok = True
    for name, (rel_p, exp_sha) in ALL_HISTORICAL_CHECKPOINTS.items():
        p = temp_root / rel_p
        exists = p.exists()
        act = sha256_file(p) if exists else None
        ok = exists and (act == exp_sha)
        if not ok:
            all_ok = False
        out[name] = {
            "path": str(p),
            "exists": exists,
            "expected_sha256": exp_sha,
            "actual_sha256": act,
            "size_bytes": p.stat().st_size if exists else 0,
            "match": ok,
        }
    return {"all_8_match": all_ok, "checkpoints": out}


def strict_load_model(ckpt_path: Path, deck_sig: str) -> tuple[arena.ArenaNet, dict[str, Any]]:
    ckpt = arena.load_checkpoint(ckpt_path, deck_signature=deck_sig)
    model = arena.build_model_from_checkpoint(ckpt).eval()
    incompat = model.load_state_dict(ckpt["model"], strict=True)
    if incompat.missing_keys or incompat.unexpected_keys:
        raise RuntimeError(
            f"strict=True load failed for {ckpt_path}: missing={incompat.missing_keys}, unexpected={incompat.unexpected_keys}"
        )
    return model, ckpt


# Worker globals
_W_DB = None
_W_DECKS = None
_W_MODELS: dict[str, arena.ArenaNet] = {}
_W_SHAS: dict[str, str] = {}
_W_OUT_DIR: Path | None = None
_W_MIX_EPS: float = 0.10


def _init_worker(
    game_root_str: str,
    model_paths: dict[str, str],
    model_shas: dict[str, str],
    out_dir_str: str,
    mix_eps: float,
) -> None:
    global _W_DB, _W_DECKS, _W_MODELS, _W_SHAS, _W_OUT_DIR, _W_MIX_EPS
    torch.set_num_threads(1)
    game_root = Path(game_root_str)
    _W_OUT_DIR = Path(out_dir_str)
    _W_MIX_EPS = float(mix_eps)
    _W_SHAS = dict(model_shas)
    _W_DB = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    _W_DECKS = arena.load_decks(_W_DB, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(_W_DB, _W_DECKS)
    _W_MODELS = {}
    for tag, pstr in model_paths.items():
        m, _ = strict_load_model(Path(pstr), deck_sig)
        _W_MODELS[tag] = m


@torch.inference_mode()
def _run_one_model(spec: dict[str, Any], tag: str) -> dict[str, Any]:
    model = _W_MODELS[tag]
    ckpt_sha = _W_SHAS[tag]
    ep_id = f"R47C2E-{tag}-{spec['pair_id'].split('-')[1]}"
    seat = spec["seat"]
    job = gate.layered_v2_job(
        ep_id, _W_DECKS, spec["decks"],
        seed=spec["seed"], seat=seat, first=spec["first"],
        opponent_mode=spec["opponent_mode"], model=model, db=_W_DB,
        checkpoint_sha=ckpt_sha, category_mix_eps=_W_MIX_EPS,
    )
    rec = gate.collect_layered_v2(job, _W_DB, _W_DECKS, model, capture=False)
    raw_path = _W_OUT_DIR / "raw-games" / tag / f"{ep_id}.json"
    raw_path.write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
    raw_sha = sha256_file(raw_path)

    ver = r47c.verify_episode_replay(rec, job, model, _W_DB, _W_DECKS)
    rows = rec["rows"]
    chain_ok = (
        len(rows) > 0
        and rows[0].get("before") == rec.get("initial")
        and rows[-1].get("after") == rec.get("final")
        and all(rows[i].get("after") == rows[i + 1].get("before") for i in range(len(rows) - 1))
    )

    act_counts = Counter()
    act_receipt_ok = Counter()
    illegal_actions = 0
    receipt_errors = 0
    ownership_errors = 0
    for seq in rec.get("actor_rows") or []:
        r = rows[seq]
        if r.get("source") != "model" or r.get("seat") != seat or r.get("seat_role") != "learner":
            ownership_errors += 1
        idx = int(r["index"])
        mask = r.get("mask") or []
        if not (0 <= idx < len(mask)) or not bool(mask[idx]):
            illegal_actions += 1
        if r.get("receipt") is not True:
            receipt_errors += 1
        if r.get("t") == "main_action":
            menu = r.get("menu") or []
            if 0 <= idx < len(menu):
                kind = str(menu[idx][0])
                act_counts[kind] += 1
                if r.get("receipt") is True:
                    act_receipt_ok[kind] += 1

    winner = rec.get("winner")
    if winner == seat:
        score = 1.0
        outcome = "win"
    elif winner == 3 - seat:
        score = 0.0
        outcome = "loss"
    else:
        score = 0.5
        outcome = "draw"

    lv2 = rec["layered_v2"]
    return {
        "episode_id": ep_id,
        "raw_path": f"raw-games/{tag}/{ep_id}.json",
        "raw_sha256": raw_sha,
        "outcome": outcome,
        "score": score,
        "terminated": bool(rec["terminated"]),
        "truncated": bool(rec["truncated"]),
        "exception": rec.get("exception"),
        "admitted": bool(lv2["admitted"]),
        "unknown_effects": len(lv2.get("unknown_effects") or []),
        "replay_success": bool(ver["replay_success"]),
        "max_logp_err": ver["max_logp_err"],
        "chain_ok": chain_ok,
        "illegal_actions": illegal_actions,
        "receipt_errors": receipt_errors,
        "ownership_errors": ownership_errors,
        "actor_rows": len(rec.get("actor_rows") or []),
        "main_actions": dict(act_counts),
        "main_actions_receipt_ok": dict(act_receipt_ok),
    }


def _run_one_triplet(spec: dict[str, Any]) -> dict[str, Any]:
    r45 = _run_one_model(spec, "R45")
    r47_1 = _run_one_model(spec, "R47_0001")
    r47_2 = _run_one_model(spec, "R47_0002")
    return {
        "spec": spec,
        "R45": r45,
        "R47_0001": r47_1,
        "R47_0002": r47_2,
        "delta_0002_vs_0001": r47_2["score"] - r47_1["score"],
        "delta_0002_vs_r45": r47_2["score"] - r45["score"],
        "delta_0001_vs_r45": r47_1["score"] - r45["score"],
    }


def exact_mcnemar_two_sided_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Use log-space / exact comb for numerical stability up to large n
    if n <= 1000:
        total = sum(math.comb(n, i) for i in range(k + 1))
        return min(1.0, 2.0 * total * (0.5 ** n))
    # Normal approximation with continuity correction if discordant pairs > 1000
    z = (abs(b - c) - 1.0) / math.sqrt(n)
    return min(1.0, math.erfc(z / math.sqrt(2.0)))


def analyze_pair_comparison(
    triplets: list[dict[str, Any]],
    model_hi: str,
    model_lo: str,
    *,
    n_boot: int = 10000,
    n_perm: int = 10000,
    seed: int = 478999,
    stratified: bool = True,
) -> dict[str, Any]:
    n = len(triplets)
    s_hi = np.array([t[model_hi]["score"] for t in triplets], dtype=np.float64)
    s_lo = np.array([t[model_lo]["score"] for t in triplets], dtype=np.float64)
    diffs = s_hi - s_lo
    obs_delta = float(np.mean(diffs))

    rng_b = np.random.default_rng(seed)
    if stratified:
        by_cell = defaultdict(list)
        for i, t in enumerate(triplets):
            by_cell[t["spec"]["cell_id"]].append(i)
        boot_deltas = np.zeros(n_boot, dtype=np.float64)
        for cid in sorted(by_cell.keys()):
            c_idx = np.array(by_cell[cid], dtype=np.int64)
            m = len(c_idx)
            drawn = c_idx[rng_b.integers(0, m, size=(n_boot, m))]
            boot_deltas += diffs[drawn].sum(axis=1)
        boot_deltas /= float(n)
    else:
        drawn = rng_b.integers(0, n, size=(n_boot, n))
        boot_deltas = diffs[drawn].mean(axis=1)

    ci_lo = float(np.percentile(boot_deltas, 2.5))
    ci_hi = float(np.percentile(boot_deltas, 97.5))

    rng_p = np.random.default_rng(seed + 1)
    signs = rng_p.choice([-1.0, 1.0], size=(n_perm, n))
    perm_deltas = (signs * diffs[None, :]).mean(axis=1)
    perm_p = float((np.sum(np.abs(perm_deltas) >= abs(obs_delta) - 1e-12) + 1) / (n_perm + 1))

    b_hi_only = int(np.sum((s_hi == 1.0) & (s_lo == 0.0)))
    c_lo_only = int(np.sum((s_hi == 0.0) & (s_lo == 1.0)))
    both_win = int(np.sum((s_hi == 1.0) & (s_lo == 1.0)))
    both_loss = int(np.sum((s_hi == 0.0) & (s_lo == 0.0)))
    mcnemar_p = exact_mcnemar_two_sided_p(b_hi_only, c_lo_only)

    return {
        "comparison": f"{model_hi}_vs_{model_lo}",
        "model_hi": model_hi,
        "model_lo": model_lo,
        "n_pairs": n,
        "hi_wins": int(np.sum(s_hi == 1.0)),
        "hi_losses": int(np.sum(s_hi == 0.0)),
        "hi_draws": int(np.sum(s_hi == 0.5)),
        "lo_wins": int(np.sum(s_lo == 1.0)),
        "lo_losses": int(np.sum(s_lo == 0.0)),
        "lo_draws": int(np.sum(s_lo == 0.5)),
        "hi_score_rate": round(float(np.mean(s_hi)), 6),
        "lo_score_rate": round(float(np.mean(s_lo)), 6),
        "delta_score": round(obs_delta, 6),
        "delta_pp": round(obs_delta * 100.0, 4),
        "boot_resamples": n_boot,
        "boot_mean": round(float(np.mean(boot_deltas)), 6),
        "boot_std": round(float(np.std(boot_deltas)), 6),
        "boot_95ci": [round(ci_lo, 6), round(ci_hi, 6)],
        "boot_95ci_pp": [round(ci_lo * 100.0, 4), round(ci_hi * 100.0, 4)],
        "perm_resamples": n_perm,
        "perm_p_two_sided": round(perm_p, 6),
        "mcnemar_hi_win_lo_loss": b_hi_only,
        "mcnemar_lo_win_hi_loss": c_lo_only,
        "both_win": both_win,
        "both_loss": both_loss,
        "mcnemar_p_two_sided": round(mcnemar_p, 6),
    }


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def agg_execution_integrity(triplets: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    items = [t[tag] for t in triplets]
    mc = Counter()
    mc_ok = Counter()
    for it in items:
        mc.update(it["main_actions"])
        mc_ok.update(it["main_actions_receipt_ok"])
    logp_errs = [x["max_logp_err"] for x in items if x["max_logp_err"] is not None]
    return {
        "model": tag,
        "games": len(items),
        "terminated": sum(1 for x in items if x["terminated"]),
        "truncated": sum(1 for x in items if x["truncated"]),
        "exceptions": sum(1 for x in items if x["exception"] is not None),
        "admitted": sum(1 for x in items if x["admitted"]),
        "replay_passed": sum(1 for x in items if x["replay_success"]),
        "max_replay_logp_err": max(logp_errs) if logp_errs else None,
        "unknown_effects": sum(x["unknown_effects"] for x in items),
        "illegal_actions": sum(x["illegal_actions"] for x in items),
        "receipt_errors": sum(x["receipt_errors"] for x in items),
        "ownership_errors": sum(x["ownership_errors"] for x in items),
        "chain_ok": sum(1 for x in items if x["chain_ok"]),
        "total_actor_rows": sum(x["actor_rows"] for x in items),
        "main_actions": dict(mc),
        "main_actions_receipt_ok": dict(mc_ok),
    }


def write_markdown_reports(
    out_dir: Path,
    summary: dict[str, Any],
    overall_cmp: dict[str, Any],
    strat_cmp: dict[str, Any],
    exec_audit: dict[str, Any],
    model_manifest: dict[str, Any],
    ckpt_prot: dict[str, Any],
    eval_cfg: dict[str, Any],
) -> None:
    p_02_01 = overall_cmp["R47_0002_vs_R47_0001"]
    p_02_45 = overall_cmp["R47_0002_vs_R45"]
    p_01_45 = overall_cmp["R47_0001_vs_R45"]

    h_02_01 = strat_cmp["opp:heuristic"]["R47_0002_vs_R47_0001"]
    h_02_45 = strat_cmp["opp:heuristic"]["R47_0002_vs_R45"]
    h_01_45 = strat_cmp["opp:heuristic"]["R47_0001_vs_R45"]

    bd2_all = strat_cmp["deck:bd2"]["R47_0002_vs_R47_0001"]
    bd2_all_45 = strat_cmp["deck:bd2"]["R47_0002_vs_R45"]
    bd2_heu = strat_cmp["heuristic:bd2"]["R47_0002_vs_R47_0001"]
    bd2_heu_45 = strat_cmp["heuristic:bd2"]["R47_0002_vs_R45"]

    def _fmt_row(label: str, d: dict[str, Any]) -> str:
        hp = d.get("holm_perm_p", "—")
        hm = d.get("holm_mcnemar_p", "—")
        return (
            f"| {label} | `{d['n_pairs']}` | `{d['hi_score_rate']*100:.2f}%` | `{d['lo_score_rate']*100:.2f}%` | "
            f"`{d['delta_pp']:+.2f} pp` | `[{d['boot_95ci_pp'][0]:+.2f}, {d['boot_95ci_pp'][1]:+.2f}] pp` | "
            f"`{d['perm_p_two_sided']:.4f}` | `{d['mcnemar_p_two_sided']:.4f}` | `{hp}` / `{hm}` |"
        )

    # 1. overall-performance.md
    (out_dir / "overall-performance.md").write_text(
        f"""# WS-AI R47-C-2-Eval — Overall Performance

- **Total Paired Conditions**: `2,048` (16 cells x 128 pairs; `6,144` natural games)
- **Overall Verdict**: **{summary["verdict"]}** (`technical_integrity_pass = {summary["technical_integrity_pass"]}`)
- **Elapsed Time**: `{summary["elapsed_sec"]} s`

## Overall Win/Score Rates (All 2,048 Paired Conditions)

| Model | Wins | Losses | Draws | Overall Score Rate | Heuristic (1,024) | Self-play (1,024) |
|---|---:|---:|---:|---:|---:|---:|
| `R45` | `{p_02_45["lo_wins"]}` | `{p_02_45["lo_losses"]}` | `{p_02_45["lo_draws"]}` | `{p_02_45["lo_score_rate"]*100:.2f}%` | `{h_02_45["lo_score_rate"]*100:.2f}%` | `{strat_cmp["opp:selfplay"]["R47_0002_vs_R45"]["lo_score_rate"]*100:.2f}%` |
| `R47_0001` | `{p_02_01["lo_wins"]}` | `{p_02_01["lo_losses"]}` | `{p_02_01["lo_draws"]}` | `{p_02_01["lo_score_rate"]*100:.2f}%` | `{h_02_01["lo_score_rate"]*100:.2f}%` | `{strat_cmp["opp:selfplay"]["R47_0002_vs_R47_0001"]["lo_score_rate"]*100:.2f}%` |
| `R47_0002` | `{p_02_01["hi_wins"]}` | `{p_02_01["hi_losses"]}` | `{p_02_01["hi_draws"]}` | `{p_02_01["hi_score_rate"]*100:.2f}%` | `{h_02_01["hi_score_rate"]*100:.2f}%` | `{strat_cmp["opp:selfplay"]["R47_0002_vs_R47_0001"]["hi_score_rate"]*100:.2f}%` |

> Note: In balanced 1,024-game Self-play, each model plays itself across symmetric `(deck, seat, first)` cells, so expected win rate is centered at 50%; external competitive strength against a fixed opponent is directly isolated in the `Heuristic (1,024)` stratum.
""",
        encoding="utf-8",
    )

    # 2. paired-statistical-analysis.md
    (out_dir / "paired-statistical-analysis.md").write_text(
        f"""# WS-AI R47-C-2-Eval — Paired Statistical Analysis

- **Resampling**: `10,000` paired stratified Bootstrap resamples + `10,000` paired sign-flip permutations + exact two-sided McNemar test.
- **Primary Comparison** (two-sided $\\alpha = 0.05$): `R47_0002 vs R47_0001`
- **Secondary Comparisons** (Holm-Bonferroni adjusted): `R47_0002 vs R45`, `R47_0001 vs R45`

## A. Overall (2,048 Paired Conditions)

| Comparison | Pairs | Hi Rate | Lo Rate | Paired Delta | 95% Paired Boot CI | Perm p | McNemar p | Holm (Perm / McN) |
|---|---:|---:|---:|---:|---|---:|---:|---|
{_fmt_row("Primary: R47_0002 vs R47_0001", p_02_01)}
{_fmt_row("Secondary: R47_0002 vs R45", p_02_45)}
{_fmt_row("Secondary: R47_0001 vs R45", p_01_45)}

## B. Fixed External Opponent — Heuristic Only (1,024 Paired Conditions)

| Comparison | Pairs | Hi Rate | Lo Rate | Paired Delta | 95% Paired Boot CI | Perm p | McNemar p | Holm (Perm / McN) |
|---|---:|---:|---:|---:|---|---:|---:|---|
{_fmt_row("Heuristic: R47_0002 vs R47_0001", h_02_01)}
{_fmt_row("Heuristic: R47_0002 vs R45", h_02_45)}
{_fmt_row("Heuristic: R47_0001 vs R45", h_01_45)}
""",
        encoding="utf-8",
    )

    # 3. stratified-performance.md
    strata_order = [
        "deck:bd2", "deck:xingta", "seat:P1", "seat:P2",
        "turn:first", "turn:second", "opp:selfplay", "opp:heuristic",
        "heuristic:bd2", "heuristic:xingta", "selfplay:bd2", "selfplay:xingta",
    ]
    rows_02_01 = "\n".join(_fmt_row(s, strat_cmp[s]["R47_0002_vs_R47_0001"]) for s in strata_order)
    rows_02_45 = "\n".join(_fmt_row(s, strat_cmp[s]["R47_0002_vs_R45"]) for s in strata_order)
    (out_dir / "stratified-performance.md").write_text(
        f"""# WS-AI R47-C-2-Eval — Stratified Performance Analysis

## 1. R47_0002 vs R47_0001 Across All Strata

| Stratum | Pairs | R47_0002 | R47_0001 | Paired Delta | 95% Paired Boot CI | Perm p | McNemar p | Holm (Perm / McN) |
|---|---:|---:|---:|---:|---|---:|---:|---|
{rows_02_01}

## 2. R47_0002 vs R45 Across All Strata

| Stratum | Pairs | R47_0002 | R45 | Paired Delta | 95% Paired Boot CI | Perm p | McNemar p | Holm (Perm / McN) |
|---|---:|---:|---:|---:|---|---:|---:|---|
{rows_02_45}
""",
        encoding="utf-8",
    )

    # 4. bd2-analysis.md
    (out_dir / "bd2-analysis.md").write_text(
        f"""# WS-AI R47-C-2-Eval — bd2 Deck Analysis

| Subset | Comparison | Pairs | Hi Rate | Lo Rate | Paired Delta | 95% Paired Boot CI | Perm p | McNemar p |
|---|---|---:|---:|---:|---:|---|---:|---:|
| All `bd2` | `R47_0002 vs R47_0001` | `{bd2_all["n_pairs"]}` | `{bd2_all["hi_score_rate"]*100:.2f}%` | `{bd2_all["lo_score_rate"]*100:.2f}%` | `{bd2_all["delta_pp"]:+.2f} pp` | `[{bd2_all["boot_95ci_pp"][0]:+.2f}, {bd2_all["boot_95ci_pp"][1]:+.2f}] pp` | `{bd2_all["perm_p_two_sided"]:.4f}` | `{bd2_all["mcnemar_p_two_sided"]:.4f}` |
| All `bd2` | `R47_0002 vs R45` | `{bd2_all_45["n_pairs"]}` | `{bd2_all_45["hi_score_rate"]*100:.2f}%` | `{bd2_all_45["lo_score_rate"]*100:.2f}%` | `{bd2_all_45["delta_pp"]:+.2f} pp` | `[{bd2_all_45["boot_95ci_pp"][0]:+.2f}, {bd2_all_45["boot_95ci_pp"][1]:+.2f}] pp` | `{bd2_all_45["perm_p_two_sided"]:.4f}` | `{bd2_all_45["mcnemar_p_two_sided"]:.4f}` |
| Heuristic `bd2` | `R47_0002 vs R47_0001` | `{bd2_heu["n_pairs"]}` | `{bd2_heu["hi_score_rate"]*100:.2f}%` | `{bd2_heu["lo_score_rate"]*100:.2f}%` | `{bd2_heu["delta_pp"]:+.2f} pp` | `[{bd2_heu["boot_95ci_pp"][0]:+.2f}, {bd2_heu["boot_95ci_pp"][1]:+.2f}] pp` | `{bd2_heu["perm_p_two_sided"]:.4f}` | `{bd2_heu["mcnemar_p_two_sided"]:.4f}` |
| Heuristic `bd2` | `R47_0002 vs R45` | `{bd2_heu_45["n_pairs"]}` | `{bd2_heu_45["hi_score_rate"]*100:.2f}%` | `{bd2_heu_45["lo_score_rate"]*100:.2f}%` | `{bd2_heu_45["delta_pp"]:+.2f} pp` | `[{bd2_heu_45["boot_95ci_pp"][0]:+.2f}, {bd2_heu_45["boot_95ci_pp"][1]:+.2f}] pp` | `{bd2_heu_45["perm_p_two_sided"]:.4f}` | `{bd2_heu_45["mcnemar_p_two_sided"]:.4f}` |
""",
        encoding="utf-8",
    )

    # 5. model-comparison.md
    m_rows = []
    for tag in ("R45", "R47_0001", "R47_0002"):
        mm = model_manifest["models"][tag]
        ex = exec_audit[tag]
        ma = ex["main_actions"]
        m_rows.append(
            f"| `{tag}` | `{mm['policy_version']}` | `{ex['total_actor_rows']}` | "
            f"`{ma.get('play_char', 0)}` | `{ma.get('pass', 0)}` | `{ma.get('move', 0)}` | "
            f"`{ma.get('play_event', 0)}` | `{ma.get('use_act', 0)}` |"
        )
    (out_dir / "model-comparison.md").write_text(
        f"""# WS-AI R47-C-2-Eval — Three-Model Comparison & Action Behavior

| Model | Policy Version | Learner Actor Rows | `play_char` | `pass` | `move` | `play_event` | `use_act` |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(m_rows)}
""",
        encoding="utf-8",
    )

    # 6. execution-integrity-audit.md
    e_rows = []
    for tag in ("R45", "R47_0001", "R47_0002"):
        ex = exec_audit[tag]
        e_rows.append(
            f"| `{tag}` | `{ex['games']}` | `{ex['terminated']}` | `{ex['truncated']}` | `{ex['exceptions']}` | "
            f"`{ex['replay_passed']}` | `{ex['max_replay_logp_err']}` | `{ex['illegal_actions']}` | "
            f"`{ex['unknown_effects']}` | `{ex['receipt_errors']}` | `{ex['ownership_errors']}` | `{ex['chain_ok']}` |"
        )
    (out_dir / "execution-integrity-audit.md").write_text(
        f"""# WS-AI R47-C-2-Eval — Execution & Replay Integrity Audit

- **Technical Integrity Pass**: **`{summary["technical_integrity_pass"]}`**

| Model | Games | Terminated | Truncated | Exceptions | Replay Passed | Max LogP Err | Illegal | Unknown Eff | Receipt Err | Owner Err | Chain OK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(e_rows)}
""",
        encoding="utf-8",
    )

    # 7. checkpoint-protection.md
    c_rows = "\n".join(
        f"| `{k}` | `{v['size_bytes']}` | `{v['expected_sha256']}` | `{v['actual_sha256']}` | {'PASS' if v['match'] else 'FAIL'} |"
        for k, v in ckpt_prot["after"]["checkpoints"].items()
    )
    (out_dir / "checkpoint-protection.md").write_text(
        f"""# WS-AI R47-C-2-Eval — Checkpoint Protection & Frozen Inference Audit

- **All 8 Checkpoints Unchanged (Before & After)**: **`{ckpt_prot["all_unchanged"]}`**
- **Runner Git SHA**: `{eval_cfg["provenance"]["runner_git_sha"]}` (`git_dirty = {eval_cfg["provenance"]["git_dirty"]}`)
- **Runner Script SHA256**: `{eval_cfg["provenance"]["runner_script_sha256"]}`
- **Evaluation Config SHA256**: `{summary["config_sha256"]}`

| Checkpoint | Size (bytes) | Expected SHA256 | Actual SHA256 | Status |
|---|---:|---|---|---|
{c_rows}
""",
        encoding="utf-8",
    )

    # 8. independent-evaluation-report.md
    (out_dir / "independent-evaluation-report.md").write_text(
        f"""# WS-AI R47-C-2-Eval — Independent Competitive Evaluation Report

- **Completed At (UTC)**: `{summary["completed_at_utc"]}`
- **Elapsed Time**: `{summary["elapsed_sec"]} s`
- **Final Acceptance Verdict**: **{summary["verdict"]}**
- **Technical Integrity Pass**: `{summary["technical_integrity_pass"]}`
- **Runner Git SHA**: `{eval_cfg["provenance"]["runner_git_sha"]}` (`git_dirty = {eval_cfg["provenance"]["git_dirty"]}`)
- **Runner Script SHA256**: `{eval_cfg["provenance"]["runner_script_sha256"]}`

## 1. Executive Summary

- **Design**: 4-factor 16-cell completely balanced paired evaluation (`2,048` paired conditions x `3` frozen models = `6,144` natural games, `6,144` deterministic replays, seeds `4780001..4782048`, `0` overlap with `{eval_cfg["historical_seeds_checked"]}` historical seeds).
- **Primary Comparison (`R47_0002 vs R47_0001`)**:
  - Overall (2,048 pairs): `{p_02_01["delta_pp"]:+.2f} pp`, 95% Paired Boot CI `[{p_02_01["boot_95ci_pp"][0]:+.2f}, {p_02_01["boot_95ci_pp"][1]:+.2f}] pp`, Perm `p = {p_02_01["perm_p_two_sided"]:.4f}`, McNemar `p = {p_02_01["mcnemar_p_two_sided"]:.4f}`
  - Heuristic-only (1,024 pairs): `{h_02_01["delta_pp"]:+.2f} pp`, 95% Paired Boot CI `[{h_02_01["boot_95ci_pp"][0]:+.2f}, {h_02_01["boot_95ci_pp"][1]:+.2f}] pp`, Perm `p = {h_02_01["perm_p_two_sided"]:.4f}`, McNemar `p = {h_02_01["mcnemar_p_two_sided"]:.4f}`
- **Secondary Comparisons (Holm-Bonferroni adjusted)**:
  - `R47_0002 vs R45` (Overall 2,048): `{p_02_45["delta_pp"]:+.2f} pp`, 95% CI `[{p_02_45["boot_95ci_pp"][0]:+.2f}, {p_02_45["boot_95ci_pp"][1]:+.2f}] pp`, Holm Perm `p = {p_02_45["holm_perm_p"]}`, Holm McNemar `p = {p_02_45["holm_mcnemar_p"]}`
  - `R47_0002 vs R45` (Heuristic 1,024): `{h_02_45["delta_pp"]:+.2f} pp`, 95% CI `[{h_02_45["boot_95ci_pp"][0]:+.2f}, {h_02_45["boot_95ci_pp"][1]:+.2f}] pp`, Perm `p = {h_02_45["perm_p_two_sided"]:.4f}`, McNemar `p = {h_02_45["mcnemar_p_two_sided"]:.4f}`
  - `R47_0001 vs R45` (Overall 2,048): `{p_01_45["delta_pp"]:+.2f} pp`, 95% CI `[{p_01_45["boot_95ci_pp"][0]:+.2f}, {p_01_45["boot_95ci_pp"][1]:+.2f}] pp`, Holm Perm `p = {p_01_45["holm_perm_p"]}`, Holm McNemar `p = {p_01_45["holm_mcnemar_p"]}`
  - `R47_0001 vs R45` (Heuristic 1,024): `{h_01_45["delta_pp"]:+.2f} pp`, 95% CI `[{h_01_45["boot_95ci_pp"][0]:+.2f}, {h_01_45["boot_95ci_pp"][1]:+.2f}] pp`, Perm `p = {h_01_45["perm_p_two_sided"]:.4f}`, McNemar `p = {h_01_45["mcnemar_p_two_sided"]:.4f}`

## 2. Deliverables Index

- `overall-performance.md`, `paired-statistical-analysis.md`, `stratified-performance.md`, `bd2-analysis.md`, `model-comparison.md`, `execution-integrity-audit.md`, `checkpoint-protection.md`, `manifest.json`, `SHA256SUMS.txt`
""",
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="WS-AI R47-C-2-Eval 2,048-pair (6,144-game) 3-model evaluation")
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
    ap.add_argument("--temp-root", default=r"D:\temp\ws-d11-native-9bfda18")
    ap.add_argument("--out-dir", default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-C-2-Eval")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--base-seed", type=int, default=4780001)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(1)

    game_root = Path(args.game_root).resolve()
    temp_root = Path(args.temp_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    for tag in ("R45", "R47_0001", "R47_0002"):
        (out_dir / "raw-games" / tag).mkdir(parents=True, exist_ok=True)

    prov = git_provenance()

    # 1. Verify ALL 8 checkpoints BEFORE evaluation
    ckpt_before = verify_all_checkpoints(temp_root)
    if not ckpt_before["all_8_match"]:
        raise RuntimeError("Pre-evaluation checkpoint integrity check FAILED!")

    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(db, decks)

    model_paths: dict[str, str] = {}
    model_shas: dict[str, str] = {}
    model_manifest_models: dict[str, Any] = {}
    for tag, spec in EXPECTED_MODELS.items():
        mp = temp_root / spec["rel_path"]
        actual_sha = sha256_file(mp)
        assert actual_sha == spec["expected_sha256"], f"{tag} SHA mismatch: {actual_sha}"
        m, ckpt = strict_load_model(mp, deck_sig)
        w_sha = gate.weights(m)
        pver = rlc.policy_version_tag(m.policy_arch_version, w_sha, 0.10)
        fp = r47b.module_fingerprints(m)
        model_paths[tag] = str(mp)
        model_shas[tag] = actual_sha
        model_manifest_models[tag] = {
            "path": str(mp),
            "sha256": actual_sha,
            "size_bytes": mp.stat().st_size,
            "strict_reload_ok": True,
            "policy_arch_version": m.policy_arch_version,
            "independent_critic_encoder": bool(getattr(m, "independent_critic_encoder", False)),
            "policy_version": pver,
            "weights_sha256": w_sha,
            "module_fingerprints": fp,
        }

    model_manifest = {
        "stage": "R47-C-2-Eval",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": model_manifest_models,
    }
    (out_dir / "model-manifest.json").write_text(json.dumps(model_manifest, indent=2), encoding="utf-8")

    # 2. Seed registry & 2,048 paired schedule
    hist_seeds, hist_sources = collect_historical_seed_registry(temp_root)
    schedule = build_paired_2048_schedule(base_seed=args.base_seed)
    new_seeds = {s["seed"] for s in schedule}
    overlap = hist_seeds & new_seeds
    if overlap:
        raise RuntimeError(f"SEED COLLISION DETECTED: {len(overlap)} overlapping seeds! Aborting immediately.")

    seed_manifest = {
        "stage": "R47-C-2-Eval",
        "new_seed_count": len(new_seeds),
        "new_seed_range": [min(new_seeds), max(new_seeds)],
        "historical_seed_count": len(hist_seeds),
        "historical_seed_overlap": 0,
        "historical_sources": hist_sources,
    }
    (out_dir / "seed-manifest.json").write_text(json.dumps(seed_manifest, indent=2), encoding="utf-8")

    # 3. Freeze evaluation-config.json
    eval_cfg = {
        "stage": "R47-C-2-Eval",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": prov,
        "models": {k: {"path": model_paths[k], "sha256": model_shas[k]} for k in ("R45", "R47_0001", "R47_0002")},
        "paired_conditions": 2048,
        "total_natural_games": 6144,
        "design": "4-factor 16-cell completely balanced (deck_assignment x seat x first x opponent_mode) x 128 pairs",
        "category_mix_eps": 0.10,
        "seed_range": [args.base_seed, args.base_seed + 2047],
        "historical_seeds_checked": len(hist_seeds),
        "historical_seed_overlap": 0,
        "primary_comparison": "R47_0002_vs_R47_0001",
        "secondary_comparisons": ["R47_0002_vs_R45", "R47_0001_vs_R45"],
        "alpha_two_sided": 0.05,
        "secondary_correction": "Holm-Bonferroni",
        "bootstrap_resamples": 10000,
        "permutation_resamples": 10000,
        "bootstrap_seed": 478999,
        "inference_mode": True,
        "workers": args.workers,
    }
    cfg_p = out_dir / "evaluation-config.json"
    cfg_p.write_text(json.dumps(eval_cfg, indent=2), encoding="utf-8")
    cfg_sha = sha256_file(cfg_p)

    # 4. Run 2,048 paired conditions (6,144 natural games + 6,144 replays) in parallel
    results_by_pair: dict[str, dict[str, Any]] = {}
    done = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(game_root), model_paths, model_shas, str(out_dir), 0.10),
    ) as ex:
        futs = [ex.submit(_run_one_triplet, spec) for spec in schedule]
        for fut in as_completed(futs):
            res = fut.result()
            results_by_pair[res["spec"]["pair_id"]] = res
            done += 1
            bad_rep = not (res["R45"]["replay_success"] and res["R47_0001"]["replay_success"] and res["R47_0002"]["replay_success"])
            if done % 128 == 0 or bad_rep:
                print(
                    f"[{done:04d}/2048 {res['spec']['pair_id']} {res['spec']['opponent_mode']}] "
                    f"r45={res['R45']['outcome']} r47_1={res['R47_0001']['outcome']} r47_2={res['R47_0002']['outcome']} "
                    f"wall={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    ordered = [results_by_pair[s["pair_id"]] for s in schedule]
    elapsed_sec = round(time.perf_counter() - t0, 2)

    # 5. Statistical analysis (overall + stratified + Holm)
    comparisons = [("R47_0002", "R47_0001"), ("R47_0002", "R45"), ("R47_0001", "R45")]
    overall_cmp = {}
    for i, (hi, lo) in enumerate(comparisons):
        overall_cmp[f"{hi}_vs_{lo}"] = analyze_pair_comparison(
            ordered, hi, lo, n_boot=10000, n_perm=10000, seed=478999 + i * 10, stratified=True,
        )
    sec_keys = ["R47_0002_vs_R45", "R47_0001_vs_R45"]
    sec_holm_perm = holm_bonferroni({k: overall_cmp[k]["perm_p_two_sided"] for k in sec_keys})
    sec_holm_mcn = holm_bonferroni({k: overall_cmp[k]["mcnemar_p_two_sided"] for k in sec_keys})
    for k in sec_keys:
        overall_cmp[k]["holm_perm_p"] = sec_holm_perm[k]
        overall_cmp[k]["holm_mcnemar_p"] = sec_holm_mcn[k]

    strata_defs = {
        "deck:bd2": [t for t in ordered if t["spec"]["learner_deck"] == "bd2"],
        "deck:xingta": [t for t in ordered if t["spec"]["learner_deck"] == "xingta"],
        "seat:P1": [t for t in ordered if t["spec"]["seat"] == 1],
        "seat:P2": [t for t in ordered if t["spec"]["seat"] == 2],
        "turn:first": [t for t in ordered if t["spec"]["turn_order"] == "first"],
        "turn:second": [t for t in ordered if t["spec"]["turn_order"] == "second"],
        "opp:selfplay": [t for t in ordered if t["spec"]["opponent_mode"] == "selfplay"],
        "opp:heuristic": [t for t in ordered if t["spec"]["opponent_mode"] == "heuristic"],
        "heuristic:bd2": [t for t in ordered if t["spec"]["opponent_mode"] == "heuristic" and t["spec"]["learner_deck"] == "bd2"],
        "heuristic:xingta": [t for t in ordered if t["spec"]["opponent_mode"] == "heuristic" and t["spec"]["learner_deck"] == "xingta"],
        "selfplay:bd2": [t for t in ordered if t["spec"]["opponent_mode"] == "selfplay" and t["spec"]["learner_deck"] == "bd2"],
        "selfplay:xingta": [t for t in ordered if t["spec"]["opponent_mode"] == "selfplay" and t["spec"]["learner_deck"] == "xingta"],
    }
    strat_cmp: dict[str, dict[str, Any]] = {}
    for s_idx, (sname, subset) in enumerate(strata_defs.items()):
        strat_cmp[sname] = {}
        for c_idx, (hi, lo) in enumerate(comparisons):
            strat_cmp[sname][f"{hi}_vs_{lo}"] = analyze_pair_comparison(
                subset, hi, lo, n_boot=10000, n_perm=10000, seed=479100 + s_idx * 30 + c_idx * 5, stratified=True,
            )

    main_8_strata = ["deck:bd2", "deck:xingta", "seat:P1", "seat:P2", "turn:first", "turn:second", "opp:selfplay", "opp:heuristic"]
    for cname in ("R47_0002_vs_R47_0001", "R47_0002_vs_R45", "R47_0001_vs_R45"):
        hp = holm_bonferroni({s: strat_cmp[s][cname]["perm_p_two_sided"] for s in main_8_strata})
        hm = holm_bonferroni({s: strat_cmp[s][cname]["mcnemar_p_two_sided"] for s in main_8_strata})
        for s in main_8_strata:
            strat_cmp[s][cname]["holm_perm_p"] = hp[s]
            strat_cmp[s][cname]["holm_mcnemar_p"] = hm[s]

    # 6. Execution & replay integrity audit
    exec_audit = {tag: agg_execution_integrity(ordered, tag) for tag in ("R45", "R47_0001", "R47_0002")}
    tech_pass = all(
        ex["games"] == 2048
        and ex["terminated"] == 2048
        and ex["truncated"] == 0
        and ex["exceptions"] == 0
        and ex["replay_passed"] == 2048
        and ex["illegal_actions"] == 0
        and ex["unknown_effects"] == 0
        and ex["receipt_errors"] == 0
        and ex["ownership_errors"] == 0
        and ex["chain_ok"] == 2048
        for ex in exec_audit.values()
    )

    # 7. Verify ALL 8 checkpoints AFTER evaluation
    ckpt_after = verify_all_checkpoints(temp_root)
    all_ckpt_ok = ckpt_before["all_8_match"] and ckpt_after["all_8_match"]

    # Determine final verdict strictly per pre-registered criteria
    prim_all = overall_cmp["R47_0002_vs_R47_0001"]
    prim_heu = strat_cmp["opp:heuristic"]["R47_0002_vs_R47_0001"]
    severe_strat_reg = any(
        strat_cmp[s]["R47_0002_vs_R47_0001"]["boot_95ci"][1] < 0.0
        and strat_cmp[s]["R47_0002_vs_R47_0001"]["holm_perm_p"] < 0.05
        for s in main_8_strata
    )
    if not (tech_pass and all_ckpt_ok):
        verdict = "BLOCKED"
    elif (
        prim_all["boot_95ci"][0] > 0.0
        and prim_all["perm_p_two_sided"] < 0.05
        and prim_all["mcnemar_p_two_sided"] < 0.05
        and not severe_strat_reg
    ):
        verdict = "PASS"
    else:
        verdict = "PARTIAL"

    # 8. Save all required JSON deliverables
    (out_dir / "paired-results.json").write_text(json.dumps(ordered, separators=(",", ":")), encoding="utf-8")
    (out_dir / "stratified-results.json").write_text(json.dumps(strat_cmp, indent=2), encoding="utf-8")
    (out_dir / "bootstrap-results.json").write_text(
        json.dumps({
            "bootstrap_resamples": 10000,
            "method": "paired_stratified_game_level_bootstrap",
            "overall": {k: {fk: v[fk] for fk in ("delta_score", "delta_pp", "boot_mean", "boot_std", "boot_95ci", "boot_95ci_pp")} for k, v in overall_cmp.items()},
            "heuristic_only": {k: {fk: v[fk] for fk in ("delta_score", "delta_pp", "boot_mean", "boot_std", "boot_95ci", "boot_95ci_pp")} for k, v in strat_cmp["opp:heuristic"].items()},
        }, indent=2),
        encoding="utf-8",
    )
    (out_dir / "statistical-tests.json").write_text(
        json.dumps({"overall": overall_cmp, "heuristic_only": strat_cmp["opp:heuristic"]}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "replay-audit.json").write_text(
        json.dumps({"technical_integrity_pass": tech_pass, "by_model": exec_audit}, indent=2),
        encoding="utf-8",
    )
    ckpt_prot = {"all_unchanged": all_ckpt_ok, "before": ckpt_before, "after": ckpt_after}
    (out_dir / "checkpoint-protection.json").write_text(json.dumps(ckpt_prot, indent=2), encoding="utf-8")

    summary = {
        "stage": "R47-C-2-Eval",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": elapsed_sec,
        "verdict": verdict,
        "technical_integrity_pass": tech_pass,
        "all_8_checkpoints_unchanged": all_ckpt_ok,
        "severe_stratified_regression": severe_strat_reg,
        "provenance": prov,
        "config_sha256": cfg_sha,
        "paired_conditions_completed": len(ordered),
        "total_natural_games_completed": sum(ex["games"] for ex in exec_audit.values()),
        "overall_comparisons": overall_cmp,
        "heuristic_comparisons": strat_cmp["opp:heuristic"],
        "bd2_all_0002_vs_0001": strat_cmp["deck:bd2"]["R47_0002_vs_R47_0001"],
        "bd2_heuristic_0002_vs_0001": strat_cmp["heuristic:bd2"]["R47_0002_vs_R47_0001"],
        "execution_integrity": exec_audit,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 9. Write all 8 Markdown reports
    write_markdown_reports(out_dir, summary, overall_cmp, strat_cmp, exec_audit, model_manifest, ckpt_prot, eval_cfg)

    # 10. Independently verify actual files on disk for manifest.json & SHA256SUMS.txt
    raw_counts = {
        tag: len(list((out_dir / "raw-games" / tag).glob("*.json")))
        for tag in ("R45", "R47_0001", "R47_0002")
    }
    assert all(c == 2048 for c in raw_counts.values()), f"Raw file count mismatch: {raw_counts}"
    total_raw_files = sum(raw_counts.values())
    assert total_raw_files == 6144

    top_files = [
        "evaluation-config.json",
        "seed-manifest.json",
        "model-manifest.json",
        "paired-results.json",
        "stratified-results.json",
        "bootstrap-results.json",
        "statistical-tests.json",
        "replay-audit.json",
        "checkpoint-protection.json",
        "summary.json",
        "independent-evaluation-report.md",
        "overall-performance.md",
        "paired-statistical-analysis.md",
        "stratified-performance.md",
        "bd2-analysis.md",
        "model-comparison.md",
        "execution-integrity-audit.md",
        "checkpoint-protection.md",
    ]
    files_meta = []
    sha_lines = []
    for fn in top_files:
        p = out_dir / fn
        assert p.exists(), f"Missing deliverable: {fn}"
        h = sha256_file(p)
        files_meta.append({"path": fn, "sha256": h, "size_bytes": p.stat().st_size})
        sha_lines.append(f"{h}  {fn}")

    manifest = {
        "stage": "R47-C-2-Eval",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": verdict,
        "provenance": prov,
        "config_sha256": cfg_sha,
        "paired_conditions_logged": len(ordered),
        "raw_game_files_by_model": raw_counts,
        "total_raw_game_files": total_raw_files,
        "top_level_files": files_meta,
    }
    man_p = out_dir / "manifest.json"
    man_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sha_lines.append(f"{sha256_file(man_p)}  manifest.json")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    print("\n=== WS-AI R47-C-2-EVAL SUMMARY ===")
    print(json.dumps({
        "verdict": verdict,
        "technical_integrity_pass": tech_pass,
        "all_8_checkpoints_unchanged": all_ckpt_ok,
        "elapsed_sec": elapsed_sec,
        "raw_counts": raw_counts,
        "overall_0002_vs_0001": prim_all,
        "heuristic_0002_vs_0001": prim_heu,
        "overall_0002_vs_R45": overall_cmp["R47_0002_vs_R45"],
        "heuristic_0002_vs_R45": strat_cmp["opp:heuristic"]["R47_0002_vs_R45"],
        "overall_0001_vs_R45": overall_cmp["R47_0001_vs_R45"],
        "heuristic_0001_vs_R45": strat_cmp["opp:heuristic"]["R47_0001_vs_R45"],
        "bd2_all_0002_vs_0001": strat_cmp["deck:bd2"]["R47_0002_vs_R47_0001"],
        "bd2_heuristic_0002_vs_0001": strat_cmp["heuristic:bd2"]["R47_0002_vs_R47_0001"],
    }, indent=2))


if __name__ == "__main__":
    main()
