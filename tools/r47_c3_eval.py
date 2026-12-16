"""WS-AI R47-C-3-Eval: Dual-Track Independent Competitive Evaluation.

Track 1 (Primary):     2,048 paired conditions (16-cell x 128), category_mix_eps = 0.05, seeds 4800001..4802048 (6,144 games)
Track 2 (Exploratory):   512 paired conditions (16-cell x  32), category_mix_eps = 0.00, seeds 4802049..4802560 (1,536 games)

Models (frozen, strict=True, torch.inference_mode()):
  - R45      : r45_bc_best.pt
  - R47_0002 : r47_ppo_update_0002_candidate.pt
  - R47_0003 : r47_ppo_update_0003_candidate.pt

NEVER mixes eps=0.05 and eps=0.0 statistics. ZERO training, ZERO backward(), ZERO optimizer.step().
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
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
import r47_c2_eval as c2e  # noqa: E402
import r47_c3_collect as c3c  # noqa: E402
import r47_pilot_collect as r47c  # noqa: E402
import r47b_critic_warmup as r47b  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402

EXPECTED_EVAL_MODELS = {
    "R45": (Path("r45") / "r45_bc_best.pt", "2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe"),
    "R47_0002": (Path("r47") / "R47-C-2" / "checkpoints" / "r47_ppo_update_0002_candidate.pt", "db62414ec5fdb4b72c861386419e4b04eff3543be01fb4fb624325ed75e9e39c"),
    "R47_0003": (Path("r47") / "R47-C-3" / "checkpoints" / "r47_ppo_update_0003_candidate.pt", "9432d6f0f335ed8172a1e26e81f628f6a89315e6b08da2325772ba279ea8b7f0"),
}

ALL_9_CHECKPOINTS = {
    **c2e.ALL_HISTORICAL_CHECKPOINTS,
    "r47_ppo_update_0003_candidate.pt": (
        Path("r47") / "R47-C-3" / "checkpoints" / "r47_ppo_update_0003_candidate.pt",
        "9432d6f0f335ed8172a1e26e81f628f6a89315e6b08da2325772ba279ea8b7f0",
    ),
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


def verify_all_9_checkpoints(temp_root: Path) -> dict[str, Any]:
    out = {}
    all_ok = True
    for name, (rel_p, exp_sha) in ALL_9_CHECKPOINTS.items():
        p = temp_root / rel_p
        exists = p.exists()
        act = sha256_file(p) if exists else None
        ok = exists and (act == exp_sha)
        if not ok:
            all_ok = False
        out[name] = {
            "path": str(p), "exists": exists, "expected_sha256": exp_sha,
            "actual_sha256": act, "size_bytes": p.stat().st_size if exists else 0, "match": ok,
        }
    return {"all_9_match": all_ok, "checkpoints": out}


def collect_all_historical_seeds(temp_root: Path) -> tuple[set[int], dict[str, Any]]:
    hist, sources = c3c.collect_all_3728_historical_seeds(temp_root)
    # Add R47-C-3-Data (4790001..4791024)
    c3d_m = temp_root / "r47" / "R47-C-3-Data" / "manifest.json"
    if c3d_m.exists():
        obj = json.loads(c3d_m.read_text(encoding="utf-8"))
        s = {int(e["seed"]) for e in obj.get("episodes", [])}
        hist.update(s)
        sources["R47-C-3-Data"] = {"path": str(c3d_m), "count": len(s), "min_seed": min(s), "max_seed": max(s)}
    # Add R47-C-3 smoke 8 games (4799001..4799008)
    c3s_p = temp_root / "r47" / "R47-C-3" / "smoke-test-8games.json"
    if c3s_p.exists():
        obj = json.loads(c3s_p.read_text(encoding="utf-8"))
        s = {int(g["seed"]) for g in obj.get("games", [])}
        hist.update(s)
        sources["R47-C-3-smoke8"] = {"path": str(c3s_p), "count": len(s), "min_seed": min(s), "max_seed": max(s)}
    return hist, sources


def build_balanced_schedule(per_cell: int, base_seed: int, prefix: str) -> list[dict[str, Any]]:
    cells = []
    for deck_pair in (["bd2", "xingta"], ["xingta", "bd2"]):
        for seat in (1, 2):
            for first in (1, 2):
                for opp_mode in ("selfplay", "heuristic"):
                    cells.append((deck_pair, seat, 3 - seat, first, opp_mode))
    assert len(cells) == 16
    schedule = []
    idx = 0
    for cell_id, (deck_pair, seat, opp_seat, first, opp_mode) in enumerate(cells, start=1):
        learner_deck = deck_pair[seat - 1]
        for _ in range(per_cell):
            idx += 1
            schedule.append({
                "pair_id": f"{prefix}-{idx:04d}",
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
    assert len(schedule) == 16 * per_cell
    return schedule


# Worker globals
_W_DB = None
_W_DECKS = None
_W_MODELS: dict[str, arena.ArenaNet] = {}
_W_SHAS: dict[str, str] = {}
_W_OUT_DIR: Path | None = None
_W_TRACK: str = "eps005"
_W_MIX_EPS: float = 0.05


def _init_worker(
    game_root_str: str,
    model_paths: dict[str, str],
    model_shas: dict[str, str],
    out_dir_str: str,
    track_name: str,
    mix_eps: float,
) -> None:
    global _W_DB, _W_DECKS, _W_MODELS, _W_SHAS, _W_OUT_DIR, _W_TRACK, _W_MIX_EPS
    torch.set_num_threads(1)
    gr = Path(game_root_str)
    _W_OUT_DIR = Path(out_dir_str)
    _W_TRACK = track_name
    _W_MIX_EPS = float(mix_eps)
    _W_SHAS = dict(model_shas)
    _W_DB = cards.CardDB(gr / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    _W_DECKS = arena.load_decks(_W_DB, gr, ["bd2", "xingta"])
    dsig = arena.effect_fingerprint(_W_DB, _W_DECKS)
    _W_MODELS = {tag: c2e.strict_load_model(Path(pstr), dsig)[0] for tag, pstr in model_paths.items()}


@torch.inference_mode()
def _run_one_model(spec: dict[str, Any], tag: str) -> dict[str, Any]:
    model = _W_MODELS[tag]
    ckpt_sha = _W_SHAS[tag]
    ep_id = f"R47C3E-{_W_TRACK}-{tag}-{spec['pair_id'].split('-')[1]}"
    seat = int(spec["seat"])
    job = gate.layered_v2_job(
        ep_id, _W_DECKS, spec["decks"],
        seed=int(spec["seed"]), seat=seat, first=int(spec["first"]),
        opponent_mode=spec["opponent_mode"], model=model, db=_W_DB,
        checkpoint_sha=ckpt_sha, category_mix_eps=_W_MIX_EPS,
    )
    rec = gate.collect_layered_v2(job, _W_DB, _W_DECKS, model, capture=False)
    raw_path = _W_OUT_DIR / "raw-games" / _W_TRACK / tag / f"{ep_id}.json"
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

    cat_counts = Counter()
    cat_receipt_ok = Counter()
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
        cats = r.get("categories") or []
        if 0 <= idx < len(cats):
            cid = int(cats[idx])
            cname = arena.ACTION_CATEGORIES[cid] if 0 <= cid < len(arena.ACTION_CATEGORIES) else f"cat_{cid}"
            cat_counts[cname] += 1
            if r.get("receipt") is True:
                cat_receipt_ok[cname] += 1

    winner = rec.get("winner")
    if winner == seat:
        score, outcome = 1.0, "win"
    elif winner == 3 - seat:
        score, outcome = 0.0, "loss"
    else:
        score, outcome = 0.5, "draw"

    lv2 = rec["layered_v2"]
    return {
        "episode_id": ep_id,
        "raw_path": f"raw-games/{_W_TRACK}/{tag}/{ep_id}.json",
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
        "category_actions": dict(cat_counts),
        "category_actions_receipt_ok": dict(cat_receipt_ok),
    }


def _run_one_triplet(spec: dict[str, Any]) -> dict[str, Any]:
    r45 = _run_one_model(spec, "R45")
    r47_2 = _run_one_model(spec, "R47_0002")
    r47_3 = _run_one_model(spec, "R47_0003")
    return {
        "spec": spec,
        "R45": r45,
        "R47_0002": r47_2,
        "R47_0003": r47_3,
        "delta_0003_vs_0002": r47_3["score"] - r47_2["score"],
        "delta_0003_vs_r45": r47_3["score"] - r45["score"],
        "delta_0002_vs_r45": r47_2["score"] - r45["score"],
    }


def agg_track_execution(triplets: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    items = [t[tag] for t in triplets]
    cc = Counter()
    cc_ok = Counter()
    for it in items:
        cc.update(it["category_actions"])
        cc_ok.update(it["category_actions_receipt_ok"])
    lp_errs = [x["max_logp_err"] for x in items if x["max_logp_err"] is not None]
    return {
        "model": tag,
        "games": len(items),
        "terminated": sum(1 for x in items if x["terminated"]),
        "truncated": sum(1 for x in items if x["truncated"]),
        "exceptions": sum(1 for x in items if x["exception"] is not None),
        "admitted": sum(1 for x in items if x["admitted"]),
        "replay_passed": sum(1 for x in items if x["replay_success"]),
        "max_replay_logp_err": max(lp_errs) if lp_errs else None,
        "unknown_effects": sum(x["unknown_effects"] for x in items),
        "illegal_actions": sum(x["illegal_actions"] for x in items),
        "receipt_errors": sum(x["receipt_errors"] for x in items),
        "ownership_errors": sum(x["ownership_errors"] for x in items),
        "chain_ok": sum(1 for x in items if x["chain_ok"]),
        "total_actor_rows": sum(x["actor_rows"] for x in items),
        "category_actions": dict(cc),
        "category_actions_receipt_ok": dict(cc_ok),
    }


def run_track(
    track_name: str,
    mix_eps: float,
    schedule: list[dict[str, Any]],
    game_root: Path,
    model_paths: dict[str, str],
    model_shas: dict[str, str],
    out_dir: Path,
    workers: int,
    boot_seed_base: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    n_pairs = len(schedule)
    results_by_pair: dict[str, dict[str, Any]] = {}
    done = 0
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(game_root), model_paths, model_shas, str(out_dir), track_name, mix_eps),
    ) as ex:
        futs = [ex.submit(_run_one_triplet, spec) for spec in schedule]
        for fut in as_completed(futs):
            res = fut.result()
            results_by_pair[res["spec"]["pair_id"]] = res
            done += 1
            bad_rep = not (res["R45"]["replay_success"] and res["R47_0002"]["replay_success"] and res["R47_0003"]["replay_success"])
            if done % 128 == 0 or done == n_pairs or bad_rep:
                print(
                    f"[{track_name} {done:04d}/{n_pairs} {res['spec']['pair_id']} {res['spec']['opponent_mode']}] "
                    f"r45={res['R45']['outcome']} r47_2={res['R47_0002']['outcome']} r47_3={res['R47_0003']['outcome']} "
                    f"wall={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
    ordered = [results_by_pair[s["pair_id"]] for s in schedule]
    elapsed = round(time.perf_counter() - t0, 2)

    comparisons = [("R47_0003", "R47_0002"), ("R47_0003", "R45"), ("R47_0002", "R45")]
    overall_cmp = {}
    for i, (hi, lo) in enumerate(comparisons):
        overall_cmp[f"{hi}_vs_{lo}"] = c2e.analyze_pair_comparison(
            ordered, hi, lo, n_boot=10000, n_perm=10000, seed=boot_seed_base + i * 10, stratified=True,
        )
    sec_keys = ["R47_0003_vs_R45", "R47_0002_vs_R45"]
    hp_sec = c2e.holm_bonferroni({k: overall_cmp[k]["perm_p_two_sided"] for k in sec_keys})
    hm_sec = c2e.holm_bonferroni({k: overall_cmp[k]["mcnemar_p_two_sided"] for k in sec_keys})
    for k in sec_keys:
        overall_cmp[k]["holm_perm_p"] = hp_sec[k]
        overall_cmp[k]["holm_mcnemar_p"] = hm_sec[k]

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
            strat_cmp[sname][f"{hi}_vs_{lo}"] = c2e.analyze_pair_comparison(
                subset, hi, lo, n_boot=10000, n_perm=10000, seed=boot_seed_base + 100 + s_idx * 30 + c_idx * 5, stratified=True,
            )

    main_8 = ["deck:bd2", "deck:xingta", "seat:P1", "seat:P2", "turn:first", "turn:second", "opp:selfplay", "opp:heuristic"]
    for cname in ("R47_0003_vs_R47_0002", "R47_0003_vs_R45", "R47_0002_vs_R45"):
        hp = c2e.holm_bonferroni({s: strat_cmp[s][cname]["perm_p_two_sided"] for s in main_8})
        hm = c2e.holm_bonferroni({s: strat_cmp[s][cname]["mcnemar_p_two_sided"] for s in main_8})
        for s in main_8:
            strat_cmp[s][cname]["holm_perm_p"] = hp[s]
            strat_cmp[s][cname]["holm_mcnemar_p"] = hm[s]

    exec_audit = {tag: agg_track_execution(ordered, tag) for tag in ("R45", "R47_0002", "R47_0003")}
    tech_pass = all(
        ex["games"] == n_pairs and ex["terminated"] == n_pairs and ex["truncated"] == 0
        and ex["exceptions"] == 0 and ex["replay_passed"] == n_pairs
        and ex["illegal_actions"] == 0 and ex["unknown_effects"] == 0
        and ex["receipt_errors"] == 0 and ex["ownership_errors"] == 0 and ex["chain_ok"] == n_pairs
        for ex in exec_audit.values()
    )
    severe_reg = any(
        strat_cmp[s]["R47_0003_vs_R47_0002"]["boot_95ci"][1] < 0.0
        and strat_cmp[s]["R47_0003_vs_R47_0002"]["holm_perm_p"] < 0.05
        for s in main_8
    )
    return {
        "track": track_name,
        "category_mix_eps": mix_eps,
        "n_pairs": n_pairs,
        "elapsed_sec": elapsed,
        "technical_integrity_pass": tech_pass,
        "severe_stratified_regression": severe_reg,
        "ordered": ordered,
        "overall": overall_cmp,
        "stratified": strat_cmp,
        "execution": exec_audit,
    }


def _fmt_row(label: str, d: dict[str, Any]) -> str:
    hp = d.get("holm_perm_p", "—")
    hm = d.get("holm_mcnemar_p", "—")
    return (
        f"| {label} | `{d['n_pairs']}` | `{d['hi_score_rate']*100:.2f}%` | `{d['lo_score_rate']*100:.2f}%` | "
        f"`{d['delta_pp']:+.2f} pp` | `[{d['boot_95ci_pp'][0]:+.2f}, {d['boot_95ci_pp'][1]:+.2f}] pp` | "
        f"`{d['perm_p_two_sided']:.4f}` | `{d['mcnemar_p_two_sided']:.4f}` | `{hp}` / `{hm}` |"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="WS-AI R47-C-3-Eval Dual-Track Independent Evaluation")
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
    ap.add_argument("--temp-root", default=r"D:\temp\ws-d11-native-9bfda18")
    ap.add_argument("--out-dir", default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-C-3-Eval")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.set_num_threads(1)

    game_root = Path(args.game_root).resolve()
    temp_root = Path(args.temp_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    for trk in ("eps005", "eps000"):
        for tag in ("R45", "R47_0002", "R47_0003"):
            (out_dir / "raw-games" / trk / tag).mkdir(parents=True, exist_ok=True)

    prov = git_provenance()
    ckpt_before = verify_all_9_checkpoints(temp_root)
    assert ckpt_before["all_9_match"], "Pre-eval 9-checkpoint integrity check FAILED!"

    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, game_root, ["bd2", "xingta"])
    dsig = arena.effect_fingerprint(db, decks)

    model_paths, model_shas, model_meta = {}, {}, {}
    for tag, (rel_p, exp_sha) in EXPECTED_EVAL_MODELS.items():
        mp = temp_root / rel_p
        sha = sha256_file(mp)
        assert sha == exp_sha
        m, _ = c2e.strict_load_model(mp, dsig)
        w_sha = gate.weights(m)
        model_paths[tag] = str(mp)
        model_shas[tag] = sha
        model_meta[tag] = {
            "path": str(mp), "sha256": sha, "size_bytes": mp.stat().st_size,
            "policy_version_eps005": rlc.policy_version_tag(m.policy_arch_version, w_sha, 0.05),
            "policy_version_eps000": rlc.policy_version_tag(m.policy_arch_version, w_sha, 0.0),
            "fingerprints": r47b.module_fingerprints(m),
        }
    (out_dir / "model-manifest.json").write_text(json.dumps({"stage": "R47-C-3-Eval", "models": model_meta}, indent=2), encoding="utf-8")

    # Seed isolation check against ALL 4,760 historical seeds
    hist_seeds, hist_sources = collect_all_historical_seeds(temp_root)
    sched_005 = build_balanced_schedule(per_cell=128, base_seed=4800001, prefix="P05")
    sched_000 = build_balanced_schedule(per_cell=32, base_seed=4802049, prefix="P00")
    s05 = {s["seed"] for s in sched_005}
    s00 = {s["seed"] for s in sched_000}
    assert len(hist_seeds & s05) == 0 and len(hist_seeds & s00) == 0 and len(s05 & s00) == 0

    (out_dir / "seed-manifest.json").write_text(
        json.dumps({
            "stage": "R47-C-3-Eval",
            "primary_eps005_seeds": [4800001, 4802048], "primary_count": 2048,
            "exploratory_eps000_seeds": [4802049, 4802560], "exploratory_count": 512,
            "historical_seeds_checked": len(hist_seeds), "overlap": 0,
            "historical_sources": hist_sources,
        }, indent=2),
        encoding="utf-8",
    )

    eval_cfg = {
        "stage": "R47-C-3-Eval",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": prov,
        "models": {k: {"path": model_paths[k], "sha256": model_shas[k]} for k in ("R45", "R47_0002", "R47_0003")},
        "primary_track": {"pairs": 2048, "games": 6144, "category_mix_eps": 0.05, "seed_range": [4800001, 4802048]},
        "exploratory_track": {"pairs": 512, "games": 1536, "category_mix_eps": 0.0, "seed_range": [4802049, 4802560]},
        "tracks_strictly_separated": True,
        "workers": args.workers,
    }
    cfg_p = out_dir / "evaluation-config.json"
    cfg_p.write_text(json.dumps(eval_cfg, indent=2), encoding="utf-8")
    cfg_sha = sha256_file(cfg_p)

    # Execute Track 1 (Primary eps=0.05, 2,048 pairs) and Track 2 (Exploratory eps=0.0, 512 pairs)
    t1 = run_track("eps005", 0.05, sched_005, game_root, model_paths, model_shas, out_dir, args.workers, 480900)
    t2 = run_track("eps000", 0.00, sched_000, game_root, model_paths, model_shas, out_dir, args.workers, 481900)

    ckpt_after = verify_all_9_checkpoints(temp_root)
    all_9_ok = ckpt_before["all_9_match"] and ckpt_after["all_9_match"]
    tech_pass = t1["technical_integrity_pass"] and t2["technical_integrity_pass"] and all_9_ok

    prim = t1["overall"]["R47_0003_vs_R47_0002"]
    if not tech_pass:
        verdict = "BLOCKED"
    elif prim["boot_95ci"][0] > 0.0 and prim["perm_p_two_sided"] < 0.05 and prim["mcnemar_p_two_sided"] < 0.05 and not t1["severe_stratified_regression"]:
        verdict = "PASS"
    else:
        verdict = "PARTIAL"

    # Save JSON data files
    (out_dir / "paired-results-eps005.json").write_text(json.dumps(t1["ordered"], separators=(",", ":")), encoding="utf-8")
    (out_dir / "paired-results-eps000.json").write_text(json.dumps(t2["ordered"], separators=(",", ":")), encoding="utf-8")
    (out_dir / "stratified-results-eps005.json").write_text(json.dumps(t1["stratified"], indent=2), encoding="utf-8")
    (out_dir / "stratified-results-eps000.json").write_text(json.dumps(t2["stratified"], indent=2), encoding="utf-8")

    now_utc = datetime.now(timezone.utc).isoformat()
    total_elapsed = round(time.perf_counter() - t_all, 2)

    # Write all 9 required Markdown reports
    p_3_2 = t1["overall"]["R47_0003_vs_R47_0002"]
    p_3_45 = t1["overall"]["R47_0003_vs_R45"]
    p_2_45 = t1["overall"]["R47_0002_vs_R45"]
    h_3_2 = t1["stratified"]["opp:heuristic"]["R47_0003_vs_R47_0002"]
    h_3_45 = t1["stratified"]["opp:heuristic"]["R47_0003_vs_R45"]
    h_2_45 = t1["stratified"]["opp:heuristic"]["R47_0002_vs_R45"]

    e0_3_2 = t2["overall"]["R47_0003_vs_R47_0002"]
    e0_3_45 = t2["overall"]["R47_0003_vs_R45"]
    e0_h_3_2 = t2["stratified"]["opp:heuristic"]["R47_0003_vs_R47_0002"]
    e0_h_3_45 = t2["stratified"]["opp:heuristic"]["R47_0003_vs_R45"]

    (out_dir / "overall-performance.md").write_text(
        f"# WS-AI R47-C-3-Eval — Overall Performance (Primary Track `eps=0.05`, 2,048 Pairs)\n\n"
        f"- **Verdict**: **{verdict}** (`technical_integrity_pass = {tech_pass}`)\n\n"
        f"| Model | Wins | Losses | Draws | Overall Rate (`2048`) | Heuristic (`1024`) | Self-play (`1024`) |\n|---|---:|---:|---:|---:|---:|---:|\n"
        f"| `R45` | `{p_3_45['lo_wins']}` | `{p_3_45['lo_losses']}` | `{p_3_45['lo_draws']}` | `{p_3_45['lo_score_rate']*100:.2f}%` | `{h_3_45['lo_score_rate']*100:.2f}%` | `{t1['stratified']['opp:selfplay']['R47_0003_vs_R45']['lo_score_rate']*100:.2f}%` |\n"
        f"| `R47_0002` | `{p_3_2['lo_wins']}` | `{p_3_2['lo_losses']}` | `{p_3_2['lo_draws']}` | `{p_3_2['lo_score_rate']*100:.2f}%` | `{h_3_2['lo_score_rate']*100:.2f}%` | `{t1['stratified']['opp:selfplay']['R47_0003_vs_R47_0002']['lo_score_rate']*100:.2f}%` |\n"
        f"| `R47_0003` | `{p_3_2['hi_wins']}` | `{p_3_2['hi_losses']}` | `{p_3_2['hi_draws']}` | `{p_3_2['hi_score_rate']*100:.2f}%` | `{h_3_2['hi_score_rate']*100:.2f}%` | `{t1['stratified']['opp:selfplay']['R47_0003_vs_R47_0002']['hi_score_rate']*100:.2f}%` |\n",
        encoding="utf-8",
    )

    (out_dir / "paired-statistical-analysis.md").write_text(
        f"# WS-AI R47-C-3-Eval — Paired Statistical Analysis (Primary Track `eps=0.05`)\n\n"
        f"## A. Overall (2,048 Paired Conditions)\n\n"
        f"| Comparison | Pairs | Hi Rate | Lo Rate | Paired Delta | 95% Paired Boot CI | Perm p | McNemar p | Holm (Perm / McN) |\n|---|---:|---:|---:|---:|---|---:|---:|---|\n"
        f"{_fmt_row('Primary: R47_0003 vs R47_0002', p_3_2)}\n"
        f"{_fmt_row('Secondary: R47_0003 vs R45', p_3_45)}\n"
        f"{_fmt_row('Secondary: R47_0002 vs R45', p_2_45)}\n\n"
        f"## B. Heuristic Only (1,024 Paired Conditions)\n\n"
        f"| Comparison | Pairs | Hi Rate | Lo Rate | Paired Delta | 95% Paired Boot CI | Perm p | McNemar p | Holm (Perm / McN) |\n|---|---:|---:|---:|---:|---|---:|---:|---|\n"
        f"{_fmt_row('Heuristic: R47_0003 vs R47_0002', h_3_2)}\n"
        f"{_fmt_row('Heuristic: R47_0003 vs R45', h_3_45)}\n"
        f"{_fmt_row('Heuristic: R47_0002 vs R45', h_2_45)}\n",
        encoding="utf-8",
    )

    strata_order = [
        "deck:bd2", "deck:xingta", "seat:P1", "seat:P2",
        "turn:first", "turn:second", "opp:selfplay", "opp:heuristic",
        "heuristic:bd2", "heuristic:xingta", "selfplay:bd2", "selfplay:xingta",
    ]
    r_32 = "\n".join(_fmt_row(s, t1["stratified"][s]["R47_0003_vs_R47_0002"]) for s in strata_order)
    r_345 = "\n".join(_fmt_row(s, t1["stratified"][s]["R47_0003_vs_R45"]) for s in strata_order)
    (out_dir / "stratified-performance.md").write_text(
        f"# WS-AI R47-C-3-Eval — Stratified Performance (`eps=0.05`)\n\n"
        f"## 1. R47_0003 vs R47_0002\n\n"
        f"| Stratum | Pairs | R47_0003 | R47_0002 | Paired Delta | 95% Paired Boot CI | Perm p | McNemar p | Holm (Perm / McN) |\n|---|---:|---:|---:|---:|---|---:|---:|---|\n{r_32}\n\n"
        f"## 2. R47_0003 vs R45\n\n"
        f"| Stratum | Pairs | R47_0003 | R45 | Paired Delta | 95% Paired Boot CI | Perm p | McNemar p | Holm (Perm / McN) |\n|---|---:|---:|---:|---:|---|---:|---:|---|\n{r_345}\n",
        encoding="utf-8",
    )

    key_cats = ["main_play_char", "main_play_event", "main_use_act", "main_move", "main_pass", "attack_front", "attack_side"]
    act_rows_05 = []
    act_rows_00 = []
    for tag in ("R45", "R47_0002", "R47_0003"):
        c05 = t1["execution"][tag]["category_actions"]
        c00 = t2["execution"][tag]["category_actions"]
        act_rows_05.append(f"| `{tag}` | " + " | ".join(f"`{c05.get(k, 0)}`" for k in key_cats) + " |")
        act_rows_00.append(f"| `{tag}` | " + " | ".join(f"`{c00.get(k, 0)}`" for k in key_cats) + " |")
    hdr = "| Model | " + " | ".join(f"`{k}`" for k in key_cats) + " |"
    sep = "|---|" + "|".join("---:" for _ in key_cats) + "|"
    (out_dir / "action-usage-analysis.md").write_text(
        f"# WS-AI R47-C-3-Eval — Action Usage Analysis\n\n"
        f"## 1. Primary Track (`eps=0.05`, 2,048 games per model)\n\n{hdr}\n{sep}\n" + "\n".join(act_rows_05) + "\n\n"
        f"## 2. Exploratory Track (`eps=0.0`, 512 games per model)\n\n{hdr}\n{sep}\n" + "\n".join(act_rows_00) + "\n",
        encoding="utf-8",
    )

    bd2_a = t1["stratified"]["deck:bd2"]["R47_0003_vs_R47_0002"]
    bd2_h = t1["stratified"]["heuristic:bd2"]["R47_0003_vs_R47_0002"]
    bd2_a45 = t1["stratified"]["deck:bd2"]["R47_0003_vs_R45"]
    bd2_h45 = t1["stratified"]["heuristic:bd2"]["R47_0003_vs_R45"]
    (out_dir / "bd2-analysis.md").write_text(
        f"# WS-AI R47-C-3-Eval — bd2 Analysis (`eps=0.05`)\n\n"
        f"| Subset | Comparison | Pairs | Hi Rate | Lo Rate | Delta | 95% Boot CI | Perm p | McNemar p |\n|---|---|---:|---:|---:|---:|---|---:|---:|\n"
        f"| All `bd2` | `R47_0003 vs R47_0002` | `{bd2_a['n_pairs']}` | `{bd2_a['hi_score_rate']*100:.2f}%` | `{bd2_a['lo_score_rate']*100:.2f}%` | `{bd2_a['delta_pp']:+.2f} pp` | `[{bd2_a['boot_95ci_pp'][0]:+.2f}, {bd2_a['boot_95ci_pp'][1]:+.2f}] pp` | `{bd2_a['perm_p_two_sided']:.4f}` | `{bd2_a['mcnemar_p_two_sided']:.4f}` |\n"
        f"| All `bd2` | `R47_0003 vs R45` | `{bd2_a45['n_pairs']}` | `{bd2_a45['hi_score_rate']*100:.2f}%` | `{bd2_a45['lo_score_rate']*100:.2f}%` | `{bd2_a45['delta_pp']:+.2f} pp` | `[{bd2_a45['boot_95ci_pp'][0]:+.2f}, {bd2_a45['boot_95ci_pp'][1]:+.2f}] pp` | `{bd2_a45['perm_p_two_sided']:.4f}` | `{bd2_a45['mcnemar_p_two_sided']:.4f}` |\n"
        f"| Heuristic `bd2` | `R47_0003 vs R47_0002` | `{bd2_h['n_pairs']}` | `{bd2_h['hi_score_rate']*100:.2f}%` | `{bd2_h['lo_score_rate']*100:.2f}%` | `{bd2_h['delta_pp']:+.2f} pp` | `[{bd2_h['boot_95ci_pp'][0]:+.2f}, {bd2_h['boot_95ci_pp'][1]:+.2f}] pp` | `{bd2_h['perm_p_two_sided']:.4f}` | `{bd2_h['mcnemar_p_two_sided']:.4f}` |\n"
        f"| Heuristic `bd2` | `R47_0003 vs R45` | `{bd2_h45['n_pairs']}` | `{bd2_h45['hi_score_rate']*100:.2f}%` | `{bd2_h45['lo_score_rate']*100:.2f}%` | `{bd2_h45['delta_pp']:+.2f} pp` | `[{bd2_h45['boot_95ci_pp'][0]:+.2f}, {bd2_h45['boot_95ci_pp'][1]:+.2f}] pp` | `{bd2_h45['perm_p_two_sided']:.4f}` | `{bd2_h45['mcnemar_p_two_sided']:.4f}` |\n",
        encoding="utf-8",
    )

    (out_dir / "exploration-comparison.md").write_text(
        f"# WS-AI R47-C-3-Eval — Exploration Comparison (`eps=0.05` vs `eps=0.0`, Strictly Separated)\n\n"
        f"## 1. Exploratory Track (`eps=0.0`, 512 Pairs / 1,536 Games, Seeds `4802049..4802560`)\n\n"
        f"| Comparison | Pairs | Hi Rate | Lo Rate | Paired Delta | 95% Paired Boot CI | Perm p | McNemar p | Holm (Perm / McN) |\n|---|---:|---:|---:|---:|---|---:|---:|---|\n"
        f"{_fmt_row('Overall eps=0.0: R47_0003 vs R47_0002', e0_3_2)}\n"
        f"{_fmt_row('Overall eps=0.0: R47_0003 vs R45', e0_3_45)}\n"
        f"{_fmt_row('Heuristic eps=0.0: R47_0003 vs R47_0002', e0_h_3_2)}\n"
        f"{_fmt_row('Heuristic eps=0.0: R47_0003 vs R45', e0_h_3_45)}\n\n"
        f"## 2. Heuristic Win Rate: `eps=0.05` (1,024 pairs) vs `eps=0.0` (256 pairs)\n\n"
        f"| Model | Heuristic `eps=0.05` | Heuristic `eps=0.0` | Diff (`eps=0.0 - eps=0.05`) |\n|---|---:|---:|---:|\n"
        f"| `R45` | `{h_3_45['lo_score_rate']*100:.2f}%` | `{e0_h_3_45['lo_score_rate']*100:.2f}%` | `{(e0_h_3_45['lo_score_rate']-h_3_45['lo_score_rate'])*100:+.2f} pp` |\n"
        f"| `R47_0002` | `{h_3_2['lo_score_rate']*100:.2f}%` | `{e0_h_3_2['lo_score_rate']*100:.2f}%` | `{(e0_h_3_2['lo_score_rate']-h_3_2['lo_score_rate'])*100:+.2f} pp` |\n"
        f"| `R47_0003` | `{h_3_2['hi_score_rate']*100:.2f}%` | `{e0_h_3_2['hi_score_rate']*100:.2f}%` | `{(e0_h_3_2['hi_score_rate']-h_3_2['hi_score_rate'])*100:+.2f} pp` |\n",
        encoding="utf-8",
    )

    ex_rows = []
    for trk_label, trk in [("eps=0.05 (2048)", t1), ("eps=0.0 (512)", t2)]:
        for tag in ("R45", "R47_0002", "R47_0003"):
            ex = trk["execution"][tag]
            ex_rows.append(
                f"| `{trk_label}` | `{tag}` | `{ex['games']}` | `{ex['terminated']}` | `{ex['truncated']}` | `{ex['exceptions']}` | "
                f"`{ex['replay_passed']}` | `{ex['max_replay_logp_err']}` | `{ex['illegal_actions']}` | `{ex['unknown_effects']}` | "
                f"`{ex['receipt_errors']}` | `{ex['ownership_errors']}` | `{ex['chain_ok']}` |"
            )
    (out_dir / "execution-integrity-audit.md").write_text(
        f"# WS-AI R47-C-3-Eval — Execution & Replay Integrity Audit (7,680 Games)\n\n"
        f"- **Technical Integrity Pass**: **`{tech_pass}`**\n\n"
        f"| Track | Model | Games | Term | Trunc | Exc | Replay | Max LogP Err | Illegal | Unknown | Receipt | Owner | Chain |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        + "\n".join(ex_rows) + "\n",
        encoding="utf-8",
    )

    ck_rows = "\n".join(
        f"| `{k}` | `{v['size_bytes']}` | `{v['actual_sha256']}` | {'PASS' if v['match'] else 'FAIL'} |"
        for k, v in ckpt_after["checkpoints"].items()
    )
    (out_dir / "checkpoint-protection.md").write_text(
        f"# WS-AI R47-C-3-Eval — Checkpoint Protection Audit (All 9 Checkpoints)\n\n"
        f"- **All 9 Checkpoints Unchanged (Before & After)**: **`{all_9_ok}`**\n"
        f"- **Runner Provenance**: `{prov['runner_git_branch']}` @ `{prov['runner_git_sha']}` (`git_dirty={prov['git_dirty']}`)\n\n"
        f"| Checkpoint | Size (bytes) | SHA256 | Status |\n|---|---:|---|---|\n{ck_rows}\n",
        encoding="utf-8",
    )

    (out_dir / "independent-evaluation-report.md").write_text(
        f"# WS-AI R47-C-3-Eval — Independent Competitive Evaluation Report\n\n"
        f"- **Completed At (UTC)**: `{now_utc}` | **Elapsed**: `{total_elapsed} s`\n"
        f"- **Final Verdict**: **{verdict}** (`technical_integrity_pass = {tech_pass}`)\n"
        f"- **Primary Track (`eps=0.05`, 2,048 pairs / 6,144 games)**:\n"
        f"  - `R47_0003 vs R47_0002` (Overall): `{p_3_2['delta_pp']:+.2f} pp`, 95% CI `[{p_3_2['boot_95ci_pp'][0]:+.2f}, {p_3_2['boot_95ci_pp'][1]:+.2f}] pp`, Perm `p={p_3_2['perm_p_two_sided']:.4f}`, McNemar `p={p_3_2['mcnemar_p_two_sided']:.4f}`\n"
        f"  - `R47_0003 vs R47_0002` (Heuristic 1,024): `{h_3_2['delta_pp']:+.2f} pp`, 95% CI `[{h_3_2['boot_95ci_pp'][0]:+.2f}, {h_3_2['boot_95ci_pp'][1]:+.2f}] pp`, Perm `p={h_3_2['perm_p_two_sided']:.4f}`\n"
        f"  - `R47_0003 vs R45` (Overall): `{p_3_45['delta_pp']:+.2f} pp`, Holm Perm `p={p_3_45['holm_perm_p']}` | Heuristic: `{h_3_45['delta_pp']:+.2f} pp`, Perm `p={h_3_45['perm_p_two_sided']:.4f}`\n"
        f"- **Exploratory Track (`eps=0.0`, 512 pairs / 1,536 games)**:\n"
        f"  - `R47_0003 vs R47_0002` (Overall): `{e0_3_2['delta_pp']:+.2f} pp`, Perm `p={e0_3_2['perm_p_two_sided']:.4f}` | Heuristic: `{e0_h_3_2['delta_pp']:+.2f} pp`, Perm `p={e0_h_3_2['perm_p_two_sided']:.4f}`\n"
        f"  - `R47_0003 vs R45` (Heuristic): `{e0_h_3_45['delta_pp']:+.2f} pp`, Perm `p={e0_h_3_45['perm_p_two_sided']:.4f}`\n",
        encoding="utf-8",
    )

    # Verify exact raw file counts on disk
    raw_counts = {
        trk: {tag: len(list((out_dir / "raw-games" / trk / tag).glob("*.json"))) for tag in ("R45", "R47_0002", "R47_0003")}
        for trk in ("eps005", "eps000")
    }
    assert all(v == 2048 for v in raw_counts["eps005"].values())
    assert all(v == 512 for v in raw_counts["eps000"].values())

    summary = {
        "stage": "R47-C-3-Eval",
        "completed_at_utc": now_utc,
        "elapsed_sec": total_elapsed,
        "verdict": verdict,
        "technical_integrity_pass": tech_pass,
        "all_9_checkpoints_unchanged": all_9_ok,
        "provenance": prov,
        "config_sha256": cfg_sha,
        "raw_counts_on_disk": raw_counts,
        "primary_eps005": {
            "overall": t1["overall"],
            "heuristic": t1["stratified"]["opp:heuristic"],
            "bd2_all": t1["stratified"]["deck:bd2"]["R47_0003_vs_R47_0002"],
            "bd2_heuristic": t1["stratified"]["heuristic:bd2"]["R47_0003_vs_R47_0002"],
            "execution": t1["execution"],
        },
        "exploratory_eps000": {
            "overall": t2["overall"],
            "heuristic": t2["stratified"]["opp:heuristic"],
            "execution": t2["execution"],
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    top_files = [
        "evaluation-config.json", "seed-manifest.json", "model-manifest.json",
        "paired-results-eps005.json", "paired-results-eps000.json",
        "stratified-results-eps005.json", "stratified-results-eps000.json",
        "summary.json",
        "independent-evaluation-report.md", "overall-performance.md",
        "paired-statistical-analysis.md", "stratified-performance.md",
        "action-usage-analysis.md", "bd2-analysis.md", "exploration-comparison.md",
        "execution-integrity-audit.md", "checkpoint-protection.md",
    ]
    files_meta = []
    sha_lines = []
    for fn in top_files:
        p = out_dir / fn
        h = sha256_file(p)
        files_meta.append({"path": fn, "sha256": h, "size_bytes": p.stat().st_size})
        sha_lines.append(f"{h}  {fn}")
    manifest = {
        "stage": "R47-C-3-Eval", "generated_at_utc": now_utc, "verdict": verdict,
        "provenance": prov, "config_sha256": cfg_sha,
        "raw_counts_on_disk": raw_counts, "total_raw_games": 7680,
        "top_level_files": files_meta,
    }
    man_p = out_dir / "manifest.json"
    man_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sha_lines.append(f"{sha256_file(man_p)}  manifest.json")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    print("\n=== WS-AI R47-C-3-EVAL SUMMARY ===")
    print(json.dumps({
        "verdict": verdict,
        "technical_integrity_pass": tech_pass,
        "all_9_checkpoints_unchanged": all_9_ok,
        "elapsed_sec": total_elapsed,
        "primary_overall_0003_vs_0002": p_3_2,
        "primary_heuristic_0003_vs_0002": h_3_2,
        "primary_overall_0003_vs_R45": p_3_45,
        "primary_heuristic_0003_vs_R45": h_3_45,
        "eps0_overall_0003_vs_0002": e0_3_2,
        "eps0_heuristic_0003_vs_0002": e0_h_3_2,
        "eps0_heuristic_0003_vs_R45": e0_h_3_45,
    }, indent=2))


if __name__ == "__main__":
    main()
