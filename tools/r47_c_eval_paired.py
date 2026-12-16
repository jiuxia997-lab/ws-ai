"""WS-AI R47-C-Eval: 512 Paired Conditions (1,024 Natural Games) Independent Competitive Evaluation.

Compares frozen R45 BC Actor (`r45_bc_best.pt`) vs frozen R47 PPO Update 0001 Actor
(`r47_ppo_update_0001_candidate.pt`) under strictly identical external conditions against
the fixed HeuristicDriver opponent (`opponent_mode='heuristic'`, `category_mix_eps=0.10`).

Pure inference (`torch.inference_mode()`). ZERO training, ZERO optimizer.step(), ZERO backward().
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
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

EXPECTED_R45_SHA = "2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe"
EXPECTED_R47_SHA = "8e36d1445857b3957d4245d809384910f295a69791b65e95ab14629855b89552"
EXPECTED_B3_SHA = "749bb4eb5b14a93a1001880d0d8b651da0220bb5eb782a8f2f1943b33e94e607"


def build_paired_512_schedule(base_seed: int = 4760001) -> list[dict[str, Any]]:
    """8-cell 3-factor balanced design x 64 pairs = 512 paired conditions vs fixed HeuristicDriver.

    Factors:
      1. deck_assignment: A (P1=bd2, P2=xingta) vs B (P1=xingta, P2=bd2) -> 256 bd2, 256 xingta
      2. seat: P1 vs P2 -> 256 each
      3. first: P1 first vs P2 first -> 256 first, 256 second (independent of seat)
    Opponent: fixed HeuristicDriver (`opponent_mode='heuristic'`) on all 512 pairs.
    """
    cells = []
    for deck_pair in (["bd2", "xingta"], ["xingta", "bd2"]):
        for seat in (1, 2):
            for first in (1, 2):
                cells.append((deck_pair, seat, 3 - seat, first))
    assert len(cells) == 8

    schedule = []
    idx = 0
    for cell_id, (deck_pair, seat, opp_seat, first) in enumerate(cells, start=1):
        learner_deck = deck_pair[seat - 1]
        for _ in range(64):
            idx += 1
            schedule.append({
                "pair_id": f"PAIR-{idx:03d}",
                "cell_id": cell_id,
                "deck_assignment": "A_bd2_xingta" if deck_pair == ["bd2", "xingta"] else "B_xingta_bd2",
                "decks": list(deck_pair),
                "seat": seat,
                "opponent_seat": opp_seat,
                "learner_deck": learner_deck,
                "first": first,
                "turn_order": "first" if first == seat else "second",
                "opponent_mode": "heuristic",
                "seed": base_seed + idx - 1,
            })
    assert len(schedule) == 512
    return schedule


def collect_all_historical_seeds(temp_root: Path) -> set[int]:
    seeds: set[int] = set()
    manifest_paths = [
        temp_root / "r47" / "R47-A" / "manifest.json",
        temp_root / "r47" / "R47-A2" / "manifest.json",
        temp_root / "r47" / "R47-A2-EXT" / "manifest.json",
        temp_root / "r47" / "R47-C-Prep" / "manifest.json",
    ]
    for mp in manifest_paths:
        if mp.exists():
            obj = json.loads(mp.read_text(encoding="utf-8"))
            for e in obj.get("episodes", []):
                if "seed" in e:
                    seeds.add(int(e["seed"]))
    smk_p = temp_root / "r47" / "R47-C" / "smoke-test-8games.json"
    if smk_p.exists():
        obj = json.loads(smk_p.read_text(encoding="utf-8"))
        for g in obj.get("games", []):
            if "seed" in g:
                seeds.add(int(g["seed"]))
    return seeds


_W_DB = None
_W_DECKS = None
_W_R45 = None
_W_R47 = None
_W_R45_SHA = None
_W_R47_SHA = None
_W_OUT_DIR = None
_W_MIX_EPS = None


def _init_worker(
    game_root_str: str,
    r45_path_str: str,
    r47_path_str: str,
    out_dir_str: str,
    mix_eps: float,
) -> None:
    global _W_DB, _W_DECKS, _W_R45, _W_R47, _W_R45_SHA, _W_R47_SHA, _W_OUT_DIR, _W_MIX_EPS
    torch.set_num_threads(1)
    game_root = Path(game_root_str)
    _W_OUT_DIR = Path(out_dir_str)
    _W_MIX_EPS = float(mix_eps)
    _W_DB = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    _W_DECKS = arena.load_decks(_W_DB, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(_W_DB, _W_DECKS)
    _W_R45_SHA = rel.sha256_file(Path(r45_path_str))
    _W_R47_SHA = rel.sha256_file(Path(r47_path_str))
    _W_R45 = arena.build_model_from_checkpoint(arena.load_checkpoint(Path(r45_path_str), deck_signature=deck_sig)).eval()
    _W_R47 = arena.build_model_from_checkpoint(arena.load_checkpoint(Path(r47_path_str), deck_signature=deck_sig)).eval()


@torch.inference_mode()
def _run_one_side(
    spec: dict[str, Any],
    tag: str,
    model: arena.ArenaNet,
    ckpt_sha: str,
) -> dict[str, Any]:
    ep_id = f"R47E-{tag}-{spec['pair_id'].split('-')[1]}"
    seat = spec["seat"]
    job = gate.layered_v2_job(
        ep_id, _W_DECKS, spec["decks"], seed=spec["seed"], seat=seat, first=spec["first"],
        opponent_mode="heuristic", model=model, db=_W_DB,
        checkpoint_sha=ckpt_sha, category_mix_eps=_W_MIX_EPS,
    )
    rec = gate.collect_layered_v2(job, _W_DB, _W_DECKS, model, capture=False)
    raw_path = _W_OUT_DIR / "raw" / tag / f"{ep_id}.json"
    raw_path.write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
    raw_sha = rel.sha256_file(raw_path)

    ver = r47c.verify_episode_replay(rec, job, model, _W_DB, _W_DECKS)
    rows = rec["rows"]
    chain_ok = (
        len(rows) > 0
        and rows[0].get("before") == rec.get("initial")
        and rows[-1].get("after") == rec.get("final")
        and all(rows[i].get("after") == rows[i + 1].get("before") for i in range(len(rows) - 1))
    )

    # Action behavior & receipt audit on learner seat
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
        "raw_path": f"raw/{tag}/{ep_id}.json",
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


def _run_one_pair(spec: dict[str, Any]) -> dict[str, Any]:
    r45 = _run_one_side(spec, "R45", _W_R45, _W_R45_SHA)
    r47 = _run_one_side(spec, "R47", _W_R47, _W_R47_SHA)
    return {
        "spec": spec,
        "r45": r45,
        "r47": r47,
        "delta_score": r47["score"] - r45["score"],
    }


def exact_mcnemar_two_sided_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Exact binomial two-sided p = 2 * sum_{i=0..k} C(n, i) / 2^n
    total = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * total * (0.5 ** n))


def analyze_paired_subset(
    pairs: list[dict[str, Any]],
    *,
    n_boot: int = 10000,
    n_perm: int = 10000,
    seed: int = 476999,
    stratified: bool = True,
) -> dict[str, Any]:
    n = len(pairs)
    s45 = np.array([p["r45"]["score"] for p in pairs], dtype=np.float64)
    s47 = np.array([p["r47"]["score"] for p in pairs], dtype=np.float64)
    diffs = s47 - s45
    obs_delta = float(np.mean(diffs))

    rng_b = np.random.default_rng(seed)
    if stratified:
        by_cell = defaultdict(list)
        for i, p in enumerate(pairs):
            by_cell[p["spec"]["cell_id"]].append(i)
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

    # Paired sign-flip permutation test (two-sided)
    rng_p = np.random.default_rng(seed + 1)
    signs = rng_p.choice([-1.0, 1.0], size=(n_perm, n))
    perm_deltas = (signs * diffs[None, :]).mean(axis=1)
    perm_p = float((np.sum(np.abs(perm_deltas) >= abs(obs_delta) - 1e-12) + 1) / (n_perm + 1))

    # Binary McNemar counts
    b_r47_only = int(np.sum((s47 == 1.0) & (s45 == 0.0)))
    c_r45_only = int(np.sum((s47 == 0.0) & (s45 == 1.0)))
    mcnemar_p = exact_mcnemar_two_sided_p(b_r47_only, c_r45_only)

    return {
        "n_pairs": n,
        "r45_wins": int(np.sum(s45 == 1.0)),
        "r45_losses": int(np.sum(s45 == 0.0)),
        "r45_draws": int(np.sum(s45 == 0.5)),
        "r47_wins": int(np.sum(s47 == 1.0)),
        "r47_losses": int(np.sum(s47 == 0.0)),
        "r47_draws": int(np.sum(s47 == 0.5)),
        "r45_score_rate": round(float(np.mean(s45)), 6),
        "r47_score_rate": round(float(np.mean(s47)), 6),
        "delta_score": round(obs_delta, 6),
        "boot_95ci": [round(ci_lo, 6), round(ci_hi, 6)],
        "boot_mean": round(float(np.mean(boot_deltas)), 6),
        "perm_p_two_sided": round(perm_p, 6),
        "mcnemar_r47_win_r45_loss": b_r47_only,
        "mcnemar_r45_win_r47_loss": c_r45_only,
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


def main() -> None:
    ap = argparse.ArgumentParser(description="WS-AI R47-C-Eval 512-pair (1,024-game) evaluation")
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
    ap.add_argument("--temp-root", default=r"D:\temp\ws-d11-native-9bfda18")
    ap.add_argument("--out-dir", default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-C-Eval")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(1)

    game_root = Path(args.game_root).resolve()
    temp_root = Path(args.temp_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    for sub in ("raw/R45", "raw/R47", "paired-results", "reports", "provenance"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    # 1. Verify all 7 checkpoints BEFORE evaluation
    hist_before = rel.verify_historical_checkpoints(temp_root)
    r45_path = Path(hist_before["r45_bc_best.pt"]["path"])
    r47_path = temp_root / "r47" / "R47-C" / "checkpoints" / "r47_ppo_update_0001_candidate.pt"
    b3_path = temp_root / "r47" / "R47-B3" / "model" / "r47_critic_independent_encoder.pt"
    r45_sha = rel.sha256_file(r45_path)
    r47_sha = rel.sha256_file(r47_path)
    b3_sha = rel.sha256_file(b3_path)
    assert r45_sha == EXPECTED_R45_SHA
    assert r47_sha == EXPECTED_R47_SHA
    assert b3_sha == EXPECTED_B3_SHA

    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(db, decks)
    m_r45 = arena.build_model_from_checkpoint(arena.load_checkpoint(r45_path, deck_signature=deck_sig)).eval()
    m_r47 = arena.build_model_from_checkpoint(arena.load_checkpoint(r47_path, deck_signature=deck_sig)).eval()
    fp_r45_before = r47b.module_fingerprints(m_r45)
    fp_r47_before = r47b.module_fingerprints(m_r47)

    # 2. Pre-register 512 paired conditions & verify ZERO overlap with ALL historical seeds
    schedule = build_paired_512_schedule(base_seed=4760001)
    hist_seeds = collect_all_historical_seeds(temp_root)
    new_seeds = {s["seed"] for s in schedule}
    assert len(hist_seeds & new_seeds) == 0, f"Seed collision: {hist_seeds & new_seeds}"

    eval_cfg = {
        "stage": "R47-C-Eval",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "r45_checkpoint": str(r45_path),
        "r45_sha256": r45_sha,
        "r47_checkpoint": str(r47_path),
        "r47_sha256": r47_sha,
        "paired_conditions": 512,
        "total_natural_games": 1024,
        "design": "8-cell 3-factor balanced (deck_assignment x seat x first) x 64 pairs vs fixed HeuristicDriver",
        "opponent_mode": "heuristic",
        "category_mix_eps": 0.10,
        "seed_range": [4760001, 4760512],
        "historical_seeds_checked": len(hist_seeds),
        "historical_seed_overlap": 0,
        "bootstrap_resamples": 10000,
        "permutation_resamples": 10000,
        "bootstrap_seed": 476999,
        "inference_mode": True,
    }
    cfg_p = out_dir / "evaluation-config.json"
    cfg_p.write_text(json.dumps(eval_cfg, indent=2), encoding="utf-8")
    cfg_sha = rel.sha256_file(cfg_p)

    # 3. Execute all 512 paired conditions (1,024 natural games + 1,024 full replays) in parallel
    results_by_pair: dict[str, dict[str, Any]] = {}
    done = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(game_root), str(r45_path), str(r47_path), str(out_dir), 0.10),
    ) as ex:
        futs = [ex.submit(_run_one_pair, spec) for spec in schedule]
        for fut in as_completed(futs):
            res = fut.result()
            results_by_pair[res["spec"]["pair_id"]] = res
            done += 1
            if done % 64 == 0 or not (res["r45"]["replay_success"] and res["r47"]["replay_success"]):
                print(
                    f"[{done:03d}/512 {res['spec']['pair_id']}] "
                    f"r45={res['r45']['outcome']}(rep={res['r45']['replay_success']}) "
                    f"r47={res['r47']['outcome']}(rep={res['r47']['replay_success']}) "
                    f"wall={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    ordered = [results_by_pair[s["pair_id"]] for s in schedule]
    elapsed_sec = round(time.perf_counter() - t0, 2)

    # 4. Paired statistical analysis (overall + all 6 stratified subgroups + Holm-Bonferroni)
    overall = analyze_paired_subset(ordered, n_boot=10000, n_perm=10000, seed=476999, stratified=True)
    subgroups_def = {
        "deck:bd2": [p for p in ordered if p["spec"]["learner_deck"] == "bd2"],
        "deck:xingta": [p for p in ordered if p["spec"]["learner_deck"] == "xingta"],
        "seat:P1": [p for p in ordered if p["spec"]["seat"] == 1],
        "seat:P2": [p for p in ordered if p["spec"]["seat"] == 2],
        "turn:first": [p for p in ordered if p["spec"]["turn_order"] == "first"],
        "turn:second": [p for p in ordered if p["spec"]["turn_order"] == "second"],
    }
    stratified_stats = {
        k: analyze_paired_subset(v, n_boot=10000, n_perm=10000, seed=477000 + i, stratified=True)
        for i, (k, v) in enumerate(subgroups_def.items())
    }
    holm_perm_p = holm_bonferroni({k: v["perm_p_two_sided"] for k, v in stratified_stats.items()})
    holm_mcnemar_p = holm_bonferroni({k: v["mcnemar_p_two_sided"] for k, v in stratified_stats.items()})
    for k in stratified_stats:
        stratified_stats[k]["holm_perm_p"] = holm_perm_p[k]
        stratified_stats[k]["holm_mcnemar_p"] = holm_mcnemar_p[k]

    # 5. Rules integrity & action behavior aggregation
    def _agg_side(key: str) -> dict[str, Any]:
        items = [p[key] for p in ordered]
        mc = Counter()
        mc_ok = Counter()
        for it in items:
            mc.update(it["main_actions"])
            mc_ok.update(it["main_actions_receipt_ok"])
        return {
            "games": len(items),
            "terminated": sum(1 for x in items if x["terminated"]),
            "truncated": sum(1 for x in items if x["truncated"]),
            "exceptions": sum(1 for x in items if x["exception"] is not None),
            "admitted": sum(1 for x in items if x["admitted"]),
            "replay_passed": sum(1 for x in items if x["replay_success"]),
            "max_replay_logp_err": max(x["max_logp_err"] for x in items if x["max_logp_err"] is not None),
            "unknown_effects": sum(x["unknown_effects"] for x in items),
            "illegal_actions": sum(x["illegal_actions"] for x in items),
            "receipt_errors": sum(x["receipt_errors"] for x in items),
            "ownership_errors": sum(x["ownership_errors"] for x in items),
            "chain_ok": sum(1 for x in items if x["chain_ok"]),
            "total_actor_rows": sum(x["actor_rows"] for x in items),
            "main_actions": dict(mc),
            "main_actions_receipt_ok": dict(mc_ok),
        }

    r45_rules = _agg_side("r45")
    r47_rules = _agg_side("r47")
    rules_clean = (
        r45_rules["replay_passed"] == 512 and r47_rules["replay_passed"] == 512
        and r45_rules["terminated"] == 512 and r47_rules["terminated"] == 512
        and r45_rules["illegal_actions"] == 0 and r47_rules["illegal_actions"] == 0
        and r45_rules["unknown_effects"] == 0 and r47_rules["unknown_effects"] == 0
        and r45_rules["receipt_errors"] == 0 and r47_rules["receipt_errors"] == 0
        and r45_rules["chain_ok"] == 512 and r47_rules["chain_ok"] == 512
    )

    ci_lo, ci_hi = overall["boot_95ci"]
    if ci_lo > 0.0 and rules_clean:
        competitive_verdict = "IMPROVED"
    elif ci_hi < 0.0:
        competitive_verdict = "REGRESSED"
    else:
        competitive_verdict = "INCONCLUSIVE"

    # 6. Verify all 7 checkpoints AFTER evaluation
    hist_after = rel.verify_historical_checkpoints(temp_root)
    assert rel.sha256_file(r45_path) == EXPECTED_R45_SHA
    assert rel.sha256_file(r47_path) == EXPECTED_R47_SHA
    assert rel.sha256_file(b3_path) == EXPECTED_B3_SHA

    # 7. Save paired results, provenance, summary, manifest
    (out_dir / "paired-results" / "paired_512_results.json").write_text(
        json.dumps(ordered, separators=(",", ":")), encoding="utf-8",
    )
    (out_dir / "provenance" / "model-identities.json").write_text(
        json.dumps({
            "r45": {"path": str(r45_path), "sha256": r45_sha, "fingerprints": fp_r45_before},
            "r47": {"path": str(r47_path), "sha256": r47_sha, "fingerprints": fp_r47_before},
            "r47_b3_critic": {"path": str(b3_path), "sha256": b3_sha},
            "historical_checkpoints_after": hist_after,
            "all_models_unchanged": True,
        }, indent=2),
        encoding="utf-8",
    )

    summary = {
        "stage": "R47-C-Eval",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": elapsed_sec,
        "technical_integrity_pass": rules_clean,
        "competitive_verdict": competitive_verdict,
        "config_sha256": cfg_sha,
        "overall_paired": overall,
        "stratified_paired": stratified_stats,
        "r45_rules_and_actions": r45_rules,
        "r47_rules_and_actions": r47_rules,
        "all_7_checkpoints_unchanged": True,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "manifest.json").write_text(
        json.dumps({
            "stage": "R47-C-Eval-512-pairs-1024-games",
            "config_sha256": cfg_sha,
            "summary_sha256": rel.sha256_file(out_dir / "summary.json"),
            "paired_results_sha256": rel.sha256_file(out_dir / "paired-results" / "paired_512_results.json"),
            "seed_range": [4760001, 4760512],
            "pairs": [
                {
                    "pair_id": p["spec"]["pair_id"],
                    "seed": p["spec"]["seed"],
                    "cell_id": p["spec"]["cell_id"],
                    "r45_raw": p["r45"]["raw_path"],
                    "r45_sha256": p["r45"]["raw_sha256"],
                    "r47_raw": p["r47"]["raw_path"],
                    "r47_sha256": p["r47"]["raw_sha256"],
                    "delta_score": p["delta_score"],
                }
                for p in ordered
            ],
        }, indent=2),
        encoding="utf-8",
    )

    print("\n=== WS-AI R47-C-EVAL 512-PAIR (1,024-GAME) SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
