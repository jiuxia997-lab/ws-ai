"""R44 Phase 8: 8-game fixed-seed natural validation for ArenaNet hierarchical_v1 + v2 state encoding.

Reads the exact 8 seeds/matchups from R42's summary.json, runs the frozen hierarchical ArenaNet
(0 parameter updates, unchanged 60-action cap, full legal action set preserved), saves all 8
trajectories to an isolated R44 output directory, and compares all move-loop & truncation metrics
against the R42 baseline.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "trainer" / "sim"
sys.path.insert(0, str(SIM))

import arena
import cards
import rl_contract as rlc
import training_gate as gate


def _sha_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def load_r42_schedule(r42_dir: Path) -> list[dict]:
    summary_path = r42_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    schedule = []
    for item in summary["episodes"]:
        ep_name = item["episode"]
        raw = json.loads((r42_dir / f"{ep_name}.json").read_text(encoding="utf-8"))
        job = raw["job"]
        schedule.append({
            "r42_episode": ep_name,
            "r44_episode": ep_name.replace("R42-", "R44-"),
            "opponent_mode": job["opponent_mode"],
            "seed": job["seed"],
            "seat": job["seat"],
            "first": job["first"],
            "decks": list(job["decks"]),
        })
    return schedule


def analyze_episode_metrics(rec: dict, seat: int) -> dict:
    rows = rec["rows"]
    learner_main = [r for r in rows if r.get("source") == "model" and r.get("seat") == seat and r.get("t") == "main_action"]
    moves = sum(1 for r in learner_main if isinstance(r.get("answer"), dict) and r["answer"].get("kind") == "move")
    passes = sum(1 for r in learner_main if isinstance(r.get("answer"), dict) and r["answer"].get("kind") == "pass")

    # Adjacent 2-step state-hash reversals (learner seat)
    adj_2step = 0
    for i in range(len(rows) - 1):
        r1, r2 = rows[i], rows[i + 1]
        if (r1.get("source") == "model" and r2.get("source") == "model"
                and r1.get("seat") == seat and r2.get("seat") == seat
                and r1.get("t") == "main_action" and r2.get("t") == "main_action"
                and r1.get("before") == r2.get("after") and r1.get("after") == r2.get("before")):
            adj_2step += 1

    # Multi-step (3+) cycles and repeated-state moves within same (turn, seat)
    by_turn = defaultdict(list)
    for r in learner_main:
        by_turn[r["turn"]].append(r)
    multi3_cycles = 0
    repeat_state_moves = 0
    for grp in by_turn.values():
        seen_idx = {}
        seen_moves = Counter()
        for idx, r in enumerate(grp):
            bh, ah = r["before"], r["after"]
            if bh not in seen_idx:
                seen_idx[bh] = idx
            if isinstance(r.get("answer"), dict) and r["answer"].get("kind") == "move":
                seen_moves[bh] += 1
            if ah in seen_idx and (idx - seen_idx[ah] + 1) >= 3:
                multi3_cycles += 1
        repeat_state_moves += sum(1 for cnt in seen_moves.values() if cnt >= 2)

    # Category probability & candidate count averages on learner_main
    cat_cand_counts = Counter()
    cat_selected_counts = Counter()
    cat_prob_sums = defaultdict(list)
    within_prob_sums = defaultdict(list)
    for r in learner_main:
        cats = r.get("categories") or []
        for cid in cats:
            cat_cand_counts[arena.ACTION_CATEGORIES[cid]] += 1
        sel_cid = r.get("category")
        if sel_cid is not None:
            cname = arena.ACTION_CATEGORIES[sel_cid]
            cat_selected_counts[cname] += 1
            cat_prob_sums[cname].append(r.get("cat_prob", 0.0))
            within_prob_sums[cname].append(r.get("within_prob", 0.0))

    max_turn = max((r.get("turn", 0) for r in rows), default=0)
    return {
        "learner_main": len(learner_main),
        "learner_moves": moves,
        "learner_passes": passes,
        "move_ratio": round(moves / len(learner_main), 4) if learner_main else 0.0,
        "adj_2step_loops": adj_2step,
        "multi3_cycles": multi3_cycles,
        "repeat_state_moves": repeat_state_moves,
        "turns": max_turn,
        "total_rows": len(rows),
        "cat_cand_totals": dict(cat_cand_counts),
        "cat_selected_counts": dict(cat_selected_counts),
        "avg_selected_cat_prob": {k: round(sum(v) / len(v), 4) for k, v in cat_prob_sums.items()},
        "avg_selected_within_prob": {k: round(sum(v) / len(v), 4) for k, v in within_prob_sums.items()},
    }


def run_8_games(game_root: Path, r42_dir: Path, legacy_ckpt: Path, out_dir: Path, init_seed: int = 44000) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    legacy_sha_before = _sha_file(legacy_ckpt)
    legacy_data = arena.load_checkpoint(legacy_ckpt)

    # Instantiate frozen hierarchical_v1 + feature_schema_version=2 ArenaNet with same card_vocab
    torch.manual_seed(init_seed)
    model = arena.ArenaNet(
        card_vocab=legacy_data.get("card_vocab", ()),
        action_encoding=arena.ACTION_ENCODING_VERSION,
        feature_schema_version=arena.FEATURE_SCHEMA_V2,
        policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
    ).eval()
    weights_before = gate.weights(model)

    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, game_root, ["bd2", "xingta"])
    schedule = load_r42_schedule(r42_dir)

    summaries = []
    for item in schedule:
        job = gate.layered_v2_job(
            item["r44_episode"], decks, item["decks"],
            seed=item["seed"], seat=item["seat"], first=item["first"],
            opponent_mode=item["opponent_mode"], model=model, db=db,
        )
        t0 = time.perf_counter()
        rec = gate.collect_layered_v2(job, db, decks, model, capture=False)
        elapsed = time.perf_counter() - t0

        ver = None
        ver_err = None
        rlc_ok = False
        rlc_steps = 0
        if rec["layered_v2"]["admitted"]:
            try:
                ver = gate.verify_layered_v2(rec, job, model, db, decks, replay=True)
                traj = rlc.build_learner_trajectory(rec, gamma=0.99, lam=0.95)
                rlc_ok = True
                rlc_steps = len(traj.transitions)
            except Exception as exc:
                ver_err = f"{type(exc).__name__}: {exc}"

        (out_dir / f"{item['r44_episode']}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        metrics = analyze_episode_metrics(rec, item["seat"])
        aux_learn = sum(1 for r in rec["rows"] if r.get("source") == "aux_teacher" and r.get("seat") == item["seat"])
        aux_opp = sum(1 for r in rec["rows"] if r.get("source") == "aux_teacher" and r.get("seat") != item["seat"])

        ep_summary = {
            "episode": item["r44_episode"],
            "r42_counterpart": item["r42_episode"],
            "mode": item["opponent_mode"],
            "seed": item["seed"],
            "seat": item["seat"],
            "first": item["first"],
            "admitted": rec["layered_v2"]["admitted"],
            "terminated": rec["terminated"],
            "truncated": rec["truncated"],
            "winner": rec["winner"],
            "reward": rec["reward"],
            "exception": rec.get("exception"),
            "l0_failures": rec["layered_v2"]["l0_failures"],
            "l1_failures": rec["layered_v2"]["l1_failures"],
            "l2_failures": rec["layered_v2"]["l2_failures"],
            "actor_count": rec["layered_v2"]["actor_count"],
            "aux_teacher_learner": aux_learn,
            "aux_teacher_opponent": aux_opp,
            "verify_ok": ver is not None and ver_err is None,
            "verify_err": ver_err,
            "max_prob_err": ver["max_prob_err"] if ver else None,
            "max_logp_err": ver["max_logp_err"] if ver else None,
            "rl_contract_ok": rlc_ok,
            "rl_contract_steps": rlc_steps,
            "elapsed_sec": round(elapsed, 2),
            **metrics,
        }
        summaries.append(ep_summary)
        print(
            f"{ep_summary['episode']} ({ep_summary['mode']}, seed={ep_summary['seed']}, seat={ep_summary['seat']}): "
            f"adm={ep_summary['admitted']} term={ep_summary['terminated']} trunc={ep_summary['truncated']} "
            f"turns={ep_summary['turns']} actor={ep_summary['actor_count']} "
            f"main={ep_summary['learner_main']} moves={ep_summary['learner_moves']} ({ep_summary['move_ratio']:.1%}) "
            f"pass={ep_summary['learner_passes']} adj2={ep_summary['adj_2step_loops']} multi3+={ep_summary['multi3_cycles']} "
            f"rep={ep_summary['repeat_state_moves']} lp_err={ep_summary['max_logp_err']} rlc={ep_summary['rl_contract_ok']}"
        )

    weights_after = gate.weights(model)
    legacy_sha_after = _sha_file(legacy_ckpt)
    assert weights_before == weights_after, "Hierarchical model weights changed!"
    assert legacy_sha_before == legacy_sha_after, "Legacy r19-test-v2.pt was modified!"

    admitted_eps = [s for s in summaries if s["admitted"]]
    agg = {
        "policy_arch_version": arena.POLICY_ARCH_HIERARCHICAL_V1,
        "feature_schema_version": arena.FEATURE_SCHEMA_V2,
        "init_seed": init_seed,
        "model_weights_sha": weights_before,
        "weights_unchanged": weights_before == weights_after,
        "legacy_ckpt_sha_unchanged": legacy_sha_before == legacy_sha_after,
        "admitted_count": len(admitted_eps),
        "total_episodes": len(summaries),
        "terminated_count": sum(1 for s in summaries if s["terminated"]),
        "truncated_60_count": sum(1 for s in summaries if s["truncated"]),
        "total_actor_actions_admitted": sum(s["actor_count"] for s in admitted_eps),
        "total_main_actions_all8": sum(s["learner_main"] for s in summaries),
        "total_moves_all8": sum(s["learner_moves"] for s in summaries),
        "move_ratio_all8": round(
            sum(s["learner_moves"] for s in summaries) / max(1, sum(s["learner_main"] for s in summaries)), 4
        ),
        "total_passes_all8": sum(s["learner_passes"] for s in summaries),
        "total_adj_2step_all8": sum(s["adj_2step_loops"] for s in summaries),
        "total_multi3_all8": sum(s["multi3_cycles"] for s in summaries),
        "total_repeat_state_all8": sum(s["repeat_state_moves"] for s in summaries),
        "avg_turns_all8": round(sum(s["turns"] for s in summaries) / len(summaries), 2),
        "avg_rows_all8": round(sum(s["total_rows"] for s in summaries) / len(summaries), 2),
        "max_logp_err": max((s["max_logp_err"] for s in admitted_eps if s["max_logp_err"] is not None), default=None),
        "rl_contract_verified_episodes": sum(1 for s in admitted_eps if s["rl_contract_ok"]),
        "episodes": summaries,
    }
    (out_dir / "summary.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print("\n=== R44 8-GAME AGGREGATE ===")
    print(json.dumps({k: v for k, v in agg.items() if k != "episodes"}, indent=2))
    return agg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game-root", type=Path, default=Path(r"D:\temp\ws-d11-native-9bfda18\client"))
    parser.add_argument("--r42-dir", type=Path, default=Path(r"D:\temp\ws-d11-native-9bfda18\r42"))
    parser.add_argument("--legacy-ckpt", type=Path, default=Path(r"D:\temp\ws-d11-native-9bfda18\r19\r19-test-v2.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"D:\temp\ws-d11-native-9bfda18\r44"))
    parser.add_argument("--init-seed", type=int, default=44000)
    args = parser.parse_args()
    run_8_games(args.game_root, args.r42_dir, args.legacy_ckpt, args.out_dir, init_seed=args.init_seed)


if __name__ == "__main__":
    main()
