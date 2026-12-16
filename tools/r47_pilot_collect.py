"""R47-1: 8-game real natural pilot collection using frozen r45_bc_best.pt with category_mix_eps=0.10.

Strictly read-only with respect to model weights: NO parameter updates, NO Critic warm-up, NO PPO.
Preserves ALL raw trajectories (including any failures, truncations, or rejections), builds a
machine-readable manifest with SHA256s, runs full L0/L1/L2 independent replay verification,
and audits main_move, main_play_event, main_use_act sampling vs execution consistency.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = REPO_ROOT / "trainer" / "sim"
TOOLS_DIR = REPO_ROOT / "tools"
for p in (str(SIM_DIR), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import arena  # noqa: E402
import cards  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402
import verify_round44 as vr44  # noqa: E402

GAME_ROOT = Path(r"D:\temp\ws-d11-native-9bfda18\client")
R45_CKPT = Path(r"D:\temp\ws-d11-native-9bfda18\r45\r45_bc_best.pt")
OUT_DIR = Path(r"D:\temp\ws-d11-native-9bfda18\r47\pilot_8")
CATEGORY_MIX_EPS = 0.10

# 8 balanced pilot cells mirroring the R47-1B stratified design (1 game per cell)
PILOT_SCHEDULE = [
    ("R47P-S1", "selfplay",  470001, 1, 1, ["bd2", "xingta"]),
    ("R47P-S2", "selfplay",  470002, 1, 2, ["bd2", "xingta"]),
    ("R47P-S3", "selfplay",  470003, 2, 1, ["bd2", "xingta"]),
    ("R47P-S4", "selfplay",  470004, 2, 2, ["bd2", "xingta"]),
    ("R47P-H1", "heuristic", 470005, 1, 1, ["bd2", "xingta"]),
    ("R47P-H2", "heuristic", 470006, 1, 2, ["bd2", "xingta"]),
    ("R47P-H3", "heuristic", 470007, 2, 1, ["bd2", "xingta"]),
    ("R47P-H4", "heuristic", 470008, 2, 2, ["bd2", "xingta"]),
]

IDX_TO_CAT = {v: k for k, v in arena.CATEGORY_INDEX.items()}
FOCUS_CATS = ("main_move", "main_play_event", "main_use_act")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def analyze_policy_and_execution(rec: dict[str, Any], model: arena.ArenaNet) -> dict[str, Any]:
    """Deep per-episode audit of sampled actions, category exploration probabilities,
    focus actions (main_move, main_play_event, main_use_act), seat distributions,
    and sampling-vs-execution settlement consistency.
    """
    rows = rec["rows"]
    actor_set = set(rec.get("actor_rows") or [])
    mix_eps = float(rec["job"].get("category_mix_eps", 0.0))

    decision_counts = Counter()
    chosen_cat_counts = Counter()
    seat_decision_counts = {1: Counter(), 2: Counter()}
    seat_cat_counts = {1: Counter(), 2: Counter()}

    # Category availability, candidate counts, execution counts, and exploration probs (learner actor rows)
    cat_frames_available = Counter()
    cat_total_candidates = Counter()
    cat_executed = Counter()
    cat_probs_when_avail: dict[str, list[float]] = defaultdict(list)
    chosen_action_probs: dict[str, list[float]] = defaultdict(list)

    focus_executions = []
    exec_consistency_errors = []

    for idx, r in enumerate(rows):
        seat = r.get("seat")
        src = r.get("source")
        dtype = str(r.get("t"))
        if seat in (1, 2) and src == "model":
            seat_decision_counts[seat][dtype] += 1
            if "categories" in r and "index" in r:
                c_name = IDX_TO_CAT.get(int(r["categories"][int(r["index"])]), "unknown")
                seat_cat_counts[seat][c_name] += 1

        if idx not in actor_set:
            continue

        decision_counts[dtype] += 1
        s_t = torch.tensor([r["state"]], dtype=torch.float32)
        c_t = torch.tensor([r["candidates"]], dtype=torch.float32)
        ids_t = torch.tensor([r["ids"]], dtype=torch.long)
        mask_t = torch.tensor([r["mask"]], dtype=torch.bool)
        cats_t = torch.tensor([r["categories"]], dtype=torch.long)

        act_lp, cat_lp, _, _ = model.policy_distribution(
            s_t, c_t, ids_t, categories=cats_t, mask=mask_t, category_mix_eps=mix_eps,
        )
        act_idx = int(r["index"])
        act_prob = float(act_lp[0, act_idx].exp().item())
        chosen_cat_id = int(r["categories"][act_idx])
        chosen_cat_name = IDX_TO_CAT.get(chosen_cat_id, f"cat_{chosen_cat_id}")
        chosen_cat_counts[chosen_cat_name] += 1
        chosen_action_probs[dtype].append(act_prob)

        # Verify sampled action legality & execution receipt/state chain consistency
        if not bool(r["mask"][act_idx]):
            exec_consistency_errors.append(f"seq={idx}: sampled masked-out action {act_idx}")
        if r.get("before") is None or r.get("after") is None:
            exec_consistency_errors.append(f"seq={idx}: missing before/after state hash")
        if r.get("receipt") is None:
            exec_consistency_errors.append(f"seq={idx}: missing execution receipt")
        if r.get("answer") is None:
            exec_consistency_errors.append(f"seq={idx}: missing executed answer payload")

        # Per-category availability & mixed exploration probability
        avail_by_cat = Counter()
        for j, (ok, cid) in enumerate(zip(r["mask"], r["categories"])):
            if ok:
                avail_by_cat[IDX_TO_CAT.get(int(cid), f"cat_{int(cid)}")] += 1

        for cname, cnt in avail_by_cat.items():
            cat_frames_available[cname] += 1
            cat_total_candidates[cname] += cnt
            cid = arena.CATEGORY_INDEX[cname]
            c_prob = float(cat_lp[0, cid].exp().item())
            cat_probs_when_avail[cname].append(c_prob)

        cat_executed[chosen_cat_name] += 1

        if chosen_cat_name in FOCUS_CATS:
            menu_item = r["menu"][act_idx] if act_idx < len(r.get("menu", ())) else None
            focus_executions.append({
                "seq": idx,
                "seat": seat,
                "category": chosen_cat_name,
                "action_index": act_idx,
                "menu_item": menu_item,
                "answer": r.get("answer"),
                "action_prob": round(act_prob, 6),
                "cat_prob": round(float(cat_lp[0, chosen_cat_id].exp().item()), 6),
                "log_prob": round(float(r["log_prob"]), 6),
                "before_hash": r.get("before"),
                "after_hash": r.get("after"),
                "state_changed": r.get("before") != r.get("after"),
                "receipt": r.get("receipt"),
            })

    cat_summary = {}
    for cname in sorted(cat_frames_available.keys()):
        ps = cat_probs_when_avail[cname]
        cat_summary[cname] = {
            "frames_available": cat_frames_available[cname],
            "legal_candidates": cat_total_candidates[cname],
            "executed": cat_executed[cname],
            "exec_rate_when_avail": round(cat_executed[cname] / max(1, cat_frames_available[cname]), 4),
            "mean_cat_prob": round(sum(ps) / len(ps), 6),
            "min_cat_prob": round(min(ps), 6),
            "max_cat_prob": round(max(ps), 6),
        }

    return {
        "learner_actor_rows": len(actor_set),
        "decision_counts": dict(decision_counts),
        "chosen_cat_counts": dict(chosen_cat_counts),
        "seat_decision_counts": {str(k): dict(v) for k, v in seat_decision_counts.items()},
        "seat_cat_counts": {str(k): dict(v) for k, v in seat_cat_counts.items()},
        "category_stats": cat_summary,
        "focus_executions": focus_executions,
        "exec_consistency_errors": exec_consistency_errors,
        "mean_chosen_action_prob": {
            k: round(sum(v) / len(v), 6) for k, v in chosen_action_probs.items()
        },
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    db = cards.CardDB(GAME_ROOT / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, GAME_ROOT, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(db, decks)

    ckpt_sha_before = sha256_file(R45_CKPT)
    ckpt = arena.load_checkpoint(R45_CKPT, deck_signature=deck_sig)
    model = arena.build_model_from_checkpoint(ckpt).eval()
    weights_before = gate.weights(model)
    policy_ver = rlc.policy_version_tag(model.policy_arch_version, weights_before, CATEGORY_MIX_EPS)

    episode_summaries = []
    manifest_entries = []

    agg_cat_frames = Counter()
    agg_cat_cands = Counter()
    agg_cat_exec = Counter()
    agg_cat_probs: dict[str, list[float]] = defaultdict(list)
    agg_decision_counts = Counter()
    agg_seat_cats = {"1": Counter(), "2": Counter()}
    agg_seat_decisions = {"1": Counter(), "2": Counter()}
    all_focus_executions = []

    for ep_name, mode, seed, seat, first, pair in PILOT_SCHEDULE:
        ep_t0 = time.time()
        job = gate.layered_v2_job(
            ep_name, decks, pair, seed=seed, seat=seat, first=first,
            opponent_mode=mode, model=model, db=db,
            checkpoint_sha=ckpt_sha_before, category_mix_eps=CATEGORY_MIX_EPS,
        )
        rec = gate.collect_layered_v2(job, db, decks, model, capture=False)

        # Independent L0/L1/L2 verification WITH full deterministic replay
        ver = {"ok": False, "max_logp_err": None, "error": None}
        if rec["layered_v2"]["admitted"]:
            try:
                v_out = gate.verify_layered_v2(rec, job, model, db, decks, replay=True)
                ver = {"ok": bool(v_out.get("ok", True)), "max_logp_err": v_out.get("max_logp_err"), "error": None}
            except Exception as exc:
                ver = {"ok": False, "max_logp_err": None, "error": f"{type(exc).__name__}: {exc}"}
        else:
            ver = {"ok": False, "max_logp_err": None, "error": "episode rejected by layered_v2"}

        # Independent RLTransition contract & log_prob/value recomputation check
        rl_check = {"ok": False, "transitions": 0, "max_lp_err": None, "max_val_err": None, "error": None}
        if rec["layered_v2"]["admitted"]:
            try:
                traj = rlc.build_learner_trajectory(rec)
                max_lp = 0.0
                max_v = 0.0
                for tr in traj.transitions:
                    re_lp, re_v = rlc.recompute_transition_log_prob(model, tr)
                    max_lp = max(max_lp, abs(re_lp - tr.behavior_log_prob))
                    max_v = max(max_v, abs(re_v - tr.value))
                rl_check = {
                    "ok": (max_lp <= 1e-5 and max_v <= 1e-5),
                    "transitions": len(traj.transitions),
                    "max_lp_err": max_lp,
                    "max_val_err": max_v,
                    "error": None,
                }
            except Exception as exc:
                rl_check["error"] = f"{type(exc).__name__}: {exc}"

        raw_path = OUT_DIR / f"{ep_name}.json"
        raw_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        raw_sha = sha256_file(raw_path)

        m_loop = vr44.analyze_episode_metrics(rec, seat)
        m_pol = analyze_policy_and_execution(rec, model)

        # Accumulate aggregates
        for k, v in m_pol["decision_counts"].items():
            agg_decision_counts[k] += v
        for s_key in ("1", "2"):
            for k, v in m_pol["seat_cat_counts"][s_key].items():
                agg_seat_cats[s_key][k] += v
            for k, v in m_pol["seat_decision_counts"][s_key].items():
                agg_seat_decisions[s_key][k] += v
        for cname, st in m_pol["category_stats"].items():
            agg_cat_frames[cname] += st["frames_available"]
            agg_cat_cands[cname] += st["legal_candidates"]
            agg_cat_exec[cname] += st["executed"]
        for ex in m_pol["focus_executions"]:
            all_focus_executions.append({"episode": ep_name, "mode": mode, **ex})

        lv2 = rec["layered_v2"]
        ep_sec = round(time.time() - ep_t0, 2)
        ep_summary = {
            "episode": ep_name,
            "opponent_mode": mode,
            "seed": seed,
            "seat": seat,
            "first": first,
            "decks": pair,
            "elapsed_sec": ep_sec,
            "terminated": rec["terminated"],
            "truncated": rec["truncated"],
            "winner": rec["winner"],
            "reward": rec["reward"],
            "exception": rec.get("exception"),
            "admitted": lv2["admitted"],
            "l0_ok": lv2["l0_passed"],
            "l1_ok": lv2["l1_passed"],
            "l2_ok": lv2["l2_passed"],
            "l0_failures": lv2.get("l0_failures", []),
            "l1_violations": lv2.get("l1_failures", {}),
            "l2_failures": lv2.get("l2_failures", []),
            "rejection_reasons": rec.get("reasons", {}),
            "aux_teacher_count": lv2.get("aux_teacher_count", 0),
            "verify_replay_ok": ver["ok"],
            "verify_max_logp_err": ver.get("max_logp_err"),
            "verify_error": ver.get("error"),
            "rl_contract_check": rl_check,
            "raw_file": raw_path.name,
            "raw_sha256": raw_sha,
            "raw_bytes": raw_path.stat().st_size,
            **m_loop,
            "learner_actor_rows": m_pol["learner_actor_rows"],
            "exec_consistency_errors": m_pol["exec_consistency_errors"],
            "focus_execution_count": len(m_pol["focus_executions"]),
            "category_stats": m_pol["category_stats"],
            "decision_counts": m_pol["decision_counts"],
            "seat_cat_counts": m_pol["seat_cat_counts"],
        }
        episode_summaries.append(ep_summary)
        manifest_entries.append({
            "episode": ep_name,
            "relative_path": raw_path.name,
            "bytes": raw_path.stat().st_size,
            "sha256": raw_sha,
            "opponent_mode": mode,
            "seed": seed,
            "seat": seat,
            "first": first,
            "decks": pair,
            "admitted": lv2["admitted"],
            "terminated": rec["terminated"],
            "truncated": rec["truncated"],
            "policy_version": policy_ver,
            "checkpoint_sha256": ckpt_sha_before,
        })
        print(
            f"[{ep_name}] mode={mode} seat={seat} first={first} seed={seed} "
            f"term={rec['terminated']} trunc={rec['truncated']} adm={lv2['admitted']} "
            f"replay={ver['ok']} win={rec['winner']} rew={rec['reward']} "
            f"actor={m_pol['learner_actor_rows']} moves={m_loop['learner_moves']}/{m_loop['learner_main']} "
            f"loops2={m_loop['adj_2step_loops']} focus_exec={len(m_pol['focus_executions'])} "
            f"max_lp_err={ver.get('max_logp_err')} ({ep_sec}s)"
        )

    # Verify model weights & checkpoint file strictly untouched
    weights_after = gate.weights(model)
    ckpt_sha_after = sha256_file(R45_CKPT)
    assert weights_after == weights_before, "CRITICAL: in-memory model weights mutated!"
    assert ckpt_sha_after == ckpt_sha_before, "CRITICAL: checkpoint file SHA256 mutated!"

    # Recompute exact pooled category probability stats across all 8 episodes
    for ep_name, *_ in PILOT_SCHEDULE:
        rec = json.loads((OUT_DIR / f"{ep_name}.json").read_text(encoding="utf-8"))
        rows = rec["rows"]
        for idx in (rec.get("actor_rows") or []):
            r = rows[idx]
            s_t = torch.tensor([r["state"]], dtype=torch.float32)
            c_t = torch.tensor([r["candidates"]], dtype=torch.float32)
            ids_t = torch.tensor([r["ids"]], dtype=torch.long)
            mask_t = torch.tensor([r["mask"]], dtype=torch.bool)
            cats_t = torch.tensor([r["categories"]], dtype=torch.long)
            _, cat_lp, _, _ = model.policy_distribution(
                s_t, c_t, ids_t, categories=cats_t, mask=mask_t, category_mix_eps=CATEGORY_MIX_EPS,
            )
            seen = set()
            for ok, cid in zip(r["mask"], r["categories"]):
                if ok:
                    seen.add(int(cid))
            for cid in seen:
                cname = IDX_TO_CAT[cid]
                agg_cat_probs[cname].append(float(cat_lp[0, cid].exp().item()))

    pooled_category_stats = {}
    for cname in sorted(agg_cat_frames.keys()):
        ps = agg_cat_probs[cname]
        pooled_category_stats[cname] = {
            "frames_available": agg_cat_frames[cname],
            "legal_candidates": agg_cat_cands[cname],
            "executed": agg_cat_exec[cname],
            "exec_rate_when_avail": round(agg_cat_exec[cname] / max(1, agg_cat_frames[cname]), 4),
            "mean_cat_prob": round(sum(ps) / len(ps), 6) if ps else None,
            "min_cat_prob": round(min(ps), 6) if ps else None,
            "max_cat_prob": round(max(ps), 6) if ps else None,
        }

    heur_eps = [e for e in episode_summaries if e["opponent_mode"] == "heuristic"]
    sp_eps = [e for e in episode_summaries if e["opponent_mode"] == "selfplay"]
    total_main = sum(e["learner_main"] for e in episode_summaries)
    total_moves = sum(e["learner_moves"] for e in episode_summaries)

    summary = {
        "stage": "R47-1-pilot",
        "baseline_git_sha": "b41c979908316777f3eda9c6073afb08015c4664",
        "branch": "feat/first-real-ppo-r47",
        "checkpoint_path": str(R45_CKPT),
        "checkpoint_sha256_before": ckpt_sha_before,
        "checkpoint_sha256_after": ckpt_sha_after,
        "weights_sha_before": weights_before,
        "weights_sha_after": weights_after,
        "policy_version": policy_ver,
        "policy_arch_version": model.policy_arch_version,
        "feature_schema_version": model.feature_schema_version,
        "category_mix_eps": CATEGORY_MIX_EPS,
        "deck_signature": deck_sig,
        "total_games": len(episode_summaries),
        "terminated_games": sum(1 for e in episode_summaries if e["terminated"]),
        "truncated_games": sum(1 for e in episode_summaries if e["truncated"]),
        "admitted_games": sum(1 for e in episode_summaries if e["admitted"]),
        "replay_verified_games": sum(1 for e in episode_summaries if e["verify_replay_ok"]),
        "rl_contract_verified_games": sum(1 for e in episode_summaries if e["rl_contract_check"]["ok"]),
        "l1_violation_games": sum(1 for e in episode_summaries if not e["l1_ok"]),
        "exception_games": sum(1 for e in episode_summaries if e["exception"] is not None),
        "exec_consistency_error_count": sum(len(e["exec_consistency_errors"]) for e in episode_summaries),
        "total_learner_actor_rows": sum(e["learner_actor_rows"] for e in episode_summaries),
        "max_verify_logp_err": max((e["verify_max_logp_err"] for e in episode_summaries if e["verify_max_logp_err"] is not None), default=None),
        "max_rl_contract_lp_err": max((e["rl_contract_check"]["max_lp_err"] for e in episode_summaries if e["rl_contract_check"]["max_lp_err"] is not None), default=None),
        "max_rl_contract_val_err": max((e["rl_contract_check"]["max_val_err"] for e in episode_summaries if e["rl_contract_check"]["max_val_err"] is not None), default=None),
        "heuristic_wins": sum(1 for e in heur_eps if e["reward"] == 1),
        "heuristic_games": len(heur_eps),
        "selfplay_learner_wins": sum(1 for e in sp_eps if e["reward"] == 1),
        "selfplay_games": len(sp_eps),
        "total_main_actions": total_main,
        "total_moves": total_moves,
        "move_ratio": round(total_moves / max(1, total_main), 4),
        "total_adj_2step_loops": sum(e["adj_2step_loops"] for e in episode_summaries),
        "total_multi3_cycles": sum(e["multi3_cycles"] for e in episode_summaries),
        "total_repeat_state_moves": sum(e["repeat_state_moves"] for e in episode_summaries),
        "decision_counts": dict(agg_decision_counts),
        "pooled_category_stats": pooled_category_stats,
        "seat_decision_counts": {k: dict(v) for k, v in agg_seat_decisions.items()},
        "seat_cat_counts": {k: dict(v) for k, v in agg_seat_cats.items()},
        "focus_executions": all_focus_executions,
        "total_elapsed_sec": round(time.time() - t0, 2),
        "episodes": episode_summaries,
    }

    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    manifest = {
        "stage": "R47-1-pilot",
        "baseline_git_sha": "b41c979908316777f3eda9c6073afb08015c4664",
        "policy_version": policy_ver,
        "checkpoint_sha256": ckpt_sha_before,
        "category_mix_eps": CATEGORY_MIX_EPS,
        "summary_sha256": sha256_file(summary_path),
        "episodes": manifest_entries,
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== R47-1 PILOT AGGREGATE SUMMARY ===")
    print(json.dumps({
        k: v for k, v in summary.items()
        if k not in ("episodes", "focus_executions")
    }, indent=2))
    print(f"\nFocus executions count: {len(all_focus_executions)}")
    for ex in all_focus_executions[:20]:
        print(" ", ex)


if __name__ == "__main__":
    main()
