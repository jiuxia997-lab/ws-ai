"""R45 Controlled Behavioral Cloning (BC) pipeline for ArenaNet hierarchical_v1.

Strictly isolated from RL actor_rows and arena.update() (which remains disabled).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

import arena
import players
import training_gate as gate


TEACHER_VERSION = "HeuristicDriver@a7d1a51"


def sha256_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def collect_bc_episode(
    episode_id: str,
    db,
    decks: dict[str, list[str]],
    deck_pair: list[str],
    *,
    seed: int,
    first: int,
    card_lookup: dict[str, int],
    teacher_version: str = TEACHER_VERSION,
) -> dict[str, Any]:
    """Run one deterministic HeuristicDriver vs HeuristicDriver episode under StrictEngine + Layered-v2 L1.

    Extracts ONLY verified, non-forced, real executed LIVE_DECISIONS into `demonstration_rows`
    (strictly isolated from RL `actor_rows`, never including aux-teacher decisions).
    """
    gs = gate.ObservedState(db, [decks[k] for k in deck_pair], seed=seed)
    gs.moves = []
    eng = gate.StrictEngine(gs, seed, deck_reorder=True)
    eng.rule_audit = Counter()
    eng.episode = episode_id
    eng.rows = []
    driver = players.HeuristicDriver(eng)

    demo_rows: list[dict[str, Any]] = []
    step_counts = {1: 0, 2: 0}
    aux_count = 0
    forced_count = 0
    move_count = 0
    adj_loops = 0
    prev_main: dict[int, tuple[str, str]] = {}
    exception_info = None

    try:
        game = eng.play_game(first_player=first - 1)
        req = next(game)
        before = gate.snapshot(gs)
        while req is not None:
            raw_seq = len(eng.rows)
            seat = req["p"]
            t = req["t"]
            eng.rows.append({"seq": raw_seq, "t": t, "seat": seat})

            pre_snap = gate.snapshot(gs)
            ans = driver.answer(req)
            if gate.snapshot(gs) != pre_snap:
                raise ValueError("teacher direct state mutation")

            candidate_demo = None
            if t in arena.LIVE_DECISIONS:
                actions = arena.enumerate_actions(eng, req)
                if actions and len(actions) > 1:
                    match_idx = next((i for i, a in enumerate(actions) if a.answer == ans), None)
                    if match_idx is None:
                        raise ValueError(f"teacher returned unrepresented legal action for {t}: {ans!r}")
                    state_t, cands_t = arena.observe(
                        eng, req, actions,
                        action_encoding=arena.ACTION_ENCODING_VERSION,
                        feature_schema_version=arena.FEATURE_SCHEMA_V2,
                    )
                    ids = [card_lookup.get((a.card or {}).get("id"), 0) for a in actions]
                    cats = arena.action_categories(t, actions)
                    candidate_demo = {
                        "episode_id": episode_id,
                        "seed": seed,
                        "seat": seat,
                        "step_index": step_counts[seat],
                        "raw_seq": raw_seq,
                        "state": state_t.tolist(),
                        "action": match_idx,
                        "action_mask": [True] * len(actions),
                        "candidates": cands_t.tolist(),
                        "ids": ids,
                        "categories": cats,
                        "selected_category": cats[match_idx],
                        "decision_type": t,
                        "teacher_version": teacher_version,
                        "feature_schema_version": arena.FEATURE_SCHEMA_V2,
                        "policy_arch_version": arena.POLICY_ARCH_HIERARCHICAL_V1,
                        "source": "bc_teacher",
                        "before_hash": before,
                    }
                    step_counts[seat] += 1
                elif actions and len(actions) == 1:
                    forced_count += 1
            else:
                aux_count += 1

            try:
                req = game.send(ans)
            except StopIteration as stop:
                if stop.value != gs.winner:
                    raise ValueError("winner mismatch")
                req = None

            after = gate.snapshot(gs)
            if t == "main_action":
                if isinstance(ans, dict) and ans.get("kind") == "move":
                    move_count += 1
                pm = prev_main.get(seat)
                if pm is not None and pm[0] == after and pm[1] == before:
                    adj_loops += 1
                prev_main[seat] = (before, after)
            else:
                prev_main.pop(seat, None)

            if candidate_demo is not None:
                candidate_demo["after_hash"] = after
                demo_rows.append(candidate_demo)
            before = after
    except Exception as exc:
        exception_info = [type(exc).__name__, str(exc)]

    terminated = bool(exception_info is None and gs.game_over and gs.winner in (0, 1))
    truncated = not terminated or any(k.startswith("safety limit:") for k in eng.rule_audit)
    l1_bad = gate.l1_violations(eng.rule_audit, eng.programs)
    admitted = bool(terminated and not truncated and not l1_bad and not exception_info and demo_rows)

    winner = (gs.winner + 1) if terminated else None
    if admitted:
        for row in demo_rows:
            row["game_result"] = 1 if winner == row["seat"] else -1

    return {
        "episode_id": episode_id,
        "seed": seed,
        "first": first,
        "decks": list(deck_pair),
        "admitted": admitted,
        "terminated": terminated,
        "truncated": truncated,
        "winner": winner,
        "turns": gs.turn_no,
        "exception": exception_info,
        "l1_failures": l1_bad,
        "demo_count": len(demo_rows) if admitted else 0,
        "aux_count": aux_count,
        "forced_count": forced_count,
        "move_count": move_count,
        "adj_loops": adj_loops,
        "demonstration_rows": demo_rows if admitted else [],
    }


def collate_bc_batch(rows: list[dict[str, Any]]):
    """Pad variable-width candidate lists into a clean batch tensor dict for hierarchical_v1."""
    states = torch.tensor([r["state"] for r in rows], dtype=torch.float32)
    cands = nn.utils.rnn.pad_sequence(
        [torch.tensor(r["candidates"], dtype=torch.float32) for r in rows], batch_first=True
    )
    ids = nn.utils.rnn.pad_sequence(
        [torch.tensor(r["ids"], dtype=torch.long) for r in rows], batch_first=True
    )
    cats = nn.utils.rnn.pad_sequence(
        [torch.tensor(r["categories"], dtype=torch.long) for r in rows], batch_first=True
    )
    counts = torch.tensor([len(r["action_mask"]) for r in rows], dtype=torch.long)
    mask = arena.batch_mask(counts, cands.shape[1])
    actions = torch.tensor([r["action"] for r in rows], dtype=torch.long)
    sel_cats = torch.tensor([r["selected_category"] for r in rows], dtype=torch.long)
    return {
        "states": states,
        "candidates": cands,
        "ids": ids,
        "categories": cats,
        "mask": mask,
        "actions": actions,
        "selected_categories": sel_cats,
    }


def hierarchical_bc_loss(
    model: arena.ArenaNet,
    batch: dict[str, torch.Tensor],
    *,
    ent_coef: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Compute exact Behavioral Cloning NLL + optional entropy regularization on legal candidates."""
    if model.policy_arch_version != arena.POLICY_ARCH_HIERARCHICAL_V1:
        raise ValueError("hierarchical_bc_loss requires hierarchical_v1 ArenaNet")
    logp, cat_lp, within_lp, _ = model.policy_distribution(
        batch["states"],
        batch["candidates"],
        batch["ids"],
        categories=batch["categories"],
        mask=batch["mask"],
    )
    actions = batch["actions"]
    mask = batch["mask"]
    selected_lp = logp.gather(1, actions[:, None]).squeeze(1)
    nll = -selected_lp.mean()

    probs = torch.where(mask, logp.exp(), torch.zeros_like(logp))
    safe_lp = torch.where(mask, logp, torch.zeros_like(logp))
    entropy = -(probs * safe_lp).sum(dim=-1).mean()
    loss = nll - ent_coef * entropy
    return {
        "loss": loss,
        "nll": nll,
        "entropy": entropy,
        "logp": logp,
        "cat_lp": cat_lp,
        "within_lp": within_lp,
    }


@torch.inference_mode()
def evaluate_bc_dataset(model: arena.ArenaNet, rows: list[dict[str, Any]], batch_size: int = 128) -> dict[str, Any]:
    """Evaluate a frozen hierarchical_v1 model on a BC dataset (overall + per decision_type + category probs)."""
    model.eval()
    total_n = 0
    nll_sum = 0.0
    ent_sum = 0.0
    top1_hits = 0
    cat_hits = 0
    legal_hits = 0

    by_type = defaultdict(lambda: {"n": 0, "nll": 0.0, "ent": 0.0, "top1": 0, "cat_hit": 0})
    main_cat_prob_sums = defaultdict(list)
    attack_mode_preds = Counter()

    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        batch = collate_bc_batch(chunk)
        out = hierarchical_bc_loss(model, batch, ent_coef=0.0)
        logp = out["logp"]
        cat_lp = out["cat_lp"]
        mask = batch["mask"]
        actions = batch["actions"]
        sel_cats = batch["selected_categories"]

        sel_lp = logp.gather(1, actions[:, None]).squeeze(1)
        probs = torch.where(mask, logp.exp(), torch.zeros_like(logp))
        safe_lp = torch.where(mask, logp, torch.zeros_like(logp))
        ents = -(probs * safe_lp).sum(dim=-1)
        preds = logp.argmax(dim=-1)
        cat_preds = cat_lp.argmax(dim=-1)

        for i, row in enumerate(chunk):
            dt = row["decision_type"]
            p_idx = int(preds[i].item())
            t_idx = int(actions[i].item())
            c_pred = int(cat_preds[i].item())
            c_true = int(sel_cats[i].item())
            row_nll = float(-sel_lp[i].item())
            row_ent = float(ents[i].item())
            is_top1 = int(p_idx == t_idx)
            is_cat = int(c_pred == c_true)
            is_legal = int(0 <= p_idx < len(row["action_mask"]) and row["action_mask"][p_idx])

            total_n += 1
            nll_sum += row_nll
            ent_sum += row_ent
            top1_hits += is_top1
            cat_hits += is_cat
            legal_hits += is_legal

            st = by_type[dt]
            st["n"] += 1
            st["nll"] += row_nll
            st["ent"] += row_ent
            st["top1"] += is_top1
            st["cat_hit"] += is_cat

            if dt == "main_action":
                present_cats = set(row["categories"])
                for cid in present_cats:
                    cname = arena.ACTION_CATEGORIES[cid]
                    main_cat_prob_sums[cname].append(float(cat_lp[i, cid].exp().item()))
            elif dt == "attack_mode":
                pred_name = arena.ACTION_CATEGORIES[row["categories"][p_idx]]
                true_name = arena.ACTION_CATEGORIES[c_true]
                attack_mode_preds[(true_name, pred_name)] += 1

    per_type_summary = {}
    for dt, st in sorted(by_type.items()):
        n = max(1, st["n"])
        per_type_summary[dt] = {
            "count": st["n"],
            "nll": round(st["nll"] / n, 4),
            "top1_acc": round(st["top1"] / n, 4),
            "cat_acc": round(st["cat_hit"] / n, 4),
            "mean_entropy": round(st["ent"] / n, 4),
        }

    main_cat_dist = {
        cname: {
            "present_count": len(vals),
            "mean_prob": round(sum(vals) / len(vals), 4),
            "min_prob": round(min(vals), 4),
            "max_prob": round(max(vals), 4),
        }
        for cname, vals in sorted(main_cat_prob_sums.items())
    }

    denom = max(1, total_n)
    return {
        "count": total_n,
        "nll": round(nll_sum / denom, 4),
        "top1_acc": round(top1_hits / denom, 4),
        "cat_acc": round(cat_hits / denom, 4),
        "mean_entropy": round(ent_sum / denom, 4),
        "legal_action_rate": round(legal_hits / denom, 4),
        "per_decision_type": per_type_summary,
        "main_action_category_probs": main_cat_dist,
        "attack_mode_confusion": {f"{t}->{p}": c for (t, p), c in sorted(attack_mode_preds.items())},
    }
