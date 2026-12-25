"""WS-AI R157 Stage 1: Universal Best-Candidate Level-Up Counterfactual Search (Zero Hand-Coded Rules).

For every `level` decision across all 8 decks (256 episodes: 32/deck, 50% E2 self-play + 50% Heuristic),
evaluates ALL distinct card-ID candidates in the 7-card clock with paired K=8 rollouts (identical continuation seeds).
Automatically discovers BOTH color-unlocking AND Experience / named-level-zone quests (e.g. gay/hyj Level 3 cards)
purely from actual game outcomes, with ZERO deck-specific or mechanic-specific heuristics!

Disjoint seed bands:
- Source episodes: 195710001..195710256 (192 train / 64 test)
- CF branches:     195720000 + ep_idx * 4096 + w_i * 32 + k
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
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
R157 = BASE / "r157"
E2_PATH = BASE / "r153" / "ppo_8deck_v3" / "r153_v3_E2.pt"
E2_SHA = "15880409929442957b7f694b67210df4db9d05de65127211c1e68d09ead04f3b"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import players  # noqa: E402
import training_gate as g  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]
SCOPE = {"level", "clock", "main_action", "climax_play", "attack_choice", "attack_mode", "yesno", "choose"}

_DB = None
_DECKS = None
_MODEL = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def exact_mcnemar(b_over_a: int, a_over_b: int) -> float:
    n = b_over_a + a_over_b
    if n == 0:
        return 1.0
    k = min(b_over_a, a_over_b)
    log_half = math.log(0.5)
    lg_n = math.lgamma(n + 1)
    p = sum(math.exp(lg_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + n * log_half) for i in range(k + 1)) * 2.0
    return min(1.0, p)


def _init_worker():
    global _DB, _DECKS, _MODEL
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL)
    assert sha(E2_PATH) == E2_SHA
    _MODEL = a.build_model_from_checkpoint(a.load_checkpoint(E2_PATH)).eval().requires_grad_(False)


def _make_engine(pair, seed, seat, first, model, opp_kind):
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = False
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r157-ulv-{seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *row: None
    learner = a.ArenaDriver(
        eng, model, torch.Generator().manual_seed(seed),
        record=False, model_decisions=SCOPE, category_mix_eps=0.0,
    )
    if opp_kind == "selfplay":
        opp = a.ArenaDriver(
            eng, model, torch.Generator().manual_seed(seed + 7919),
            record=False, model_decisions=SCOPE, category_mix_eps=0.0,
        )
    else:
        opp = players.HeuristicDriver(eng)
    aux = players.HeuristicDriver(eng)
    return gs, eng, learner, opp, aux


def _step_answer(eng, req, seat, learner, opp, aux, opp_kind):
    p = req["p"]
    t = req["t"]
    if p != seat:
        if opp_kind == "selfplay":
            if t == "choose" and g.choose_teacher_reason(eng, req):
                return aux.answer(req)
            if t in SCOPE:
                return opp.answer(req)
            return aux.answer(req)
        return opp.answer(req)
    if t == "choose" and g.choose_teacher_reason(eng, req):
        return aux.answer(req)
    if t in SCOPE:
        return learner.answer(req)
    return aux.answer(req)


@torch.inference_mode()
def _run_branch(pair, ep_seed, seat, first, opp_kind, prefix_answers, branch_answer, cf_seed):
    gs, eng, learner, opp, aux = _make_engine(pair, ep_seed, seat, first, _MODEL, opp_kind)
    game = eng.play_game(first_player=first - 1)
    req = next(game)
    step = 0
    try:
        for ans in prefix_answers:
            if req is None:
                return None
            eng.rows.append({"seq": step})
            req = game.send(ans)
            step += 1
        if req is None:
            return None
        eng.rows.append({"seq": step})
        req = game.send(branch_answer)
        step += 1
        gs.rng = random.Random(cf_seed)
        eng.rng = random.Random(cf_seed)
        learner.rng = torch.Generator().manual_seed(cf_seed)
        if opp_kind == "selfplay":
            opp.rng = torch.Generator().manual_seed(cf_seed + 7919)
        while req is not None:
            if step >= 2048:
                return None
            ans = _step_answer(eng, req, seat, learner, opp, aux, opp_kind)
            eng.rows.append({"seq": step})
            req = game.send(ans)
            step += 1
    except StopIteration as stop:
        w = stop.value if stop.value is not None else gs.winner
        if w is None:
            return None
        return 1 if w == seat - 1 else 0
    except Exception:
        return None
    if gs.winner is None:
        return None
    return 1 if gs.winner == seat - 1 else 0


@torch.inference_mode()
def _process_episode(spec):
    ep_idx, ep_seed, pair, seat, first, opp_kind, split, k_pairs = spec
    gs, eng, learner, opp, aux = _make_engine(pair, ep_seed, seat, first, _MODEL, opp_kind)
    game = eng.play_game(first_player=first - 1)
    req = next(game)
    prefix = []
    windows = []
    step = 0

    while req is not None and step < 2048:
        p = req["p"]
        t = req["t"]
        if p == seat and t == "level":
            me = gs.players[seat - 1]
            me_lv = me.level_zone.size
            actions = a.enumerate_actions(eng, req)
            # Deduplicate by card ID so identical copies aren't rolled out twice
            rep_indices = []
            seen_ids = {}
            for i, x in enumerate(actions):
                cid = (x.card or {}).get("id") or f"idx_{i}"
                if cid not in seen_ids:
                    seen_ids[cid] = []
                    rep_indices.append(i)
                seen_ids[cid].append(i)
            if len(rep_indices) >= 2:
                s, c = a.observe(eng, req, actions, action_encoding=2, feature_schema_version=2)
                ids = torch.tensor([_MODEL.card_lookup.get((x.card or {}).get("id"), 0) for x in actions], dtype=torch.long)
                cats = torch.tensor(a.action_categories(t, actions), dtype=torch.long)
                yn_v1 = a.yn.live(_MODEL, eng, req)
                lp, _, _, _ = _MODEL.policy_distribution(
                    s.unsqueeze(0), c.unsqueeze(0), ids.unsqueeze(0),
                    categories=cats.unsqueeze(0),
                    mask=torch.ones(1, len(actions), dtype=torch.bool),
                    yesno_v1=a.yn.batch([yn_v1]),
                )
                lp0 = lp[0]
                probs0 = lp0.exp()
                model_top = int(lp0.argmax().item())
                windows.append((
                    me_lv, gs.turn_no, step, list(prefix),
                    [(i, actions[i].answer, (actions[i].card or {}).get("id") or "", (actions[i].card or {}).get("lv", 0)) for i in rep_indices],
                    seen_ids, model_top,
                    probs0.numpy(), s.numpy(), c.numpy(), ids.numpy(), cats.numpy(), yn_v1,
                ))

        ans = _step_answer(eng, req, seat, learner, opp, aux, opp_kind)
        prefix.append(ans)
        eng.rows.append({"seq": step})
        try:
            req = game.send(ans)
        except StopIteration:
            req = None
        step += 1

    out_records = []
    for w_i, item in enumerate(windows):
        (
            me_lv, turn_no, w_step, w_prefix,
            rep_list, seen_ids, model_top,
            probs0_np, s_np, c_np, ids_np, cats_np, yn_v1,
        ) = item
        # Evaluate every distinct candidate on the exact same K continuation seeds
        cand_wins = {}
        cand_res = {}
        for rep_i, rep_ans, rep_cid, rep_lv in rep_list:
            res_k = []
            for k in range(k_pairs):
                cf_seed = 195720000 + ep_idx * 4096 + w_i * 32 + k
                res_k.append(_run_branch(pair, ep_seed, seat, first, opp_kind, w_prefix, rep_ans, cf_seed))
            cand_res[rep_i] = res_k
            valid = [x for x in res_k if x is not None]
            cand_wins[rep_i] = (sum(valid), len(valid))

        # Find best candidate by win rate (tie-break by higher pre-policy prob)
        valid_reps = [r for r in rep_list if cand_wins[r[0]][1] > 0]
        if len(valid_reps) < 2:
            continue
        wrs = {r[0]: cand_wins[r[0]][0] / cand_wins[r[0]][1] for r in valid_reps}
        best_rep = max(valid_reps, key=lambda r: (wrs[r[0]], float(probs0_np[r[0]])))
        worst_wr = min(wrs.values())
        best_wr = wrs[best_rep[0]]
        spread = best_wr - worst_wr

        # Find representative of model's current top choice
        model_cid = next((cid for cid, idxs in seen_ids.items() if model_top in idxs), None)
        model_rep_i = next((r[0] for r in valid_reps if r[2] == model_cid), valid_reps[0][0])
        b_res = cand_res[best_rep[0]]
        m_res = cand_res[model_rep_i]
        t_only = sum(1 for a1, b1 in zip(b_res, m_res) if a1 == 1 and b1 == 0)
        b_only = sum(1 for a1, b1 in zip(b_res, m_res) if a1 == 0 and b1 == 1)
        valid_pairs = sum(1 for a1, b1 in zip(b_res, m_res) if a1 is not None and b1 is not None)

        # Build soft target distribution over ALL action indices proportional to exp(wr / 0.15)
        n_act = len(probs0_np)
        cid_to_wr = {r[2]: wrs[r[0]] for r in valid_reps}
        act_wrs = []
        for idx_a in range(n_act):
            cid_a = next((cid for cid, idxs in seen_ids.items() if idx_a in idxs), None)
            act_wrs.append(cid_to_wr.get(cid_a, worst_wr))
        mx = max(act_wrs)
        exps = [math.exp((v - mx) / 0.12) for v in act_wrs]
        z = sum(exps)
        target_probs = [e / z for e in exps]

        out_records.append({
            "family": "universal_level",
            "deck": pair[seat - 1],
            "opp_deck": pair[2 - seat],
            "opp_kind": opp_kind,
            "split": split,
            "ep_idx": ep_idx,
            "ep_seed": ep_seed,
            "t": "level",
            "me_lv": me_lv,
            "turn_no": turn_no,
            "n_distinct": len(valid_reps),
            "best_idx": best_rep[0],
            "best_cid": best_rep[2],
            "best_card_lv": best_rep[3],
            "model_top_idx": model_top,
            "best_wr": best_wr,
            "model_wr": wrs[model_rep_i],
            "spread": spread,
            "valid_pairs": valid_pairs,
            "t_only": t_only,
            "b_only": b_only,
            "target_probs": target_probs,
            "pre_probs": probs0_np,
            "state": s_np,
            "candidates": c_np,
            "card_ids": ids_np,
            "categories": cats_np,
            "yesno_v1": yn_v1,
        })
    return out_records


def main():
    t0 = time.perf_counter()
    assert sha(E2_PATH) == E2_SHA
    out_dir = R157 / "stage1_universal_level_cf"
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = []
    ep_idx = 0
    for d_i, dk in enumerate(DECK_POOL):
        for j in range(32):
            ep_idx += 1
            opp_dk = DECK_POOL[(d_i + j) % len(DECK_POOL)]
            seat = 1 if (j % 2 == 0) else 2
            first = 1 if ((j // 2) % 2 == 0) else 2
            pair = [dk, opp_dk] if seat == 1 else [opp_dk, dk]
            opp_kind = "selfplay" if (j < 16) else "heuristic"
            split = "train" if ((j % 4) < 3) else "test"
            specs.append((ep_idx, 195710000 + ep_idx, pair, seat, first, opp_kind, split, 8))

    print(f"[R157-S1] Running Universal Best-Candidate Level CF: {len(specs)} eps x ALL distinct candidates x K=8...", flush=True)
    all_recs = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as pool:
        for chunk in pool.map(_process_episode, specs, chunksize=2):
            all_recs.extend(chunk)

    torch.save(all_recs, out_dir / "universal_level_cf_records.pt")

    by_dk = {}
    for dk in DECK_POOL:
        dr = [r for r in all_recs if r["deck"] == dk]
        lv3_best = sum(1 for r in dr if r["best_card_lv"] == 3 and r["spread"] >= 0.25)
        strong = [r for r in dr if r["spread"] >= 0.25]
        by_dk[dk] = {
            "windows": len(dr),
            "strong_signal_windows": len(strong),
            "avg_spread_pp": round(100.0 * sum(r["spread"] for r in dr) / max(1, len(dr)), 2),
            "best_is_lv3_in_strong": lv3_best,
            "best_lv3_rate_in_strong": round(lv3_best / max(1, len(strong)), 4),
        }

    summary = {
        "total_episodes": len(specs),
        "total_windows": len(all_recs),
        "train_windows": sum(1 for r in all_recs if r["split"] == "train"),
        "test_windows": sum(1 for r in all_recs if r["split"] == "test"),
        "strong_signal_windows": sum(1 for r in all_recs if r["spread"] >= 0.25),
        "by_deck": by_dk,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "universal_level_cf_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R157-S1] DONE in {summary['elapsed_sec']}s windows={summary['total_windows']} strong={summary['strong_signal_windows']}", flush=True)
    for dk, v in by_dk.items():
        print(f"  {dk:10s}: win={v['windows']:3d} strong={v['strong_signal_windows']:3d} avg_spread={v['avg_spread_pp']:5.1f}pp lv3_best={v['best_is_lv3_in_strong']}/{v['strong_signal_windows']} ({v['best_lv3_rate_in_strong']*100:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
