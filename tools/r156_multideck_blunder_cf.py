"""WS-AI R156 Stage 1: 8-Deck 5-Blunder Paired Counterfactual Lookahead Diagnosis on R153_v3_E2.

Diagnoses five universal real-WS blunder categories across all 8 decks (50% E2 self-play + 50% Heuristic):
1. level_color: Level-up card matching a needed hand color vs non-matching color.
2. clock_lv3: Skipping clock at Level 3 vs E2's chosen clock card.
3. t1_first_overplay: Passing main phase on Turn 1 (going first, 1 attack max) once >=1 front-row char is played vs playing another char.
4. low_atk_climax: Skipping climax_play on Turn 1 or with <=1 standing front-row attacker vs playing climax.
5. attack_mode_underdog: Choosing side attack vs frontal attack when attacker power < defender power.

Disjoint seed bands:
- Source episodes: 195610001..195610256 (192 train / 64 test)
- CF branches:     195620000 + ep_idx * 4096 + w_i * 32 + k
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
R156 = BASE / "r156"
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
    eng.episode = f"r156-cf-{seed}"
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
    cap = {"level_color": 2, "clock_lv3": 2, "t1_first_overplay": 2, "low_atk_climax": 2, "attack_mode_underdog": 2}
    cnt = Counter()
    step = 0

    while req is not None and step < 2048:
        p = req["p"]
        t = req["t"]
        if p == seat and t in ("level", "clock", "main_action", "climax_play", "attack_mode"):
            me = gs.players[seat - 1]
            op = gs.players[2 - seat]
            me_lv = me.level_zone.size
            me_clk = me.clock.size
            actions = a.enumerate_actions(eng, req)
            cand_pairs = []  # (family, subtag, tac_candidates, base_candidates)
            if len(actions) >= 2:
                if t == "level" and cnt["level_color"] < cap["level_color"]:
                    existing_lv_colors = {c.card.color for c in me.level_zone.cards if c.card.color}
                    needed_hand_colors = {
                        c.card.color for c in me.hand.cards
                        if c.card.color and c.card.color not in existing_lv_colors
                        and (c.card.cat == "Climax" or c.card.level >= 1)
                    }
                    if needed_hand_colors:
                        match_idx = [i for i, x in enumerate(actions)
                                     if (x.card or {}).get("col") is not None
                                     and _col_letter((x.card or {}).get("col")) in needed_hand_colors]
                        non_idx = [i for i in range(len(actions)) if i not in match_idx]
                        if match_idx and non_idx:
                            cand_pairs.append(("level_color", f"lv{me_lv}_need{len(needed_hand_colors)}", match_idx, non_idx))
                elif t == "clock" and me_lv == 3 and cnt["clock_lv3"] < cap["clock_lv3"]:
                    skip_idx = [i for i, x in enumerate(actions) if x.kind == "skip"]
                    clk_idx = [i for i, x in enumerate(actions) if x.kind != "skip"]
                    if skip_idx and clk_idx:
                        cand_pairs.append(("clock_lv3", f"lv3_clk{me_clk}", skip_idx, clk_idx))
                elif t == "main_action" and gs.turn_no == 1 and cnt["t1_first_overplay"] < cap["t1_first_overplay"]:
                    front_cnt = sum(1 for s_name in ("left", "mid", "right") if me.stage[s_name].top is not None)
                    if front_cnt >= 1:
                        pass_idx = [i for i, x in enumerate(actions) if x.kind == "pass"]
                        play_idx = [i for i, x in enumerate(actions) if x.kind == "play_char"]
                        if pass_idx and play_idx:
                            cand_pairs.append(("t1_first_overplay", f"front{front_cnt}", pass_idx, play_idx))
                elif t == "climax_play" and cnt["low_atk_climax"] < cap["low_atk_climax"]:
                    stand_front = sum(1 for s_name in ("left", "mid", "right")
                                      if me.stage[s_name].top is not None and me.stage[s_name].top.pos == "Stand")
                    if gs.turn_no == 1 or stand_front <= 1:
                        skip_idx = [i for i, x in enumerate(actions) if x.kind == "skip"]
                        cx_idx = [i for i, x in enumerate(actions) if x.kind != "skip"]
                        if skip_idx and cx_idx:
                            tag = "t1" if gs.turn_no == 1 else f"atk{stand_front}"
                            cand_pairs.append(("low_atk_climax", tag, skip_idx, cx_idx))
                elif t == "attack_mode" and cnt["attack_mode_underdog"] < cap["attack_mode_underdog"]:
                    side_idx = [i for i, x in enumerate(actions) if x.kind == "side"]
                    front_idx = [i for i, x in enumerate(actions) if x.kind == "frontal"]
                    slot = req.get("slot")
                    atk_card = me.stage[slot].top if slot in me.stage else None
                    opp_slot = {"left": "right", "mid": "mid", "right": "left"}.get(slot)
                    def_card = op.stage[opp_slot].top if opp_slot in op.stage else None
                    if side_idx and front_idx and atk_card is not None and def_card is not None:
                        atk_pw = atk_card.power()
                        def_pw = def_card.power()
                        if atk_pw < def_pw:
                            cand_pairs.append(("attack_mode_underdog", f"gap{def_pw - atk_pw}", side_idx, front_idx))

            if cand_pairs:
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
                for fam, subtag, tac_cands, base_cands in cand_pairs:
                    if cnt[fam] >= cap[fam]:
                        continue
                    tac_i = max(tac_cands, key=lambda i: float(lp0[i]))
                    base_i = max(base_cands, key=lambda i: float(lp0[i]))
                    cnt[fam] += 1
                    windows.append((
                        fam, subtag, t, me_lv, me_clk, gs.turn_no, step, list(prefix),
                        actions[tac_i].answer, actions[base_i].answer,
                        tac_i, base_i,
                        float(probs0[tac_i].item()), float(probs0[base_i].item()),
                        s.numpy(), c.numpy(), ids.numpy(), cats.numpy(), yn_v1,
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
            fam, subtag, dec_type, me_lv, me_clk, turn_no, w_step, w_prefix,
            tac_ans, base_ans, tac_i, base_i, p_tac, p_base,
            s_np, c_np, ids_np, cats_np, yn_v1,
        ) = item
        w_tac = w_base = t_only = b_only = valid_pairs = 0
        for k in range(k_pairs):
            cf_seed = 195620000 + ep_idx * 4096 + w_i * 32 + k
            rt = _run_branch(pair, ep_seed, seat, first, opp_kind, w_prefix, tac_ans, cf_seed)
            rb = _run_branch(pair, ep_seed, seat, first, opp_kind, w_prefix, base_ans, cf_seed)
            if rt is None or rb is None:
                continue
            valid_pairs += 1
            w_tac += rt
            w_base += rb
            if rt == 1 and rb == 0:
                t_only += 1
            elif rt == 0 and rb == 1:
                b_only += 1
        if valid_pairs == 0:
            continue
        delta = (w_tac - w_base) / valid_pairs
        label = 1 if (w_tac - w_base) >= 2 else (0 if (w_base - w_tac) >= 2 else -1)
        out_records.append({
            "family": fam,
            "subtag": subtag,
            "deck": pair[seat - 1],
            "opp_deck": pair[2 - seat],
            "opp_kind": opp_kind,
            "split": split,
            "ep_idx": ep_idx,
            "ep_seed": ep_seed,
            "t": dec_type,
            "me_lv": me_lv,
            "me_clk": me_clk,
            "turn_no": turn_no,
            "tac_idx": tac_i,
            "base_idx": base_i,
            "p_tac": p_tac,
            "p_base": p_base,
            "valid_pairs": valid_pairs,
            "w_tac": w_tac,
            "w_base": w_base,
            "t_only": t_only,
            "b_only": b_only,
            "delta": delta,
            "label": label,
            "state": s_np,
            "candidates": c_np,
            "card_ids": ids_np,
            "categories": cats_np,
            "yesno_v1": yn_v1,
        })
    return out_records


def _col_letter(col_idx):
    # encode.COLORS: Y=0, G=1, R=2, B=3
    return {0: "Y", 1: "G", 2: "R", 3: "B"}.get(col_idx, "")


def main():
    t0 = time.perf_counter()
    assert sha(E2_PATH) == E2_SHA
    out_dir = R156 / "stage1_blunder_cf"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 256 balanced episodes across all 8 decks (32 per deck: 16 selfplay + 16 heuristic; 75% train / 25% test)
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
            specs.append((ep_idx, 195610000 + ep_idx, pair, seat, first, opp_kind, split, 8))

    print(f"[R156-S1] Running {len(specs)} episodes x K=8 paired CF rollouts across 8 decks...", flush=True)
    all_recs = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as pool:
        for chunk in pool.map(_process_episode, specs, chunksize=2):
            all_recs.extend(chunk)

    torch.save(all_recs, out_dir / "blunder_cf_records.pt")

    summary = {"total_episodes": len(specs), "total_windows": len(all_recs), "families": {}}
    by_fam = defaultdict(list)
    for r in all_recs:
        by_fam[r["family"]].append(r)

    for fam in ("level_color", "clock_lv3", "t1_first_overplay", "low_atk_climax", "attack_mode_underdog"):
        recs = by_fam[fam]
        n_w = len(recs)
        n_p = sum(r["valid_pairs"] for r in recs)
        w_t = sum(r["w_tac"] for r in recs)
        w_b = sum(r["w_base"] for r in recs)
        t_o = sum(r["t_only"] for r in recs)
        b_o = sum(r["b_only"] for r in recs)
        diff_pp = round(100.0 * (w_t - w_b) / n_p, 2) if n_p else 0.0
        p_val = round(exact_mcnemar(t_o, b_o), 6)
        mean_p_tac = round(sum(r["p_tac"] for r in recs) / n_w, 4) if n_w else 0.0
        by_dk = {}
        for dk in DECK_POOL:
            dr = [r for r in recs if r["deck"] == dk]
            dp = sum(r["valid_pairs"] for r in dr)
            dwt = sum(r["w_tac"] for r in dr)
            dwb = sum(r["w_base"] for r in dr)
            by_dk[dk] = {
                "windows": len(dr),
                "pairs": dp,
                "diff_pp": round(100.0 * (dwt - dwb) / dp, 2) if dp else 0.0,
            }
        summary["families"][fam] = {
            "windows": n_w,
            "train_windows": sum(1 for r in recs if r["split"] == "train"),
            "test_windows": sum(1 for r in recs if r["split"] == "test"),
            "valid_pairs": n_p,
            "tac_wr": round(w_t / n_p, 4) if n_p else 0.0,
            "base_wr": round(w_b / n_p, 4) if n_p else 0.0,
            "diff_pp": diff_pp,
            "t_only": t_o,
            "b_only": b_o,
            "mcnemar_p": p_val,
            "mean_p_tac_pre": mean_p_tac,
            "significant_positive": bool(diff_pp > 0 and p_val < 0.05),
            "by_deck": by_dk,
        }
        print(
            f"  [{fam:20s}] win={n_w:3d} pairs={n_p:4d} diff={diff_pp:+6.2f} pp "
            f"({t_o}:{b_o} p={p_val:.6f}) pre_p={mean_p_tac:.3f} SIG={diff_pp > 0 and p_val < 0.05}",
            flush=True,
        )

    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    (out_dir / "blunder_cf_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R156-S1] DONE in {summary['elapsed_sec']}s -> {out_dir / 'blunder_cf_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
