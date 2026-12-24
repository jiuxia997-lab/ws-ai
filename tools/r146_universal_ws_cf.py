"""WS-AI R146 Stage 1: Universal WS Blind-Spot Paired Counterfactual Diagnosis on R141_v2_P1.

Diagnoses three universal strategy blind spots identified in R145 across ALL 3 decks
(tuizi, xingta, airen_v2) with 50% P1-selfplay + 50% Heuristic opponent:
1. clock_skip_lv23: Skipping clock at Level 2 or Level 3 vs P1's chosen clock action.
2. play_event: Playing a legal Event card in main_action vs P1's top non-event action.
3. yesno_decline: Declining a legal yesno prompt (especially PayCost / HandClock) vs accepting.

Strict disjoint seed bands (verified via verify_disjoint_seed_sets):
- Source episodes: 195010001..195010144 (108 train / 36 held-out test)
- Counterfactual branches: 195200000 + ep_idx * 4096 + w_i * 32 + k
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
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
R146 = BASE / "r146"
P1_PATH = BASE / "r141" / "ppo_from_C1" / "r139_v2_P1.pt"
P1_SHA = "255081da0c0770771ca124f0fb6248e9254fe6f5e154dd948085eedf9e7bba61"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import players  # noqa: E402
import training_gate as g  # noqa: E402
from r139_3deck_ppo import verify_disjoint_seed_sets  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2"]
SCOPE = {"level", "clock", "main_action", "climax_play", "attack_choice", "attack_mode", "yesno", "choose"}

_DB = None
_DECKS = None
_MODEL = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _init_worker():
    global _DB, _DECKS, _MODEL
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL)
    assert sha(P1_PATH) == P1_SHA
    _MODEL = a.build_model_from_checkpoint(a.load_checkpoint(P1_PATH)).eval().requires_grad_(False)


def _make_engine(pair, seed, seat, first, model, opp_kind):
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = False
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r146-cf-{seed}"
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
    cap_by_family = {"clock_lv2": 2, "clock_lv3": 3, "play_event": 3, "yesno_decline": 3}
    cnt_by_family = Counter()
    step = 0

    while req is not None and step < 2048:
        p = req["p"]
        t = req["t"]
        if p == seat and t in ("clock", "main_action", "yesno"):
            me = gs.players[seat - 1]
            me_lv = len(me.level) if hasattr(me.level, "__len__") else int(me.level)
            me_clk = len(me.clock) if hasattr(me.clock, "__len__") else int(me.clock)
            actions = a.enumerate_actions(eng, req)
            cand_pairs = []  # (family, subtag, tac_i, base_i)
            if len(actions) >= 2:
                if t == "clock" and me_lv in (2, 3):
                    fam = f"clock_lv{me_lv}"
                    if cnt_by_family[fam] < cap_by_family[fam]:
                        skip_idx = [i for i, x in enumerate(actions) if x.kind == "skip"]
                        clk_idx = [i for i, x in enumerate(actions) if x.kind != "skip"]
                        if skip_idx and clk_idx:
                            cand_pairs.append((fam, f"lv{me_lv}_clk{me_clk}", skip_idx[0], clk_idx))
                elif t == "main_action" and cnt_by_family["play_event"] < cap_by_family["play_event"]:
                    ev_idx = [i for i, x in enumerate(actions) if x.kind == "play_event"]
                    non_idx = [i for i, x in enumerate(actions) if x.kind != "play_event"]
                    if ev_idx and non_idx:
                        seen_ev = set()
                        for ei in ev_idx:
                            cid = (actions[ei].card or {}).get("id") or "UNKNOWN"
                            if cid in seen_ev:
                                continue
                            seen_ev.add(cid)
                            cand_pairs.append(("play_event", cid, ei, non_idx))
                            if len(seen_ev) >= 1:
                                break
                elif t == "yesno" and cnt_by_family["yesno_decline"] < cap_by_family["yesno_decline"]:
                    dec_idx = [i for i, x in enumerate(actions) if x.kind == "decline"]
                    acc_idx = [i for i, x in enumerate(actions) if x.kind == "accept"]
                    if dec_idx and acc_idx:
                        meta = str(req.get("meta") or "yesno")[:48]
                        src_c = req.get("source")
                        src_id = getattr(src_c, "card_id", None) or (src_c.get("id") if isinstance(src_c, dict) else None) or "UNKNOWN"
                        # Prioritize cost payments & high-level prompts
                        if ("Pay " in meta) or me_lv >= 2:
                            cand_pairs.append(("yesno_decline", f"{src_id}|{meta}|lv{me_lv}", dec_idx[0], acc_idx))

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
                for fam, subtag, tac_i, base_candidates in cand_pairs:
                    if cnt_by_family[fam] >= cap_by_family[fam]:
                        continue
                    base_i = max(base_candidates, key=lambda i: float(lp0[i]))
                    cnt_by_family[fam] += 1
                    windows.append((
                        fam, subtag, t, me_lv, me_clk, step, list(prefix),
                        actions[tac_i].answer, actions[base_i].answer,
                        tac_i, base_i,
                        float(probs0[tac_i].item()),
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
            fam, subtag, dec_type, me_lv, me_clk, w_step, w_prefix,
            tac_ans, base_ans, tac_i, base_i, p_tac,
            s_np, c_np, ids_np, cats_np, yn_v1,
        ) = item
        w_tac = w_base = t_only = b_only = valid_pairs = 0
        for k in range(k_pairs):
            cf_seed = 195200000 + ep_idx * 4096 + w_i * 32 + k
            rt = _run_branch(pair, ep_seed, seat, first, opp_kind, w_prefix, tac_ans, cf_seed)
            rb = _run_branch(pair, ep_seed, seat, first, opp_kind, w_prefix, base_ans, cf_seed)
            if rt is None or rb is None:
                continue
            valid_pairs += 1
            w_tac += rt
            w_base += rb
            if rt > rb:
                t_only += 1
            elif rb > rt:
                b_only += 1
        if valid_pairs < k_pairs:
            continue
        delta_wr = (w_tac - w_base) / valid_pairs
        label = 1 if delta_wr >= 0.25 else (0 if delta_wr <= -0.25 else -1)
        out_records.append({
            "ep_idx": ep_idx, "ep_seed": ep_seed, "pair": pair,
            "model_deck": pair[seat - 1], "opp_deck": pair[2 - seat],
            "seat": seat, "first": first, "opp_kind": opp_kind, "split": split,
            "family": fam, "subtag": subtag, "dec_type": dec_type,
            "me_lv": me_lv, "me_clk": me_clk, "step": w_step,
            "tac_idx": tac_i, "base_idx": base_i, "p1_p_tac": round(p_tac, 6),
            "s": s_np, "c": c_np, "ids": ids_np, "cats": cats_np, "yn_v1": yn_v1,
            "k_pairs": valid_pairs, "w_tac": w_tac, "w_base": w_base,
            "t_only": t_only, "b_only": b_only, "delta_wr": round(delta_wr, 4),
            "label": label,
        })
    return out_records


def main():
    t0 = time.perf_counter()
    assert sha(P1_PATH) == P1_SHA
    out_dir = R146 / "stage1_universal_cf"
    out_dir.mkdir(parents=True, exist_ok=False)

    # 144 episodes = 9 ordered matchups x 16 games (2 seats x 2 first x 2 opp_kind x 2 reps)
    verify_disjoint_seed_sets({
        "dev_holdout": set(range(193950001, 193950577)),
        "confirm_holdout": set(range(194400001, 194400577)),
        "r146_cf_source": set(range(195010001, 195010145)),
        "r146_cf_branches": set(range(195200000, 195800000)),
    })

    deck_pairs = [[d1, d2] for d1 in DECK_POOL for d2 in DECK_POOL]
    specs = []
    idx = 0
    for rep in range(2):
        for pair in deck_pairs:
            for opp_kind in ("selfplay", "heuristic"):
                for seat in (1, 2):
                    for first in (1, 2):
                        idx += 1
                        split = "test" if (idx % 4 == 0) else "train"
                        specs.append((idx, 195010000 + idx, pair, seat, first, opp_kind, split, 8))
    assert len(specs) == 144

    all_recs = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as pool:
        for done, chunk in enumerate(pool.map(_process_episode, specs, chunksize=2), start=1):
            all_recs.extend(chunk)
            if done % 24 == 0 or done == len(specs):
                print(f"  [R146-CF] {done}/144 eps processed, windows={len(all_recs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    torch.save(all_recs, out_dir / "universal_cf_records.pt")

    # Aggregate statistics by family, deck, opp_kind, and top subtags
    def _stat(rows):
        if not rows:
            return {"n": 0}
        n = len(rows)
        mean_d = sum(r["delta_wr"] for r in rows) / n
        pos = sum(1 for r in rows if r["label"] == 1)
        neg = sum(1 for r in rows if r["label"] == 0)
        neu = sum(1 for r in rows if r["label"] == -1)
        mean_p = sum(r["p1_p_tac"] for r in rows) / n
        return {
            "n": n, "mean_delta_pp": round(100.0 * mean_d, 2),
            "pos": pos, "neg": neg, "neutral": neu,
            "mean_p1_prob": round(mean_p, 4),
        }

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "p1_sha256": P1_SHA,
        "episodes": len(specs),
        "total_windows": len(all_recs),
        "by_family": {},
        "by_family_and_deck": {},
        "by_family_and_opp": {},
        "top_subtags": {},
    }
    for fam in ("clock_lv2", "clock_lv3", "play_event", "yesno_decline"):
        fr = [r for r in all_recs if r["family"] == fam]
        summary["by_family"][fam] = _stat(fr)
        summary["by_family_and_deck"][fam] = {d: _stat([r for r in fr if r["model_deck"] == d]) for d in DECK_POOL}
        summary["by_family_and_opp"][fam] = {o: _stat([r for r in fr if r["opp_kind"] == o]) for o in ("selfplay", "heuristic")}
        by_sub = defaultdict(list)
        for r in fr:
            by_sub[r["subtag"]].append(r)
        summary["top_subtags"][fam] = {
            k: _stat(v) for k, v in sorted(by_sub.items(), key=lambda kv: -len(kv[1]))[:12]
        }

    (out_dir / "stage1_cf_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== R146 STAGE 1 UNIVERSAL CF COMPLETE ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "top_subtags"}, indent=2), flush=True)
    print("=== TOP SUBTAGS ===", flush=True)
    print(json.dumps(summary["top_subtags"], indent=2), flush=True)


if __name__ == "__main__":
    main()
