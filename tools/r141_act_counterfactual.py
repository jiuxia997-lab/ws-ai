"""WS-AI R141 Stage 1: Paired Counterfactual Rollout Diagnosis for airen_v2 ACTs from R140_v2_A2.

Samples main_action states with legal use_act candidates from R140_v2_A2 playing airen_v2
(balanced across mirror, vs tuizi, vs xingta, seats 1/2, first 1/2), then runs K=8 paired
counterfactual rollouts (synchronized downstream RNG) comparing each legal ACT candidate
against A2's highest-scoring non-ACT baseline action.

Strict disjoint seed bands:
- Source episodes: 194110001..194110192 (144 train / 48 held-out test)
- Downstream counterfactual branches: 194120000 + ep_idx * 512 + w_i * 16 + k
"""
from collections import Counter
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
R141 = BASE / "r141"
A2_PATH = BASE / "r140" / "ppo_from_A0" / "r139_v2_A2.pt"
A2_SHA = "ac775a99249df59288c0a1477d2d16aaed0093a9ab66842ecc28450fe9999328"

sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import players  # noqa: E402
import training_gate as g  # noqa: E402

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
    assert sha(A2_PATH) == A2_SHA
    _MODEL = a.build_model_from_checkpoint(a.load_checkpoint(A2_PATH)).eval().requires_grad_(False)


def _make_engine(pair, seed, seat, first, model):
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = False
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r141-cf-{seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *row: None
    learner = a.ArenaDriver(
        eng, model, torch.Generator().manual_seed(seed),
        record=False, model_decisions=SCOPE, category_mix_eps=0.0,
    )
    opp = players.HeuristicDriver(eng)
    aux = players.HeuristicDriver(eng)
    return gs, eng, learner, opp, aux


def _step_answer(eng, req, seat, learner, opp, aux):
    p = req["p"]
    t = req["t"]
    if p != seat:
        return opp.answer(req)
    if t == "choose" and g.choose_teacher_reason(eng, req):
        return aux.answer(req)
    if t in SCOPE:
        return learner.answer(req)
    return aux.answer(req)


@torch.inference_mode()
def _run_branch(pair, ep_seed, seat, first, prefix_answers, branch_answer, cf_seed):
    gs, eng, learner, opp, aux = _make_engine(pair, ep_seed, seat, first, _MODEL)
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
        while req is not None:
            if step >= 2048:
                return None
            ans = _step_answer(eng, req, seat, learner, opp, aux)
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
    ep_idx, ep_seed, pair, seat, first, split, k_pairs = spec
    gs, eng, learner, opp, aux = _make_engine(pair, ep_seed, seat, first, _MODEL)
    game = eng.play_game(first_player=first - 1)
    req = next(game)
    prefix = []
    windows = []
    step = 0
    max_windows = 6

    while req is not None and step < 2048:
        p = req["p"]
        t = req["t"]
        if p == seat and t == "main_action" and len(windows) < max_windows:
            actions = a.enumerate_actions(eng, req)
            if len(actions) >= 2:
                act_indices = [i for i, x in enumerate(actions) if x.kind == "use_act"]
                non_indices = [i for i, x in enumerate(actions) if x.kind != "use_act"]
                if act_indices and non_indices:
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
                    base_i = max(non_indices, key=lambda i: float(lp0[i]))
                    # Deduplicate by (card_id, ability_index) within this state, evaluate up to 2 distinct ACTs
                    seen_act_keys = set()
                    for tac_i in act_indices:
                        if len(windows) >= max_windows:
                            break
                        cid = (actions[tac_i].card or {}).get("id") or "UNKNOWN"
                        akey = (cid, str(actions[tac_i].answer))
                        if akey in seen_act_keys:
                            continue
                        seen_act_keys.add(akey)
                        windows.append((
                            cid, step, list(prefix),
                            actions[tac_i].answer, actions[base_i].answer,
                            tac_i, base_i,
                            float(probs0[tac_i].item()),
                            float(sum(probs0[i].item() for i in act_indices)),
                            s.numpy(), c.numpy(), ids.numpy(), cats.numpy(), yn_v1,
                        ))
        ans = _step_answer(eng, req, seat, learner, opp, aux)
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
            card_id, w_step, w_prefix, tac_ans, base_ans,
            tac_i, base_i, p_act, p_act_cat,
            s_np, c_np, ids_np, cats_np, yn_v1,
        ) = item
        w_tac = w_base = t_only = b_only = valid_pairs = 0
        for k in range(k_pairs):
            cf_seed = 194120000 + ep_idx * 512 + w_i * 16 + k
            rt = _run_branch(pair, ep_seed, seat, first, w_prefix, tac_ans, cf_seed)
            rb = _run_branch(pair, ep_seed, seat, first, w_prefix, base_ans, cf_seed)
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
        net = t_only - b_only
        if delta_wr >= 0.25:
            label = 1
        elif delta_wr <= -0.25:
            label = 0
        else:
            label = -1
        out_records.append({
            "ep_idx": ep_idx,
            "ep_seed": ep_seed,
            "pair": pair,
            "opp_deck": pair[2 - seat],
            "seat": seat,
            "first": first,
            "split": split,
            "card_id": card_id,
            "step": w_step,
            "tac_idx": tac_i,
            "base_idx": base_i,
            "a2_p_act": round(p_act, 6),
            "a2_p_act_cat": round(p_act_cat, 6),
            "s": s_np,
            "c": c_np,
            "ids": ids_np,
            "cats": cats_np,
            "yn_v1": yn_v1,
            "k_pairs": valid_pairs,
            "w_tac": w_tac,
            "w_base": w_base,
            "t_only": t_only,
            "b_only": b_only,
            "delta_wr": round(delta_wr, 4),
            "net": net,
            "label": label,
        })
    return out_records


def main():
    t0 = time.perf_counter()
    assert sha(A2_PATH) == A2_SHA
    out_dir = R141 / "stage1_cf"
    out_dir.mkdir(parents=True, exist_ok=False)

    # 192 episodes (144 train / 48 test):
    # 3 opponents (airen_v2, tuizi, xingta) x 2 seats x 2 firsts = 12 cells x 16 eps = 192
    specs = []
    idx = 0
    for opp_dk in ("airen_v2", "tuizi", "xingta"):
        for seat in (1, 2):
            pair = ["airen_v2", opp_dk] if seat == 1 else [opp_dk, "airen_v2"]
            for first in (1, 2):
                for rep in range(16):
                    split = "train" if rep < 12 else "test"
                    specs.append((idx, 194110001 + idx, pair, seat, first, split, 8))
                    idx += 1
    assert len(specs) == 192

    print(f"[R141-Stage1] Collecting paired ACT counterfactuals across {len(specs)} airen_v2 episodes (K=8)...", flush=True)
    all_recs = []
    with ProcessPoolExecutor(12, initializer=_init_worker) as pool:
        for ep_i, recs in enumerate(pool.map(_process_episode, specs), start=1):
            all_recs.extend(recs)
            if ep_i % 32 == 0:
                pos = sum(1 for r in all_recs if r["label"] == 1)
                neg = sum(1 for r in all_recs if r["label"] == 0)
                print(f"  {ep_i}/{len(specs)} eps -> {len(all_recs)} ACT windows (pos={pos}, neg={neg}, {time.perf_counter()-t0:.1f}s)", flush=True)

    torch.save(all_recs, out_dir / "airen_v2_act_cf.pt")

    def _agg(sub):
        if not sub:
            return {"n": 0}
        pos = sum(1 for r in sub if r["label"] == 1)
        neg = sum(1 for r in sub if r["label"] == 0)
        amb = sum(1 for r in sub if r["label"] == -1)
        return {
            "n": len(sub),
            "pos": pos,
            "neg": neg,
            "amb": amb,
            "pos_rate": round(pos / len(sub), 4),
            "neg_rate": round(neg / len(sub), 4),
            "mean_delta_wr": round(sum(r["delta_wr"] for r in sub) / len(sub), 4),
            "mean_a2_p_act": round(sum(r["a2_p_act"] for r in sub) / len(sub), 6),
        }

    cards_seen = sorted({r["card_id"] for r in all_recs})
    summary = {
        "source_model": str(A2_PATH),
        "source_sha256": A2_SHA,
        "source_seed_range": [194110001, 194110192],
        "cf_seed_base": 194120000,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_windows": len(all_recs),
        "by_split": {sp: _agg([r for r in all_recs if r["split"] == sp]) for sp in ("train", "test")},
        "by_card_all": {cid: _agg([r for r in all_recs if r["card_id"] == cid]) for cid in cards_seen},
        "by_opp_all": {dk: _agg([r for r in all_recs if r["opp_deck"] == dk]) for dk in ("airen_v2", "tuizi", "xingta")},
    }
    (out_dir / "airen_v2_act_cf_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== R141 STAGE 1 ACT COUNTERFACTUAL SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
