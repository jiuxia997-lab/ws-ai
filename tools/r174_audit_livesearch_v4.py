"""WS-AI R174: Audit LiveSearch_v4 (+attack_mode frontal/side search + K=6 CRN + public zones + LIFO stock).

Runs two strict 128-game paired 8-deck A/B benchmarks (100% ZERO_TEACHER_SCOPE, fb == 0, nt == 0):
1. LiveSearch_v4 (K=6, +attack_mode) vs Raw R171c_v3_H_yn_all3 (comparing directly vs R172c's 94-34 = 73.44%).
2. Direct H2H: LiveSearch_v4 (K=6, +attack_mode) vs LiveSearch_v3 (K=4, no attack_mode).
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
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
OUT = BASE / "r174" / "formal_lifo"
CHAMP_CKPT = BASE / "r171" / "decoupled_heads" / "r171c_v3_H_yn_all3.pt"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import live_search as ls  # noqa: E402
import training_gate as g  # noqa: E402
import r172_validate_live_search_ab as r172  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]

_DB = None
_DECKS = None
_DECK_IDS = None
_MODEL = None


def _init_worker(ckpt_path: str):
    global _DB, _DECKS, _DECK_IDS, _MODEL
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL)
    _DECK_IDS = {dk: ls.load_deck_ids(REPO / "decks" / "ch07" / f"{dk}.txt") for dk in DECK_POOL}
    _MODEL = a.build_model_from_checkpoint(a.load_checkpoint(Path(ckpt_path))).eval().requires_grad_(False)


@torch.inference_mode()
def _play_v4_match(spec):
    ep_seed, d1, d2, first, seat_v4, mode_opp = spec  # mode_opp: "raw" or "v3"
    gs = ls.TrackedState(_DB, [_DECKS[d1], _DECKS[d2]], seed=ep_seed)
    gs.moves = []
    eng = g.StrictEngine(gs, ep_seed, deck_reorder=True)
    eng.clock_audit = True; eng.slot_enabled = True; eng.protected_seats = {1, 2}
    eng.rule_audit = Counter(); eng.episode = f"r174-{ep_seed}"; eng.rows = [{"seq": 0}]
    actual_attacks = Counter()
    def record_attack(*_):
        actual_attacks[gs.turn + 1] += 1
    eng.attack_observer = record_attack

    p1 = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(ep_seed + 1),
                       record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)
    p2 = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(ep_seed + 2),
                       record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)

    s_v4 = ls.LiveWithinTurnSearcher(
        _MODEL, _DB,
        me_deck_ids=_DECK_IDS[d1 if seat_v4 == 1 else d2],
        op_deck_ids=_DECK_IDS[d2 if seat_v4 == 1 else d1],
        k_det=6, max_cands=5,
    )
    seat_opp = 3 - seat_v4
    s_v3 = None
    if mode_opp == "v3":
        s_v3 = ls.LiveWithinTurnSearcher(
            _MODEL, _DB,
            me_deck_ids=_DECK_IDS[d1 if seat_opp == 1 else d2],
            op_deck_ids=_DECK_IDS[d2 if seat_opp == 1 else d1],
            k_det=4, max_cands=5,
        )

    v3_types = frozenset(("clock", "main_action", "climax_play", "attack_choice"))
    v4_types = frozenset(("clock", "main_action", "climax_play", "attack_choice", "attack_mode"))

    dec_no = 0
    t_ms_v4 = 0.0
    mode_searched, mode_overridden, gain = 0, 0, 0.0
    attacks_by_turn = {1: Counter(), 2: Counter()}
    turns_seen = {1: set(), 2: set()}

    gen = eng.play_game(first_player=first - 1)
    req = next(gen)
    step = 0
    try:
        while req is not None and step < 2048:
            p = req["p"]
            t = req["t"]
            if eng.gs.turn == (p - 1) and eng.gs.turn_no >= 2:
                turns_seen[p].add(eng.gs.turn_no)

            use_searcher = None
            if p == seat_v4 and t in v4_types and eng.gs.turn == (p - 1):
                use_searcher = s_v4
            elif p == seat_opp and s_v3 is not None and t in v3_types and eng.gs.turn == (p - 1):
                use_searcher = s_v3

            if use_searcher is not None:
                sim_acts = a.enumerate_actions(eng, req)
                if sim_acts and len(sim_acts) >= 2:
                    dec_no += 1
                    s, c_t = a.observe(eng, req, sim_acts, action_encoding=2, feature_schema_version=a.FEATURE_SCHEMA_V3)
                    ids = torch.tensor([_MODEL.card_lookup.get((x.card or {}).get("id"), 0) for x in sim_acts], dtype=torch.long)
                    cats = a.action_categories(t, sim_acts)
                    lp, _, _, val = _MODEL.policy_distribution(
                        s.unsqueeze(0), c_t.unsqueeze(0), ids.unsqueeze(0),
                        categories=torch.tensor([cats], dtype=torch.long),
                        mask=torch.ones((1, len(sim_acts)), dtype=torch.bool),
                        yesno_v1=a.yn.batch([None]),
                    )
                    probs = lp[0].exp().tolist()
                    frame = r172._synth_lossy_ch07_frame(eng, req, sim_acts, dec_no, include_public_zones=True)
                    idx, sinfo = use_searcher.select_action(frame, {"probabilities": probs, "value": float(val[0].item())})
                    if use_searcher is s_v4 and sinfo.get("searched"):
                        t_ms_v4 += sinfo["elapsed_ms"]
                        if t == "attack_mode":
                            mode_searched += 1
                            if sinfo.get("changed"):
                                mode_overridden += 1
                                gain += sinfo["q_best"] - sinfo["q_prior"]
                    chosen = sim_acts[idx]
                    ans = chosen.answer
                    if t == "attack_choice" and not chosen.skip and eng.gs.turn_no >= 2:
                        attacks_by_turn[p][eng.gs.turn_no] += 1
                else:
                    ans = p1.answer(req) if p == 1 else p2.answer(req)
            else:
                ans = p1.answer(req) if p == 1 else p2.answer(req)
                if t == "attack_choice" and ans and eng.gs.turn_no >= 2:
                    attacks_by_turn[p][eng.gs.turn_no] += 1

            eng.rows.append({"seq": step})
            req = gen.send(ans)
            step += 1
    except StopIteration:
        if gs.winner not in (0, 1):
            gs.winner = None

    fb = (
        sum(v for (_, s), v in p1.decision_sources.items() if s in ("fallback", "heuristic", "teacher", "unrepresented_teacher"))
        + sum(v for (_, s), v in p2.decision_sources.items() if s in ("fallback", "heuristic", "teacher", "unrepresented_teacher"))
    )
    if s_v4.frame_mismatches or (s_v3 and s_v3.frame_mismatches):
        raise ValueError(f"invalid public frame in {spec}")
    ts_v4 = turns_seen[seat_v4]
    atks_v4 = [attacks_by_turn[seat_v4].get(tn, 0) for tn in ts_v4]
    if step >= 2048 or any("safety limit" in k for k in eng.rule_audit):
        gs.winner = None
    return (
        seat_v4, gs.winner, fb,
        len(ts_v4), sum(atks_v4), sum(1 for x in atks_v4 if x < 3),
        s_v4.total_searched, s_v4.total_overridden, t_ms_v4, mode_searched, mode_overridden, gain, actual_attacks[seat_v4],
    )


def run_suite(name: str, mode_opp: str, seed_base: int):
    t0 = time.time()
    specs = []
    idx = 0
    for i in range(8):
        for j in range(8):
            idx += 1
            first = 1 if idx % 2 else 2
            specs.append((seed_base + idx * 2 - 1, DECK_POOL[i], DECK_POOL[j], first, 1, mode_opp))
            specs.append((seed_base + idx * 2 - 1, DECK_POOL[i], DECK_POOL[j], first, 2, mode_opp))
    print(f"\n[R174-{name}] Running {len(specs)} paired 8-deck games (LiveSearch_v4 vs {mode_opp})...", flush=True)
    w_v4, w_opp, nt, fb_tot = 0, 0, 0, 0
    t_turns, t_atks, t_lt3, t_srch, t_ov, t_ms, t_ms_m, t_mo_m = 0, 0, 0, 0, 0, 0.0, 0, 0
    total_gain = 0.0
    total_attacks = 0
    with ProcessPoolExecutor(max_workers=int(os.getenv("WS_WORKERS", "6")), initializer=_init_worker, initargs=(str(CHAMP_CKPT),)) as ex:
        for di, (sv4, w, fb, ntu, natk, nlt3, ns, no, ms, m_s, m_o, gain, attacks) in enumerate(ex.map(_play_v4_match, specs, chunksize=1), 1):
            total_gain += gain
            total_attacks += attacks
            with (OUT / (name + ".jsonl")).open("a") as log:
                print(json.dumps(dict(spec=specs[di-1], winner=w, fb=fb, turns=ntu, attacks=natk,
                                      lt3=nlt3, searched=ns, overrides=no, ms=ms, modes=m_s,
                                      changes=m_o, gain=gain, all_attacks=attacks)), file=log)
            fb_tot += fb; t_turns += ntu; t_atks += natk; t_lt3 += nlt3
            t_srch += ns; t_ov += no; t_ms += ms; t_ms_m += m_s; t_mo_m += m_o
            if w == (sv4 - 1): w_v4 += 1
            elif w == (1 - (sv4 - 1)): w_opp += 1
            else: nt += 1
            if di % 8 == 0 or di == len(specs):
                dec = w_v4 + w_opp
                print(f"  [{di:3d}/{len(specs)}] v4 vs {mode_opp}: {w_v4}-{w_opp} ({w_v4/max(1,dec):.2%}, nt={nt}) "
                      f"| atk/T={t_atks/max(1,t_turns):.2f} lt3={t_lt3/max(1,t_turns):.1%} "
                      f"| mode_ov={t_mo_m}/{t_ms_m} | {t_ms/max(1,t_srch):.0f}ms", flush=True)
    assert fb_tot == 0
    dec = w_v4 + w_opp
    wr = w_v4 / max(1, dec)
    p_val = 2.0 * sum(math.comb(dec, k) for k in range(max(w_v4, w_opp), dec + 1)) / (2 ** dec) if dec > 0 else 1.0
    elo_d = round(400.0 * math.log10(max(1e-4, wr) / max(1e-4, 1.0 - wr)), 1) if 0 < wr < 1 else 0.0
    return {
        "name": name, "opp": mode_opp, "wins_v4": w_v4, "wins_opp": w_opp, "nt": nt, "fb": fb_tot,
        "wr": round(wr, 4), "exact_binom_p": round(p_val, 6), "est_dElo": elo_d,
        "avg_attacks_per_game": total_attacks / len(specs),
        "avg_attacks_after_opening_per_game": t_atks / len(specs),
        "mode_delta_q_per_change": total_gain / max(1, t_mo_m),
        "avg_atks_per_turn": round(t_atks / max(1, t_turns), 3),
        "lt3_atk_turn_rate": round(t_lt3 / max(1, t_turns), 4),
        "override_rate": round(t_ov / max(1, t_srch), 4),
        "attack_mode_searched": t_ms_m, "attack_mode_overridden": t_mo_m,
        "avg_ms_per_decision": round(t_ms / max(1, t_srch), 1),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if any(OUT.iterdir()):
        raise FileExistsError(OUT)
    res_raw = run_suite("v4_vs_raw", "raw", 197430000)
    res_v3 = run_suite("v4_vs_v3", "v3", 197440000)
    summary = {"v4_vs_raw": res_raw, "v4_vs_v3": res_v3}
    (OUT / "r174_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    assert not (res_raw["nt"] or res_v3["nt"])
    print(f"\n[R174] DONE:\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
