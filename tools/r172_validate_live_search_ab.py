"""Historical v3 diagnostic. Use r174_audit_livesearch_v4 for checked native priors."""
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
OUT = BASE / "r174" / "legacy_v3_recheck"
CHAMP_CKPT = BASE / "r171" / "decoupled_heads" / "r171c_v3_H_yn_all3.pt"

sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import live_search as ls  # noqa: E402
from state import Pos, STAGE_ORDER  # noqa: E402
import training_gate as g  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]
COLOR_BITS = {"Y": 1, "G": 2, "R": 4, "B": 8}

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


def _synth_lossy_ch07_frame(eng, req, sim_acts, dec_no: int, *, include_public_zones: bool = False) -> dict:
    """Build an observer projection for simulation, optionally including public zones."""
    seat = req["p"]
    me_idx = seat - 1
    op_idx = 1 - me_idx
    p_me = eng.gs.players[me_idx]
    p_op = eng.gs.players[op_idx]

    me_colors = 0
    for c in p_me.clock.cards + p_me.level_zone.cards:
        me_colors |= COLOR_BITS.get(c.card.color[:1], 0)
    op_colors = 0
    for c in p_op.clock.cards + p_op.level_zone.cards:
        op_colors |= COLOR_BITS.get(c.card.color[:1], 0)

    facing = []
    for sl in STAGE_ORDER:
        fc = p_op.facing(sl)
        facing.append([fc.level(), fc.power()] if fc is not None else None)

    slot_to_i = {s: i for i, s in enumerate(STAGE_ORDER)}
    f_acts = []
    f_cards = []
    for act in sim_acts:
        t = req["t"]
        if act.skip or act.kind == "pass":
            kind = "pass" if t == "main_action" else "skip"
            f_acts.append({"kind": kind, "slot": -1, "destination": -1, "skip": True})
            f_cards.append(None)
        else:
            kind = act.kind or t
            sl_i = slot_to_i.get(act.source if kind == "move" else act.slot, -1)
            dst_i = slot_to_i.get(act.destination, sl_i)
            f_acts.append({"kind": kind, "slot": sl_i, "destination": dst_i, "skip": False})
            c = act.card
            if isinstance(c, dict):
                pos_code = 0
                if sl_i >= 0:
                    z = p_me.stage[STAGE_ORDER[sl_i]]
                    if len(z):
                        pos_code = 0 if z.top.pos == Pos.STAND else (1 if z.top.pos == Pos.REST else 2)
                f_cards.append({
                    "id": c.get("id"), "lv": c.get("lv", 0), "pw": c.get("pw", 0),
                    "pos": pos_code, "rest": 1 if pos_code == 1 else 0, "arenaStand": 1 if pos_code == 0 else 0,
                })
            else:
                f_cards.append(None)

    frame = {
        "event": "decision", "t": req["t"], "p": seat, "turn": eng.gs.turn_no, "decision": dec_no,
        "me": {
            "lv": p_me.level, "clk": p_me.clock.size, "stk": p_me.stock.size,
            "hnd": p_me.hand.size, "dk": p_me.deck.size, "wr": p_me.wr.size,
            "mem": p_me.memory.size, "clx": p_me.climax.size,
            "hand": [c.id for c in p_me.hand.cards],
            "stage": [p_me.stage[s].top.id if len(p_me.stage[s]) else "" for s in STAGE_ORDER],
        },
        "op": {
            "lv": p_op.level, "clk": p_op.clock.size, "stk": p_op.stock.size,
            "hnd": p_op.hand.size, "dk": p_op.deck.size, "wr": p_op.wr.size,
            "mem": p_op.memory.size, "clx": p_op.climax.size,
            "stage": [p_op.stage[s].top.id if len(p_op.stage[s]) else "" for s in STAGE_ORDER],
        },
        "arena": {
            "ownTurn": 1 if eng.gs.turn == me_idx else 0,
            "firstTurn": 1 if eng.gs.turn_no == 1 else 0,
            "meColors": me_colors, "opColors": op_colors, "facing": facing,
            "meKnown": sum(c.is_climax for c in (p_me.clock.cards + p_me.level_zone.cards + p_me.wr.cards + p_me.climax.cards + p_me.hand.cards + [x for x in p_me.memory.cards if x.face_up])),
            "opKnown": sum(c.is_climax for c in (p_op.clock.cards + p_op.level_zone.cards + p_op.wr.cards + p_op.climax.cards + [x for x in p_op.memory.cards if x.face_up])),
        },
        "actions": f_acts, "cards": f_cards,
    }
    if include_public_zones:
        # 100% legal human-equivalent public zones (WR, Clock, Level, Climax, Face-up Memory)
        # Simulation-only extension. A hidden marker contributes a slot, never its ID.
        def marker_slots(player):
            result = []
            for slot in STAGE_ORDER:
                host = player.stage[slot].top
                result.append([c.id if c.face_up else None for c in host.markers.cards]
                              if host and host.markers else [])
            return result

        frame["me"].update({
            "wr_cards": [c.id for c in p_me.wr.cards],
            "clk_cards": [c.id for c in p_me.clock.cards],
            "lv_cards": [c.id for c in p_me.level_zone.cards],
            "clx_cards": [c.id for c in p_me.climax.cards],
            "mem_cards": [c.id for c in p_me.memory.cards if c.face_up],
            "stage_markers": marker_slots(p_me),
            "known_stock": eng.gs.trackers[p_me.idx].snapshot(p_me.stock.size),
            "stage_pos": [None if not len(p_me.stage[sl]) else
                          (Pos.STAND, Pos.REST, Pos.REVERSE).index(p_me.stage[sl].top.pos)
                          for sl in STAGE_ORDER],
        })
        frame["op"].update({
            "wr_cards": [c.id for c in p_op.wr.cards],
            "clk_cards": [c.id for c in p_op.clock.cards],
            "lv_cards": [c.id for c in p_op.level_zone.cards],
            "clx_cards": [c.id for c in p_op.climax.cards],
            "mem_cards": [c.id for c in p_op.memory.cards if c.face_up],
            "stage_markers": marker_slots(p_op),
            "known_stock": eng.gs.trackers[p_op.idx].snapshot(p_op.stock.size),
            "stage_pos": [None if not len(p_op.stage[sl]) else
                          (Pos.STAND, Pos.REST, Pos.REVERSE).index(p_op.stage[sl].top.pos)
                          for sl in STAGE_ORDER],
        })
        frame["phase"] = eng.gs.phase
        frame["stage_uids"] = [p_me.stage[s].top.uid if p_me.stage[s].size else None for s in STAGE_ORDER]
        frame["hand_uids"] = [c.uid for c in p_me.hand.cards]
        frame["main_count"] = getattr(eng, "main_actions_this_turn", 0)
        frame["move_count"] = getattr(eng, "stage_moves_this_turn", 0)
        for item, action in zip(f_acts, sim_acts, strict=True):
            target = action.target
            if req["t"] == "attack_mode":
                defender = p_op.facing(action.slot)
                target = defender.uid if defender else None
            item.update(instance=action.instance, target=target, ability_index=action.ability_index)
            if req["t"] == "attack_mode":
                item["source"] = action.source
        frame = ls.SimulationFrame(frame)
        frame.stage_state = (ls.capture_stage(p_me), ls.capture_stage(p_op))
        for player, view in ((p_me, "me"), (p_op, "op")):
            positions = eng.gs.known_decks[me_idx][player.idx]
            frame[view]["known_deck"] = [entry[1] if entry else None for entry in positions]
            frame[view]["stage_uids"] = [player.stage[s].top.uid if player.stage[s].size else None
                                         for s in STAGE_ORDER]
            frame[view]["stage_stats"] = [
                [z.top.level(), z.top.power(), z.top.soul()] if z.size else None
                for z in (player.stage[sl] for sl in STAGE_ORDER)]
    return frame


@torch.inference_mode()
def _play_ab_game(spec):
    ep_seed, d1, d2, first, search_seat, k_det = spec
    gs = ls.TrackedState(_DB, [_DECKS[d1], _DECKS[d2]], seed=ep_seed)
    gs.moves = []
    eng = g.StrictEngine(gs, ep_seed, deck_reorder=True)
    eng.clock_audit = True; eng.slot_enabled = True; eng.protected_seats = {1, 2}
    eng.rule_audit = Counter(); eng.episode = f"r172ab-{ep_seed}"; eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *r: None

    p1 = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(ep_seed + 1),
                       record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)
    p2 = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(ep_seed + 2),
                       record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)

    me_dk = _DECK_IDS[d1 if search_seat == 1 else d2]
    op_dk = _DECK_IDS[d2 if search_seat == 1 else d1]
    searcher = ls.LiveWithinTurnSearcher(_MODEL, _DB, me_deck_ids=me_dk, op_deck_ids=op_dk, k_det=k_det, max_cands=5)

    # Telemetry per seat: attacks per turn (turn_no >= 2), moves count, value predictions
    attacks_by_turn = {1: Counter(), 2: Counter()}
    turns_seen = {1: set(), 2: set()}
    moves_cnt = {1: 0, 2: 0}
    val_preds = []  # (turn_no, seat, v)
    t_search_ms = 0.0
    dec_no = 0

    gen = eng.play_game(first_player=first - 1)
    req = next(gen)
    step = 0
    try:
        while req is not None and step < 2048:
            p = req["p"]
            t = req["t"]
            if eng.gs.turn == (p - 1) and eng.gs.turn_no >= 2:
                turns_seen[p].add(eng.gs.turn_no)

            if p == search_seat and t in ls.PHASE_FOR_DECISION and eng.gs.turn == (p - 1):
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
                    val_preds.append((eng.gs.turn_no, p - 1, float(val[0].item())))
                    frame = _synth_lossy_ch07_frame(eng, req, sim_acts, dec_no, include_public_zones=True)
                    idx, sinfo = searcher.select_action(frame, {"probabilities": probs, "value": float(val[0].item())})
                    if sinfo.get("searched"):
                        t_search_ms += sinfo["elapsed_ms"]
                    chosen = sim_acts[idx]
                    ans = chosen.answer
                    if t == "main_action" and chosen.kind == "move":
                        moves_cnt[p] += 1
                    elif t == "attack_choice" and not chosen.skip and eng.gs.turn_no >= 2:
                        attacks_by_turn[p][eng.gs.turn_no] += 1
                else:
                    ans = p1.answer(req) if p == 1 else p2.answer(req)
            else:
                ans = p1.answer(req) if p == 1 else p2.answer(req)
                if t == "main_action" and isinstance(ans, dict) and ans.get("kind") == "move":
                    moves_cnt[p] += 1
                elif t == "attack_choice" and ans and eng.gs.turn_no >= 2:
                    attacks_by_turn[p][eng.gs.turn_no] += 1

            eng.rows.append({"seq": step})
            req = gen.send(ans)
            step += 1
    except StopIteration:
        if gs.winner not in (0, 1):
            gs.winner = None

    except ValueError as exc:
        raise ValueError(f"invalid game {spec}, step={step}: {exc}") from exc

    fb = (
        sum(v for (_, s), v in p1.decision_sources.items() if s in ("fallback", "heuristic", "teacher", "unrepresented_teacher"))
        + sum(v for (_, s), v in p2.decision_sources.items() if s in ("fallback", "heuristic", "teacher", "unrepresented_teacher"))
    )

    def seat_stats(s_id):
        ts = turns_seen[s_id]
        n_t = len(ts)
        atks = [attacks_by_turn[s_id].get(tn, 0) for tn in ts]
        return {
            "turns": n_t, "total_atks": sum(atks),
            "lt3_turns": sum(1 for x in atks if x < 3),
            "zero_turns": sum(1 for x in atks if x == 0),
            "moves": moves_cnt[s_id],
        }

    val_hits = Counter()
    val_tot = Counter()
    if gs.winner in (0, 1):
        for tn, seat0, v in val_preds:
            b = "T1-3" if tn <= 3 else ("T4-6" if tn <= 6 else ("T7-10" if tn <= 10 else "T11+"))
            val_tot[b] += 1
            if (v > 0) == (gs.winner == seat0):
                val_hits[b] += 1

    return (
        search_seat, gs.winner, fb,
        seat_stats(search_seat), seat_stats(3 - search_seat),
        searcher.total_searched, searcher.total_overridden, t_search_ms,
        dict(val_hits), dict(val_tot),
    )


def exact_two_sided(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses)+1)) / 2**n)


def main():
    import sys
    if "--legacy-simulator-only" not in sys.argv:
        raise SystemExit("Historical simulator prior only. Explicit --legacy-simulator-only required.")
    t0 = time.time()
    from r174_protocol import preflight
    plan = preflight()
    OUT.mkdir(parents=True, exist_ok=False)
    k_det = 4
    specs = [(*row[:-1], k_det) for row in plan["suites"]["raw"]]

    print(f"[R172-AB] Running {len(specs)}-game BLIND lossy-frame A/B: H_yn_all3+LiveSearch_v2(CRN,K={k_det}) vs raw H_yn_all3...", flush=True)
    s_wins, raw_wins, nt, fb_tot = 0, 0, 0, 0
    agg_s, agg_r = Counter(), Counter()
    tot_srch, tot_ov, tot_ms = 0, 0, 0.0
    v_hits, v_tot = Counter(), Counter()

    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(str(CHAMP_CKPT),)) as ex:
        for done_i, (ss, w, fb, st_s, st_r, ns, no, ms, vh, vt) in enumerate(ex.map(_play_ab_game, specs, chunksize=2), 1):
            fb_tot += fb; tot_srch += ns; tot_ov += no; tot_ms += ms
            agg_s.update(st_s); agg_r.update(st_r)
            v_hits.update(vh); v_tot.update(vt)
            if w == (ss - 1):
                s_wins += 1
            elif w == (1 - (ss - 1)):
                raw_wins += 1
            else:
                nt += 1
            if done_i % 32 == 0 or done_i == len(specs):
                dec = s_wins + raw_wins
                print(f"  [{done_i:3d}/{len(specs)}] LiveSearch vs Raw: {s_wins}-{raw_wins} ({s_wins/max(1,dec):.2%}, nt={nt}) "
                      f"| atk/T: {agg_s['total_atks']/max(1,agg_s['turns']):.2f} vs {agg_r['total_atks']/max(1,agg_r['turns']):.2f} "
                      f"| moves/g: {agg_s['moves']/done_i:.2f} vs {agg_r['moves']/done_i:.2f} "
                      f"| ov={tot_ov}/{tot_srch} ({tot_ov/max(1,tot_srch):.1%}) {tot_ms/max(1,tot_srch):.0f}ms", flush=True)

    assert fb_tot == 0 and nt == 0
    dec = s_wins + raw_wins
    wr = s_wins / max(1, dec)
    p_val = exact_two_sided(s_wins, raw_wins)
    elo_d = round(400.0 * math.log10(max(1e-4, wr) / max(1e-4, 1.0 - wr)), 1) if 0 < wr < 1 else 0.0

    val_by_turn = {b: {"n": v_tot[b], "acc": round(v_hits[b] / max(1, v_tot[b]), 4)} for b in ("T1-3", "T4-6", "T7-10", "T11+")}
    summary = {
        "prior_protocol": "legacy_simulator", "k_det": k_det, "games": len(specs), "search_wins": s_wins, "raw_wins": raw_wins,
        "non_terminal": nt, "win_rate": round(wr, 4), "exact_binom_p": p_val, "est_dElo": elo_d,
        "fb": fb_tot,
        "search_tactics": {
            "avg_atks_per_turn": round(agg_s["total_atks"] / max(1, agg_s["turns"]), 3),
            "lt3_atk_turn_rate": round(agg_s["lt3_turns"] / max(1, agg_s["turns"]), 4),
            "zero_atk_turn_rate": round(agg_s["zero_turns"] / max(1, agg_s["turns"]), 4),
            "avg_moves_per_game": round(agg_s["moves"] / len(specs), 3),
        },
        "raw_tactics": {
            "avg_atks_per_turn": round(agg_r["total_atks"] / max(1, agg_r["turns"]), 3),
            "lt3_atk_turn_rate": round(agg_r["lt3_turns"] / max(1, agg_r["turns"]), 4),
            "zero_atk_turn_rate": round(agg_r["zero_turns"] / max(1, agg_r["turns"]), 4),
            "avg_moves_per_game": round(agg_r["moves"] / len(specs), 3),
        },
        "override_rate": round(tot_ov / max(1, tot_srch), 4),
        "avg_ms_per_decision": round(tot_ms / max(1, tot_srch), 1),
        "value_acc_by_turn": val_by_turn,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "r172c_public_info_ab_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[R172-AB] DONE in {summary['elapsed_sec']:.1f}s:\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
