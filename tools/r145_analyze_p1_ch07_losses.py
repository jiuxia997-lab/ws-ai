"""WS-AI R145 Stage 2: Quantitative CH-0.7 Loss & Decision Diagnosis for R141_v2_P1 on airen_v2.

Analyzes valid real-machine CH-0.7 logs across:
- R144 P1_96 (airen_v2_vs_tuizi, airen_v2_vs_xingta)
- R142 P1_cross6_192 (airen_v2_vs_tuizi, airen_v2_vs_xingta)
- R141 P1_airen_v2_64 (airen_v2_mirror, reference where P1 wins 57.81%)
Extracts real card IDs for play_event, use_act, yesno, clock-skip by level, attack_mode,
and level/stock/hand/stage trajectories in Wins vs Losses.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
OUT_DIR = BASE / "r145" / "p1_ch07_diagnosis"


def _action_card_id(act: dict, dec: dict) -> str:
    me = dec.get("me") or {}
    src = act.get("source")
    slot = act.get("slot")
    cards = dec.get("cards") or []
    # For stage-based actions (use_act), match by slot or sync.stage
    if src == "stage" and isinstance(slot, int) and 0 <= slot < 5:
        st = me.get("stage") or []
        if slot < len(st) and st[slot]:
            return str(st[slot])
    # For hand-based actions (play_event, play_char), match by target/slot index in hand
    if src == "hand":
        h = me.get("hand") or []
        idx = act.get("target") if act.get("target") is not None else act.get("slot")
        if isinstance(idx, int) and 0 <= idx < len(h) and h[idx]:
            return str(h[idx])
        # Fallback: check cards list where cat=='H' and pos==idx
        for c in cards:
            if isinstance(c, dict) and c.get("cat") == "H" and c.get("pos") == idx:
                return str(c.get("id"))
    # Fallback: check cards list by pos/slot
    if isinstance(slot, int) and slot >= 0:
        for c in cards:
            if isinstance(c, dict) and c.get("cat") == "S" and c.get("pos") == slot:
                return str(c.get("id"))
    return f"inst:{act.get('instance')}/slot:{slot}"


def _load_game(gdir: Path, expected_seat: int) -> dict | None:
    trace_p = gdir / "native_policy.jsonl"
    pred_p = gdir / "predictions.jsonl"
    log_p = gdir / "ws_train.log"
    if not (trace_p.exists() and pred_p.exists() and log_p.exists()):
        return None
    log_txt = log_p.read_text(encoding="utf-8-sig", errors="replace")
    m = re.search(r"GAME_END n=1 winner=(p[12]) turns=(\d+)", log_txt)
    if not m:
        return None
    winner = m.group(1)
    turns = int(m.group(2))
    won = (winner == f"p{expected_seat}")

    decs = []
    fallbacks = Counter()
    for line in trace_p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        et = ev.get("event")
        if et == "decision":
            decs.append(ev)
        elif et == "fallback":
            fallbacks[ev.get("t") or ev.get("reason") or "unknown"] += 1
    preds = [json.loads(l) for l in pred_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(decs) != len(preds) or not decs:
        return None
    if any(p.get("error") for p in preds):
        return None

    main_kinds = Counter()
    main_avail_kinds = Counter()
    act_avail_by_card = Counter()
    act_used_by_card = Counter()
    ev_avail_by_card = Counter()
    ev_used_by_card = Counter()
    yesno_by_src = defaultdict(lambda: [0, 0])
    clock_by_lv = defaultdict(lambda: [0, 0])  # lv -> [skip, total]
    climax_plays = [0, 0]
    attack_modes = Counter()
    stage_t34_me, stage_t34_op = [], []
    hand_t56_me, stock_t56_me, lvl_diff_t56 = [], [], []
    crit_vals = []
    first_lv = {}

    for d, p in zip(decs, preds):
        t = d.get("t")
        turn = d.get("turn", 0)
        me = d.get("me") or {}
        op = d.get("op") or {}
        act = p.get("action") or {}
        if p.get("value") is not None:
            crit_vals.append(float(p["value"]))

        me_lv = int(me.get("lv", 0) or 0)
        op_lv = int(op.get("lv", 0) or 0)
        for k in (1, 2, 3):
            if me_lv >= k and k not in first_lv:
                first_lv[k] = turn

        if t == "main_action":
            main_kinds[act.get("kind", "unknown")] += 1
            seen_kinds_in_frame = set()
            for a in (d.get("actions") or []):
                ak = a.get("kind")
                seen_kinds_in_frame.add(ak)
                if ak == "use_act":
                    act_avail_by_card[_action_card_id(a, d)] += 1
                elif ak == "play_event":
                    ev_avail_by_card[_action_card_id(a, d)] += 1
            for ak in seen_kinds_in_frame:
                main_avail_kinds[ak] += 1
            if act.get("kind") == "use_act":
                act_used_by_card[_action_card_id(act, d)] += 1
            elif act.get("kind") == "play_event":
                ev_used_by_card[_action_card_id(act, d)] += 1
            if turn in (3, 4):
                stage_t34_me.append(sum(1 for x in (me.get("stage") or []) if x))
                stage_t34_op.append(sum(1 for x in (op.get("stage") or []) if x))
            if turn in (5, 6):
                hand_t56_me.append(int(me.get("hnd", 0) or 0))
                stock_t56_me.append(int(me.get("stk", 0) or 0))
                lvl_diff_t56.append(me_lv - op_lv)
        elif t == "clock":
            clock_by_lv[me_lv][1] += 1
            if act.get("skip") or act.get("kind") == "skip":
                clock_by_lv[me_lv][0] += 1
        elif t == "climax_play":
            climax_plays[1] += 1
            if not (act.get("skip") or act.get("kind") == "skip"):
                climax_plays[0] += 1
        elif t == "attack_mode":
            attack_modes[act.get("kind", "unknown")] += 1
        elif t == "yesno":
            eff = (d.get("sync") or {}).get("effect") or {}
            src = f"{eff.get('source', 'unknown')}|{eff.get('route', '?')}|{eff.get('command', '?')}"
            yesno_by_src[src][1] += 1
            if act.get("kind") == "accept" or act.get("accept") is True:
                yesno_by_src[src][0] += 1

    return {
        "game": gdir.name,
        "seat": expected_seat,
        "won": won,
        "turns": turns,
        "main_kinds": dict(main_kinds),
        "main_avail_kinds": dict(main_avail_kinds),
        "act_avail_by_card": dict(act_avail_by_card),
        "act_used_by_card": dict(act_used_by_card),
        "ev_avail_by_card": dict(ev_avail_by_card),
        "ev_used_by_card": dict(ev_used_by_card),
        "yesno_by_src": {k: list(v) for k, v in yesno_by_src.items()},
        "clock_by_lv": {str(k): list(v) for k, v in clock_by_lv.items()},
        "climax_plays": climax_plays,
        "attack_modes": dict(attack_modes),
        "fallbacks": dict(fallbacks),
        "mean_stage_t34_me": (sum(stage_t34_me) / len(stage_t34_me)) if stage_t34_me else None,
        "mean_stage_t34_op": (sum(stage_t34_op) / len(stage_t34_op)) if stage_t34_op else None,
        "mean_hand_t56_me": (sum(hand_t56_me) / len(hand_t56_me)) if hand_t56_me else None,
        "mean_stock_t56_me": (sum(stock_t56_me) / len(stock_t56_me)) if stock_t56_me else None,
        "mean_lvl_diff_t56": (sum(lvl_diff_t56) / len(lvl_diff_t56)) if lvl_diff_t56 else None,
        "mean_critic_val": (sum(crit_vals) / len(crit_vals)) if crit_vals else None,
        "first_lv1": first_lv.get(1),
        "first_lv2": first_lv.get(2),
        "first_lv3": first_lv.get(3),
    }


def _collect_group(root: Path, sched_path: Path, batch_name: str, allowed_strata: set[str]) -> list[dict]:
    sched = json.loads(sched_path.read_text(encoding="utf-8"))
    out = []
    for it in sched:
        if it["stratum"] not in allowed_strata:
            continue
        gdir = root / batch_name / f"g{it['slot_id']:03d}"
        rec = _load_game(gdir, it["seat"])
        if rec is not None:
            rec["stratum"] = it["stratum"]
            out.append(rec)
    return out


def _agg(games: list[dict]) -> dict:
    if not games:
        return {"n": 0}
    n = len(games)
    wins = sum(1 for g in games if g["won"])
    mk, mak, am = Counter(), Counter(), Counter()
    act_av, act_us = Counter(), Counter()
    ev_av, ev_us = Counter(), Counter()
    yn = defaultdict(lambda: [0, 0])
    clk = defaultdict(lambda: [0, 0])
    cx = [0, 0]
    for g in games:
        mk.update(g["main_kinds"])
        mak.update(g["main_avail_kinds"])
        am.update(g["attack_modes"])
        act_av.update(g["act_avail_by_card"])
        act_us.update(g["act_used_by_card"])
        ev_av.update(g["ev_avail_by_card"])
        ev_us.update(g["ev_used_by_card"])
        for k, v in g["yesno_by_src"].items():
            yn[k][0] += v[0]; yn[k][1] += v[1]
        for k, v in g["clock_by_lv"].items():
            clk[k][0] += v[0]; clk[k][1] += v[1]
        cx[0] += g["climax_plays"][0]; cx[1] += g["climax_plays"][1]

    def _avg(key):
        vals = [g[key] for g in games if g[key] is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    return {
        "n": n, "wins": wins, "wr": round(wins / n, 4),
        "mean_turns": _avg("turns"),
        "mean_stage_t34_me": _avg("mean_stage_t34_me"),
        "mean_stage_t34_op": _avg("mean_stage_t34_op"),
        "mean_hand_t56_me": _avg("mean_hand_t56_me"),
        "mean_stock_t56_me": _avg("mean_stock_t56_me"),
        "mean_lvl_diff_t56": _avg("mean_lvl_diff_t56"),
        "first_lv1": _avg("first_lv1"),
        "first_lv2": _avg("first_lv2"),
        "first_lv3": _avg("first_lv3"),
        "mean_critic_val": _avg("mean_critic_val"),
        "clock_skip_by_lv": {k: f"{v[0]}/{v[1]} ({100.0*v[0]/max(1,v[1]):.1f}%)" for k, v in sorted(clk.items())},
        "climax_play_rate": f"{cx[0]}/{cx[1]} ({100.0*cx[0]/max(1,cx[1]):.1f}%)",
        "main_used_vs_avail_frames": {k: f"{mk[k]}/{mak[k]}" for k in sorted(mak)},
        "attack_modes": dict(am),
        "act_by_card": {k: f"{act_us[k]}/{act_av[k]} ({100.0*act_us[k]/max(1,act_av[k]):.1f}%)" for k in sorted(act_av, key=lambda c: -act_av[c])},
        "event_by_card": {k: f"{ev_us[k]}/{ev_av[k]} ({100.0*ev_us[k]/max(1,ev_av[k]):.1f}%)" for k in sorted(ev_av, key=lambda c: -ev_av[c])},
        "top_yesno": {k: f"{v[0]}/{v[1]} ({100.0*v[0]/max(1,v[1]):.1f}%)" for k, v in sorted(yn.items(), key=lambda kv: -kv[1][1])[:10]},
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r144_games = _collect_group(
        BASE / "r144" / "eval_ch07_paired_192",
        BASE / "r144" / "eval_ch07_paired_192" / "schedule_96.json",
        "P1_96",
        {"airen_v2_vs_tuizi", "airen_v2_vs_xingta"},
    )
    r142_games = _collect_group(
        BASE / "r142" / "eval_ch07_3x3_256",
        BASE / "r142" / "eval_ch07_3x3_256" / "schedule_cross6_192.json",
        "P1_cross6_192",
        {"airen_v2_vs_tuizi", "airen_v2_vs_xingta"},
    )
    r141_mirror = _collect_group(
        BASE / "r141" / "eval_ch07_192",
        BASE / "r141" / "eval_ch07_192" / "schedule_airen_v2_64.json",
        "P1_airen_v2_64",
        {"airen_v2_mirror"},
    ) if (BASE / "r141" / "eval_ch07_192" / "schedule_airen_v2_64.json").exists() else []
    all_cross = r144_games + r142_games
    summary = {
        "airen_v2_vs_tuizi": _agg([g for g in all_cross if g["stratum"] == "airen_v2_vs_tuizi"]),
        "airen_v2_vs_xingta": _agg([g for g in all_cross if g["stratum"] == "airen_v2_vs_xingta"]),
        "airen_v2_mirror_ref": _agg(r141_mirror),
        "cross_wins": _agg([g for g in all_cross if g["won"]]),
        "cross_losses": _agg([g for g in all_cross if not g["won"]]),
    }
    (OUT_DIR / "p1_ch07_diagnosis.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
