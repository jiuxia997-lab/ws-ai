"""Hardened independent per-game verifier for CH-0.7 native sync games (R134 P0-1 / P0-2 closure)."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import native_arena as wire
from native_active import verify_sync_predictions
from native_probe_guard import audit_search_tokens, runtime_faults
from native_sync import validate_act_return
from native_sync_cost import (
    audit_discard_payments,
    audit_empty_targets,
    audit_opponent_single_targets,
    audit_teacher_multi_targets,
    audit_use_act_closures,
)


def _require(ok, why):
    if not ok:
        raise ValueError("verify: " + why)


def verify_trace_integrity(trace, frames, valid_preds, execs, sync_returns, *, seat: int, end_lines: list[str]) -> str:
    """Strictly bind trace reset, decisions, predictions, executions, sync_returns, and GAME_END winner."""
    resets = [r for r in trace if r.get("event") == "reset"]
    _require(len(resets) == 1, "missing or duplicate reset")
    reset = resets[0]
    _require(reset.get("isolated_probe") is True
             and reset.get("controlled_seat") == seat
             and reset.get("sync") == wire.sync.VERSION, "reset handshake")
    session = reset.get("session")
    episode = reset.get("episode")
    _require(isinstance(session, str) and bool(session) and type(episode) is int and episode >= 1,
             "reset identity")

    term_events = [r for r in trace if r.get("event") == "terminal"]
    _require(len(term_events) == 1, "missing or duplicate terminal")
    term = term_events[0]
    _require(term.get("session") == session and term.get("episode") == episode, "terminal identity")
    winner_str = term.get("winner")
    _require(winner_str in ("p1", "p2"), "invalid trace winner")

    _require(len(end_lines) == 1, "missing or duplicate GAME_END")
    m = re.search(r"\bwinner=(p1|p2|draw)\b", end_lines[0])
    _require(m is not None and m.group(1) == winner_str, "GAME_END winner mismatch")

    _require(len(frames) > 0 and len(frames) == len(valid_preds) == len(execs),
             "decision/prediction/execution count mismatch")

    pos = {id(row): idx for idx, row in enumerate(trace)}
    _require(pos[id(reset)] == 0 and pos[id(reset)] < pos[id(frames[0])], "reset order")
    exec_by_dec = {}
    for ex in execs:
        _require(ex.get("session") == session and ex.get("episode") == episode
                 and ex.get("seat") == seat, "execution identity")
        dec_id = ex.get("decision")
        _require(type(dec_id) is int and dec_id > 0 and dec_id not in exec_by_dec,
                 "duplicate or invalid execution decision")
        exec_by_dec[dec_id] = ex

    sr_by_dec = {}
    for sr in sync_returns:
        _require(sr.get("session") == session and sr.get("episode") == episode
                 and sr.get("seat") == seat, "sync_return identity")
        dec_id = sr.get("decision")
        _require(type(dec_id) is int and dec_id > 0 and dec_id not in sr_by_dec, "duplicate sync_return")
        sr_by_dec[dec_id] = sr

    prev_dec = 0
    seen_decs = set()
    expected_sr_decs = set()
    for frame, pred in zip(frames, valid_preds, strict=True):
        dec_id = frame.get("decision")
        _require(type(dec_id) is int and dec_id > prev_dec, "decision ordering")
        prev_dec = dec_id
        seen_decs.add(dec_id)
        _require(frame.get("session") == session and frame.get("episode") == episode
                 and frame.get("p") == seat, "decision identity")
        _require(dec_id in exec_by_dec, "missing execution for decision")
        ex = exec_by_dec[dec_id]
        _require(pred.get("identity") == [session, episode, dec_id], "prediction identity")

        idx = ex.get("index")
        actions = frame.get("actions")
        _require(isinstance(actions, list) and type(idx) is int and 0 <= idx < len(actions),
                 "execution index out of range")
        _require(idx == pred.get("index"), "execution index mismatch")
        action = actions[idx]
        _require(wire._same_wire_value(action, ex.get("action"))
                 and wire._same_wire_value(action, pred.get("action")), "execution action mismatch")
        expected_src = "forced" if len(actions) == 1 else "model"
        _require(ex.get("source") == expected_src, "execution source mismatch")
        _require(pos[id(frame)] < pos[id(ex)] < pos[id(term)], "trace execution order")

        needs_act_sr = action.get("kind") == "use_act"
        needs_sync_sr = frame.get("t") in ("yesno", "choose")
        if needs_act_sr or needs_sync_sr:
            _require(dec_id in sr_by_dec, "missing sync_return")
            sr = sr_by_dec[dec_id]
            expected_sr_decs.add(dec_id)
            _require(pos[id(ex)] < pos[id(sr)] < pos[id(term)], "sync_return order")
            _require(type(sr.get("index")) is int and sr["index"] == idx
                     and type(sr.get("parent")) is int, "sync_return fields")
            st = sr.get("state")
            _require(isinstance(st, list) and len(st) == 6
                     and all(type(v) is int and v >= 0 for v in st), "sync_return state")
            if needs_act_sr:
                _require(sr["parent"] == dec_id and sr.get("paid") is True, "act sync_return header")
                validate_act_return(sr, action, frame["me"]["stk"])
            else:
                ctx = frame["sync"]["effect"]
                exp_paid = bool(idx) if ctx["route"] == "payment" else None
                _require(sr["parent"] == ctx["parent"] and sr.get("paid") is exp_paid
                         and "act" not in sr, "sync_return effect header")

    _require(set(exec_by_dec.keys()) == seen_decs, "unexpected extra execution")
    _require(set(sr_by_dec.keys()) == expected_sr_decs, "unexpected extra sync_return")

    # P1-03: Offline verification of teacher fallbacks — enforce strict LIFO settlement nesting.
    # Model-owned fallback kinds are forbidden except PayCost HandClock clock fallback when the
    # innermost (top-of-stack) active settlement is an accepted PayCost HandClock payment.
    settlement_meta = {}
    for frame in frames:
        dec_id = frame["decision"]
        ex = exec_by_dec[dec_id]
        action = frame["actions"][ex["index"]]
        needs_act_sr = action.get("kind") == "use_act"
        needs_sync_sr = frame.get("t") in ("yesno", "choose")
        if needs_act_sr or needs_sync_sr:
            is_hc = False
            if frame.get("t") == "yesno":
                ctx = (frame.get("sync") or {}).get("effect") or {}
                lines = ctx.get("lines") or []
                pc = ctx.get("pc")
                cmd_line = lines[pc] if isinstance(pc, int) and 0 <= pc < len(lines) and isinstance(lines[pc], str) else ""
                is_hc = (
                    ctx.get("route") == "payment"
                    and ex.get("index") == 1
                    and cmd_line.strip().startswith("PayCost ")
                    and "HandClock" in cmd_line.split()
                )
            settlement_meta[dec_id] = is_hc

    open_settlements = []
    for row in trace:
        ev = row.get("event")
        if ev == "execution" and row.get("seat") == seat:
            dec_id = row.get("decision")
            if dec_id in settlement_meta:
                open_settlements.append((dec_id, settlement_meta[dec_id]))
        elif ev == "sync_return" and row.get("seat") == seat:
            dec_id = row.get("decision")
            if dec_id in settlement_meta:
                match_idx = next((i for i, item in enumerate(open_settlements) if item[0] == dec_id), None)
                _require(match_idx is not None, "unopened sync_return settlement")
                open_settlements.pop(match_idx)
        elif ev == "fallback" and row.get("seat") == seat and row.get("decision") == 0:
            kind = row.get("kind")
            if kind in (*wire.DECISION_TYPES, "yesno", "use_effect"):
                top_is_hc = bool(open_settlements) and open_settlements[-1][1] is True
                _require(kind == "clock" and row.get("reason") == "teacher_unsupported" and top_is_hc,
                         "unexpected model delegation fallback")
    _require(not open_settlements, "unclosed settlement stack")

    return winner_str


def verify_native_game(
    game_dir: Path,
    checkpoint: Path,
    *,
    seat: int,
    deck: str,
    game_seed: int,
    sample_seed: int,
    model=None,
    ckpt_sha: str | None = None,
) -> dict:
    """Fail-closed per-game verifier for CH-0.7 sync_a2 games (v1 A2 and ArenaNet v2)."""
    game_dir = Path(game_dir)
    checkpoint = Path(checkpoint)
    summary = json.loads((game_dir / "summary.json").read_text(encoding="utf-8-sig"))
    trace = wire.records(game_dir / "native_policy.jsonl")
    pred = wire.records(game_dir / "predictions.jsonl")
    log_lines = (game_dir / "ws_train.log").read_text(encoding="utf-8-sig", errors="replace").splitlines()

    def read_tag(tag: str) -> list[dict]:
        return [json.loads(ln.split(tag, 1)[1]) for ln in log_lines if tag in ln]

    tx = read_tag(" TX ")
    rel = read_tag(" REL ")
    win = read_tag(" WINDOW ")
    rejects = [ln for ln in log_lines if "MIXED_REJECT" in ln or "SYNC_ABORT" in ln]
    first_lines = [ln for ln in log_lines if "FIRST_TURN " in ln]
    first_player = int(first_lines[0].split("player=")[1].split()[0]) if first_lines else None
    end_lines = [ln for ln in log_lines if "GAME_END " in ln]
    faults = runtime_faults(game_dir)

    term_events = [r for r in trace if r.get("event") == "terminal"]
    winner_str = term_events[-1].get("winner") if term_events else None
    a2_won = (winner_str == f"p{seat}") if winner_str in ("p1", "p2") else None

    frames = [r for r in trace if r.get("event") == "decision"]
    valid_preds = [r for r in pred if "error" not in r]
    pred_errors = [r.get("reason", r.get("error")) for r in pred if "error" in r]

    if ckpt_sha is None:
        ckpt_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if model is None:
        is_v1_pin = ckpt_sha == wire.sync.PIN
        model = wire.load_policy(checkpoint, sync_a2=True, v2_sha256=None if is_v1_pin else ckpt_sha)

    max_logp_err = None
    audit_err = None
    searches = 0
    act_closures = []
    payments = []
    empty_targets = []
    multi_targets = []

    execs = [r for r in trace if r.get("event") == "execution"]
    sync_returns = [r for r in trace if r.get("event") == "sync_return"]
    fallbacks = [r for r in trace if r.get("event") == "fallback"]

    exec_by_src = Counter()
    model_by_type = Counter()
    forced_by_type = Counter()
    frame_by_dec = {f.get("decision"): f for f in frames}
    for ex in execs:
        f = frame_by_dec.get(ex.get("decision"))
        t = f["t"] if f else "unknown"
        src = ex.get("source", "unknown")
        exec_by_src[src] += 1
        if src == "model":
            model_by_type[t] += 1
        elif src == "forced":
            forced_by_type[t] += 1
    teacher_by_type = Counter(r.get("kind", "unknown") for r in fallbacks)

    act_used = sum(1 for ex in execs if isinstance(ex.get("action"), dict) and ex["action"].get("kind") == "use_act")
    act_frames = sum(1 for f in frames if f.get("t") == "main_action"
                     and any(a.get("kind") == "use_act" for a in f.get("actions", [])))
    direct_count = sum(1 for r in valid_preds if r.get("direct"))
    last_count = sum(1 for r in valid_preds if r.get("last"))
    teacher_counters = sum(1 for r in rel if r.get("kind") == "teacher_counter")

    try:
        fp_path = game_dir / "fingerprints.json"
        _require(fp_path.is_file(), "missing fingerprints.json")
        fp = json.loads(fp_path.read_text(encoding="utf-8-sig"))
        _require(fp.get("weights") is not None
                 and str(fp["weights"]).lower() == ckpt_sha.lower(), "fingerprint weights mismatch")
        seed_matches = [int(m.group(1)) for ln in log_lines for m in (re.search(r"\bSYNC_SEED\s+(\d+)\b", ln),) if m]
        _require(len(seed_matches) >= 1 and len(set(seed_matches)) == 1, "missing or inconsistent SYNC_SEED")
        _require(fp.get("seed") == seed_matches[0], "SYNC_SEED mismatch with fingerprints")
        if game_seed > 0:
            _require(fp.get("seed") == game_seed and seed_matches[0] == game_seed, "fingerprint game_seed mismatch")
        if sample_seed > 0:
            _require(fp.get("sample") == sample_seed, "fingerprint sample_seed mismatch")
        if deck and deck != "unknown":
            deck_file = Path(__file__).resolve().parent.parent.parent / "decks" / "ch07" / f"{deck}.txt"
            _require(deck_file.is_file(), f"unknown deck file: {deck}")
            exp_deck_sha = hashlib.sha256(deck_file.read_bytes()).hexdigest().lower()
            _require(str(fp.get(f"p{seat}", "")).lower() == exp_deck_sha, "fingerprint deck mismatch")
        if frames and valid_preds:
            expected_sseed = sample_seed if sample_seed > 0 else valid_preds[0]["sample_seed"]
            max_logp_err = verify_sync_predictions(
                model, frames[:len(valid_preds)], valid_preds, expected_sseed, ckpt_sha
            )
        verified_winner = verify_trace_integrity(
            trace, frames, valid_preds, execs, sync_returns, seat=seat, end_lines=end_lines
        )
        winner_str = verified_winner
        a2_won = (winner_str == f"p{seat}")
        searches = audit_search_tokens(trace, tx)
        act_closures = audit_use_act_closures(tx, rel, trace)
        payments = audit_discard_payments(tx, rel, trace, require_send_choice=True)
        empty_targets = audit_empty_targets(tx, rel, win, trace)
        multi_targets = audit_teacher_multi_targets(tx, rel, win)
        opp_single_targets = audit_opponent_single_targets(tx, win, audited_payments=set(payments))
    except Exception as exc:
        audit_err = f"{type(exc).__name__}: {exc}"

    ok = (
        summary.get("status") == "requested_terminals"
        and summary.get("terminal_count", 0) >= 1
        and len(faults) == 0
        and not rejects
        and not pred_errors
        and max_logp_err is not None and max_logp_err <= 1e-5
        and audit_err is None
    )

    return {
        "name": game_dir.name,
        "ok": ok,
        "status": summary.get("status"),
        "seconds": round(float(summary.get("seconds", 0.0)), 2),
        "seat": seat,
        "deck": deck,
        "first_player": first_player,
        "turn_order": ("first" if first_player == seat else "second") if first_player in (1, 2) else "unknown",
        "game_seed": game_seed,
        "sample_seed": sample_seed,
        "winner": winner_str,
        "a2_won": a2_won,
        "decisions": len(frames),
        "executions": len(execs),
        "sync_returns": len(sync_returns),
        "max_logp_err": max_logp_err,
        "model_decisions": exec_by_src["model"],
        "forced_decisions": exec_by_src["forced"],
        "model_by_type": dict(sorted(model_by_type.items())),
        "forced_by_type": dict(sorted(forced_by_type.items())),
        "teacher_fallbacks": len(fallbacks),
        "teacher_by_type": dict(sorted(teacher_by_type.items())),
        "act_frames": act_frames,
        "act_used": act_used,
        "audited_act_closures": act_closures,
        "direct_lethal_triggers": direct_count,
        "last_card_triggers": last_count,
        "searches": searches,
        "audited_payments": payments,
        "audited_empty_targets": empty_targets,
        "audited_multi_targets": multi_targets,
        "teacher_counters": teacher_counters,
        "runtime_faults": faults[:5],
        "rejects": rejects[:5],
        "pred_errors": pred_errors[:5],
        "audit_error": audit_err,
    }
