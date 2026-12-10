"""Compare CH-0.7 effect trace boundaries against minimal Python game states."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

from cards import Card, CardDB
from rules import Engine
from selfplay import conservation
from state import GameState, Pos


COUNTS = ("markers", "deck", "hand", "stock", "clock", "memory", "waiting")
ZONES = {"": "trigger", "-": "detached", "Stage": "stage", "WaitingRoom": "waiting",
         "Hand": "hand", "Memory": "memory"}
TRACES = ("ch07-rule-trace-airen-xingta", "ch07-rule-trace-tuizi-bd2", "ch07-m1-emilia-model-p1",
          "ch07-main-emilia-p2")
META = ("game", "id", "turn", "seat", "card", "category", "label", "other")


@dataclass(frozen=True)
class EffectEvent:
    meta: dict
    lines: tuple[int, int]
    before: dict
    after: dict


def read_trace(path: Path) -> list[EffectEvent]:
    pending = {}
    finished = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            parts = line.split()
            if len(parts) < 2 or parts[1] not in ("EFFECT_BEFORE", "EFFECT_AFTER"):
                continue
            try:
                pairs = [part.split("=", 1) for part in parts[2:]]
                fields = dict(pairs)
                if len(fields) != len(pairs):
                    raise ValueError("duplicate field")
                meta = {name: fields[name] for name in META}
                for name in META[:4]:
                    meta[name] = int(meta[name])
                state = {"zone": fields["zone"], **{name: int(fields[name]) for name in COUNTS}}
                key = (meta["game"], meta["id"])
                if parts[1] == "EFFECT_BEFORE":
                    if key in pending or key in finished:
                        raise ValueError(f"duplicate start for effect {key}")
                    pending[key] = (line_no, meta, state)
                else:
                    start_line, start_meta, before = pending.pop(key)
                    if start_meta != meta:
                        raise ValueError(f"effect metadata changed: {start_meta} → {meta}")
                    finished[key] = EffectEvent(meta, (start_line, line_no), before, state)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid effect trace: {exc}") from exc
    if pending:
        raise ValueError(f"{path}: unclosed effects {list(pending)}")
    return sorted(finished.values(), key=lambda event: event.lines[0])


@dataclass(frozen=True)
class Case:
    trace: int
    effect_id: int
    kind: str
    icon: str = ""
    following_effect: int | None = None
    game: int = 1


CASES = (
    Case(0, 1, "choice_pass", "Choice"),
    Case(0, 5, "leave_for_memory"),
    Case(0, 14, "attach_marker"),
    Case(0, 16, "bar_stock", "Bar"),
    Case(0, 54, "return_marker"),
    Case(0, 76, "choice_stock", "Choice"),
    Case(1, 1, "reverse_bomb"),
    Case(1, 4, "standby_no_change", "Standby"),
    Case(1, 7, "leave_before_encore", following_effect=8),
    Case(1, 14, "door_recovery", "Door"),
    Case(1, 15, "focus_recovery", "Focus"),
    Case(1, 45, "focus_empty", "Focus"),
    Case(2, 116, "emilia_check_three", game=3),
    Case(2, 275, "emilia_check_three_refresh", game=5),
    Case(3, 131, "puck_stock_healer", game=3),
)


def snapshot(player, source):
    if source.zone is None:
        zone = "detached"
    elif source.on_stage or source.zone.name == "marker":
        zone = "stage"
    else:
        zone = {"wr": "waiting"}.get(source.zone.name, source.zone.name)
    return {"zone": zone, "markers": source.marker_count if source.on_stage else 0,
            **{name: player.zones[name].size for name in COUNTS if name in player.zones},
            "waiting": player.wr.size}


def drive(routine, request, steps, seat):
    for kind, ids, answer in steps:
        expected = {"t": kind, "p": seat, "opt": True}
        if ids is not None:
            expected["ids"] = ids
        actual = {name: request.get(name) for name in expected} if request else None
        if expected != actual:
            return {"field": "fixture_request", "expected": expected, "python": actual}
        request = next_request(routine, answer)
    if request is not None:
        return {"field": "fixture_request", "expected": None, "python": request}
    return None


def next_request(routine, *answer):
    try:
        return routine.send(answer[0]) if answer else next(routine)
    except StopIteration:
        return None


def replay(db: CardDB, case: Case, event: EffectEvent):
    meta = event.meta
    seat = meta["seat"]
    gs = GameState(db, [[], []], seed=7)
    gs.turn, gs.turn_no = seat - 1, meta["turn"]
    player, opponent = gs.players[seat - 1], gs.players[2 - seat]
    eng = Engine(gs, None, seed=7)

    def put(card, zone, owner=player):
        instance = gs.spawn(db.get(card) if isinstance(card, str) else card, owner.idx)
        gs.move(instance, zone)
        return instance

    def filler(name, zone, **kwargs):
        return put(Card(id=name, **kwargs), zone)

    source = gs.spawn(db.get(meta["card"]), player.idx)
    steps = []
    host = None
    if case.icon:
        if meta["category"] != "TriggerIcon" or case.icon not in eng.trigger_icons(source):
            raise ValueError(f"expected {case.icon} for {meta}")
        gs.move(source, gs.trigger_zone)
        if case.kind == "bar_stock":
            filler("reserve", player.deck)
            filler("stock_target", player.deck)
            steps.append(("yesno", None, True))
        elif case.kind in ("choice_stock", "choice_pass"):
            filler("ineligible", player.wr)
            filler("choice_target", player.wr, trigger="DoubleSoul")
            steps.append(("choose", ["choice_target"], [0] if case.kind == "choice_stock" else []))
            if case.kind == "choice_stock":
                steps.append(("yesno", None, True))
        elif case.kind == "standby_no_change":
            filler("ineligible", player.wr, level=2)
        elif case.kind == "door_recovery":
            filler("ineligible", player.wr, cat="Event")
            filler("door_target", player.wr, cost=2)
            steps.append(("choose", ["door_target"], [0]))
        elif case.kind == "focus_recovery":
            filler("ineligible", player.wr, cost=1)
            filler("focus_character", player.wr)
            filler("focus_event", player.wr, cat="Event", cost=2)
            steps.append(("choose", ["focus_character", "focus_event"], [1]))
        routine = eng.resolve_trigger_icon(player, source, case.icon)
    elif case.kind == "leave_for_memory":
        gs.move(source, player.stage["mid"])
        routine = eng.fire("OnEndOfAttack", player, source=source)
        steps.append(("yesno", None, True))
    elif case.kind == "attach_marker":
        gs.move(source, player.memory)
        host = put(meta["other"], player.stage["mid"])
        routine = eng.stage_entry_triggers(player, host)
        steps.append(("yesno", None, True))
    elif case.kind == "return_marker":
        host = put(meta["other"], player.stage["mid"])
        gs.attach_marker(source, host, face_up=True)
        gs.move(host, player.wr)
        routine = eng.marker_departure_triggers()
    elif case.kind == "reverse_bomb":
        gs.move(source, player.stage["mid"])
        source.pos = Pos.REVERSE
        target = put(meta["other"], opponent.stage["mid"], opponent)
        eng.attacking, eng.battle_defender = source, target
        routine = eng.fire("OnReversed", player, source=source, other=target)
        steps.append(("yesno", None, True))
    elif case.kind == "leave_before_encore":
        gs.move(source, player.stage["mid"])
        source.pos = Pos.REVERSE
        filler("discard", player.hand)
        for i in range(3):
            filler(f"stock_{i}", player.stock)
        for i in range(6):
            filler(f"deck_{i}", player.deck, level=int(i == 5))
        routine = eng.encore_phase(player)
        steps = [("yesno", None, True), ("choose", ["deck_5"], [0]), ("choose", [source.id], [0])]
    elif case.kind in ("emilia_check_three", "emilia_check_three_refresh"):
        gs.move(source, player.stage["mid"])
        source.played_from_hand_turn = gs.turn_no
        refresh = case.kind == "emilia_check_three_refresh"
        if refresh:
            for i in range(event.before["waiting"]):
                filler(f"waiting_{i}", player.wr)
        else:
            filler("reserve", player.deck)
            filler("third", player.deck)
        filler("second", player.deck)
        filler("first", player.deck)
        routine = eng.fire("OnPlay", player, source=source)
        steps = [("choose", ["first", "second"] if refresh else ["first", "second", "third"], [0])]
    elif case.kind == "puck_stock_healer":
        gs.move(source, player.stage["mid"])
        source.played_from_hand_turn = gs.turn_no
        filler("discard", player.hand)
        filler("clock_top", player.clock)
        routine = eng.fire("OnPlay", player, source=source)
        steps = [("yesno", None, True)]
    else:
        raise ValueError(f"unknown case: {case.kind}")

    totals = conservation(gs)
    before = snapshot(player, source)
    try:
        request = next_request(routine)
        if case.kind == "leave_before_encore":
            before = snapshot(player, source)
        difference = drive(routine, request, steps, seat)
    finally:
        routine.close()
    if not difference and conservation(gs) != totals:
        difference = {"field": "conservation", "expected": totals, "python": conservation(gs)}
    if not difference and case.kind == "attach_marker" and source.zone is not host.markers:
        actual_host = source.zone.host if source.zone is not None else None
        difference = {"field": "marker_host", "expected": host.id,
                      "python": actual_host.id if actual_host is not None else None}
    if not difference and case.kind == "reverse_bomb" and target.pos != Pos.REVERSE:
        difference = {"field": "fixture_position", "expected": Pos.REVERSE, "python": target.pos}
    return before, snapshot(player, source), difference


def change(before, after):
    return {"zone_before": before["zone"], "zone_after": after["zone"],
            **{name: after[name] - before[name] for name in COUNTS}}


def compare(native, python):
    for name, expected in native.items():
        if python[name] != expected:
            return {"field": name, "native": expected, "python": python[name]}
    return None


def run(db, viewer_root):
    report = {"scope": "effect boundaries in minimal states; native legal candidates were not recorded",
              "traces": [], "cases": [], "first_difference": None}
    for trace, directory in enumerate(TRACES):
        path = viewer_root / directory / "ws_train.log"
        events = {(event.meta["game"], event.meta["id"]): event for event in read_trace(path)}
        report["traces"].append({"path": str(path), "paired_effects": len(events)})
        for case in (case for case in CASES if case.trace == trace):
            event = events.get((case.game, case.effect_id))
            if event is None:
                raise ValueError(f"{path}: missing effect {case.effect_id} in game {case.game}")
            before, after, difference = replay(db, case, event)
            native_before = {**event.before, "zone": ZONES[event.before["zone"]]}
            native_after = {**event.after, "zone": ZONES[event.after["zone"]]}
            native = change(native_before, native_after)
            python = change(before, after)
            record = {"case": case.kind, "trace": directory, "lines": event.lines, **event.meta,
                      "native": {"before": native_before, "after": native_after, "change": native},
                      "python": {"before": before, "after": after, "change": python},
                      "difference": difference or compare(native, python)}
            if case.following_effect is not None:
                following = events[(event.meta["game"], case.following_effect)]
                if (following.meta["label"] != "Encore" or following.meta["card"] != event.meta["card"]
                        or event.lines[1] >= following.lines[0] or event.after != following.before
                        or following.before != following.after):
                    raise ValueError(f"{path}:{following.lines[0]}: expected unchanged Encore after the card left")
                record["following_effect"] = {**following.meta, "lines": following.lines}
            report["cases"].append(record)
            if record["difference"] and report["first_difference"] is None:
                report["first_difference"] = record
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-root", type=Path, required=True)
    parser.add_argument("--viewer-root", type=Path,
                        default=Path(r"D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaViewer"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        db = CardDB(args.game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
        report = run(db, args.viewer_root)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for record in report["cases"]:
        status = f"DIFF {record['difference']}" if record["difference"] else "OK"
        print(f"{record['trace']} game={record['game']} id={record['id']} {record['case']} {status}")
    matched = sum(record["difference"] is None for record in report["cases"])
    scanned = sum(trace["paired_effects"] for trace in report["traces"])
    print(f"{matched}/{len(report['cases'])} fixtures matched ({scanned} native effect pairs parsed)")
    return int(report["first_difference"] is not None)


if __name__ == "__main__":
    raise SystemExit(main())
