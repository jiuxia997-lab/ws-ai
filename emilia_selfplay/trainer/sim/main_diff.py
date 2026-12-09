"""Compare Python hand-play legality with native CH-0.7 main-phase snapshots."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from attack_diff import POSITIONS
from cards import Card, CardDB
from rules import Engine
from state import GameState, STAGE_ORDER


MASKED_CARD = Card(id="")
VISIBLE_ZONES = {"clock": "clock", "level_cards": "level", "waiting": "wr",
                 "climax": "climax", "memory": "memory"}


def reconstruct(db, native):
    gs = GameState(db, [[], []])
    gs.turn, gs.turn_no, gs.phase = native["seat"] - 1, native["turn"], "Main"

    def put(owner, zone, card_id=None, *, face_up=False):
        card = gs.spawn(db.get(card_id) if card_id else MASKED_CARD, owner.idx)
        gs.move(card, zone, face_up=face_up)
        return card

    for p, snapshot in ((gs.turn_player, native["own"]), (gs.defender, native["opp"])):
        p.level = snapshot["level"]
        for name, zone in VISIBLE_ZONES.items():
            for card_id in snapshot[name]:
                put(p, p.zones[zone], card_id, face_up=True)
        for _ in range(snapshot["memory_count"] - p.memory.size):
            put(p, p.memory)
        for name in ("deck", "stock"):
            for _ in range(snapshot[name]):
                put(p, p.zones[name])
        for slot, entry in zip(STAGE_ORDER, snapshot["stage"], strict=True):
            if entry is not None:
                host = put(p, p.stage[slot], entry["id"], face_up=True)
                host.pos = POSITIONS[entry["pos"]]
                for _ in range(entry["markers"]):
                    gs.attach_marker(gs.spawn(MASKED_CARD, p.idx), host, face_up=False)
    for card in native["hand"]:
        put(gs.turn_player, gs.turn_player.hand, card["id"])
    for _ in range(native["opp"]["hand_count"]):
        put(gs.defender, gs.defender.hand)
    return gs


def compare(native, db):
    gs = reconstruct(db, native)
    player = gs.turn_player
    engine = Engine(gs, None)
    engine.recompute_static()
    actions = engine.legal_main_actions(player)
    expected = set(native["playable"])
    actual = {action["hand"] for action in actions if "hand" in action}
    snapshots = native["hand"]
    expected_offers = {(i, slot) for i in expected
                       for slot in (range(len(STAGE_ORDER)) if snapshots[i]["cat"] == "H" else (-1,))}
    offered = {(i, slot) for i, slot in native["offered"] if i >= 0}
    native_acts = {slot for i, slot in native["offered"] if i < 0}
    python_acts = {STAGE_ORDER.index(action["slot"]) for action in actions if action["kind"] == "use_act"}
    values = []
    for index, (native_card, python_card) in enumerate(zip(snapshots, player.hand.cards, strict=True)):
        if native_card["cat"] == "C":
            continue
        for key, value in (("lv", python_card.level()), ("co", python_card.cost())):
            if native_card[key] != value:
                values.append({"index": index, "card": native_card["id"], "field": key,
                               "native": native_card[key], "python": value})
    detail = {"missing_hand": sorted(expected - actual), "extra_hand": sorted(actual - expected),
              "bridge_omitted": sorted(expected_offers - offered), "bridge_extra": sorted(offered - expected_offers),
              "values": values}
    return detail, Counter({"hand_instances": sum(card["cat"] != "C" for card in snapshots),
                            "native_playable": len(expected), "native_offers": len(offered),
                            "event_offers": sum(slot == -1 for _, slot in offered),
                            "bridge_acts": len(native_acts), "python_acts": len(python_acts),
                            "python_acts_not_offered": len(python_acts - native_acts),
                            "bridge_acts_not_in_python": len(native_acts - python_acts)})


def compare_log(db, path):
    counts = Counter()
    differences = Counter()
    first = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            parts = line.split(maxsplit=2)
            if len(parts) < 2:
                continue
            if parts[1] == "ARENA_PLAY_EVENT":
                counts["event_attempts"] += 1
            if parts[1] == "MAIN_STATE_FAIL":
                counts["trace_errors"] += 1
            if parts[1] != "MAIN_STATE":
                continue
            native = json.loads(parts[2])
            detail, metrics = compare(native, db)
            counts.update(metrics)
            counts["snapshots"] += 1
            counts["snapshots_matching_hand"] += not (detail["missing_hand"] or detail["extra_hand"])
            counts["snapshots_matching_bridge"] += not (detail["bridge_omitted"] or detail["bridge_extra"])
            for category, items in detail.items():
                if items:
                    differences[category] += 1
                    first.setdefault(category, {"line": line_no, "difference": items, "snapshot": native})
    return {"path": str(path), "counts": dict(counts), "differences": dict(differences), "first_by_type": first}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-root", type=Path, required=True)
    parser.add_argument("--log", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    db = CardDB(args.game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    reports = [compare_log(db, path) for path in args.log]
    if args.output:
        report = {"scope": "own hand and both public boards and zones; ACT slot counts are diagnostic",
                  "runs": reports}
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for run in reports:
        print(f"{run['path']}: {run['counts']}; differences={run['differences']}")
    return int(any(not run["counts"].get("snapshots") or run["counts"].get("trace_errors")
                   or run["differences"] for run in reports))


if __name__ == "__main__":
    raise SystemExit(main())
