"""Summarize native ACT probe events collected for Issue #29 phase 1."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path


def _norm(value):
    return " ".join((value or "").split())


def _origin(action):
    origin = action.get("origin") or {}
    return origin.get("id"), origin.get("instance"), origin.get("effectNumber")


def _semantic(action):
    origin_id, _, origin_number = _origin(action)
    return (action.get("category"), _norm(action.get("cost")), action.get("textHash"),
            action.get("linesHash"), action.get("requirementHash"),
            action.get("activationLimit"), bool(action.get("granted")),
            origin_id, origin_number)


def _snapshot(card):
    return tuple(sorted(
        (effect.get("runtimeOrdinal"), effect.get("number"), effect.get("category"),
         _norm(effect.get("cost")), effect.get("textHash"), effect.get("linesHash"),
         effect.get("requirementHash"), bool(effect.get("granted"))) + _origin(effect)
        for effect in card.get("actEffects", [])))


def _act_candidates(frames):
    candidates = []
    for frame_index, frame in enumerate(frames):
        for card in frame.get("cards", []):
            for action in card.get("actions", []):
                if action.get("type") != "UseAct":
                    continue
                candidates.append({
                    "session": frame.get("session"), "episode": frame.get("episode"),
                    "seat": frame.get("seat"), "turn": frame.get("turn"),
                    "frame": frame.get("frame", frame_index),
                    "card_id": card.get("id"), "card_instance": card.get("instance"),
                    "slot": card.get("slot"), "actNumber": action.get("actNumber"),
                    "effectNumber": action.get("effectNumber"),
                    "runtimeOrdinal": action.get("runtimeOrdinal"),
                    "category": action.get("category"), "cost": _norm(action.get("cost")),
                    "granted": bool(action.get("granted")), "semantic": _semantic(action),
                })
    return candidates


def _summarize_candidates(candidates):
    grouped = defaultdict(list)
    for item in candidates:
        key = (item["card_id"], item["actNumber"], item["effectNumber"], item["runtimeOrdinal"],
               item["semantic"])
        grouped[key].append(item)
    rows = []
    for (card_id, act_number, effect_number, ordinal, semantic), items in sorted(grouped.items()):
        first = items[0]
        rows.append({
            "card_id": card_id, "actNumber": act_number, "effectNumber": effect_number,
            "category": first["category"], "cost": first["cost"], "granted": first["granted"],
            "semantic": list(semantic), "count": len(items),
            "sessions": sorted({item["session"] for item in items}),
            "instance_refs": sorted({(item["session"], item["card_instance"]) for item in items}),
            "runtimeOrdinals": sorted({item["runtimeOrdinal"] for item in items if item["runtimeOrdinal"]}),
            "origins": sorted({(item["semantic"][-2], item["semantic"][-1])
                               for item in items if item["granted"]}),
        })
    return rows


def _snapshots(frames):
    series = defaultdict(list)
    for frame in frames:
        for card in frame.get("cards", []):
            series[(frame.get("session"), frame.get("episode"), card.get("instance"))].append({
                "turn": frame.get("turn"), "card_id": card.get("id"),
                "snapshot": _snapshot(card),
            })
    changes = []
    for key, rows in series.items():
        distinct = []
        previous = None
        for row in rows:
            if row["snapshot"] != previous:
                distinct.append(row)
                previous = row["snapshot"]
        for before, after in zip(distinct, distinct[1:]):
            removed = [item for item in before["snapshot"] if item not in after["snapshot"]]
            added = [item for item in after["snapshot"] if item not in before["snapshot"]]
            if removed or added:
                changes.append({
                    "session": key[0], "episode": key[1], "card_instance": key[2],
                    "card_id": after["card_id"], "turn_before": before["turn"],
                    "turn_after": after["turn"], "added": added, "removed": removed,
                })
    return [{"series": len(series), "changes": changes}]


_RELEVANT_APPLIED = {"GiveEffect", "LoseAllAbilities", "CannotUseOwnAct", "UsesPerTurnCounter"}


def _state(card):
    applied = tuple(sorted(
        (item.get("type"), item.get("givenCategory"),
         (item.get("givenOrigin") or {}).get("id"))
        for item in card.get("applied", []) if item.get("type") in _RELEVANT_APPLIED))
    uses = tuple(sorted(
        (action.get("actNumber"), action.get("effectNumber"), _norm(action.get("cost")),
         bool(action.get("granted")), (action.get("origin") or {}).get("id"),
         (action.get("origin") or {}).get("effectNumber"))
        for action in card.get("actions", []) if action.get("type") == "UseAct"))
    return (applied, uses)


def _state_changes(frames):
    series = defaultdict(list)
    for frame in frames:
        for card in frame.get("cards", []):
            series[(frame.get("session"), frame.get("episode"), card.get("instance"))].append({
                "turn": frame.get("turn"), "card_id": card.get("id"), "state": _state(card),
            })
    changes = []
    for key, rows in series.items():
        distinct = []
        previous = None
        for row in rows:
            if row["state"] != previous:
                distinct.append(row)
                previous = row["state"]
        for before, after in zip(distinct, distinct[1:]):
            removed = [item for item in before["state"] if item not in after["state"]]
            added = [item for item in after["state"] if item not in before["state"]]
            if removed or added:
                changes.append({
                    "session": key[0], "episode": key[1], "card_instance": key[2],
                    "card_id": after["card_id"], "turn_before": before["turn"],
                    "turn_after": after["turn"], "added": added, "removed": removed,
                })
    return [{"series": len(series), "changes": changes}]


def _moves(events):
    return [{
        "session": event.get("session"), "episode": event.get("episode"),
        "seat": event.get("seat"), "frame": event.get("frame"),
        "card_id": event.get("card_id"), "card_instance": event.get("card_instance"),
        "from": event.get("from"), "to": event.get("to"),
        "before": event.get("before"), "after": event.get("after"),
    } for event in events if event.get("event") == "act_move"]


def _applies(events):
    return [{
        "session": event.get("session"), "episode": event.get("episode"),
        "seat": event.get("seat"), "frame": event.get("frame"),
        "card_id": event.get("card_id"), "card_instance": event.get("card_instance"),
        "effect_type": event.get("effect_type"), "given": event.get("given"),
        "before": event.get("before"), "after": event.get("after"),
    } for event in events if event.get("event") == "act_apply"]


def _grants(frames):
    grants = {}
    for frame in frames:
        for card in frame.get("cards", []):
            for effect in card.get("actEffects", []):
                if not effect.get("granted"):
                    continue
                origin = effect.get("origin") or {}
                key = (frame.get("session"), frame.get("episode"), frame.get("seat"),
                       card.get("id"), card.get("instance"), effect.get("number"),
                       _norm(effect.get("cost")), effect.get("runtimeOrdinal"),
                       origin.get("id"), origin.get("instance"), origin.get("effectNumber"))
                if key not in grants:
                    grants[key] = {
                        "session": frame.get("session"), "episode": frame.get("episode"),
                        "seat": frame.get("seat"),
                        "card_id": card.get("id"), "card_instance": card.get("instance"),
                        "number": effect.get("number"), "cost": _norm(effect.get("cost")),
                        "runtimeOrdinal": effect.get("runtimeOrdinal"),
                        "origin": origin, "first_turn": frame.get("turn"),
                        "first_seat": frame.get("seat"), "first_location": card.get("location"),
                        "first_slot": card.get("slot"),
                    }
    return sorted(grants.values(), key=lambda item: (item["card_id"], item["card_instance"],
                                                     item["runtimeOrdinal"] or 0))


def _first_seen(frames):
    seen = {}
    for frame in frames:
        for card in frame.get("cards", []):
            key = (frame.get("session"), frame.get("episode"), card.get("instance"))
            if key not in seen:
                seen[key] = {
                    "session": frame.get("session"), "episode": frame.get("episode"),
                    "card_id": card.get("id"), "card_instance": card.get("instance"),
                    "turn": frame.get("turn"), "seat": frame.get("seat"),
                    "location": card.get("location"), "slot": card.get("slot"),
                    "actEffects": [(effect.get("runtimeOrdinal"), effect.get("number"),
                                    effect.get("category"), _norm(effect.get("cost")),
                                    bool(effect.get("granted")))
                                   for effect in card.get("actEffects", [])],
                }
    return sorted(seen.values(), key=lambda item: (item["card_id"], item["card_instance"]))


def _risks(candidates):
    by_card = defaultdict(list)
    for item in candidates:
        by_card[item["card_id"]].append(item)
    risks = []
    for card_id, items in sorted(by_card.items()):
        by_number = defaultdict(set)
        by_cost = defaultdict(set)
        for item in items:
            by_number[(item["actNumber"], item["effectNumber"])].add(item["semantic"])
            by_cost[item["cost"]].add(item["semantic"])
        for (act_number, effect_number), values in sorted(by_number.items()):
            if len(values) > 1:
                risks.append({
                    "card_id": card_id, "kind": "number_collision",
                    "actNumber": act_number, "effectNumber": effect_number,
                    "distinct_semantics": len(values),
                })
        # Distinct granted abilities sharing number 0 on one instance in one
        # frame are a real collision. The same ability seen again in later
        # frames is not.
        granted_by_frame = defaultdict(set)
        for item in items:
            if item["granted"] and item["effectNumber"] == 0:
                key = (item["session"], item["episode"], item["seat"],
                       item["frame"], item["card_instance"])
                granted_by_frame[key].add(item["semantic"])
        for key, semantics in granted_by_frame.items():
            if len(semantics) > 1:
                risks.append({
                    "card_id": card_id, "kind": "granted_zero_collision",
                    "session": key[0], "episode": key[1], "seat": key[2],
                    "frame": key[3], "card_instance": key[4],
                    "distinct_abilities": len(semantics),
                })
        for cost, values in sorted(by_cost.items()):
            if len(values) > 1:
                risks.append({"card_id": card_id, "kind": "same_cost_multiple_acts",
                              "cost": cost, "distinct_semantics": len(values)})
        ordinals = defaultdict(set)
        for item in items:
            ordinals[item["semantic"]].add(item["runtimeOrdinal"])
        if any(len(values) > 1 for values in ordinals.values()):
            risks.append({"card_id": card_id, "kind": "ordinal_unstable"})
    return risks


def _python_risks(candidates_by_card, game_root):
    try:
        import cards
    except ImportError as exc:
        return {"error": f"cannot import card database: {exc}"}
    root = Path(game_root) / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards"
    db = cards.CardDB(root)
    result = {}
    for card_id, items in sorted(candidates_by_card.items()):
        card = db.get(card_id)
        blocks = [(index, block.label, _norm(block.arg))
                  for index, block in enumerate(card.blocks)
                  if block.label in ("Act", "Act_Backup")]
        matches = {}
        for item in items:
            possible = [index for index, _, cost in blocks
                        if cost == item["cost"] and item["category"] == "Act"]
            matches[str(item["semantic"])] = possible
        collisions = []
        for cost in sorted({item["cost"] for item in items}):
            keys = {item["semantic"] for item in items if item["cost"] == cost}
            indices = tuple(sorted({index for index, _, block_cost in blocks
                                    if block_cost == cost}))
            if len(keys) > 1 and len(indices) == 1:
                collisions.append({"cost": cost, "python_block": indices[0],
                                   "distinct_native_semantics": len(keys)})
        result[card_id] = {
            "diagnostic_only": True,
            "python_act_blocks": [{"block_index": index, "label": label, "cost": cost}
                                  for index, label, cost in blocks],
            "cost_match_candidates": matches,
            "diagnostic_block_overlap": collisions,
        }
    return {"diagnostic_only": True,
            "warning": "cost matching is a diagnostic clue, never a verified mapping",
            "cards": result}


def summarize(events, game_root=None):
    frames = [event for event in events if event.get("event") == "act_probe"]
    candidates = _act_candidates(frames)
    by_card = defaultdict(list)
    for item in candidates:
        by_card[item["card_id"]].append(item)
    unsupported = Counter()
    unsupported_examples = []
    action_types = Counter()
    for frame in frames:
        action_types.update(frame.get("actionTypes", {}))
        for item in frame.get("unsupported", []):
            key = (item.get("type"), item.get("reason"))
            unsupported[key] += 1
            if len(unsupported_examples) < 20:
                unsupported_examples.append({
                    "session": frame.get("session"), "episode": frame.get("episode"),
                    "seat": frame.get("seat"), "turn": frame.get("turn"),
                    "card_id": item.get("id"), "card_instance": item.get("instance"),
                    "slot": item.get("slot"), "type": item.get("type"),
                    "reason": item.get("reason"),
                })
    report = {
        "frames": len(frames),
        "sessions": sorted({frame.get("session") for frame in frames}),
        "episodes": sorted({(frame.get("session"), frame.get("episode")) for frame in frames}),
        "seats": sorted({frame.get("seat") for frame in frames}),
        "candidates": _summarize_candidates(candidates),
        "candidate_counts": {
            "total": len(candidates),
            "by_card": dict(Counter(item["card_id"] for item in candidates)),
            "granted": sum(1 for item in candidates if item["granted"]),
        },
        "unsupported": [
            {"type": key[0], "reason": key[1], "count": count}
            for key, count in sorted(unsupported.items(), key=lambda item: (-item[1], item[0]))
        ],
        "unsupported_examples": unsupported_examples,
        "action_types": dict(sorted(action_types.items())),
        "ability_list_changes": _snapshots(frames),
        "state_changes": _state_changes(frames),
        "moves": _moves(events),
        "applies": _applies(events),
        "grants": _grants(frames),
        "first_seen": _first_seen(frames),
        "mapping_risks": _risks(candidates),
    }
    if game_root is not None:
        report["python_diagnostics"] = _python_risks(by_card, game_root)
    return report


def records(path):
    with Path(path).open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--game-root", type=Path)
    args = parser.parse_args()
    report = summarize(records(args.trace), args.game_root)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
