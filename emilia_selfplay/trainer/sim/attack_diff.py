"""Compare native CH-0.7 attack declarations and legal modes using the logged stage."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from cards import CardDB
from rules import Engine
from state import GameState, Pos, STAGE_ORDER


NATIVE_MODES = {"DirectAttack": "direct", "FrontalAttack": "frontal", "SideAttack": "side"}
POSITIONS = (Pos.STAND, Pos.REST, Pos.REVERSE)


def stage_fields(text):
    cards = []
    for token in text.split(","):
        if token == "-":
            cards.append(None)
        else:
            card_id, position, level, power, soul = token.rsplit(":", 4)
            cards.append({"card": card_id, "position": POSITIONS[int(position)],
                          "level": int(level), "power": int(power), "soul": int(soul)})
    return cards


def replay(db, native):
    gs = GameState(db, [[], []])
    gs.turn, gs.turn_no, gs.phase = native["seat"] - 1, native["turn"], "Attack"
    player, opponent = gs.turn_player, gs.defender
    for owner, stage in ((player, native["own"]), (opponent, native["opp"])):
        for slot, entry in zip(STAGE_ORDER, stage, strict=True):
            if entry is not None:
                definition = db.get(entry["card"])
                inst = gs.spawn(definition, owner.idx)
                gs.move(inst, owner.stage[slot], face_up=True)
                inst.pos = entry["position"]
    engine = Engine(gs, None)
    engine.recompute_static()
    actions = {slot: sorted(engine.attack_modes(opponent.facing(slot))) for slot, _ in engine.attackers(player)}
    selected_slot = STAGE_ORDER[native["slot"]] if native["slot"] >= 0 else None
    selected_mode = native["mode"]
    facing = opponent.facing(selected_slot) if selected_slot else None
    target_slot = STAGE_ORDER.index(facing.zone.name) if facing is not None else -1
    return {"legal": actions, "selected_is_legal": selected_mode in actions.get(selected_slot, ()),
            "target": target_slot if selected_mode != "direct" else -1}


def compare_log(db, path):
    outcomes = Counter()
    differences = Counter()
    first_difference = None
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            parts = line.split()
            if len(parts) < 2:
                continue
            if parts[1] == "ATTACK_STATE_FAIL":
                outcomes["native_trace_errors"] += 1
            if parts[1] != "ATTACK_STATE":
                continue
            try:
                fields = dict(token.split("=", 1) for token in parts[2:])
                native = {key: int(fields[key]) for key in ("game", "turn", "seat", "slot", "target")}
                native.update({side: stage_fields(fields[side]) for side in ("own", "opp")})
                native["mode"] = NATIVE_MODES[fields["mode"]]
                native["legal"] = {
                    slot: sorted(NATIVE_MODES.get(mode, mode) for mode in modes.split("+"))
                    for slot, modes in zip(STAGE_ORDER, fields["legal"].split(","), strict=True)
                    if modes not in ("", "-")
                }
                if fields["phase"] != "Attack" or fields["combat"] != "None":
                    outcomes["outside_declaration"] += 1
                    continue
                python = replay(db, native)
                outcomes["compared"] += 1
                kinds = []
                actual = {(slot, mode) for slot, modes in python["legal"].items() for mode in modes}
                expected = {(slot, mode) for slot, modes in native["legal"].items() for mode in modes}
                if expected - actual:
                    kinds.append("missing_action")
                if actual - expected:
                    kinds.append("extra_action")
                if not python["selected_is_legal"]:
                    kinds.append("selected_action")
                if python["target"] != native["target"]:
                    kinds.append("selected_target")
                if not kinds:
                    outcomes["matched"] += 1
                    continue
                differences.update(kinds)
                if first_difference is None:
                    first_difference = {"line": line_no, "native": native, "python": python, "kinds": kinds,
                                        "missing_actions": sorted(expected - actual),
                                        "extra_actions": sorted(actual - expected)}
            except (ValueError, KeyError, IndexError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid attack trace: {exc}") from exc
    return {"path": str(path), "counts": {key: outcomes[key] for key in (
            "compared", "matched", "outside_declaration", "native_trace_errors")},
            "differences": dict(differences), "first_difference": first_difference}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-root", type=Path, required=True)
    parser.add_argument("--log", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    db = CardDB(args.game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    try:
        reports = [compare_log(db, path) for path in args.log]
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    if args.output:
        result = {"scope": "attack declaration with stage cards and positions; other zones and effect history unavailable",
                  "runs": reports}
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for report in reports:
        counts = report["counts"]
        print(f"{report['path']}: {counts['matched']}/{counts['compared']} declarations matched; "
              f"{counts['outside_declaration']} outside declaration; {counts['native_trace_errors']} trace errors")
        if first := report["first_difference"]:
            print(f"  first difference on line {first['line']}: {', '.join(first['kinds'])}")
    return int(any(report["first_difference"] or not report["counts"]["compared"]
                   or report["counts"]["native_trace_errors"] for report in reports))


if __name__ == "__main__":
    raise SystemExit(main())
