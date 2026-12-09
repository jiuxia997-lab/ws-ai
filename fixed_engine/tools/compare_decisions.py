"""Compare two already-aligned decision traces without reconstructing hidden state."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import zip_longest
from pathlib import Path

REQUEST_FIELDS = ("t", "p", "amt", "opt")
ZONE_FIELDS = ("lv", "clk", "stk", "hnd", "dk", "wr", "mem", "clx", "stage")


def read_trace(path, game):
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            req = record.get("req", record)
            if not isinstance(req, dict):
                raise ValueError(f"{path}:{line_number}: request must be an object")
            if game is not None:
                if req.get("g") is None:
                    raise ValueError(f"{path}:{line_number}: game id is missing; cannot filter safely")
                if str(req["g"]) != game:
                    continue
            yield line_number, req


def compare_requests(left, right):
    differences = []
    missing = []

    def compare_field(name, a, b):
        if a is None or b is None:
            missing.append(name)
        elif a != b:
            differences.append({"field": name, "game": a, "engine": b})

    for field in REQUEST_FIELDS:
        compare_field(field, left.get(field), right.get(field))
    for side in ("me", "op"):
        a, b = left.get(side), right.get(side)
        if not isinstance(a, dict) or not isinstance(b, dict):
            missing.append(side)
            continue
        for field in ZONE_FIELDS:
            compare_field(f"{side}.{field}", a.get(field), b.get(field))

    a, b = left.get("cards"), right.get("cards")
    if not isinstance(a, list) or not isinstance(b, list):
        missing.append("cards")
    elif not all(isinstance(card, dict) and isinstance(card.get("id"), str)
                 and (card["id"] or card.get("slot") == "pass") for card in a + b):
        missing.append("cards.id")
    else:
        def candidate(card):
            return json.dumps([card["id"], card.get("slot"), card.get("mode")], ensure_ascii=False)

        game_cards = Counter(candidate(card) for card in a)
        engine_cards = Counter(candidate(card) for card in b)
        if game_cards != engine_cards:
            differences.append({"field": "cards", "game_only": dict(game_cards - engine_cards),
                                "engine_only": dict(engine_cards - game_cards)})
    return differences, missing


def compare_traces(game, engine):
    checked = 0
    for index, (a, b) in enumerate(zip_longest(game, engine), 1):
        if a is None or b is None:
            return {"status": "length_mismatch", "decision": index, "compared": checked,
                    "game_line": a[0] if a else None, "engine_line": b[0] if b else None}
        differences, missing = compare_requests(a[1], b[1])
        if differences or missing:
            return {"status": "different" if differences else "incomplete", "decision": index,
                    "compared": checked, "game_line": a[0], "engine_line": b[0],
                    "differences": differences, "missing": missing}
        checked += 1
    return {"status": "match" if checked else "empty", "compared": checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path, help="game decision JSONL")
    parser.add_argument("engine", type=Path, help="engine decision JSONL")
    parser.add_argument("--game-id", help="game id in the game trace")
    parser.add_argument("--engine-game-id", help="game id in the engine trace")
    args = parser.parse_args()
    try:
        result = compare_traces(read_trace(args.game, args.game_id),
                                read_trace(args.engine, args.engine_game_id))
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "match" else 1


if __name__ == "__main__":
    raise SystemExit(main())
