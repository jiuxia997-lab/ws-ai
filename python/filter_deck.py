"""Keep only decisions whose candidate cards all belong to a given deck.

Used to honour "train only on the decks I allow": records from other
match-ups contain cards outside the deck list and are filtered out.

Usage:
    python filter_deck.py --deck ../../Weiss\ Schwarz_Data/StreamingAssets/DefaultDecks/"AI_Emilia Book.txt" \
        --in ../data/decisions_p1.jsonl ../data/decisions_p2.jsonl \
        --out ../data/decisions_emilia.jsonl
"""

from __future__ import annotations

import argparse
import json


def load_deck(path: str) -> set[str]:
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                ids.add(line)
    return ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", required=True)
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-ratio", type=float, default=1.0, help="fraction of candidate ids that must be in the deck")
    args = ap.parse_args()

    deck = load_deck(args.deck)
    kept = 0
    dropped = 0
    with open(args.out, "w", encoding="utf-8", buffering=1) as out:
        for path in args.inputs:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    req = obj.get("req") or obj
                    teacher = [int(x) for x in (obj.get("teacher") or req.get("teacher") or [])]
                    cards = req.get("cards") or []
                    if not teacher or not cards:
                        dropped += 1
                        continue
                    ids = [c.get("id", "") for c in cards]
                    hit = sum(1 for i in ids if i in deck)
                    if hit < args.min_ratio * len(ids):
                        dropped += 1
                        continue
                    out.write(line + "\n")
                    kept += 1
    print(f"kept={kept} dropped={dropped}")


if __name__ == "__main__":
    main()
