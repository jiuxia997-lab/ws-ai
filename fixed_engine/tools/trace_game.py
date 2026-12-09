"""Write one seeded random self-play decision trace as JSONL."""

import argparse
import json
import sys
from pathlib import Path

SIM = Path(__file__).resolve().parents[1] / "sim"
sys.path.insert(0, str(SIM))

import cards
import arena
import encode
import selfplay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-root", type=Path, required=True)
    parser.add_argument("--deck-a", default="AI_Emilia Book")
    parser.add_argument("--deck-b", default="AI_Mushoku")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    db = cards.CardDB(args.game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, args.game_root, list(dict.fromkeys((args.deck_a, args.deck_b))))
    deck_a = decks[args.deck_a]
    deck_b = decks[args.deck_b]
    with args.out.open("x", encoding="utf-8") as output:
        def record(engine, req, answer):
            encoded = encode.build(engine, req)
            encoded["g"] = args.seed
            output.write(json.dumps({"req": encoded, "answer": answer}, ensure_ascii=False) + "\n")

        result = selfplay.run_game(db, deck_a, deck_b, args.seed, trace=record)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
