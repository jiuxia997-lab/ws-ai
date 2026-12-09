"""Report per-deck runtime rule gaps and cards using turn-limit commands."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))

import arena
import cards
import torch


def turn_limit_commands(block):
    found = set()
    if block.times_per_turn:
        found.add("TimesPerTurn")
    for line in block.body:
        command = line.strip().partition(" ")[0]
        if command in ("TimesPerTurn", "RefundTimesPerTurn"):
            found.add(command)
    for blocks in block.grants.values():
        for child in blocks:
            found.update(turn_limit_commands(child))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-root", type=Path, required=True)
    parser.add_argument("--deck", action="append", required=True)
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.pairs < 1 or args.seed < 0:
        parser.error("pairs must be positive and seed must be nonnegative")
    torch.set_num_threads(1)
    db = cards.CardDB(args.game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, args.game_root, args.deck)
    report = {"seed": args.seed, "pairs_per_deck": args.pairs, "decks": {}}
    for name, deck in decks.items():
        static = {}
        for card_id in sorted(set(deck)):
            commands = set()
            for block in db.get(card_id).blocks:
                commands.update(turn_limit_commands(block))
            if commands:
                static[card_id] = sorted(commands)
        audit = Counter()
        timeouts = 0
        for offset in range(args.pairs):
            for seat in (1, 2):
                result, _ = arena.rollout(db, deck, args.seed + offset, seat, None, None,
                                          greedy=True, rule_audit=audit)
                timeouts += result is None
        report["decks"][name] = {
            "games": 2 * args.pairs,
            "timeouts": timeouts,
            "turn_limit_cards": static,
            "observed_rule_gaps": dict(sorted(audit.items())),
        }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
