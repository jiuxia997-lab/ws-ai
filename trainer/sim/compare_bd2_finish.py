"""Compare three BD2 event orders from the same public finishing position."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics

from arena import engine_fingerprint, load_decks
from cards import CardDB
from learn_decks import BUNNIES, MAGIC_STONE
from players import HeuristicDriver
from rules import Engine
from selfplay import conservation
from state import GameState


ORDERS = {
    "stone_first": (MAGIC_STONE, BUNNIES, BUNNIES),
    "burns_first": (BUNNIES, BUNNIES, MAGIC_STONE),
    "stone_between": (BUNNIES, MAGIC_STONE, BUNNIES),
}


def position(db, decks, seed, opponent_deck_size):
    gs = GameState(db, [[], []], seed)
    gs.turn_no, gs.phase = 11, "Main"
    own, opponent = gs.players
    own.level, opponent.level = 3, 2
    own_pool = list(map(db.get, decks["bd2"]))
    enemy_pool = list(map(db.get, decks["AI_Emilia Book"]))

    def put(player, zone, card, pool):
        pool.remove(card)
        inst = gs.spawn(card, player.idx)
        gs.move(inst, zone, face_up=zone not in (player.deck, player.stock, player.hand))
        return inst

    def fixed(player, zone, card_id, pool):
        return put(player, zone, db.get(card_id), pool)

    for _ in range(2):
        fixed(own, own.memory, BUNNIES, own_pool)
    for card_id in (BUNNIES, MAGIC_STONE, BUNNIES, "BRD/W139-T08"):
        fixed(own, own.hand, card_id, own_pool)
    for slot in ("left", "mid", "right"):
        fixed(own, own.stage[slot], "BRD/W139-T07", own_pool)
    for color in ("Y", "B", "R"):
        put(own, own.level_zone, next(c for c in own_pool if c.color == color and not c.is_climax), own_pool)
    for _ in range(3):
        put(own, own.clock, next(c for c in own_pool if "RPG" in c.traits and c.cat == "Character"), own_pool)
    for _ in range(12):
        put(own, own.wr, own_pool[0], own_pool)
    for _ in range(2):
        put(opponent, opponent.level_zone, next(c for c in enemy_pool if not c.is_climax), enemy_pool)
    for _ in range(4):
        put(opponent, opponent.clock, next(c for c in enemy_pool if not c.is_climax), enemy_pool)
    for slot in ("left", "mid", "right"):
        put(opponent, opponent.stage[slot], next(c for c in enemy_pool if c.cat == "Character" and c.level == 0),
            enemy_pool)
    for _ in range(3):
        put(opponent, opponent.wr, next(c for c in enemy_pool if c.is_climax), enemy_pool)
    visible_waiting_count = 50 - (opponent_deck_size + 8 + 5 + 2 + 4 + 3)
    for _ in range(visible_waiting_count - 3):
        put(opponent, opponent.wr, next(c for c in enemy_pool if not c.is_climax), enemy_pool)

    rng = random.Random(seed)
    rng.shuffle(own_pool)
    rng.shuffle(enemy_pool)
    for player, pool, stock, hand in ((own, own_pool, 6, 0), (opponent, enemy_pool, 8, 5)):
        for zone, count in ((player.stock, stock), (player.hand, hand)):
            for _ in range(count):
                put(player, zone, pool[-1], pool)
        while pool:
            put(player, player.deck, pool[-1], pool)
    return gs


def play(db, decks, seed, opponent_deck_size, order):
    gs = position(db, decks, seed, opponent_deck_size)
    own, opponent = gs.players
    engine = Engine(gs, None, seed)
    driver = HeuristicDriver(engine)

    def resolve(routine):
        try:
            request = next(routine)
            while True:
                if request["t"] == "number" and request["p"] == 1:
                    damage = 7 - opponent.clock.size if opponent.level == 3 else 3
                    answer = min(request["maximum"], max(request["minimum"], damage))
                else:
                    answer = driver.answer(request)
                request = routine.send(answer)
        except StopIteration:
            return

    for card_id in order:
        engine.hand_continuous(own)
        card = next(c for c in own.hand.cards if c.id == card_id)
        if not engine.can_play(own, card):
            raise RuntimeError(f"event {card_id} unavailable on seed {seed}")
        resolve(engine.play_event(own, card))
        if gs.game_over:
            break
    if not gs.game_over:
        gs.phase = "Climax"
        resolve(engine.climax_phase(own))
    if not gs.game_over:
        gs.phase = "Attack"
        resolve(engine.attack_phase(own))
    if conservation(gs) != {0: 50, 1: 50}:
        raise RuntimeError(f"card conservation failed on seed {seed}")
    return int(gs.winner == 0), 7 * opponent.level + opponent.clock.size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=256)
    parser.add_argument("--seed", type=int, default=923_080)
    args = parser.parse_args()
    if args.worlds < 2:
        parser.error("need at least two worlds")
    root = args.game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards"
    db = CardDB(root)
    decks = load_decks(db, args.game_root, ["AI_Emilia Book", "bd2"])
    seed = args.seed
    rows = []
    for deck_size in (1, 5):
        trials = {name: [play(db, decks, seed + offset, deck_size, order) for offset in range(args.worlds)]
                  for name, order in ORDERS.items()}
        result = {}
        for name, worlds in trials.items():
            delta = [won - base[0] for (won, _), base in zip(worlds, trials["stone_first"], strict=True)]
            mean = statistics.mean(delta)
            radius = 1.96 * statistics.stdev(delta) / len(delta) ** 0.5
            result[name] = {"kills": sum(won for won, _ in worlds),
                            "mean_opponent_total_clock": round(statistics.mean(n for _, n in worlds), 3),
                            "delta_pp": round(100 * mean, 3),
                            "paired_ci95_pp": [round(100 * (mean - radius), 3), round(100 * (mean + radius), 3)]}
        rows.append({"opponent_deck_size": deck_size, "worlds_per_order": args.worlds, "orders": result})
    report = {"engine_signature": engine_fingerprint(), "seed": seed,
              "scope": "fixed BD2 board and hand; uniformly resampled hidden zones; win this turn",
              "cases": rows}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
