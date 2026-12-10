"""Measure local self-play inference and decision collection with eight CPU workers."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import time

import torch

from arena import DECISIONS, ArenaDriver, engine_fingerprint, load_decks
from cards import CardDB
from eval_expert import load_policy
from learn_decks import DECKS
from rules import Engine
from selfplay import conservation
from state import GameState


def initialize(definitions, decks, checkpoint):
    global worker_cards, worker_decks, worker_model
    worker_cards, worker_decks = definitions, decks
    worker_model = load_policy(checkpoint)


def batch(jobs):
    counts = Counter()
    for seed, matchup in jobs:
        decks = [worker_decks[name] for name in matchup]
        gs = GameState(worker_cards, decks, seed)
        engine = Engine(gs, None, seed)
        drivers = [ArenaDriver(engine, worker_model, torch.Generator().manual_seed(seed + seat), record=True)
                   for seat in (0, 1)]
        game = engine.play_game()
        request = next(game, None)
        while request is not None:
            driver = drivers[request["p"] - 1]
            previous = len(driver.trajectory)
            answer = driver.answer(request)
            counts["requests"] += 1
            if len(driver.trajectory) > previous:
                counts["model_decisions"] += 1
            elif request["t"] in DECISIONS and (request.get("uids") or request["t"] in ("main_action", "attack_mode")):
                counts["forced"] += 1
            else:
                counts["fallback"] += 1
            try:
                request = game.send(answer)
            except StopIteration:
                break
        if conservation(gs) != {0: 50, 1: 50}:
            raise RuntimeError(f"card conservation failed on seed {seed}")
        counts["games"] += 1
        counts["timeouts"] += gs.winner is None
    return counts


def jobs(seed, games, matchups, chunk):
    return [[(seed + i, matchups[i % len(matchups)]) for i in range(first, min(games, first + chunk))]
            for first in range(0, games, chunk)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if min(args.games, args.workers) < 1:
        parser.error("games and workers must be positive")
    db = CardDB(args.game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = load_decks(db, args.game_root, DECKS)
    definitions = {cid: db.get(cid) for deck in decks.values() for cid in deck}
    matchups = list(product(decks, repeat=2))
    counts = Counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(definitions, decks, args.checkpoint)) as pool:
        warmup = sum(pool.map(batch, jobs(2_811_000, 16 * args.workers, matchups, 16)), Counter())
        start = time.perf_counter()
        for result in pool.map(batch, jobs(8_811_000, args.games, matchups, 32)):
            counts.update(result)
        elapsed = time.perf_counter() - start
    report = {"engine_signature": engine_fingerprint(), "checkpoint": str(args.checkpoint), "workers": args.workers,
              "seed": 8_811_000, "warmup_games": warmup["games"], "seconds": round(elapsed, 3),
              **counts, "games_per_second": round(counts["games"] / elapsed, 2),
              "model_decisions_per_second": round(counts["model_decisions"] / elapsed, 2),
              "scope": "local stochastic Arena-vs-Arena rollouts, both traces recorded in workers, excluding learner updates"}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
