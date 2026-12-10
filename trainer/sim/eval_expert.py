"""Measure optional tactical changes against the same Python heuristic and seeds."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import cards
import torch
from arena import ArenaDriver, ArenaNet, checkpoint_action_encoding, engine_fingerprint, load_checkpoint, load_decks
from players import HeuristicDriver
from rules import Engine
from selfplay import conservation
from state import GameState

ARMS = ("refresh_guard", "lethal_packet")


class TacticalDriver(HeuristicDriver):
    def __init__(self, engine, arm, delegate=None):
        super().__init__(engine)
        self.arm = arm
        self.delegate = delegate
        self.changes = 0

    def answer(self, request):
        answer = self.delegate.answer(request) if self.delegate is not None else super().answer(request)
        kind = request["t"]
        if kind not in ("attack_choice", "attack_mode"):
            return answer
        player = self.eng.gs.players[request["p"] - 1]
        opponent = self.eng.gs.players[1 - player.idx]
        if self.arm == "refresh_guard" and kind == "attack_choice":
            if player.level == 3 and player.clock.size >= 6 and player.deck.size <= 1:
                self.changes += 1
                return []
        if self.arm != "lethal_packet" or opponent.level != 3:
            return answer
        needed = 7 - opponent.clock.size
        if kind == "attack_choice":
            if not answer:
                return answer
            lethal = []
            for i, slot in enumerate(request["slots"]):
                packet = self.lethal_packet(player, opponent, slot, needed)
                if packet is not None:
                    lethal.append((packet[0], i))
            if lethal:
                choice = [min(lethal)[1]]
                if choice != answer:
                    self.changes += 1
                return choice
        else:
            packet = self.lethal_packet(player, opponent, request["slot"], needed)
            if packet is not None and packet[1] != answer:
                self.changes += 1
                return packet[1]
        return answer

    @staticmethod
    def lethal_packet(player, opponent, slot, needed):
        attacker = player.stage[slot].top
        defender = opponent.facing(slot)
        if defender is None:
            packets = [(attacker.soul() + 1, "direct")]
        else:
            packets = [(attacker.soul(), "frontal"), (attacker.soul() - max(0, defender.level()), "side")]
        candidates = [(amount, mode) for amount, mode in packets if needed <= amount <= opponent.deck.size]
        return min(candidates) if candidates else None


@lru_cache(maxsize=1)
def load_policy(path):
    if path is None:
        return None
    torch.set_num_threads(1)
    checkpoint = load_checkpoint(path)
    model = ArenaNet(checkpoint.get("card_vocab", []), action_encoding=checkpoint_action_encoding(checkpoint)).eval()
    model.load_state_dict(checkpoint["model"])
    return model


def play(definitions, own, other, seed, seat, arm, model):
    deck_order = (own, other) if seat == 0 else (other, own)
    gs = GameState(definitions, deck_order, seed)
    engine = Engine(gs, None, seed)
    delegate = ArenaDriver(engine, model, torch.Generator().manual_seed(seed), greedy=True) if model else None
    learner = TacticalDriver(engine, arm, delegate)
    opponent = HeuristicDriver(engine)
    actors = (learner, opponent) if seat == 0 else (opponent, learner)
    game = engine.play_game()
    request = next(game, None)
    while request is not None:
        try:
            request = game.send(actors[request["p"] - 1].answer(request))
        except StopIteration:
            break
    if conservation(gs) != {0: len(deck_order[0]), 1: len(deck_order[1])}:
        raise RuntimeError(f"card conservation failed on seed {seed}, seat {seat + 1}, variant {arm}")
    return gs.winner == seat, learner.changes, gs.winner is None


def evaluate_matchup(definitions, own, other, seed, pairs, checkpoint):
    model = load_policy(checkpoint)
    totals = {arm: {"wins": 0, "changed_games": 0, "flipped_to_win": 0, "flipped_to_loss": 0, "timeouts": 0}
              for arm in ("baseline", *ARMS)}
    differences = {arm: [] for arm in ARMS}
    for offset in range(pairs):
        pair_delta = {arm: 0 for arm in ARMS}
        for seat in (0, 1):
            baseline, _, timeout = play(definitions, own, other, seed + offset, seat, "baseline", model)
            totals["baseline"]["wins"] += baseline
            totals["baseline"]["timeouts"] += timeout
            for arm in ARMS:
                won, changes, timeout = play(definitions, own, other, seed + offset, seat, arm, model)
                totals[arm]["wins"] += won
                totals[arm]["changed_games"] += bool(changes)
                totals[arm]["flipped_to_win"] += won and not baseline
                totals[arm]["flipped_to_loss"] += baseline and not won
                totals[arm]["timeouts"] += timeout
                pair_delta[arm] += int(won) - int(baseline)
        for arm in ARMS:
            differences[arm].append(pair_delta[arm] / 2)
    return totals, differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-root", type=Path, required=True)
    parser.add_argument("--deck", action="append")
    parser.add_argument("--checkpoint", type=Path, help="change the learner to an Arena checkpoint")
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=57183)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.pairs < 2 or args.workers < 1 or args.seed < 0:
        parser.error("require at least two pairs, positive workers, and a nonnegative seed")

    root = args.game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards"
    db = cards.CardDB(root)
    decks = load_decks(db, args.game_root, args.deck or ["bd2", "xingta", "tuizi", "airen"])
    definitions = {cid: db.get(cid) for ids in decks.values() for cid in ids}
    matchups = list(product(decks, repeat=2))
    totals, differences = [], {arm: [] for arm in ARMS}
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        results = [executor.submit(evaluate_matchup, definitions, decks[own], decks[other],
                                   args.seed + i * args.pairs, args.pairs, args.checkpoint)
                   for i, (own, other) in enumerate(matchups)]
        for (own, other), result in zip(matchups, results, strict=True):
            metrics, pair_deltas = result.result()
            totals.append({"learner_deck": own, "opponent_deck": other, "arms": metrics})
            for arm, values in pair_deltas.items():
                differences[arm].extend(values)

    n = 2 * args.pairs * len(matchups)
    summary = {arm: {key: sum(row["arms"][arm][key] for row in totals) for key in totals[0]["arms"][arm]}
               for arm in ("baseline", *ARMS)}
    for arm, values in differences.items():
        delta = statistics.mean(values)
        radius = 1.96 * statistics.stdev(values) / len(values) ** 0.5
        summary[arm]["delta_pp"] = round(100 * delta, 3)
        summary[arm]["paired_ci95_pp"] = [round(100 * (delta - radius), 3), round(100 * (delta + radius), 3)]
    print(json.dumps({"games_per_arm": n, "seed": args.seed, "engine_signature": engine_fingerprint(),
                      "checkpoint": str(args.checkpoint) if args.checkpoint else None,
                      "seconds": round(time.perf_counter() - start, 2), "summary": summary, "matchups": totals}))


if __name__ == "__main__":
    main()
