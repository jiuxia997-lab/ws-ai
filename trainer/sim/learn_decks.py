"""Screen shared Weiss Schwarz strategies by deck, then test the picks on held-out seeds."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import statistics

from arena import LIVE_DECISIONS, ArenaDriver, engine_fingerprint, load_decks
from cards import CardDB
from eval_expert import TacticalDriver, load_policy
from players import HeuristicDriver
from rules import Engine
from selfplay import conservation
from state import GameState, Pos


DECKS = ("AI_Emilia Book", "bd2", "xingta", "tuizi", "airen")
ARMS = ("baseline", "combo", "conversion")
EVENT_ARM = "event_engine"
FRONT = ("left", "mid", "right")
BUNNIES = "BRD/W139-023"
MAGIC_STONE = "BRD/W139-T16"


class DeckStrategy(HeuristicDriver):
    """Score legal actions using the player's visible cards and the registered deck's combos."""

    def __init__(self, engine, deck_ids, arm):
        super().__init__(engine)
        self.arm = arm
        self.metrics = Counter()
        self.combo_levels = {}
        for card_id in deck_ids:
            card = engine.gs.db.get(card_id)
            if card.combo:
                self.combo_levels[card.combo] = min(card.level, self.combo_levels.get(card.combo, card.level))

    def answer(self, req):
        player = self.eng.gs.players[req["p"] - 1]
        opponent = self.eng.gs.players[1 - player.idx]
        kind = req["t"]
        answer = None
        if kind == "mulligan" and self.arm != "baseline":
            starters = sum(card.is_character and card.level() == 0 for card in player.hand.cards)
            keep_climax = None
            if starters >= 2:
                keep_climax = next((c for c in player.hand.cards if self.combo_levels.get(c.card.name) == 1), None)
            answer = [i for i, c in enumerate(player.hand.cards)
                      if c is not keep_climax and (not c.is_character or c.level() > 0)]
        elif kind == "main_action" and self.arm != "baseline":
            climaxes = {card.card.name for card in player.hand.cards if card.is_climax}
            answer = max(req["acts"], key=lambda a: self.main_score(player, opponent, climaxes, a))
        elif kind == "climax_play" and self.arm != "baseline":
            lanes = [c for c in player.center_stage() if c.pos == Pos.STAND]
            cards = [self.eng.gs.cards_by_uid[uid] for uid in req["uids"]]
            scores = [3 * sum(c.card.combo == cx.card.name for c in lanes)
                      + (0.5 if cx.card.name not in self.combo_levels else 0.0) for cx in cards]
            if not lanes or (len(lanes) < 2 and not any(score >= 3 for score in scores)):
                answer = []
            elif scores:
                answer = [max(range(len(cards)), key=scores.__getitem__)]
        elif kind == "clock" and self.arm == EVENT_ARM:
            if player.level >= 2 and player.clock.size >= 3 and player.hand.size >= 5:
                answer = []
            else:
                answer = [min(range(len(player.hand.cards)), key=lambda i: self.keep_value(player, player.hand.cards[i]))]
        elif kind == "choose" and self.arm == EVENT_ARM and req.get("meta") in ("Discard", "SearchWaitingRoom"):
            options = [self.eng.gs.cards_by_uid[uid] for uid in req["uids"]]
            indices = list(range(len(options)))
            reverse = req["meta"] == "SearchWaitingRoom"
            indices.sort(key=lambda i: self.keep_value(player, options[i]), reverse=reverse)
            answer = indices[:req["amt"]]
        elif kind == "attack_choice" and self.arm in ("conversion", EVENT_ARM):
            if player.level == 3 and player.clock.size >= 6 and player.deck.size <= 1:
                answer = []
            elif opponent.level == 3:
                need = 7 - opponent.clock.size
                lethal = [(packet[0], i) for i, slot in enumerate(req["slots"])
                          if (packet := TacticalDriver.lethal_packet(player, opponent, slot, need)) is not None]
                if lethal:
                    answer = [min(lethal)[1]]
        elif kind == "attack_mode" and self.arm in ("conversion", EVENT_ARM) and opponent.level == 3:
            packet = TacticalDriver.lethal_packet(player, opponent, req["slot"], 7 - opponent.clock.size)
            if packet is not None:
                answer = packet[1]
        if answer is None:
            answer = super().answer(req)
        if kind == "climax_play" and answer:
            climax = self.eng.gs.cards_by_uid[req["uids"][answer[0]]]
            self.metrics["combo_lanes"] += sum(c.pos == Pos.STAND and c.card.combo == climax.card.name
                                                for c in player.center_stage())
        if kind == "main_action" and answer:
            if answer["kind"] == "play_event":
                self.metrics["events"] += 1
                card = player.hand.cards[answer["hand"]]
                if card.id == BUNNIES and sum(c.id == BUNNIES for c in player.memory.cards) >= 2:
                    self.metrics["late_bunnies"] += 1
            elif answer["kind"] == "use_act":
                self.metrics["acts"] += 1
        return answer

    def keep_value(self, player, card):
        if card.id in (BUNNIES, MAGIC_STONE):
            prepared = sum(c.id == BUNNIES for c in player.memory.cards)
            return 4.0 + 0.5 * prepared
        combo_level = self.combo_levels.get(card.card.name, card.card.level)
        if card.card.combo or card.card.name in self.combo_levels:
            return 3.0 if combo_level <= player.level + 1 else 1.8
        return 0.7 + card.power() / 10000

    def main_score(self, player, opponent, climaxes, action):
        kind = action["kind"]
        if kind == "pass":
            return 0.0
        if kind == "use_act":
            source = player.stage[action["slot"]].top
            effect = self.eng.supported_main_act(player, source, action.get("ability"))
            if (effect is None or player.deck.size < 3
                    or not any(line.strip().startswith("Brainstorm ") for line in effect.body)):
                return -1.0
            return 1.3 + (player.hand.size <= 4) - (player.level >= 2 and player.stock.size <= 3)
        card = player.hand.cards[action["hand"]]
        if kind == "play_event":
            return self.event_score(player, opponent, card) if self.arm in ("conversion", EVENT_ARM) else -1.0
        slot = action["slot"]
        current = player.stage[slot].top
        support = any(b.label == "Act" or (b.label == "Cont" and b.arg in ("GiveAll", "Assist"))
                      for b in card.card.blocks)
        event_engine = (self.arm == EVENT_ARM and any(b.label == "Auto" and b.arg == "OnUseEvent"
                                                     for b in card.card.blocks))
        can_combo = card.card.combo in climaxes
        cost = card.cost()
        if slot not in FRONT:
            if event_engine and current is None:
                return 2.5 + 0.75 * sum(c.is_event for c in player.hand.cards)
            return (1.6 + card.power() / 10000 - 0.6 * cost if support and current is None else -1.0)
        facing = opponent.facing(slot)
        attack_value = (0.45 if facing is None else max(-0.4, min(0.4, (card.power() - facing.power()) / 5000)))
        value = 1.7 + card.power() / 7500 + attack_value + (2.7 if can_combo else 0) - 0.65 * cost
        if support and any(not player.stage[s].size for s in ("leftback", "rightback")):
            value -= 1.8
        if current is not None:
            value -= 2.8 + current.power() / 8000
            if current.card.combo in climaxes:
                value -= 3.0
        if self.arm in ("conversion", EVENT_ARM) and player.level >= 2 and cost and not can_combo:
            value -= 1.0
        return value

    def event_score(self, player, opponent, card):
        hand = player.hand.size
        if card.id == BUNNIES:
            copies = sum(c.id == BUNNIES for c in player.memory.cards)
            if copies >= 2:
                return 10.0 if opponent.level == 3 or opponent.level == 2 and opponent.clock.size >= 4 else -1.0
            return 3.1 if hand >= 4 or copies == 1 else 1.1
        if card.id == MAGIC_STONE:
            if self.arm == EVENT_ARM and opponent.deck.size == 1 and opponent.stock.size >= 4:
                ready = sum(c.id == BUNNIES for c in player.memory.cards) == 2
                ready = ready and sum(c.id == BUNNIES for c in player.hand.cards) >= 2
                ready = ready and sum(bool(c.card.combo) and c.level() >= 3 for c in player.center_stage()) >= 2
                if ready:
                    return 11.0
            return 7.0 if opponent.level >= 2 and opponent.stock.size >= 4 and opponent.deck.size >= 2 else -1.0
        if card.id == "BRD/W139-021":
            count = sum(c.id == card.id for c in player.wr.cards)
            recovers = any("RPG" in c.card.traits and c.level() <= count for c in player.wr.cards)
            return 2.1 if recovers and hand <= 6 else -1.0
        lines = [line.strip() for b in card.card.blocks for line in b.body]
        searches = any(line.startswith(("Search", "Peek Deck", "RevealUpTo Deck")) for line in lines)
        return 2.3 - 0.45 * card.cost() if searches and hand <= 5 else -1.0


def sample(definitions, own, other, seed, seat, arm, opponent_checkpoint):
    decks = (own, other) if seat == 0 else (other, own)
    gs = GameState(definitions, decks, seed)
    engine = Engine(gs, None, seed)
    learner = DeckStrategy(engine, frozenset(own), arm)
    if opponent_checkpoint:
        import torch
        opponent = ArenaDriver(engine, load_policy(opponent_checkpoint), torch.Generator().manual_seed(seed),
                               greedy=True, model_decisions=LIVE_DECISIONS)
    else:
        opponent = HeuristicDriver(engine)
    drivers = (learner, opponent) if seat == 0 else (opponent, learner)
    routine = engine.play_game()
    try:
        request = next(routine)
        while True:
            request = routine.send(drivers[request["p"] - 1].answer(request))
    except StopIteration:
        pass
    if conservation(gs) != {0: len(decks[0]), 1: len(decks[1])}:
        raise RuntimeError(f"card conservation failed on seed {seed}, seat {seat + 1}, strategy {arm}")
    return (int(gs.winner == seat), int(gs.winner is None), learner.metrics)


def matchup(definitions, own, other, seed, pairs, arms, checkpoint):
    results = {arm: {"wins": 0, "timeouts": 0, "metrics": Counter(), "pair_deltas": []} for arm in arms}
    for offset in range(pairs):
        pair_wins = Counter()
        for seat in (0, 1):
            for arm in arms:
                won, timeout, metrics = sample(definitions, own, other, seed + offset, seat, arm, checkpoint)
                row = results[arm]
                pair_wins[arm] += won
                row["wins"] += won
                row["timeouts"] += timeout
                row["metrics"].update(metrics)
        for arm in arms:
            results[arm]["pair_deltas"].append((pair_wins[arm] - pair_wins["baseline"]) / 2)
    return results


def run(executor, definitions, decks, seeds, pairs, choices, checkpoint):
    jobs = []
    for i, (own, other, opponent) in enumerate(product(choices, decks, ("heuristic", "arena"))):
        arms = choices[own]
        future = executor.submit(matchup, definitions, decks[own], decks[other], seeds + i * pairs,
                                 pairs, arms, checkpoint if opponent == "arena" else None)
        jobs.append((own, other, opponent, future))
    rows = []
    for own, other, opponent, future in jobs:
        rows.append({"deck": own, "opponent_deck": other, "opponent_policy": opponent,
                     "games_per_arm": pairs * 2, "arms": future.result()})
    return rows


def summarize(rows, decks, choices):
    reports = {}
    for deck in decks:
        selected = [row for row in rows if row["deck"] == deck]
        games = sum(row["games_per_arm"] for row in selected)
        reports[deck] = {}
        for arm in choices[deck]:
            trials = [row["arms"][arm] for row in selected]
            deltas = [delta for trial in trials for delta in trial["pair_deltas"]]
            mean = statistics.mean(deltas)
            radius = 1.96 * statistics.stdev(deltas) / len(deltas) ** 0.5
            metrics = Counter()
            for trial in trials:
                metrics.update(trial["metrics"])
            wins = sum(trial["wins"] for trial in trials)
            reports[deck][arm] = {"wins": wins, "games": games, "timeouts": sum(t["timeouts"] for t in trials),
                                  "delta_pp": round(100 * mean, 3), "metrics": dict(metrics),
                                  "paired_ci95_pp": [round(100 * (mean - radius), 3), round(100 * (mean + radius), 3)]}
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="frozen Arena opponent in the six live categories")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--selection-pairs", type=int, default=12)
    parser.add_argument("--validation-pairs", type=int, default=24)
    parser.add_argument("--learn-deck", choices=DECKS, action="append",
                        help="screen only these pilots, with the full opponent pool")
    parser.add_argument("--include-event-engine", action="store_true", help="include the additional BD2 pilot")
    parser.add_argument("--validate-all", action="store_true", help="evaluate all screen arms on the independent seeds")
    parser.add_argument("--test-strategy", choices=(*ARMS, EVENT_ARM), help="test a fixed strategy against baseline without screening")
    parser.add_argument("--validation-seed", type=int, default=914_209)
    args = parser.parse_args()
    if min(args.selection_pairs, args.validation_pairs) < 2 or args.workers < 1 or args.validation_seed < 0:
        parser.error("need at least two pairs per stage, a positive worker count and a nonnegative seed")
    root = args.game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards"
    db = CardDB(root)
    decks = load_decks(db, args.game_root, DECKS)
    definitions = {cid: db.get(cid) for deck in decks.values() for cid in deck}
    selection_seed, validation_seed = 183_027, args.validation_seed
    focus = args.learn_deck or decks
    selection_arms = {deck: ARMS + (EVENT_ARM,) if deck == "bd2" and args.include_event_engine else ARMS
                      for deck in focus}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        if args.test_strategy:
            selection, picked = {}, {}
            validation_arms = {deck: tuple(dict.fromkeys(("baseline", args.test_strategy))) for deck in focus}
        else:
            selection_end = selection_seed + len(focus) * len(decks) * 2 * args.selection_pairs
            validation_end = validation_seed + len(focus) * len(decks) * 2 * args.validation_pairs
            if selection_seed < validation_end and validation_seed < selection_end:
                parser.error("screening and validation seed ranges must be disjoint")
            selection_rows = run(executor, definitions, decks, selection_seed, args.selection_pairs,
                                 selection_arms, args.checkpoint)
            selection = summarize(selection_rows, focus, selection_arms)
            picked = {deck: max(selection_arms[deck], key=lambda arm: selection[deck][arm]["wins"]) for deck in focus}
            validation_arms = (selection_arms if args.validate_all else
                               {deck: tuple(dict.fromkeys(("baseline", arm))) for deck, arm in picked.items()})
        validation_rows = run(executor, definitions, decks, validation_seed, args.validation_pairs,
                              validation_arms, args.checkpoint)
    validation = summarize(validation_rows, focus, validation_arms)
    report = {"engine_signature": engine_fingerprint(), "arena_opponent": str(args.checkpoint),
              "selection_seed": None if args.test_strategy else selection_seed, "validation_seed": validation_seed,
              "fixed_strategy": args.test_strategy,
              "picked_on_selection": picked, "selection": selection, "validation": validation,
              "validation_matchups": validation_rows}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selection": selection, "picked": picked, "validation": validation}, ensure_ascii=False))


if __name__ == "__main__":
    main()
