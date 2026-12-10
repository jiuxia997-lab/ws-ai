"""Compare real legal actions in fixed five-deck positions under shared hidden-card samples."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from math import comb
from pathlib import Path
import random
import statistics

from arena import Action, LIVE_DECISIONS, ArenaDriver, engine_fingerprint, enumerate_actions, load_decks, observe
from cards import CardDB
from compare_bd2_finish import position as bd2_position
from encode import card_json
from eval_expert import load_policy
from learn_decks import BUNNIES, DECKS, MAGIC_STONE, DeckStrategy
from players import HeuristicDriver
from rules import Engine
from selfplay import conservation
from state import GameState, Pos, STAGE_ORDER


EMILIA = DECKS[0]
NATSUKA = "STS/W140-004"
MARKER = "STS/W140-078"
HIMMEL = "SFN/S108-003"
STANDBY_TARGETS = ("OSK/S107-044", "OSK/S133-037")


@dataclass(frozen=True)
class Case:
    name: str
    deck: str
    phase: str
    family: str
    variant: str
    source: str
    candidates: tuple[str, str]


CASES = (
    Case("emt_book_open_lane", EMILIA, "Main", "book", "open", "RZ/S55-E059", ("hold", "fill_backstage")),
    Case("emt_book_facing", EMILIA, "Main", "book", "facing", "RZ/S55-E059", ("hold", "fill_backstage")),
    Case("bd2_finish_one", "bd2", "Main", "events", "1", BUNNIES, ("bunnies_first", "stone_first")),
    Case("bd2_finish_five", "bd2", "Main", "events", "5", BUNNIES, ("bunnies_first", "stone_first")),
    Case("xingta_marker_known_bar", "xingta", "Main", "marker", "known_bar", MARKER, ("support", "natsuka")),
    Case("xingta_marker_unknown_trigger", "xingta", "Main", "marker", "unknown", MARKER, ("support", "natsuka")),
    Case("tuizi_standby_front_pressure", "tuizi", "Attack", "standby", "facing", "OSK/S133-059", ("ai", "ruby")),
    Case("tuizi_standby_open_lane", "tuizi", "Attack", "standby", "open", "OSK/S133-059", ("ai", "ruby")),
    Case("airen_choice_short_stock", "airen", "Attack", "choice", "short_stock", "SFN/S108-022r", ("hand", "stock")),
    Case("airen_choice_missing_himmel", "airen", "Attack", "choice", "missing_himmel", "SFN/S108-022r", ("hand", "stock")),
    Case("tuizi_standby_slot_clear_stage", "tuizi", "Attack", "standby_slot", "clear", STANDBY_TARGETS[0], ("back", "front")),
    Case("tuizi_standby_slot_threatened", "tuizi", "Attack", "standby_slot", "threat", STANDBY_TARGETS[0], ("back", "front")),
)


class Layout:
    """Reserve visible cards from the real deck and shuffle the remaining cards into hidden zones."""

    def __init__(self, db, gs, seat, deck):
        self.db = db
        self.gs = gs
        self.player = gs.players[seat]
        self.pool = [db.get(card_id) for card_id in deck]
        self.top = None

    def place(self, zone, definition, *, face_up=True):
        self.pool.remove(definition)
        instance = self.gs.spawn(definition, self.player.idx)
        self.gs.move(instance, zone, face_up=face_up)
        return instance

    def fixed(self, zone, *ids, face_up=True):
        for card_id in ids:
            self.place(zone, self.db.get(card_id), face_up=face_up)

    def stage(self, slot, card_id, pos=Pos.STAND):
        instance = self.place(self.player.stage[slot], self.db.get(card_id))
        instance.pos = pos

    def visible(self, level, clock, color, waiting=12):
        player = self.player
        player.level = level
        for i in range(level):
            definition = next(c for c in self.pool if not c.is_climax and (i or c.color == color))
            self.place(player.level_zone, definition)
        for _ in range(clock):
            self.place(player.clock, next(c for c in self.pool if not c.is_climax))
        cx_count = sum(card.is_climax for card in player.wr.cards)
        for _ in range(max(0, 3 - cx_count)):
            self.place(player.wr, next(c for c in self.pool if c.is_climax))
        while player.wr.size < waiting:
            self.place(player.wr, next(c for c in self.pool if not c.is_climax))

    def reserve_top(self, card_id):
        self.top = self.db.get(card_id)
        self.pool.remove(self.top)

    def hidden(self, rng, stock, hand=0):
        player = self.player
        rng.shuffle(self.pool)
        for zone, n in ((player.stock, stock), (player.hand, hand)):
            for _ in range(n):
                self.place(zone, self.pool[-1], face_up=False)
        while self.pool:
            self.place(player.deck, self.pool[-1], face_up=False)
        if self.top is not None:
            self.pool.append(self.top)
            self.place(player.deck, self.top, face_up=False)


def position(db, decks, case, seed):
    if case.family == "events":
        return bd2_position(db, decks, seed, int(case.variant))
    gs = GameState(db, [[], []], seed)
    gs.turn_no, gs.phase = 11, case.phase
    own, opp = Layout(db, gs, 0, decks[case.deck]), Layout(db, gs, 1, decks[EMILIA])
    p = own.player
    if case.family == "book":
        own.fixed(p.hand, "RZ/S55-E061", "RZ/S55-E096", "RZ/SE35-E08f", face_up=False)
        own.stage("left", "RZ/S55-E059")
        own.stage("mid", "RZ/S46-E059")
        own.stage("right", "RZ/S55-E067")
        own.stage("leftback", "RZ/S55-E065")
        own.visible(3, 1, "B")
        stock = 3
    elif case.family == "marker":
        own.fixed(p.memory, MARKER)
        own.fixed(p.hand, "STS/W140-008", NATSUKA, "STS/W140-032", "STS/W140-025", face_up=False)
        own.stage("left", "STS/W140-002", Pos.REST)
        own.stage("right", "STS/W140-024", Pos.REST)
        if case.variant == "known_bar":
            own.reserve_top("STS/W140-031")
        own.visible(3, 2, "G")
        stock = 2
    elif case.family in ("standby", "standby_slot"):
        own.fixed(p.hand, "OSK/S133-043", "OSK/S133-059", "OSK/S133-061", face_up=False)
        own.fixed(p.wr, *STANDBY_TARGETS)
        own.stage("mid", "OSK/S133-061")
        own.stage("right", "OSK/S133-043", Pos.REST)
        own.reserve_top("OSK/S133-059")
        own.visible(2, 4, "R")
        stock = 3
    elif case.family == "choice":
        scarce = case.variant == "short_stock"
        own.fixed(p.hand, "SFN/S108-022r", "SFN/S108-021", face_up=False)
        if scarce:
            own.fixed(p.hand, HIMMEL, face_up=False)
        own.fixed(p.wr, HIMMEL)
        own.stage("left", "SFN/S108-017", Pos.REST)
        own.stage("mid", "SFN/S108-T04")
        own.stage("right", "SFN/S108-T13r", Pos.REST)
        own.reserve_top(case.source)
        own.visible(3, 1, "Y")
        stock = 0 if scarce else 5
    else:
        raise ValueError(f"unknown position family {case.family}")

    if case.variant != "clear":
        opposite_card = {"facing": "RZ/S46-E059", "threat": "RZ/S46-E061"}.get(case.variant, "RZ/S55-E062")
        opp.stage("right", opposite_card, Pos.REST)
    if case.family in ("book", "marker"):
        opp.stage("mid", "RZ/S55-E067", Pos.REST)
        if case.variant == "facing":
            opp.stage("left", "RZ/S46-E075", Pos.REST)
    opponent_clock = 4 if case.family == "standby_slot" else (1 if case.family == "book" else 3)
    opp.visible(3, opponent_clock, "B")
    rng = random.Random(seed)
    own.hidden(rng, stock)
    opp.hidden(rng, 5, 5)
    return gs


def pick_main(eng, req, card_id, slot=None):
    for act in req["acts"]:
        if (act["kind"] in ("play_event", "play_char") and act.get("slot") == slot
                and eng.gs.players[req["p"] - 1].hand.cards[act["hand"]].id == card_id):
            return act
    raise ValueError(f"card {card_id} unavailable in slot {slot}")


def encode_card(card):
    return {"id": card.id, "level": card.level(), "cost": card.cost(), "power": card.power(),
            "soul": card.soul(), "position": card.pos, "markers": card.marker_count}


def public_cards(player):
    return {"level": player.level, "deck_size": player.deck.size, "stock_size": player.stock.size,
            "hand_size": player.hand.size, "level_cards": [c.id for c in player.level_zone.cards],
            "clock": [c.id for c in player.clock.cards], "waiting": [c.id for c in player.wr.cards],
            "memory_size": player.memory.size, "memory": [c.id for c in player.memory.cards if c.face_up],
            "climax": [c.id for c in player.climax.cards],
            "stage": {slot: encode_card(player.stage[slot].top) if player.stage[slot].size else None
                      for slot in STAGE_ORDER}}


class PositionPilot:
    def __init__(self, engine, case, branch, deck):
        self.engine = engine
        self.case = case
        self.branch = branch
        self.follow = DeckStrategy(engine, set(deck), "event_engine" if case.deck == "bd2" else "combo")
        self.observation = None
        self.candidate_indices = None

    def record(self, req, choices):
        if self.observation is not None:
            raise RuntimeError(f"repeated root decision in {self.case.name}")
        engine = self.engine
        legal = enumerate_actions(engine, req)
        arena_encoded = legal is not None
        if req["t"] == "slot_place":
            placed = engine.gs.cards_by_uid[req["uid"]]
            legal = [Action(slot, dict(card_json(placed, i), slot=slot), slot)
                     for i, slot in enumerate(req["slots"])]
        indices = [next(i for i, action in enumerate(legal) if action.answer == choice) for choice in choices]
        state, features = observe(engine, req, legal)
        player, opponent = engine.gs.players
        top = "STS/W140-031" if self.case.variant == "known_bar" else None
        self.observation = {"decision": req["t"], "source": self.case.source, "prompt": req.get("meta", ""),
                            "arena_encoded": arena_encoded,
                            "own_hand": [encode_card(card) for card in player.hand.cards],
                            "own": public_cards(player), "opponent": public_cards(opponent),
                            "known_deck_top": top, "state_vector": state.tolist(),
                            "legal_actions": [{"card": action.card, "slot": action.slot, "skip": action.skip,
                                               "answer": action.answer} for action in legal],
                            "action_vectors": features.tolist()}
        self.candidate_indices = indices
        return choices[self.branch]

    def answer(self, req):
        eng, case = self.engine, self.case
        p = eng.gs.players[0]
        kind = req["t"]
        pending = self.observation is None
        if case.family == "book" and kind == "main_action":
            stop = {"kind": "pass"}
            if pending:
                return self.record(req, (stop, pick_main(eng, req, "RZ/S55-E061", "rightback")))
            return stop
        if case.family == "events":
            if kind == "main_action":
                if pending:
                    return self.record(req, (pick_main(eng, req, BUNNIES), pick_main(eng, req, MAGIC_STONE)))
                for cid in (BUNNIES, MAGIC_STONE):
                    if any(c.id == cid for c in p.hand.cards):
                        return pick_main(eng, req, cid)
                return {"kind": "pass"}
            if kind == "number":
                opponent = eng.gs.players[1]
                damage = 7 - opponent.clock.size if opponent.level == 3 else 3
                return min(req["maximum"], max(req["minimum"], damage))
        if case.family == "marker":
            if kind == "main_action":
                for cid, slot in (("STS/W140-008", "rightback"), (NATSUKA, "mid")):
                    if not p.stage[slot].size:
                        return pick_main(eng, req, cid, slot)
                return {"kind": "pass"}
            if kind == "yesno" and "标识物表侧" in req.get("meta", ""):
                return self.record(req, (True, False)) if pending else True
            if kind == "yesno" and "灵魂值-1" in req.get("meta", ""):
                return False
        if case.family == "standby" and pending and kind == "choose":
            if all(cid in req["ids"] for cid in STANDBY_TARGETS):
                return self.record(req, tuple([req["ids"].index(cid)] for cid in STANDBY_TARGETS))
        if case.family == "standby_slot" and pending:
            if kind == "choose" and case.source in req["ids"]:
                return [req["ids"].index(case.source)]
            if kind == "slot_place" and req["card"] == case.source:
                return self.record(req, ("leftback", "left"))
        if case.family == "choice" and pending:
            if kind == "choose" and HIMMEL in req["ids"]:
                return [req["ids"].index(HIMMEL)]
            if kind == "yesno" and req.get("meta", "").startswith("Choice: stock"):
                return self.record(req, (False, True))
        if kind == "climax_play" and case.family in ("book", "marker", "events"):
            return [0]
        if kind == "slot_place" and case.family == "standby" and req.get("card") in STANDBY_TARGETS:
            return "left"
        return self.follow.answer(req)


def rollout(db, decks, case, branch, seed, opponent_checkpoint=None):
    gs = position(db, decks, case, seed)
    own, opponent = gs.players
    engine = Engine(gs, None, seed)
    pilot = PositionPilot(engine, case, branch, decks[case.deck])
    if opponent_checkpoint is None:
        other = HeuristicDriver(engine)
    else:
        import torch
        other = ArenaDriver(engine, load_policy(opponent_checkpoint), torch.Generator().manual_seed(seed),
                            greedy=True, model_decisions=LIVE_DECISIONS)
    start_turn = gs.turn_no

    def drive(routine):
        req = next(routine, None)
        while req is not None:
            if req["p"] == 1:
                answer = pilot.answer(req) if gs.turn_no == start_turn else pilot.follow.answer(req)
            else:
                answer = other.answer(req)
            try:
                req = routine.send(answer)
            except StopIteration:
                break

    drive(engine.play_turn_from(own, case.phase))
    if pilot.observation is None:
        raise RuntimeError(f"root decision was never reached for {case.name} seed {seed}")
    after = {"win_this_turn": int(gs.winner == 0), "opponent_clock": 7 * opponent.level + opponent.clock.size,
             "own_stock": own.stock.size, "own_hand": own.hand.size,
             "front_positions": sum(own.stage[slot].size > 0 for slot in ("left", "mid", "right"))}
    drive(engine.play_remaining(1))
    if conservation(gs) != {0: 50, 1: 50}:
        raise RuntimeError(f"card conservation failed for {case.name} seed {seed}")
    after.update(win=int(gs.winner == 0), timeout=int(gs.winner is None))
    return after, pilot.observation, pilot.candidate_indices


def interval(deltas):
    mean = statistics.mean(deltas)
    radius = 1.96 * statistics.stdev(deltas) / len(deltas) ** 0.5
    return [round(100 * (mean - radius), 3), round(100 * (mean + radius), 3)]


def sign_test(deltas):
    wins = sum(delta > 0 for delta in deltas)
    losses = sum(delta < 0 for delta in deltas)
    flips = wins + losses
    tail = sum(comb(flips, i) for i in range(min(wins, losses) + 1))
    return {"toward_second": wins, "toward_first": losses, "exact_p": min(1.0, 2 * tail / (1 << flips))}


def study_policy(db, decks, case, seed, worlds, checkpoint):
    shared_observation = None
    splits = {}
    for split, split_seed in (("selection", seed), ("validation", seed + 10_000_000)):
        results = [[], []]
        for offset in range(worlds):
            for branch in (0, 1):
                after, observation, indices = rollout(db, decks, case, branch, split_seed + offset, checkpoint)
                if shared_observation is None:
                    shared_observation = (observation, indices)
                elif shared_observation != (observation, indices):
                    raise RuntimeError(f"the observable root changed across worlds for {case.name}")
                results[branch].append(after)
        deltas = [b["win"] - a["win"] for a, b in zip(*results, strict=True)]
        totals = [Counter() for _ in range(2)]
        for branch, values in enumerate(results):
            for row in values:
                totals[branch].update(row)
        splits[split] = {"seed": split_seed, "worlds": worlds, "paired_delta_pp": round(100 * statistics.mean(deltas), 3),
                         "paired_ci95_pp": interval(deltas), "paired_sign_test": sign_test(deltas),
                         "branches": {name: dict(totals[i]) for i, name in enumerate(case.candidates)}}
    selection, validation = splits["selection"], splits["validation"]
    selection_delta = selection["paired_delta_pp"]
    low, high = validation["paired_ci95_pp"]
    preferred = None
    if (validation["paired_sign_test"]["exact_p"] < 0.05
            and not any(row["timeout"] for split in splits.values() for row in split["branches"].values())):
        if selection_delta > 0 and low > 0:
            preferred = 1
        elif selection_delta < 0 and high < 0:
            preferred = 0
    return splits, shared_observation, preferred


def study(db, decks, case, seed, worlds, checkpoint):
    heuristic, root, first_preference = study_policy(db, decks, case, seed, worlds, None)
    probes = {"heuristic": heuristic}
    preferred = first_preference
    if checkpoint is not None:
        arena, alternate_root, alternate_preference = study_policy(db, decks, case, seed + 20_000_000,
                                                                    worlds, checkpoint)
        if root != alternate_root:
            raise RuntimeError(f"opponent policy changed the observable root for {case.name}")
        probes["arena_six"] = arena
        if first_preference != alternate_preference:
            preferred = None
    report = {"name": case.name, "deck": case.deck, "source": case.source, "candidates": case.candidates,
              "probes": probes, "preferred": case.candidates[preferred] if preferred is not None else None}
    example = {"position": case.name, "deck": case.deck, "engine_signature": engine_fingerprint(),
               "observation": root[0], "candidate_indices": root[1], "candidate_names": case.candidates,
               "preferred_index": preferred,
               "preferred_legal_action_index": root[1][preferred] if preferred is not None else None,
               "worlds_per_split": worlds,
               "validation": {name: probe["validation"] for name, probe in probes.items()}}
    return report, example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=256)
    parser.add_argument("--seed", type=int, default=752_618)
    parser.add_argument("--case", action="append", choices=[case.name for case in CASES])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--opponent-checkpoint", type=Path)
    args = parser.parse_args()
    if args.worlds < 2 or args.seed < 0 or args.worlds * len(CASES) >= 10_000_000 or args.workers < 1:
        parser.error("use disjoint seed ranges and at least two worlds")
    db = CardDB(args.game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = load_decks(db, args.game_root, DECKS)
    definitions = {card_id: db.get(card_id) for deck in decks.values() for card_id in deck}
    reports, examples = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        work = [pool.submit(study, definitions, decks, case, args.seed + i * args.worlds,
                            args.worlds, args.opponent_checkpoint)
                for i, case in enumerate(CASES) if not args.case or case.name in args.case]
        for future in work:
            report, example = future.result()
            reports.append(report)
            examples.append(example)
            deltas = {name: probe["validation"]["paired_delta_pp"] for name, probe in report["probes"].items()}
            print(f"{report['name']} {deltas}, preferred={report['preferred']}", flush=True)
    result = {"engine_signature": engine_fingerprint(), "scope": "fixed public positions and full game continuation",
              "outcome": "full-game win across matched hidden worlds", "cases": reports,
              "arena_opponent": str(args.opponent_checkpoint) if args.opponent_checkpoint is not None else None}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.examples.write_text("".join(json.dumps(example, ensure_ascii=False) + "\n" for example in examples),
                             encoding="utf-8")


if __name__ == "__main__":
    main()
