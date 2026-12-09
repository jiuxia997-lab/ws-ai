"""A/B: 是否在「刷新必死」时停手不攻击（修正版引擎，CH-0.7 卡池）。

对照：启发式 vs 启发式；实验：启发式 + 护栏（Lv3 & clock>=6 & 卡组<=1 时结束攻击阶段）。
同一批种子、换座，统计护栏玩家胜率与触发次数。
"""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

SIM = Path(__file__).resolve().parents[1] / "sim"
sys.path.insert(0, str(SIM))

import cards as cards_db
import players
from state import GameState
from rules import Engine

GAME_ROOT = Path(r"D:\wsgcwj\WS-CN-CARDDATA-master")


def load_deck(path: Path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


class GuardHeuristic(players.HeuristicDriver):
    name = "heuristic+guard"

    def __init__(self, eng, deck_limit=1):
        super().__init__(eng)
        self.fires = 0
        self.deck_limit = deck_limit

    def answer(self, raw):
        if raw.get("t") == "attack_choice":
            p = self.eng.gs.players[int(raw["p"]) - 1]
            if p.level >= 3 and p.clock.size >= 6 and p.deck.size <= self.deck_limit:
                self.fires += 1
                return []          # 结束攻击阶段：不再攻击，避免刷新罚血
        return super().answer(raw)


def run_game(db, deck_a, deck_b, seed, guard_side):
    gs = GameState(db, [list(deck_a), list(deck_b)], seed=seed)
    gs.turn = seed % 2
    eng = Engine(gs, None, seed)
    d1 = GuardHeuristic(eng) if guard_side == 1 else players.HeuristicDriver(eng)
    d2 = GuardHeuristic(eng) if guard_side == 2 else players.HeuristicDriver(eng)
    drivers = {1: d1, 2: d2}
    gen = eng.play_game()
    req = next(gen)
    while True:
        req = gen.send(drivers[int(req["p"])].answer(req))
    # unreachable
    return None


def play(db, deck_a, deck_b, seed, guard_side, deck_limit=1):
    gs = GameState(db, [list(deck_a), list(deck_b)], seed=seed)
    gs.turn = seed % 2
    eng = Engine(gs, None, seed)
    d1 = GuardHeuristic(eng, deck_limit) if guard_side == 0 else players.HeuristicDriver(eng)
    d2 = GuardHeuristic(eng, deck_limit) if guard_side == 1 else players.HeuristicDriver(eng)
    drivers = {1: d1, 2: d2}
    gen = eng.play_game()
    winner = None
    try:
        req = next(gen)
        while True:
            req = gen.send(drivers[int(req["p"])].answer(req))
    except StopIteration as e:
        winner = e.value
    fires = (d1.fires if guard_side == 0 else d2.fires) if guard_side is not None else 0
    return winner, fires, gs.turn_no


def main():
    pairs = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    deck_limit = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    db = cards_db.CardDB(GAME_ROOT / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks_dir = SIM.parents[1] / "decks" / "ch07"
    deck = load_deck(decks_dir / "bd2.txt")
    wins = losses = draws = 0
    fire_games = fire_wins = 0
    fired_cases = []
    turns = []
    t0 = time.time()
    for i in range(pairs):
        for seat in (0, 1):
            w, fires, tn = play(db, deck, deck, seed=4000 + i, guard_side=seat, deck_limit=deck_limit)
            turns.append(tn)
            if fires:
                fire_games += 1
            if w is None:
                draws += 1
            elif w == seat:
                wins += 1
                if fires:
                    fire_wins += 1
            else:
                losses += 1
            if fires:
                fired_cases.append((4000 + i, seat))
        if (i + 1) % 50 == 0:
            dt = time.time() - t0
            print(f"{i+1} pairs done, {dt:.0f}s, guard wins {wins} losses {losses}", flush=True)
    # 反事实：护栏触发的同一批局面，若不放护栏会怎样
    cf_wins = 0
    for seed, seat in fired_cases:
        w2, _, _ = play(db, deck, deck, seed=seed, guard_side=None, deck_limit=0)
        if w2 == seat:
            cf_wins += 1

    n = wins + losses + draws
    p = wins / n if n else 0
    se = (p * (1 - p) / n) ** 0.5 if n else 0
    print(f"\nguard deck_limit={deck_limit}")
    print(f"games={n} guard_wins={wins} baseline_wins={losses} draws={draws}")
    print(f"guard winrate={100*p:.1f}% +/- {100*1.96*se:.1f}pp")
    print(f"guard fired in {fire_games} games; wins in those games={fire_wins}")
    print(f"counterfactual (no guard, same seeds) wins in those games={cf_wins}")
    print(f"mean turns={statistics.mean(turns):.1f}")
    print(f"elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
