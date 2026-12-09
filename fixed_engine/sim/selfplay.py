"""Random-policy self-play smoke test for the mechanics-only engine."""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import cards as cards_db
from state import GameState
from rules import Engine

DB_ROOT = Path("Weiss Schwarz_Data/StreamingAssets/Cards")
DECKS = Path("train_client/Weiss Schwarz_Data/StreamingAssets/DefaultDecks")


def load_deck(name: str, game_root: Path | None = None):
    if game_root is None:
        path = DECKS / f"{name}.txt"
    else:
        path = game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "DefaultDecks" / f"{name}.txt"
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


class RandomDecider:
    def __init__(self, rng):
        self.rng = rng

    def answer(self, req):
        t = req["t"]
        if t == "mulligan":
            return [i for i in range(len(req["cards"])) if self.rng.random() < 0.2]
        if t == "level":
            return [self.rng.randrange(len(req["cards"]))]
        if t == "clock":
            return [] if self.rng.random() < 0.2 else [self.rng.randrange(len(req["cards"]))]
        if t == "main_action":
            acts = req["acts"]
            return acts[self.rng.randrange(len(acts))]
        if t == "climax_play":
            return [] if self.rng.random() < 0.3 else [self.rng.randrange(len(req["cards"]))]
        if t == "attack_choice":
            return [] if self.rng.random() < 0.1 else [self.rng.randrange(len(req["slots"]))]
        if t == "attack_mode":
            return "side" if self.rng.random() < 0.5 else "frontal"
        if t == "yesno":
            return self.rng.random() < 0.5
        if t == "choose":
            n = req.get("amt", 1)
            idx = list(range(len(req.get("ids", []))))
            self.rng.shuffle(idx)
            return idx[:n]
        if t == "end_discard":
            return [self.rng.randrange(len(req["cards"]))]
        return []


def conservation(gs):
    """Total cards per owner must stay 50."""
    tot = {0: 0, 1: 0}
    for p in gs.players:
        for name, z in p.zones.items():
            if name in ("trigger", "damage", "resolve"):
                continue
            tot[p.idx] += z.size
        tot[p.idx] += sum(z.size for z in p.stage.values())
        for host in p.all_stage_cards():
            if host.markers is not None:
                for marker in host.markers.cards:
                    tot[marker.owner] += 1
    for z in (gs.trigger_zone, gs.damage_zone, gs.effect_zone):
        for c in z.cards:
            tot[c.owner] += 1
    return tot


def run_game(db, deck_a, deck_b, seed, trace=None):
    rng = random.Random(seed)
    gs = GameState(db, [deck_a, deck_b], seed=seed)
    gs.turn = rng.randint(0, 1)
    eng = Engine(gs, None, seed)
    dec = RandomDecider(rng)
    gen = eng.play_game()
    steps = 0
    try:
        req = next(gen)
        while True:
            ans = dec.answer(req)
            if trace is not None:
                trace(eng, req, ans)
            steps += 1
            req = gen.send(ans)
    except StopIteration as e:
        winner = e.value
    return {"winner": winner, "turns": gs.turn_no, "steps": steps,
            "cons": conservation(gs)}


def main():
    db = cards_db.CardDB(DB_ROOT)
    deck_a = load_deck("AI_Emilia Book")
    deck_b = load_deck("AI_ShionAqua")
    print(f"decks: a={len(deck_a)} b={len(deck_b)}")
    wins = 0
    games = 200
    t0 = time.time()
    bad = 0
    for i in range(games):
        r = run_game(db, list(deck_a), list(deck_b), seed=i)
        wins += 1 if r["winner"] == 0 else 0
        if r["cons"] != {0: 50, 1: 50}:
            bad += 1
            print(f"game {i}: CONSERVATION {r['cons']}")
        if i < 5:
            print(f"game {i}: winner={r['winner']} turns={r['turns']} steps={r['steps']}")
    dt = time.time() - t0
    print(f"done: {games} games in {dt:.2f}s ({games/dt:.0f}/s), p1 wins {wins}, bad={bad}")


if __name__ == "__main__":
    main()
