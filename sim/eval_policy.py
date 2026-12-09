"""Fast offline evaluation: BC policy vs heuristic inside the Python engine."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM.parent / "python"))

import cards  # noqa: E402
from rules import Engine  # noqa: E402
from state import GameState  # noqa: E402
import selfplay  # noqa: E402
import players  # noqa: E402

ROOT = SIM.parents[1]
DB = cards.CardDB(ROOT / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")


def play(deck_a, deck_b, seed, drv_a, drv_b):
    gs = GameState(DB, [deck_a, deck_b], seed=seed)
    eng = Engine(gs, None)
    da = drv_a(eng)
    db = drv_b(eng)
    gen = eng.play_game()
    req = next(gen)
    while True:
        driver = da if req.get("p") == 1 else db
        try:
            ans = driver.answer(req)
            req = gen.send(ans)
        except StopIteration:
            break
        except Exception as e:
            print("[eval] error:", type(e).__name__, e, flush=True)
            raise
    return gs


def run(n, deck_a, deck_b, drv_a, drv_b, tag):
    t = time.time()
    w = [0, 0]
    turns = 0
    for i in range(n):
        gs = play(deck_a, deck_b, 1000 + i, drv_a, drv_b)
        w[gs.winner] += 1
        turns += gs.turn_no
    dt = time.time() - t
    print(f"{tag}: {n} games in {dt:.1f}s ({n/dt:.1f}/s) p1={w[0]} p2={w[1]} "
          f"p1_rate={w[0]/n:.3f} avg_turns={turns/n:.1f}", flush=True)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="../models/bcv10.pt")
    ap.add_argument("--gate", type=float, default=0.6)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--decks", nargs=2, default=["AI_Emilia Book", "AI_Emilia Book"])
    args = ap.parse_args()

    a = selfplay.load_deck(args.decks[0])
    b = selfplay.load_deck(args.decks[1])

    import policy
    policy.load(str(SIM.parent / "models" / Path(args.model).name))

    run(args.games, a, b, players.HeuristicDriver, players.HeuristicDriver, "heur vs heur")
    run(args.games, a, b,
        lambda e: players.PolicyDriver(e, gate=args.gate), players.HeuristicDriver,
        "policy(p1) vs heur")
    run(args.games, a, b, players.HeuristicDriver,
        lambda e: players.PolicyDriver(e, gate=args.gate), "heur vs policy(p2)")


if __name__ == "__main__":
    main()
