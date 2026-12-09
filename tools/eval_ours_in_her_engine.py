"""Evaluate our BC / RL checkpoints inside the *fixed* engine from the other AI's package.

Usage:
  python -X utf8 .tools/eval_ours_in_her_engine.py --model trainer/models/rl_ctx1.bc.pt --games 64

The fixed engine lives at D:\\wsgcwj\\WS-CN-CARDDATA-master\\EmiliaSelfPlay (CH-0.7 card pool).
Our policy/features come from this workspace and speak the same bridge JSON via encode.build.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HER_SIM = Path(r"D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay\trainer\sim")
HER_PY = Path(r"D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay\trainer\python")
OUR_PY = Path(__file__).resolve().parent.parent / "trainer" / "python"
CARD_ROOT = Path(r"D:\wsgcwj\WS-CN-CARDDATA-master\Weiss Schwarz_Data\StreamingAssets\Cards")
DECK = Path(r"D:\Weiss Schwarz CH-0.6\train_client\Weiss Schwarz_Data\StreamingAssets\DefaultDecks\AI_Emilia Book.txt")

sys.path.insert(0, str(OUR_PY))
sys.path.insert(0, str(HER_PY))
sys.path.insert(0, str(HER_SIM))

import cards  # noqa: E402
import encode  # noqa: E402
import players  # noqa: E402
import policy  # noqa: E402
from rules import Engine  # noqa: E402
from state import GameState  # noqa: E402


class OurDriver:
    def __init__(self, eng, model, player, fallback):
        self.eng = eng
        self.model = model
        self.player = player
        self.fallback = fallback
        self.calls = 0
        self.model_used = 0
        self.fallbacks = 0
        self.types = {}

    def answer(self, req):
        self.calls += 1
        t = req.get("t")
        self.types[t] = self.types.get(t, 0) + 1
        ans = []
        if self.model is not None:
            try:
                j = encode.build(self.eng, req)
                ans = policy.choose_action(j, model_player=self.player, gate=0.0)
            except Exception as exc:  # noqa: BLE001
                print("[driver] fallback:", exc, flush=True)
                ans = []
        if ans:
            self.model_used += 1
        else:
            self.fallbacks += 1
            ans = self.fallback.answer(req)
        return ans


def run(db, deck, games, model, main_acts, seed0):
    wins = 0
    started = time.time()
    total = {"calls": 0, "model_used": 0, "fallbacks": 0, "types": {}}
    for g in range(games):
        seed = seed0 + g
        seat = 1 if g % 2 == 0 else 2
        gs = GameState(db, [deck, deck], seed=seed)
        eng = Engine(gs, None, seed=seed, main_acts=main_acts)
        learner = OurDriver(eng, model, seat, players.HeuristicDriver(eng))
        other = players.HeuristicDriver(eng)
        drivers = {seat: learner, 3 - seat: other}
        game = eng.play_game()
        try:
            req = next(game)
            while True:
                req = game.send(drivers[req["p"]].answer(req))
        except StopIteration:
            pass
        won = gs.winner == seat - 1
        wins += int(won)
        total["calls"] += learner.calls
        total["model_used"] += learner.model_used
        total["fallbacks"] += learner.fallbacks
        for k, v in learner.types.items():
            total["types"][k] = total["types"].get(k, 0) + v
        if (g + 1) % 8 == 0:
            rate = wins / (g + 1)
            print(f"  {g+1:4d} games  wins={wins}  rate={rate:.1%}  ({time.time()-started:.0f}s)", flush=True)
    print("driver stats:", total, flush=True)
    return wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--seed", type=int, default=800001)
    ap.add_argument("--deck", default=str(DECK))
    ap.add_argument("--no-main-acts", action="store_true")
    ap.add_argument("--no-model", action="store_true")
    args = ap.parse_args()

    db = cards.CardDB(CARD_ROOT)
    deck = db.load_deck(Path(args.deck))
    missing = sorted({cid for cid in deck if not db.get(cid).name})
    climaxes = [db.get(cid) for cid in deck if db.get(cid).is_climax]
    print(f"deck: {len(deck)} cards, climaxes={len(climaxes)}, missing IDs={missing}", flush=True)
    if len(deck) != 50 or missing or len(climaxes) > 8:
        raise SystemExit("deck is not compatible with the CH-0.7 card pool")

    model = None if args.no_model else policy.load(Path(args.model))
    print(f"model: {args.model}", flush=True)
    wins = run(db, deck, args.games, model, not args.no_main_acts, args.seed)
    rate = wins / args.games
    print(f"RESULT model={Path(args.model).name} games={args.games} wins={wins} rate={rate:.3f}")


if __name__ == "__main__":
    main()
