"""Self-play policy-gradient training on the Python engine.

Example:
    python -X utf8 trainer/sim/rl_train.py --games 2000 --init ../models/bcv10.pt

The two players share one network (self-play); macro decisions are heuristic.
After every batch we log the mean reward and periodically evaluate greedily
against the heuristic baseline.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM.parent / "python"))

import torch  # noqa: E402

import cards  # noqa: E402
import encode  # noqa: E402
import players  # noqa: E402
import rl  # noqa: E402
import selfplay  # noqa: E402
from rules import Engine  # noqa: E402
from state import GameState  # noqa: E402

ROOT = SIM.parents[1]
DB = cards.CardDB(ROOT / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")


def play(pol, deck, seed, heur_cls, temp):
    gs = GameState(DB, [deck, list(deck)], seed=seed)
    eng = Engine(gs, None)
    d = {1: rl.RLDriver(eng, pol, 1, heur_cls, game_id=seed),
         2: rl.RLDriver(eng, pol, 2, heur_cls, game_id=seed)}
    gen = eng.play_game()
    req = next(gen)
    while True:
        try:
            req_ans = d[req.get("p")].answer(req)
            req = gen.send(req_ans)
        except StopIteration:
            break
    return gs


def evaluate(net, sd, cd, deck, games, seed0=90000):
    pol = rl.CardPolicy(net, sd, cd, temp=0.02)  # near-greedy sampling
    w = [0, 0]
    for i in range(games):
        gs = GameState(DB, [deck, list(deck)], seed=seed0 + i)
        eng = Engine(gs, None)
        d = {1: rl.RLDriver(eng, pol, 1, players.HeuristicDriver, game_id=i)}
        gen = eng.play_game()
        req = next(gen)
        while True:
            try:
                driver = d.get(req.get("p"), players.HeuristicDriver(eng))
                req = gen.send(driver.answer(req))
            except StopIteration:
                break
        w[gs.winner] += 1
    return w[0] / games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="AI_Emilia Book")
    ap.add_argument("--init", default=None)
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-games", type=int, default=100)
    ap.add_argument("--out", default="../models/rl_engine.pt")
    args = ap.parse_args()

    deck = selfplay.load_deck(args.deck)
    if args.init:
        net, sd, cd = rl.load_net(str(SIM.parent / "models" / Path(args.init).name))
    else:
        net, sd, cd = rl.Net(99, 82, 128), 99, 82
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    pol = rl.CardPolicy(net, sd, cd, temp=args.temp)
    baseline = 0.0
    t0 = time.time()
    done = 0
    last_eval = 0
    while done < args.games:
        pol.reset()
        rewards = {}
        batch = min(args.batch, args.games - done)
        for i in range(batch):
            seed = 10000 + done + i
            gs = play(pol, deck, seed, players.HeuristicDriver, args.temp)
            rewards[(seed, 1)] = 1.0 if gs.winner == 0 else -1.0
            rewards[(seed, 2)] = 1.0 if gs.winner == 1 else -1.0
        # zero-sum self-play: mean over both players is 0; track p1 win rate
        p1_win = sum(1 for (g_, pl), r in rewards.items() if pl == 1 and r > 0) / batch
        baseline = 0.9 * baseline + 0.1 * (2 * p1_win - 1)
        loss = rl.update(net, pol.traj, rewards, baseline, args.entropy, opt)
        done += batch
        if done % (args.batch * 8) == 0:
            print(f"[rl] games={done} loss={loss:+.3f} p1win={p1_win*100:.1f}% "
                  f"base={baseline:+.2f} {done/(time.time()-t0):.1f} g/s", flush=True)
        if args.eval_every and done - last_eval >= args.eval_every:
            last_eval = done
            wr = evaluate(net, sd, cd, deck, args.eval_games)
            print(f"[rl] EVAL @{done}: greedy p1 vs heuristic p2 = {wr*100:.1f}% "
                  f"({args.eval_games} games)", flush=True)
    out = SIM.parent / "models" / Path(args.out).name
    torch.save({"state_dict": net.state_dict(), "state_dim": sd, "card_dim": cd,
                "games": done}, out)
    print(f"[rl] saved {out}", flush=True)


if __name__ == "__main__":
    main()
