"""Multi-process self-play + policy-gradient training on the Python engine.

Workers play games in parallel; the parent process only batches trajectories and
runs one optimiser step per round.

Example:
    python -X utf8 trainer/sim/rl_mp.py --workers 8 --games 20000 \
        --init bcv10.pt --out rl_mp.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM.parent / "python"))

import torch  # noqa: E402

import cards  # noqa: E402
import features  # noqa: E402
import players  # noqa: E402
import rl  # noqa: E402
import selfplay  # noqa: E402
from rules import Engine  # noqa: E402
from state import GameState  # noqa: E402

ROOT = SIM.parents[1]
DECK = "AI_Emilia Book"
DB = None
_NETS = {}
_DECK = None
_SD = 99
_CD = features.CARD_DIM


def _init_worker(deckname):
    global DB, _DECK
    torch.set_num_threads(1)
    DB = cards.CardDB(ROOT / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    _DECK = selfplay.load_deck(deckname)


def _net_for(path):
    key = (path, os.path.getmtime(path))
    net = _NETS.get(key)
    if net is None:
        net, _, _ = rl.load_net(path, card_dim=_CD)
        net.eval()
        _NETS.clear()
        _NETS[key] = net
    return net


def _play(pol, opp_pol, seed):
    gs = GameState(DB, [_DECK, list(_DECK)], seed=seed)
    eng = Engine(gs, None)
    d = {1: rl.RLDriver(eng, pol, 1, players.HeuristicDriver, game_id=seed)}
    d[2] = (rl.RLDriver(eng, opp_pol, 2, players.HeuristicDriver, game_id=seed)
            if opp_pol is not None else players.HeuristicDriver(eng))
    gen = eng.play_game()
    req = next(gen)
    while True:
        try:
            req = gen.send(d[req.get("p")].answer(req))
        except StopIteration:
            break
    return gs


def _task(args):
    path, opp_path, seed0, ngames, temp, learn = args
    net = _net_for(path)
    pol = rl.CardPolicy(net, _SD, _CD, temp=temp)
    opp_pol = None
    if opp_path:
        opp_pol = rl.CardPolicy(_net_for(opp_path), _SD, _CD, temp=temp)
    rewards = {}
    wins = 0
    for i in range(ngames):
        seed = seed0 + i
        gs = _play(pol, opp_pol, seed)
        p1win = gs.winner == 0
        wins += 1 if p1win else 0
        if learn:
            rewards[(seed, 1)] = 1.0 if p1win else -1.0
    traj = []
    if learn:
        traj = [{"s": x["s"].numpy(), "c": x["c"].numpy(), "picks": x["picks"],
                 "logp": x["logp"], "ent": x["ent"], "p": x["p"], "g": x["g"]}
                for x in pol.traj]
    return traj, rewards, wins


def _to_traj(items):
    return [{"s": torch.from_numpy(x["s"]), "c": torch.from_numpy(x["c"]),
             "picks": x["picks"], "logp": x["logp"], "ent": x["ent"],
             "p": x["p"], "g": x["g"]} for x in items]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--games", type=int, default=20000)
    ap.add_argument("--task-games", type=int, default=8)
    ap.add_argument("--init", default=None)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-games", type=int, default=200)
    ap.add_argument("--out", default="rl_mp.pt")
    args = ap.parse_args()

    # Each worker needs ~350-450 MB (torch runtime + parsed card DB).  On a
    # 16 GB machine with a browser/game open, 12 workers x 32-game batches ran
    # the box out of memory ("DefaultCPUAllocator: not enough memory"), so cap
    # the worker count by the memory actually available.
    try:
        import psutil
        free_mb = psutil.virtual_memory().available / 1e6
        budget = int(max(1, (free_mb - 1500) // 450))
        if args.workers > budget:
            print(f"[mp] only {free_mb:.0f} MB free -> using {budget} workers "
                  f"(requested {args.workers})", flush=True)
            args.workers = budget
    except Exception:
        pass

    global _SD, _CD
    if args.init:
        net, _SD, _CD = rl.load_net(str(SIM.parent / "models" / Path(args.init).name),
                                    card_dim=_CD)
    else:
        net = rl.Net(_SD, _CD, 128)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    tmp = SIM.parent / "models" / "_rl_mp_weights.pt"
    torch.save({"state_dict": net.state_dict(), "state_dim": _SD, "card_dim": _CD}, tmp)

    baseline = 0.0
    done = 0
    t0 = time.time()
    last_eval = 0
    seed_base = 100000
    ntasks = max(1, args.workers)
    league_dir = SIM.parent / "models" / "league"
    league_dir.mkdir(exist_ok=True)
    for old in league_dir.glob("*.pt"):
        old.unlink()
    print(f"[mp] workers={args.workers} games={args.games} init={args.init}", flush=True)

    with Pool(args.workers, initializer=_init_worker, initargs=(DECK,)) as pool:
        while done < args.games:
            games_this = min(args.games - done, ntasks * args.task_games)
            per = max(1, games_this // ntasks)
            seeds = [seed_base + done + i * per for i in range(ntasks)]
            torch.save({"state_dict": net.state_dict(), "state_dim": _SD, "card_dim": _CD}, tmp)
            league = sorted(league_dir.glob("*.pt"))
            tasks = []
            for j, s in enumerate(seeds):
                opp = ""
                if league and j < len(league):
                    opp = str(league[j % len(league)])
                tasks.append((str(tmp), opp, s, per, args.temp, True))
            results = pool.map(_task, tasks)
            traj = []
            rewards = {}
            wins = 0
            played = 0
            for t, r, w in results:
                traj.extend(t)
                rewards.update(r)
                wins += w
                played += per
            baseline = 0.9 * baseline + 0.1 * (2 * wins / max(1, played) - 1)
            loss = rl.update(net, _to_traj(traj), rewards, baseline, args.entropy, opt)
            done += played
            el = time.time() - t0
            print(f"[mp] games={done} loss={loss:+.3f} p1win={wins/played*100:.1f}% "
                  f"base={baseline:+.2f} {done/el:.1f} g/s", flush=True)
            if args.eval_every and done - last_eval >= args.eval_every:
                last_eval = done
                torch.save({"state_dict": net.state_dict(), "state_dim": _SD, "card_dim": _CD}, tmp)
                ev = [(str(tmp), "", 900000 + i * args.eval_games, args.eval_games, 0.02, False)
                      for i in range(ntasks)]
                ev_wins = sum(r[2] for r in pool.map(_task, ev))
                ev_games = ntasks * args.eval_games
                print(f"[mp] EVAL @{done}: greedy p1 vs heuristic p2 = "
                      f"{ev_wins / ev_games * 100:.1f}% ({ev_games} games)", flush=True)
                snap = league_dir / f"step_{done:07d}.pt"
                torch.save({"state_dict": net.state_dict(), "state_dim": _SD,
                            "card_dim": _CD, "games": done}, snap)

    out = SIM.parent / "models" / Path(args.out).name
    torch.save({"state_dict": net.state_dict(), "state_dim": _SD, "card_dim": _CD,
                "games": done}, out)
    print(f"[mp] saved {out} ({done} games in {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
