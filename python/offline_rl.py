"""Offline RL (reward-weighted regression) on collected RL trajectories.

Reads rl_traj_inst*.jsonl ({"g","req","ans"}) plus rl_inst*.jsonl
({"g","win","R"}), keeps the decisions from the better-returning games and
fine-tunes the bcv5 scorer on them with per-game weights exp((R-mean)/beta).

usage: python offline_rl.py --init ../models/bcv5.pt --out ../models/rwr.pt
"""
import argparse
import glob
import json
import math

import torch

import features
from rl_policy import Net, _fit


def load_records():
    by_inst = {}
    for path in glob.glob("../data/rl_traj_inst*.jsonl"):
        inst = path.split("_inst")[-1].split(".")[0]
        recs = []
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("g") is None:
                    continue
                recs.append(r)
        by_inst[inst] = recs
    meta = {}
    for path in glob.glob("../data/rl_inst*.jsonl"):
        inst = path.split("_inst")[-1].split(".")[0]
        meta[inst] = {}
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                meta[inst][int(r["g"])] = r
    return by_inst, meta


def main():
    raise PermissionError("parameter updates disabled")
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="../models/bcv5.pt")
    ap.add_argument("--out", default="../models/rwr.pt")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--keep", type=float, default=0.5, help="fraction of games kept (by return)")
    args = ap.parse_args()

    traj, meta = load_records()
    samples = []  # (s, c, target, weight)
    for inst, recs in traj.items():
        games = {}
        for r in recs:
            games.setdefault(int(r["g"]), []).append(r)
        for g, rows in games.items():
            m = meta.get(inst, {}).get(g)
            if not m:
                continue
            R = float(m.get("R", -1.0))
            win = bool(m.get("win"))
            games[g] = (rows, R, win)
        Rs = [v[1] for v in games.values() if isinstance(v, tuple)]
        if not Rs:
            continue
        Rs_sorted = sorted(Rs, reverse=True)
        cutoff = Rs_sorted[max(0, int(len(Rs_sorted) * args.keep) - 1)]
        mean_r = sum(Rs) / len(Rs)
        for g, val in games.items():
            if not isinstance(val, tuple):
                continue
            rows, R, win = val
            if R < cutoff:
                continue
            w = math.exp((R - mean_r) / args.beta)
            for r in rows:
                req = r.get("req") or {}
                ans = [int(x) for x in (r.get("ans") or [])]
                cards = req.get("cards") or []
                if req.get("t") not in features.CARD_TYPES or not cards or not ans:
                    continue
                if ans[0] < 0 or ans[0] >= len(cards):
                    continue
                samples.append((req, ans[0], w, win, R))
    print(f"kept {len(samples)} decisions from {sum(1 for _ in traj)} files")

    ck = torch.load(args.init, map_location="cpu")
    net = Net(ck["state_dim"], ck["card_dim"])
    net.load_state_dict(ck["state_dict"])
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sd, cd = int(ck["state_dim"]), int(ck["card_dim"])

    for ep in range(args.epochs):
        tot = 0.0
        n = 0
        order = torch.randperm(len(samples)).tolist()
        for bi in range(0, len(order), 32):
            batch = [samples[i] for i in order[bi:bi + 32]]
            s = torch.tensor([_fit(features.state_features(r), sd) for r, _, _, _, _ in batch],
                             dtype=torch.float32)
            cs = []
            masks = []
            tg = []
            ws = []
            maxn = max(len(r["cards"]) for r, _, _, _, _ in batch)
            for r, tgt, w, _, _ in batch:
                feats = [_fit(features.card_features(c), cd) for c in r["cards"]]
                mask = [1.0] * len(feats) + [0.0] * (maxn - len(feats))
                feats = feats + [[0.0] * cd] * (maxn - len(feats))
                cs.append(feats)
                masks.append(mask)
                tg.append(tgt)
                ws.append(w)
            c = torch.tensor(cs, dtype=torch.float32)
            st = s
            logits = net(st, c)
            mask = torch.tensor(masks, dtype=torch.float32)
            logits = logits + (1.0 - mask) * -1e9
            logp = torch.log_softmax(logits, dim=1)
            target = torch.tensor(tg, dtype=torch.long)
            w = torch.tensor(ws, dtype=torch.float32)
            loss = -(logp.gather(1, target.unsqueeze(1)).squeeze(1) * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
            n += 1
        print(f"epoch {ep+1} loss={tot/max(1,n):.4f}")
    torch.save({"state_dict": net.state_dict(), "state_dim": sd, "card_dim": cd}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
