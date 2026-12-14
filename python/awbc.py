"""Advantage-weighted behaviour cloning (RWR) from model-eval logs.

Uses the per-game reward log written by bridge_server (--reward-log) to weight
the teacher labels of the corresponding game: weight = exp((R - mean(R)) / tau).

Usage:
  python awbc.py --eval 'trainer/data/eval_inst*.jsonl' --reward 'trainer/data/reward_inst*.jsonl' \
      --init trainer/models/bcv9.pt --out trainer/models/awbc.pt --epochs 8 --tau 0.5
"""
import argparse
import glob
import json
import os
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import CARD_TYPES, state_features, card_features, teacher_indices  # noqa: E402
from train_bc import Scorer, make_example  # noqa: E402


def load_rewards(pattern):
    """-> {instance_tag: {g: R}} and list of all R."""
    out = {}
    allr = []
    for path in sorted(glob.glob(pattern)):
        tag = os.path.basename(path).replace("reward_", "").replace(".jsonl", "")
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        d = {}
        for r in rows:
            g = r.get("game")
            if g is None:
                continue
            d[int(g)] = float(r.get("total", 0.0))
            allr.append(float(r.get("total", 0.0)))
        out[tag] = d
    return out, allr


def main():
    raise PermissionError("parameter updates disabled")
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="trainer/data/eval_inst*.jsonl")
    ap.add_argument("--reward", default="trainer/data/reward_inst*.jsonl")
    ap.add_argument("--init", default="trainer/models/bcv9.pt")
    ap.add_argument("--out", default="trainer/models/awbc.pt")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()

    rewards, allr = load_rewards(args.reward)
    if not allr:
        print("no reward records")
        return
    mean_r = sum(allr) / len(allr)
    print(f"reward games={len(allr)} mean={mean_r:.3f} min={min(allr):.3f} max={max(allr):.3f}")

    examples = []  # (state, cards, target, weight)
    for path in sorted(glob.glob(args.eval)):
        tag = os.path.basename(path).replace("eval_", "").replace(".jsonl", "")
        rmap = rewards.get(tag, {})
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            q = r.get("req") or {}
            if q.get("t") not in CARD_TYPES or q.get("p") != 1:
                continue
            teacher = q.get("teacher") or []
            if not teacher or not teacher_indices(q):
                continue
            g = q.get("g")
            R = rmap.get(int(g)) if g is not None else None
            if R is None:
                w = 1.0
            else:
                w = min(20.0, max(0.05, pow(2.718281828, (R - mean_r) / args.tau)))
            ex = [make_example(q)]
            ex = [e for e in ex if e is not None]
            if not ex:
                continue
            for (s, c, y, _t) in ex:
                examples.append((s, c, y, w))

    if not examples:
        print("no examples")
        return
    ws = [e[3] for e in examples]
    ws_sum = sum(ws)
    print(f"examples={len(examples)} weight_sum={ws_sum:.1f} mean_w={ws_sum/len(examples):.2f}")

    ds = torch.load(args.init, map_location="cpu", weights_only=False)
    sdim = int(ds.get("state_dim", 99))
    cdim = int(ds.get("card_dim", 82))
    model = Scorer(sdim, cdim, hidden=int(ds.get("hidden", 128)))
    model.load_state_dict(ds["state_dict"])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    idx = list(range(len(examples)))
    for ep in range(args.epochs):
        random.shuffle(idx)
        model.train()
        total = 0.0
        wsum = 0.0
        for start in range(0, len(idx), 64):
            batch = [examples[i] for i in idx[start:start+64]]
            nmax = max(b[1].shape[0] for b in batch)
            s = torch.stack([b[0] for b in batch])
            c = torch.zeros(len(batch), nmax, cdim)
            y = torch.tensor([b[2] for b in batch], dtype=torch.long)
            w = torch.tensor([b[3] for b in batch], dtype=torch.float32)
            for bi, b in enumerate(batch):
                c[bi, :b[1].shape[0]] = b[1]
            logits = model(s, c)
            loss = -(F.log_softmax(logits, dim=-1).gather(1, y.unsqueeze(1)).squeeze(1) * w).sum() / w.sum()
            opt.zero_grad(); loss.backward(); opt.step()
            total += float(loss) * float(w.sum()); wsum += float(w.sum())
        print(f"epoch {ep+1} loss={total/max(wsum,1e-9):.4f}")

    torch.save({"state_dict": model.state_dict(), "state_dim": sdim, "card_dim": cdim, "hidden": int(ds.get("hidden", 128))}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
