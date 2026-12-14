"""Train a state-action value model (win probability) from evaluation logs.

Uses the model-eval logs (eval_inst*.jsonl) plus the per-game results
(results_inst*.jsonl) to label each teacher-chosen action with the eventual
game outcome.  The output is a Scorer whose logit is interpreted as P(win).

Usage:
  python qvalue.py --out trainer/models/q1.pt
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
from train_bc import Scorer  # noqa: E402


def load_results(pattern):
    out = {}
    for path in sorted(glob.glob(pattern)):
        tag = os.path.basename(path).replace("results_", "").replace(".jsonl", "")
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        out[tag] = {int(r.get("game", 0)): (r.get("result") == "p1") for r in rows}
    return out


def main():
    raise PermissionError("parameter updates disabled")
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="trainer/data/eval_inst*.jsonl")
    ap.add_argument("--results", default="trainer/data/results_inst*.jsonl")
    ap.add_argument("--out", default="trainer/models/q1.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    res = load_results(args.results)
    examples = []  # (state, cards, label)
    for path in sorted(glob.glob(args.eval)):
        tag = os.path.basename(path).replace("eval_", "").replace(".jsonl", "")
        rmap = res.get(tag, {})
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
            cards = q.get("cards") or []
            ti = [i for i in teacher_indices(q) if i < len(cards)]
            if not ti:
                continue
            win = rmap.get(int(q.get("g", 0)))
            if win is None:
                continue
            examples.append((state_features(q), [card_features(c) for c in cards], ti[0], 1.0 if win else 0.0))
    if not examples:
        print("no examples")
        return
    random.shuffle(examples)
    cut = int(len(examples) * 0.8)
    train, val = examples[:cut], examples[cut:]
    print(f"examples={len(examples)} train={len(train)} val={len(val)}")

    model = Scorer(99, 82, 128)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    def batch(ex, bs=64):
        bs = min(bs, len(ex))
        ex = [ex[i] for i in random.sample(range(len(ex)), bs)]
        nmax = max(len(e[1]) for e in ex)
        s = torch.tensor([e[0] for e in ex], dtype=torch.float32)
        c = torch.zeros(len(ex), nmax, 82)
        for i, e in enumerate(ex):
            c[i, :len(e[1])] = torch.tensor(e[1])
        idx = torch.tensor([e[2] for e in ex], dtype=torch.long)
        y = torch.tensor([e[3] for e in ex], dtype=torch.float32)
        return s, c, idx, y

    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for _ in range(max(1, len(train) // 64)):
            s, c, idx, y = batch(train)
            logits = model(s, c)
            chosen = logits.gather(1, idx.unsqueeze(1)).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(chosen, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        # eval AUC
        model.eval()
        with torch.no_grad():
            s, c, idx, y = batch(val, len(val))
            p = torch.sigmoid(model(s, c).gather(1, idx.unsqueeze(1)).squeeze(1))
        ys = y.tolist(); ps = p.tolist()
        pairs = sorted(zip(ps, ys))
        auc = 0.0
        for i, (pi, yi) in enumerate(pairs):
            if yi == 1.0:
                auc += sum(1 for pj, yj in pairs[i+1:] if yj == 0.0)
        npos = sum(ys); nneg = len(ys) - npos
        auc = auc / max(npos * nneg, 1)
        print(f"epoch {ep+1} loss={tot/max(len(train)//64,1):.4f} val_auc={auc:.3f}")

    torch.save({"state_dict": model.state_dict(), "state_dim": 99, "card_dim": 82}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
