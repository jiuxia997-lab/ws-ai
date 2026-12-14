"""Behaviour-cloning trainer for the card-selection policy.

Reads the JSONL collected by bridge_server.py and trains a small two-tower
scorer: f(state) . g(card) -> score, listwise cross-entropy against the
AIVersion6 teacher choice.

Usage:
    python train_bc.py --data ../data/decisions.jsonl --out ../models/bc.pt
"""
import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from features import CARD_DIM, STATE_DIM, CARD_TYPES, card_features, state_features, teacher_indices


class Scorer(nn.Module):
    def __init__(self, state_dim=STATE_DIM, card_dim=CARD_DIM, hidden=128):
        super().__init__()
        self.state_enc = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.card_enc = nn.Sequential(
            nn.Linear(card_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.card_bias = nn.Linear(hidden, 1)
        self.state_gate = nn.Linear(hidden, hidden)

    def forward(self, state, cards):
        # state: (B, S)  cards: (B, N, C)
        s = self.state_enc(state)
        c = self.card_enc(cards)
        s = self.state_gate(s).unsqueeze(1)
        return (c * s).sum(-1) / math.sqrt(c.shape[-1]) + self.card_bias(c).squeeze(-1)


def load_records(paths, min_cards=2, types=None):
    records = []
    if isinstance(paths, str):
        paths = [paths]
    for src, path in enumerate(paths):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                t = r.get("t")
                if t not in CARD_TYPES:
                    continue
                if types and t not in types:
                    continue
                cards = r.get("cards") or []
                if len(cards) < min_cards:
                    continue
                ti = [i for i in teacher_indices(r) if i < len(cards)]
                if not ti:
                    continue
                r["_src"] = src
                records.append(r)
    return records


def make_example(r):
    state = torch.tensor(state_features(r), dtype=torch.float32)
    cards = torch.tensor([card_features(c) for c in r["cards"]], dtype=torch.float32)
    label = random.choice(teacher_indices(r))
    return state, cards, label, r.get("t")


def collate(batch):
    n = max(b[1].shape[0] for b in batch)
    B = len(batch)
    states = torch.zeros(B, STATE_DIM)
    cards = torch.zeros(B, n, CARD_DIM)
    mask = torch.zeros(B, n, dtype=torch.bool)
    labels = torch.zeros(B, dtype=torch.long)
    for i, (s, c, lab, _) in enumerate(batch):
        states[i] = s
        cards[i, : c.shape[0]] = c
        mask[i, : c.shape[0]] = True
        labels[i] = lab
    return states, cards, mask, labels


def evaluate(model, examples, device, bs=128):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(0, len(examples), bs):
            states, cards, mask, labels = collate(examples[i : i + bs])
            states, cards, mask, labels = states.to(device), cards.to(device), mask.to(device), labels.to(device)
            logits = model(states, cards).masked_fill(~mask, -1e9)
            pred = logits.argmax(-1)
            correct += (pred == labels).sum().item()
            total += labels.numel()
    return correct / max(1, total), total


def main():
    raise PermissionError("parameter updates disabled")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["../data/decisions_v2.jsonl"])
    ap.add_argument("--out", default="../models/bc.pt")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    records = load_records(args.data)
    print("records:", len(records), flush=True)
    print("by type:", Counter(r["t"] for r in records).most_common(), flush=True)
    if not records:
        raise SystemExit("no records")

    games = sorted({(r["_src"], r.get("g", 0)) for r in records})
    val_games = set(games[:: args.val_every])
    train = [r for r in records if (r["_src"], r.get("g", 0)) not in val_games]
    val = [r for r in records if (r["_src"], r.get("g", 0)) in val_games]
    print(f"train={len(train)} val={len(val)} val_games={len(val_games)}", flush=True)

    train_ex = [make_example(r) for r in train]
    val_ex = [make_example(r) for r in val]

    model = Scorer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, len(train_ex) // args.batch)

    best = 0.0
    for epoch in range(1, args.epochs + 1):
        random.shuffle(train_ex)
        model.train()
        total_loss = 0.0
        nb = 0
        for i in range(0, len(train_ex) - args.batch + 1, args.batch):
            batch = train_ex[i : i + args.batch]
            states, cards, mask, labels = collate(batch)
            states, cards = states.to(device), cards.to(device)
            mask, labels = mask.to(device), labels.to(device)
            logits = model(states, cards).masked_fill(~mask, -1e9)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            nb += 1
        acc, n = evaluate(model, val_ex, device)
        print(f"epoch {epoch} loss={total_loss/max(1,nb):.4f} val_top1={acc:.3f} n={n}", flush=True)
        if acc >= best:
            best = acc
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "state_dim": STATE_DIM,
                    "card_dim": CARD_DIM,
                    "val_top1": acc,
                    "epoch": epoch,
                },
                out,
            )
            print("saved", out, flush=True)

    print("best val_top1", best, flush=True)


if __name__ == "__main__":
    main()
