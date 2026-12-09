"""Inference wrapper around the behaviour-cloning scorer."""
import argparse
import json
from pathlib import Path

import torch

import features

_MODEL = None
_MODEL_PATH = None
_STATE_DIM = None
_CARD_DIM = None
_NETS = []  # list of (net, state_dim, card_dim) for ensembles


class _Net(torch.nn.Module):
    def __init__(self, state_dim, card_dim, hidden=128):
        super().__init__()
        self.state_enc = torch.nn.Sequential(
            torch.nn.Linear(state_dim, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
        )
        self.card_enc = torch.nn.Sequential(
            torch.nn.Linear(card_dim, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
        )
        self.card_bias = torch.nn.Linear(hidden, 1)
        self.state_gate = torch.nn.Linear(hidden, hidden)

    def forward(self, state, cards):
        s = self.state_enc(state)
        c = self.card_enc(cards)
        s = self.state_gate(s).unsqueeze(1)
        return (c * s).sum(-1) / (c.shape[-1] ** 0.5) + self.card_bias(c).squeeze(-1)


def load(path):
    global _MODEL, _MODEL_PATH, _STATE_DIM, _CARD_DIM, _NETS
    ckpt = torch.load(path, map_location="cpu")
    net = _Net(ckpt["state_dim"], ckpt["card_dim"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    _MODEL = net
    _MODEL_PATH = path
    _STATE_DIM = int(ckpt["state_dim"])
    _CARD_DIM = int(ckpt["card_dim"])
    _NETS = [(net, _STATE_DIM, _CARD_DIM)]
    print(f"[policy] loaded {path} val_top1={ckpt.get('val_top1')}", flush=True)
    return net


def load_ensemble(paths):
    """Load multiple scorers; their logits are averaged deterministically."""
    global _MODEL, _NETS
    _NETS = []
    for p in paths:
        ckpt = torch.load(p, map_location="cpu")
        net = _Net(ckpt["state_dim"], ckpt["card_dim"])
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        _NETS.append((net, int(ckpt["state_dim"]), int(ckpt["card_dim"])))
        print(f"[policy] ensemble member {p} val_top1={ckpt.get('val_top1')}", flush=True)
    _MODEL = _NETS[0][0]
    return [n for n, _, _ in _NETS]


def _fit(vec, dim):
    if len(vec) < dim:
        return vec + [0.0] * (dim - len(vec))
    return vec[:dim]


def _score(req):
    total = None
    with torch.no_grad():
        for net, sd, cd in _NETS:
            s = _fit(features.state_features(req), sd)
            c = [_fit(features.card_features(x), cd) for x in req["cards"]]
            st = torch.tensor([s], dtype=torch.float32)
            ct = torch.tensor([c], dtype=torch.float32)
            out = net(st, ct)[0].tolist()
            total = out if total is None else [a + b for a, b in zip(total, out)]
    return [x / len(_NETS) for x in total]


def choose_action(req, model_player=None, gate=0.0):
    teacher = [int(x) for x in (req.get("teacher") or [])]
    if _MODEL is None:
        return teacher
    if model_player is not None and req.get("p") != model_player:
        return teacher
    t = req.get("t")
    cards = req.get("cards") or []
    if t not in features.CARD_TYPES or not cards:
        return teacher
    try:
        scores = _score(req)
    except Exception as e:
        print("[policy] scoring failed:", e, flush=True)
        return teacher

    order = sorted(range(len(cards)), key=lambda i: scores[i], reverse=True)
    if t == "mulligan":
        if gate > 0:
            return teacher
        # discard the cards the teacher would most likely have discarded
        picked = [i for i in order if scores[i] > 0.0]
        if len(picked) > len(cards) - 1:
            picked = picked[: len(cards) - 1]
        return picked
    if gate > 0:
        m = max(scores)
        ex = [(s - m) for s in scores]
        ssum = sum(2.718281828459045 ** e for e in ex)
        top = order[0]
        if (2.718281828459045 ** ex[top]) / ssum < gate:
            return teacher
    k = int(req.get("amt") or 1)
    k = max(1, min(k, len(cards)))
    return order[:k]


if __name__ == "__main__":
    # quick offline check on one record
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="../models/bc.pt")
    ap.add_argument("--data", default="../data/decisions.jsonl")
    args = ap.parse_args()
    load(args.model)
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["t"] in features.CARD_TYPES and len(r.get("cards") or []) >= 2:
                print(r["t"], "teacher", r["teacher"], "model", choose_action(r, model_player=r.get("p")))
                break
