"""Policy-gradient training inside the Python engine.

* Card decisions are sampled from a scorer head (same architecture as the BC
  model, so `bcv10.pt` can initialise it).
* Macro decisions (which card to play, side/frontal, yes/no) stay heuristic.
* Reward: +1 win / -1 loss from each decision maker's perspective.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM.parent / "python"))

import encode  # noqa: E402
import features  # noqa: E402

LEARN_TYPES = {"level", "clock", "climax", "climax_play", "attack_choice",
               "attack_mode", "main_action", "end_discard"}


class Net(nn.Module):
    def __init__(self, state_dim, card_dim, hidden=128):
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
        s = self.state_enc(state)
        c = self.card_enc(cards)
        s = self.state_gate(s).unsqueeze(1)
        return (c * s).sum(-1) / (c.shape[-1] ** 0.5) + self.card_bias(c).squeeze(-1)


def _fit(vec, dim):
    if len(vec) < dim:
        return vec + [0.0] * (dim - len(vec))
    return vec[:dim]


def load_net(path, card_dim=None):
    """Load a checkpoint; if card_dim grows, old columns are kept and new
    columns (action-extra features) start at zero."""
    ckpt = torch.load(path, map_location="cpu")
    sd, cd = int(ckpt["state_dim"]), int(ckpt["card_dim"])
    new_cd = int(card_dim or cd)
    net = Net(sd, new_cd)
    if new_cd == cd:
        net.load_state_dict(ckpt["state_dict"])
        return net, sd, cd
    old = Net(sd, cd)
    old.load_state_dict(ckpt["state_dict"])
    with torch.no_grad():
        net.state_enc.load_state_dict(old.state_enc.state_dict())
        net.state_gate.load_state_dict(old.state_gate.state_dict())
        net.card_bias.load_state_dict(old.card_bias.state_dict())
        net.card_enc[0].weight[:, :cd] = old.card_enc[0].weight
        net.card_enc[0].bias[:] = old.card_enc[0].bias
        net.card_enc[2].weight[:] = old.card_enc[2].weight
        net.card_enc[2].bias[:] = old.card_enc[2].bias
    return net, sd, new_cd


class CardPolicy:
    """Samples actions for card-type decisions and remembers log-probs."""

    def __init__(self, net, state_dim, card_dim, temp=1.0):
        self.net = net
        self.state_dim = state_dim
        self.card_dim = card_dim
        self.temp = temp
        self.traj = []

    def _tensors(self, req):
        s = torch.tensor([_fit(features.state_features(req), self.state_dim)],
                         dtype=torch.float32)
        c = torch.tensor([[_fit(features.card_features(x), self.card_dim)
                           for x in req["cards"]]], dtype=torch.float32)
        return s, c

    def act(self, req, k=1, greedy=False, player=1, game=0):
        s, c = self._tensors(req)
        n = int(c.shape[1])
        if n == 0:
            return []
        with torch.no_grad():
            scores = self.net(s, c)[0] / max(self.temp, 1e-3)
        k = max(1, min(k, n))
        logp = torch.log_softmax(scores, dim=0)
        if greedy:
            picks = torch.topk(scores, k).indices.tolist()
            lp = float(sum(float(logp[i]) for i in picks)) / len(picks)
            ent = float(-(logp.exp() * logp).sum())
        else:
            # Gumbel(0,1) noise: g = -log(-log(U)), U ~ Uniform(0,1).
            # (The earlier one-liner lost its parentheses and produced NaN,
            # which made topk return index 0 for every decision.)
            u = torch.rand(n).clamp_min(1e-9)
            g = -torch.log((-torch.log(u)).clamp_min(1e-9))
            picks = torch.topk(scores + g, k).indices.tolist()
            if k == 1:
                # fast path: single pick -> log-prob is just logp[idx]
                lp = float(logp[picks[0]])
            else:
                remaining = scores.clone()
                lp = 0.0
                for idx in picks:
                    lp += float(torch.log_softmax(remaining, dim=0)[idx])
                    remaining[idx] = -1e9
                lp /= len(picks)
            ent = float(-(logp.exp() * logp).sum())
        self.traj.append({"s": s, "c": c, "picks": picks, "logp": lp,
                          "ent": ent, "p": player, "g": game})
        return picks

    def reset(self):
        self.traj = []


class RLDriver:
    """Answers engine requests: sampled for learn types, heuristic otherwise."""

    def __init__(self, engine, policy: CardPolicy, player: int, heuristic_cls, game_id=0):
        self.eng = engine
        self.policy = policy
        self.player = player
        self.h = heuristic_cls(engine)
        self.game_id = game_id

    def answer(self, raw):
        t = raw.get("t")
        if raw.get("p") != self.player or t not in LEARN_TYPES:
            return self.h.answer(raw)
        req = encode.build(self.eng, raw)
        if not req.get("cards"):
            return self.h.answer(raw)
        k = 1 if t == "attack_choice" else int(raw.get("amt") or 1)
        picks = self.policy.act(req, k=k, player=self.player, game=self.game_id)
        if not picks:
            return self.h.answer(raw)
        if t == "main_action":
            acts = raw.get("acts") or []
            idx = min(picks[0], len(acts) - 1) if acts else 0
            return acts[idx] if acts else {"kind": "pass"}
        if t == "attack_mode":
            modes = raw.get("modes") or ["frontal"]
            return modes[min(picks[0], len(modes) - 1)]
        return picks


def update(net, traj, rewards, baseline, ent_coef, opt, clip=5.0):
    """One batched REINFORCE step.

    All decisions go through the network in a single forward pass (per-item
    forward passes made updates ~2x slower than self-play itself).
    """
    if not traj:
        return 0.0
    n = len(traj)
    s = torch.cat([x["s"] for x in traj], 0)           # (n, state_dim)
    max_c = max(x["c"].shape[1] for x in traj)
    card_dim = traj[0]["c"].shape[2]
    c = torch.zeros(n, max_c, card_dim)
    mask = torch.zeros(n, max_c)
    for i, x in enumerate(traj):
        k = x["c"].shape[1]
        c[i, :k] = x["c"][0]
        mask[i, :k] = 1.0
    scores = net(s, c).masked_fill(mask == 0, -1e9)    # (n, max_c)
    logp = torch.log_softmax(scores, dim=1)
    ent = -(logp.exp() * logp).sum(1)
    # Vectorised log-prob of the sampled picks (the per-item python loop over
    # 10k+ decisions was a serial bottleneck for multi-process training).
    kmax = max(len(x["picks"]) for x in traj)
    picks_t = torch.zeros(n, kmax, dtype=torch.long)
    picks_mask = torch.zeros(n, kmax)
    for i, x in enumerate(traj):
        k = len(x["picks"])
        picks_t[i, :k] = torch.tensor(x["picks"])
        picks_mask[i, :k] = 1.0
    lp = (logp.gather(1, picks_t) * picks_mask).sum(1) / picks_mask.sum(1)
    adv = torch.tensor([rewards.get((x["g"], x["p"]), 0.0) - baseline for x in traj])
    loss = -(adv.detach() * lp).mean() - ent_coef * ent.mean()
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
    opt.step()
    return float(loss.item())
