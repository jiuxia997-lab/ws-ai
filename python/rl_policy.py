"""Online policy-gradient (REINFORCE) trainer for the card-selection policy.

The network is the same two-tower scorer as the behaviour-cloning model; the
difference is that actions are sampled from a softmax/Gumbel distribution and
the network is updated from episode returns (shaped reward + terminal +-1).
"""
import math

import torch

import features


class Net(torch.nn.Module):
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


def _fit(vec, dim):
    if len(vec) < dim:
        return vec + [0.0] * (dim - len(vec))
    return vec[:dim]


class RLPolicy:
    def __init__(self, init_path, lr=3e-4, temp=1.0, entropy_coef=0.02, hidden=128):
        ckpt = torch.load(init_path, map_location="cpu")
        self.state_dim = int(ckpt["state_dim"])
        self.card_dim = int(ckpt["card_dim"])
        self.net = Net(self.state_dim, self.card_dim, hidden)
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.train()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.temp = temp
        self.entropy_coef = entropy_coef
        self.baseline = 0.0
        self.cur = []
        self.episodes = []
        self.updates = 0

    def _inputs(self, req):
        s = _fit(features.state_features(req), self.state_dim)
        c = [_fit(features.card_features(x), self.card_dim) for x in req["cards"]]
        s = torch.tensor([s], dtype=torch.float32)
        c = torch.tensor([c], dtype=torch.float32)
        return s, c

    # -- acting -------------------------------------------------------
    def act(self, req):
        """Return (answer, transition) for a card decision; transition is None
        when the decision type is not handled (bridge then keeps the teacher)."""
        cards = req.get("cards") or []
        t = req.get("t")
        if t not in features.CARD_TYPES or not cards:
            return None, None
        s, c = self._inputs(req)
        with torch.no_grad():
            logits = self.net(s, c)[0] / self.temp
        n = len(cards)

        if t == "mulligan":
            probs = torch.sigmoid(logits)
            u = torch.rand(n)
            picks = [i for i in range(n) if u[i].item() < probs[i].item()]
            if len(picks) > n - 1:
                picks = picks[: n - 1]
            return picks, {"s": s, "c": c, "idx": picks, "mode": "bernoulli"}

        k = int(req.get("amt") or 1)
        k = max(1, min(k, n))
        noise = -torch.log(-torch.log(torch.rand(n).clamp_min(1e-9)))
        order = torch.argsort(logits + noise, descending=True).tolist()
        picks = order[:k]
        return picks, {"s": s, "c": c, "idx": picks, "mode": "pick"}

    # -- returning ----------------------------------------------------
    def record(self, req, trans, rstep):
        if trans is not None:
            self.cur.append((trans, float(rstep)))

    def finish_episode(self, episode_return):
        if self.cur:
            self.episodes.append((self.cur, float(episode_return)))
        self.cur = []

    def ready(self, n):
        return len(self.episodes) >= n

    # -- learning -----------------------------------------------------
    def update(self):
        raise PermissionError("parameter updates disabled")
        if not self.episodes:
            return {}
        returns = [r for _, r in self.episodes]
        mean_r = sum(returns) / len(returns)
        self.baseline = 0.9 * self.baseline + 0.1 * mean_r
        loss = torch.zeros((), dtype=torch.float32)
        steps = 0
        for traj, ret in self.episodes:
            adv = ret - self.baseline
            for trans, _ in traj:
                logits = self.net(trans["s"], trans["c"])[0] / self.temp
                if trans["mode"] == "pick":
                    remaining = list(range(logits.shape[0]))
                    lp = torch.zeros((), dtype=torch.float32)
                    for pick in trans["idx"]:
                        rest = torch.tensor(remaining, dtype=torch.long)
                        lp = lp + logits[pick] - torch.logsumexp(logits[rest], 0)
                        remaining.remove(pick)
                    probs = torch.softmax(logits, 0)
                    h = -(probs * torch.log_softmax(logits, 0)).sum()
                    loss = loss - (adv * lp - self.entropy_coef * h)
                else:
                    lp = torch.zeros((), dtype=torch.float32)
                    for i in range(logits.shape[0]):
                        p = torch.sigmoid(logits[i])
                        lp = lp + (torch.log(p) if i in trans["idx"] else torch.log(1 - p))
                    loss = loss - adv * lp
                steps += 1
        loss = loss / max(1, steps)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.opt.step()
        self.updates += 1
        out = {"updates": self.updates, "loss": float(loss.item()), "mean_return": mean_r,
               "baseline": self.baseline, "episodes": len(self.episodes)}
        self.episodes = []
        return out

    def save(self, path):
        torch.save({"state_dict": self.net.state_dict(), "state_dim": self.state_dim,
                    "card_dim": self.card_dim, "updates": self.updates,
                    "baseline": self.baseline}, path)
