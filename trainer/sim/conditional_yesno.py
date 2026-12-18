"""Opt-in, inference-only R67 diagnostic. No new model or checkpoint keys."""
from dataclasses import dataclass
import math
import re

import torch

import arena
from rules import MAX_LEVEL


@dataclass(frozen=True)
class Resources:
    stock: int
    hand: int
    stage: int
    level: int
    clock: int


@dataclass(frozen=True)
class Offer:
    resources: Resources
    stock: int
    discard: int
    sacrifice: int
    clock: int
    gain: str
    look: int
    reorder: bool

    @property
    def lethal(self):
        return self.clock > 0 and self.resources.level == MAX_LEVEL and self.resources.clock == 6

    def contrast(self):
        """Fixed diagnostic log-odds, not learned utility or a guaranteed outcome."""
        r = self.resources
        benefit = {"conditional": .5, "search": 1., "recover": 1., "select": 1.}[self.gain]
        benefit += .5 * (self.look > 1 or self.reorder)
        spend = sum(n + n / available for n, available in
                    ((self.stock, r.stock), (self.discard, r.hand),
                     (self.sacrifice, r.stage)) if n)
        return benefit - spend - self.clock * (1 + (7 * r.level + r.clock) / 27)


def describe(body, resources):
    """Read public DSL only, after the engine's own legality and cost preflight.

    Only a leading optional PayCost and a single understood benefit are supported.
    A search or an optional selection represents an opportunity, never a known hit.
    """
    if (len(body) < 4 or body[1] != "{" or body[-1] != "}"
            or not body[0].startswith("PayCost ") or "&&&" in body[0]):
        return None
    r = resources
    if (any(type(v) is not int or v < 0 for v in vars(r).values())
            or r.stage > 5 or r.level > MAX_LEVEL or r.clock > 6):
        return None
    match = re.fullmatch(r"PayCost (?:([0-9]{1,2}) )?(.+)", body[0])
    if not match:
        return None
    stock, cost = match.groups()
    stock = int(stock or 0)
    discard = int(cost == "Discard 1 Any")
    sacrifice = int(bool(re.fullmatch(r"Send 1 WaitingRoom Other(?: && HasTrait \S+)?", cost)))
    clock = int(bool(re.fullmatch(r"SendFromWaitingRoomToBottom 1 Clock HasTrait \S+", cost)))
    if (discard + sacrifice + clock != 1 or stock > r.stock or discard > r.hand
            or sacrifice > r.stage):
        return None
    ops = list(body[2:-1])
    look, reorder = 0, False
    if ops[:2] == ["TargetTop Deck 2", "Reorder"]:
        reorder = True
        ops = ops[2:]
    if len(ops) == 1 and ops[0].startswith("SearchDeck "):
        gain = "search"
    elif (len(ops) == 3 and ops[0].startswith("SearchLocationForTargets WaitingRoom 0 1 ")
          and ops[1:] == ["RevealTargets", "MoveCard Hand"]):
        gain = "recover"
    elif (len(ops) == 6 and ops[:2] == ["TargetTop Deck 1", "Reveal"]
          and ops[2].startswith("IfTarget ") and ops[3:] == ["{", "MoveCard Hand", "}"]):
        gain = "conditional"
        look = 1
    elif (len(ops) >= 5 and re.fullmatch(r"Peek Deck [1-9]", ops[0])
          and ops[1].startswith("ChooseCardsFromTargets 0 1 ")
          and ops[2:5] == ["RevealTargets", "MoveCard Hand", "PutTheRestIntoTheWaitingRoom"]):
        # A subsequent optional WR-to-memory transfer has no assigned hand value.
        tail = ops[5:]
        if tail and not (len(tail) == 5 and tail[0].startswith("If LocationContainsOrLess Memory ")
                         and tail[1] == "{" and tail[2].startswith("SearchLocationForTargets WaitingRoom 0 1 ")
                         and tail[3:] == ["MoveCard Memory", "}"]):
            return None
        gain, look = "select", int(ops[0].split()[-1])
    else:
        return None
    return Offer(r, stock, discard, sacrifice, clock, gain, look, reorder)


def current_offer(eng, req):
    stack = getattr(eng, "stack", None)
    tx = stack[-1] if stack else None
    if (not tx or req.get("t") != "yesno" or req.get("opt") != 1
            or req.get("p") != tx["owner"] or req.get("effect_source") != tx["source"]
            or tx["path"] != [0] or not tx["body"] or tx["returned"]
            or req.get("meta") != "Pay " + tx["body"][0].removeprefix("PayCost ") + "?"):
        return None
    p = eng.gs.players[tx["owner"] - 1]
    return describe(tx["body"], Resources(p.stock.size, p.hand.size,
                    sum(1 for _ in p.all_stage_cards()), p.level, p.clock.size))


def condition(logp, categories, mask, offer, bias, *, mode="off"):
    """Return log probabilities in original candidate order. Keep both actions legal."""
    if mode not in ("off", "center", "semantic"):
        raise ValueError("unknown yesno mode")
    if mode == "off" or offer is None:
        return logp
    yes, no = (arena.CATEGORY_INDEX["yesno_" + k] for k in ("accept", "decline"))
    if (logp.shape != (2,) or categories.shape != (2,) or categories.dtype != torch.long
            or set(categories.tolist()) != {yes, no} or mask.shape != (2,)
            or mask.dtype != torch.bool or not mask.all() or not torch.isfinite(logp).all()):
        raise ValueError("requires a complete legal yesno pair")
    scores = logp - bias[categories]
    if mode == "semantic":
        if offer.lethal:
            # Bound the risk without removing a legal action. Not a safety guarantee.
            scores = torch.where(categories == yes, -math.log(9999.), 0.).to(logp)
        else:
            scores = scores + (categories == yes).to(logp) * offer.contrast()
    if not torch.isfinite(scores).all():
        raise ValueError("non-finite yesno score")
    return scores.log_softmax(0)


class ConditionalYesNoDriver(arena.ArenaDriver):
    """Restrict the experiment to frozen evaluation. Never emit PPO records."""
    def __init__(self, *args, mode="off", **kwargs):
        super().__init__(*args, **kwargs)
        if mode not in ("off", "center", "semantic") or self.record:
            raise ValueError("invalid evaluation configuration")
        self.mode = mode

    @torch.inference_mode()
    def distribution(self, req, offer):
        actions = arena.enumerate_actions(self.eng, req)
        state, cards = arena.observe(self.eng, req, actions, action_encoding=self.action_encoding,
                                     feature_schema_version=self.feature_schema_version)
        cats = torch.tensor(arena.action_categories("yesno", actions))
        mask = torch.ones_like(cats, dtype=torch.bool)
        ids = torch.zeros_like(cats)
        lp = self.model.policy_distribution(state[None], cards[None], ids[None],
                                            categories=cats[None], mask=mask[None])[0][0]
        return actions, condition(lp, cats, mask, offer, self.model.category_head.bias, mode=self.mode)

    def answer(self, req):
        if self.record:
            raise ValueError("evaluation only")
        if (self.mode == "off" or req["t"] != "yesno" or self.model is None
                or (self.model_decisions is not None and "yesno" not in self.model_decisions)):
            return super().answer(req)
        offer = current_offer(self.eng, req)
        if offer is None:
            return super().answer(req)
        if (self.model.training or self.category_mix_eps
                or self.model.policy_arch_version != arena.POLICY_ARCH_HIERARCHICAL_V1):
            raise ValueError("requires frozen hierarchical evaluation without exploration")
        actions, lp = self.distribution(req, offer)
        index = lp.argmax() if self.greedy else torch.multinomial(lp.exp(), 1, generator=self.rng)
        self.decision_sources["yesno", "conditional_eval"] += 1
        return actions[index.item()].answer
