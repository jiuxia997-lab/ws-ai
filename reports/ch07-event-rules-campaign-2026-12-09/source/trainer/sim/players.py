"""Drivers that answer engine decision requests.

A driver receives the raw request produced by rules.py / effects.py and returns
an answer (list of indices, a string, a dict, a bool ...).

* HeuristicDriver: rule-of-thumb policy used as baseline and as teacher fallback.
* PolicyDriver: uses the BC scorer (trainer/python/policy.py) for the card-selection
  decision types, and the heuristic for everything else (macro choices, yes/no ...).
"""
from __future__ import annotations

import sys
from pathlib import Path

from state import Pos

SIM = Path(__file__).resolve().parent
PY = SIM.parent / "python"
if str(PY) not in sys.path:
    sys.path.insert(0, str(PY))

import encode  # noqa: E402


def uid_map(engine):
    return engine.gs.cards_by_uid


class HeuristicDriver:
    name = "heuristic"

    def __init__(self, engine):
        self.eng = engine

    # -- helpers -------------------------------------------------------
    def _inst(self, engine, raw, i):
        uids = raw.get("uids") or []
        if i < len(uids):
            return uid_map(engine).get(uids[i])
        return None

    def _lowest(self, engine, raw):
        best, bi = None, 0
        for i in range(len(raw.get("uids") or [])):
            c = self._inst(engine, raw, i)
            if c is None:
                continue
            key = (1 if c.is_climax else 0, c.power())
            if best is None or key < best:
                best, bi = key, i
        return bi

    # -- main ----------------------------------------------------------
    def answer(self, raw):
        eng = self.eng
        t = raw.get("t")
        if t == "mulligan":
            cards = uid_map(eng)
            return [i for i, uid in enumerate(raw.get("uids") or [])
                    if cards[uid].card.level > 0 or cards[uid].is_event]
        if t == "level":
            return [self._lowest(eng, raw)]
        if t == "clock":
            return [self._lowest(eng, raw)]
        if t == "climax_play":
            return [0] if raw.get("uids") else []
        if t == "attack_choice":
            return [0]
        if t == "attack_mode":
            p = eng.gs.players[int(raw["p"]) - 1]
            o = eng.gs.players[1 - p.idx]
            atk = None
            for s, c in ((s, c) for s in p.stage for c in p.stage[s].cards):
                if c.id == raw.get("attacker"):
                    atk = c
                    break
            fac = None
            for s in o.stage:
                for c in o.stage[s].cards:
                    if c.id == raw.get("facing"):
                        fac = c
                        break
            if atk is not None and fac is not None:
                return "side" if atk.power() < fac.power() else "frontal"
            return "frontal"
        if t == "counter":
            needed = raw["power_needed"]
            cards = uid_map(eng)
            affordable = [(cards[uid].cost(), cards[uid].card.backup_power, i)
                          for i, uid in enumerate(raw["uids"])
                          if needed > 0 and cards[uid].card.backup_power >= needed]
            if affordable:
                return [min(affordable)[2]]
            events = [i for i, uid in enumerate(raw["uids"]) if cards[uid].is_event and not cards[uid].cost()]
            return events[:1]
        if t == "encore":
            card = self._inst(eng, raw, 0)
            return card is not None and card.card.level >= 2
        if t == "slot_place":
            return (raw["empty_slots"] or raw["slots"])[0]
        if t == "end_discard":
            n = int(raw.get("amt") or 0)
            order = sorted(range(len(raw.get("uids") or [])),
                           key=lambda i: (self._inst(eng, raw, i).power()
                                          if self._inst(eng, raw, i) else 0))
            return order[:n]
        if t == "yesno":
            return not raw.get("meta", "").startswith("Choice:")
        if t == "number":
            opponent = eng.gs.players[2 - int(raw["p"])]
            damage_to_finish = 28 - 7 * opponent.level - opponent.clock.size
            return min(raw["maximum"], max(raw["minimum"], damage_to_finish))
        if t == "choose":
            n = int(raw.get("amt") or 1)
            return list(range(min(n, len(raw.get("ids") or []))))
        if t == "multi":
            return [0]
        if t == "main_action":
            return self._main_action(raw)
        return None

    def _main_action(self, raw):
        eng = self.eng
        p = eng.gs.players[int(raw["p"]) - 1]
        acts = raw.get("acts") or []
        for action in acts:
            if action["kind"] != "use_act":
                continue
            source = p.stage[action["slot"]].top
            if source.id == "RZ/S55-E065" and p.deck.size + p.wr.size > 5:
                return action
            if source.id == "RZ/SE35-E08" and source.pos != Pos.STAND and p.deck.size:
                return action
        best, best_key = None, (-1, -1)
        slot_order = {"mid": 0, "left": 1, "right": 2}
        for a in acts:
            if a.get("kind") != "play_char":
                continue
            if p.stage[a["slot"]].size:
                continue
            hand = p.hand.cards
            if a["hand"] >= len(hand):
                continue
            c = hand[a["hand"]]
            if c.card.cost > p.stock.size:
                continue
            key = (c.power() + c.level() * 500, -slot_order.get(a.get("slot"), 9))
            if key > best_key:
                best, best_key = a, key
        return best if best else {"kind": "pass"}


class PolicyDriver(HeuristicDriver):
    name = "policy"

    def __init__(self, engine, gate=0.6, player=1):
        super().__init__(engine)
        self.gate = gate
        self.player = player
        import policy
        self.policy = policy

    def answer(self, raw):
        req = encode.build(self.eng, raw)
        teacher = self._teacher(raw)
        req["teacher"] = teacher
        t = req.get("t")
        if t in self.policy.features.CARD_TYPES and req.get("cards"):
            try:
                return self.policy.choose_action(req, model_player=self.player,
                                                 gate=self.gate)
            except Exception as e:
                print("[policy-driver] fallback:", e, flush=True)
        return super().answer(raw)

    def _teacher(self, raw):
        t = raw.get("t")
        if t in ("mulligan", "level", "clock", "climax_play", "attack_choice", "end_discard"):
            ans = super().answer(raw)
            if isinstance(ans, list):
                return ans
        return []
