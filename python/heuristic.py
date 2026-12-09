"""Heuristic overrides distilled from player advice.

Rules (all optional, only applied to the human-controlled player):

1. refresh-accel: when the deck is nearly empty and clock (damage) has cards,
   prefer YES on "use a draw/search effect" questions.  Refreshing earlier
   keeps the clock cards out of the waiting room, so the refreshed deck has a
   higher climax density.
2. hold-refresh: when the deck is down to its last card, say NO to optional
   draw effects, so a climax played this turn reaches the waiting room before
   the refresh happens.
3. spend-stock: stock cards are paid in order and cannot be chosen directly.
   When the stock contains a climax card, prefer plays that spend the most
   stock (so the climax eventually leaves the stock and does not clog it).

Effect classification is read from the game's card data: a card is "draw-like"
when its effect block contains DrawCard / SearchDeck / "Peek Deck" /
"SearchLocationForTargets ... Deck" / "TargetTop Deck".
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

OP_DRAW = re.compile(r"DrawCard|SearchDeck|Peek Deck|SearchLocationForTargets .*Deck|TargetTop Deck")
OP_PURE_DRAW = re.compile(r"DrawCard")
CARD_START = re.compile(r"^(Character|Event|Climax):\s*(\S+)")


def index_cards(card_dirs: list[Path]) -> dict[str, dict]:
    index: dict[str, dict] = {}
    for root in card_dirs:
        for path in root.rglob("CardData.txt"):
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            cur_id = None
            block: list[str] = []
            cat = ""
            for line in lines:
                m = CARD_START.match(line.strip())
                if m:
                    if cur_id:
                        body = "\n".join(block)
                        index[cur_id] = {
                            "draw": bool(OP_DRAW.search(body)),
                            "pure": bool(OP_PURE_DRAW.search(body)),
                            "cat": cat,
                        }
                    cur_id = m.group(2)
                    cat = m.group(1)
                    block = []
                elif line.strip() == "EndCard":
                    if cur_id:
                        body = "\n".join(block)
                        index[cur_id] = {
                            "draw": bool(OP_DRAW.search(body)),
                            "pure": bool(OP_PURE_DRAW.search(body)),
                            "cat": cat,
                        }
                    cur_id = None
                    block = []
                elif cur_id:
                    block.append(line)
    return index


class Heuristic:
    def __init__(
        self,
        index: dict[str, dict],
        low_deck: int = 10,
        hold: bool = True,
        accel: bool = True,
        spend: bool = True,
        dense_hold: float = 0.25,
        sparse_push: float = 0.10,
    ):
        self.index = index
        self.low_deck = low_deck
        self.hold = hold
        self.accel = accel
        self.spend = spend
        self.dense_hold = dense_hold
        self.sparse_push = sparse_push
        self.fired: dict[str, int] = {}

    def stock_has_climax(self, me: dict) -> bool:
        for cid in me.get("stkid") or ():
            if self.index.get(cid, {}).get("cat") == "Climax":
                return True
        return False

    def apply(self, req: dict, teacher: list[int]) -> list[int]:
        t = req.get("t")
        me = req.get("me") or {}
        if self.spend and t == "add_hand" and self.stock_has_climax(me):
            opt = req.get("opt") or []
            cards = req.get("cards") or []
            if opt:
                best = max(opt, key=lambda i: (cards[i].get("co") or 0) if 0 <= i < len(cards) else 0)
                if cards and 0 <= best < len(cards) and (cards[best].get("co") or 0) > 0:
                    self.fired["spend"] = self.fired.get("spend", 0) + 1
                    return [best]
        meta = req.get("meta") or ""
        if t not in ("yesno", "use_effect") or not meta:
            return teacher
        info = self.index.get(meta)
        if not info or not info.get("draw"):
            return teacher
        dk = int(me.get("dk") or 0)
        clk = int(me.get("clk") or 0)
        dens = (me.get("dkclimax") or 0) / dk if dk else 0.2
        if t == "yesno" and info.get("pure"):
            # Short-term deck management (see RULES.md 12): do not push a
            # climax-rich deck, do push a climax-starved one towards refresh.
            if self.dense_hold and dens >= self.dense_hold and dk >= 8:
                self.fired["denshold"] = self.fired.get("denshold", 0) + 1
                return [0]
            if self.sparse_push and dens <= self.sparse_push and dk >= 12:
                self.fired["denspush"] = self.fired.get("denspush", 0) + 1
                return [1]
        if self.hold and t == "yesno" and dk <= 1:
            self.fired["hold"] = self.fired.get("hold", 0) + 1
            return [0]
        if self.accel and t == "yesno" and dk <= self.low_deck and clk >= 1:
            self.fired["accel"] = self.fired.get("accel", 0) + 1
            return [1]
        return teacher
