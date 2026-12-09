"""Core state model for the Python Weiss Schwarz simulator.

Mirrors the C# source (Player.cs / CardZone.cs / DeckCard.cs):
  zones: deck, hand, clock, level, stock, waiting room, memory, climax, stage(5)
  card instance keeps: card id, owner, position, face, markers
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from cards import Card, CardDB

ZONE_NAMES = ["deck", "hand", "clock", "level", "stock", "wr", "memory", "climax"]
STAGE_SLOTS = ["left", "mid", "right", "leftback", "rightback"]
# C# GameLocation order used in logs: leftCenter, middleCenter, rightCenter, leftBack, rightBack
STAGE_ORDER = ["left", "mid", "right", "leftback", "rightback"]


class Pos:
    STAND = "Stand"
    REST = "Rest"
    REVERSE = "Reverse"


@dataclass
class CardInst:
    uid: int
    card: Card
    owner: int
    pos: str = Pos.STAND
    face_up: bool = True
    rest: bool = False          # "rest" in logs means ?? (kept for compat)
    markers: int = 0
    applied: list = field(default_factory=list)  # (effect, value)
    dont_stand: bool = False
    static_bonus: dict = field(default_factory=dict)
    temp_bonus: dict = field(default_factory=dict)
    temp_turn: int = -1
    on_stage: bool = False

    def power(self) -> int:
        return self.card.power + self.static_bonus.get("power", 0) + self.temp_bonus.get("power", 0)

    def level(self) -> int:
        return self.card.level + self.static_bonus.get("level", 0) + self.temp_bonus.get("level", 0)

    def soul(self) -> int:
        return self.card.soul + self.static_bonus.get("soul", 0) + self.temp_bonus.get("soul", 0)

    @property
    def id(self) -> str:
        return self.card.id

    @property
    def is_climax(self) -> bool:
        return self.card.cat == "Climax"

    @property
    def is_character(self) -> bool:
        return self.card.cat == "Character"

    @property
    def is_event(self) -> bool:
        return self.card.cat == "Event"


class Zone:
    def __init__(self, name: str):
        self.name = name
        self.cards: list[CardInst] = []

    def __len__(self):
        return len(self.cards)

    @property
    def size(self) -> int:
        return len(self.cards)

    @property
    def top(self):
        return self.cards[-1] if self.cards else None

    @property
    def bottom(self):
        return self.cards[0] if self.cards else None

    def add(self, c: CardInst):
        self.cards.append(c)

    def remove(self, c: CardInst):
        self.cards.remove(c)

    def take_top(self):
        return self.cards.pop()

    def take_bottom(self):
        return self.cards.pop(0)

    def count_climax(self) -> int:
        return sum(1 for c in self.cards if c.is_climax)

    def shuffle(self, rng: random.Random):
        rng.shuffle(self.cards)


class PlayerState:
    def __init__(self, idx: int, deck_cards: list[CardInst]):
        self.idx = idx
        self.zones = {n: Zone(n) for n in ZONE_NAMES}
        self.stage = {s: Zone(s) for s in STAGE_SLOTS}
        self.deck.add_many = None  # noqa  (guard)
        for c in deck_cards:
            self.zones["deck"].add(c)
        self.level = 0
        self.g = 0

    @property
    def deck(self) -> Zone:
        return self.zones["deck"]

    @property
    def hand(self) -> Zone:
        return self.zones["hand"]

    @property
    def clock(self) -> Zone:
        return self.zones["clock"]

    @property
    def level_zone(self) -> Zone:
        return self.zones["level"]

    @property
    def stock(self) -> Zone:
        return self.zones["stock"]

    @property
    def wr(self) -> Zone:
        return self.zones["wr"]

    @property
    def memory(self) -> Zone:
        return self.zones["memory"]

    @property
    def climax(self) -> Zone:
        return self.zones["climax"]

    def all_stage_cards(self):
        for s in STAGE_ORDER:
            z = self.stage[s]
            if len(z):
                yield z.top

    def center_stage(self):
        for s in ["left", "mid", "right"]:
            z = self.stage[s]
            if len(z):
                yield z.top

    def back_stage(self):
        for s in ["leftback", "rightback"]:
            z = self.stage[s]
            if len(z):
                yield z.top

    def facing(self, slot: str):
        """Opponent's character facing the given slot (mirror mapping)."""
        m = {"left": "right", "mid": "mid", "right": "left",
             "leftback": "rightback", "rightback": "leftback"}
        z = self.stage[m[slot]]
        return z.top if len(z) else None

    def snapshot(self) -> dict:
        """Same shape as the plugin's me/op JSON."""
        hand = [c.id for c in self.hand.cards]
        stage = []
        for s in STAGE_ORDER:
            z = self.stage[s]
            stage.append(z.top.id if len(z) else "")
        return {
            "lv": self.level,
            "clk": self.clock.size,
            "stk": self.stock.size,
            "hnd": self.hand.size,
            "dk": self.deck.size,
            "wr": self.wr.size,
            "mem": self.memory.size,
            "clx": self.climax.size,
            "combo": 0,
            "stkid": [c.id for c in self.stock.cards],
            "stkclimax": self.stock.count_climax(),
            "dkclimax": self.deck.count_climax(),
            "hand": hand,
            "stage": stage,
        }


class GameState:
    def __init__(self, db: CardDB, deck_ids: list[list[str]], seed: int = 0):
        self.db = db
        self.rng = random.Random(seed)
        self.uid = 0
        self.players: list[PlayerState] = []
        for i, ids in enumerate(deck_ids):
            cards = []
            for cid in ids:
                card = db.get(cid)
                self.uid += 1
                cards.append(CardInst(self.uid, card, i))
            ps = PlayerState(i, cards)
            ps.deck.shuffle(self.rng)
            self.players.append(ps)
        self.turn = 0            # 0/1 player index
        self.turn_no = 0
        self.phase = "start"
        self.winner = None
        self.game_over = False
        self.attacking = None
        self.battle_opponent = None
        self.damage_zone = Zone("damage")
        self.trigger_zone = Zone("trigger")
        self.log: list[str] = []

    # ------------------------------------------------------------------
    @property
    def turn_player(self) -> PlayerState:
        return self.players[self.turn]

    @property
    def defender(self) -> PlayerState:
        return self.players[1 - self.turn]

    def move(self, card: CardInst, dst: Zone, face_up: bool | None = None):
        src = self.zone_of(card)
        if src is not None:
            src.remove(card)
        dst.add(card)
        if face_up is not None:
            card.face_up = face_up
        else:
            # cards in deck/hand are face down for the opponent; keep simple flags
            if dst.name in ("deck", "hand", "stock", "level", "memory"):
                card.face_up = (dst.name in ("level", "memory"))

    def zone_of(self, card: CardInst) -> Zone | None:
        p = self.players[card.owner]
        for z in p.zones.values():
            if card in z.cards:
                return z
        for s in STAGE_ORDER:
            if card in p.stage[s].cards:
                return p.stage[s]
        if card in self.damage_zone.cards:
            return self.damage_zone
        if card in self.trigger_zone.cards:
            return self.trigger_zone
        return None

    def stage_slot_of(self, card: CardInst) -> str | None:
        p = self.players[card.owner]
        for s in STAGE_ORDER:
            if card in p.stage[s].cards:
                return s
        return None

    def spawn(self, card, owner_id: int) -> CardInst:
        """Create a fresh CardInst (not placed in any zone)."""
        self.uid += 1
        return CardInst(self.uid, card, owner_id)
