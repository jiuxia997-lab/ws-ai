"""Core state model for the Python Weiss Schwarz simulator.

Mirrors the C# source (Player.cs / CardZone.cs / DeckCard.cs):
  zones: deck, hand, clock, level, stock, waiting room, memory, climax, stage(5)
  card instance keeps: card id, owner, position, face, markers
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from cards import Block, Card, CardDB

ZONE_NAMES = ["deck", "hand", "clock", "level", "stock", "wr", "memory", "climax"]
STAGE_SLOTS = ["left", "mid", "right", "leftback", "rightback"]
# C# GameLocation order used in logs: leftCenter, middleCenter, rightCenter, leftBack, rightBack
STAGE_ORDER = ["left", "mid", "right", "leftback", "rightback"]


class Pos:
    STAND = "Stand"
    REST = "Rest"
    REVERSE = "Reverse"


@dataclass(eq=False)
class CardInst:
    uid: int
    card: Card
    owner: int
    pos: str = Pos.STAND
    face_up: bool = True
    rest: bool = False          # "rest" in logs means ?? (kept for compat)
    markers: Zone | None = field(default=None, repr=False)
    applied: list = field(default_factory=list)  # (effect, value)
    dont_stand: bool = False
    static_bonus: dict = field(default_factory=dict)
    extra_triggers: list[str] = field(default_factory=list)
    timed_bonuses: list[tuple[str, int, int]] = field(default_factory=list)
    static_grants: list[Block] = field(default_factory=list)
    timed_grants: list[tuple[Block, int]] = field(default_factory=list)
    temp_labels: dict[str, int] = field(default_factory=dict)
    auto_uses: dict[int, tuple[int, int]] = field(default_factory=dict)
    usage_effects: list[Block] = field(default_factory=list)
    static_grant_instances: list[tuple[CardInst, int, Block, Block]] = field(default_factory=list)
    grant_generation: int = 0
    return_exchange: tuple[CardInst, int, int] | None = field(default=None, repr=False, compare=False)
    played_from_hand_turn: int = -1
    last_revive_trigger_turn: int = -1
    on_stage: bool = False
    counter_power: int = 0
    zone: Zone | None = field(default=None, repr=False)
    previous_stage_slot: str | None = None

    def effect_usage_key(self, block: Block) -> int:
        """Use a per-card index so copied game states retain their counters."""
        for index, effect in enumerate(self.usage_effects):
            if effect is block:
                return index
        self.usage_effects.append(block)
        return len(self.usage_effects) - 1

    def bonus(self, kind: str) -> int:
        value = self.static_bonus.get(kind, 0)
        if self.timed_bonuses:
            value += sum(amount for name, amount, _ in self.timed_bonuses if name == kind)
        return value

    def power(self) -> int:
        return self.card.power + self.bonus("power") + self.counter_power

    def level(self) -> int:
        return self.card.level + self.bonus("level")

    def soul(self) -> int:
        return self.card.soul + self.bonus("soul")

    def cost(self) -> int:
        return max(0, self.card.cost + self.bonus("cost"))

    @property
    def marker_count(self) -> int:
        return self.markers.size if self.markers is not None else 0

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
    def __init__(self, name: str, host: CardInst | None = None, owner: int | None = None):
        self.name = name
        self.host = host
        self.owner = owner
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
        c.zone = self

    def remove(self, c: CardInst):
        if self.top is c:
            self.cards.pop()
        else:
            self.cards.remove(c)
        c.zone = None

    def take_top(self):
        card = self.cards.pop()
        card.zone = None
        return card

    def take_bottom(self):
        card = self.cards.pop(0)
        card.zone = None
        return card

    def count_climax(self) -> int:
        return sum(1 for c in self.cards if c.is_climax)

    def shuffle(self, rng: random.Random):
        rng.shuffle(self.cards)


class PlayerState:
    def __init__(self, idx: int, deck_cards: list[CardInst]):
        self.idx = idx
        self.own_deck_ids: frozenset[str] = frozenset(c.id for c in deck_cards)
        self.zones = {n: Zone(n, owner=idx) for n in ZONE_NAMES}
        self.stage = {s: Zone(s) for s in STAGE_SLOTS}
        self.deck.add_many = None  # noqa  (guard)
        for c in deck_cards:
            self.zones["deck"].add(c)
        self.level = 0
        self.g = 0
        self.played_names: set[str] = set()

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
        self.replay_shuffle = None
        self.rng = random.Random(seed)
        self.uid = 0
        self.cards_by_uid: dict[int, CardInst] = {}
        self.players: list[PlayerState] = []
        for i, ids in enumerate(deck_ids):
            cards = []
            for cid in ids:
                card = db.get(cid)
                cards.append(self.spawn(card, i))
            ps = PlayerState(i, cards)
            ps.deck.shuffle(self.rng)
            self.players.append(ps)
        self.turn = 0            # 0/1 player index
        self.turn_no = 0
        self.stage_revision = 0
        self.phase = "start"
        self.winner = None
        self.game_over = False
        self.attacking = None
        self.battle_opponent = None
        self.damage_zone = Zone("damage")
        self.trigger_zone = Zone("trigger")
        self.effect_zone = Zone("effect")
        self.marker_departures: list[tuple[CardInst, CardInst | None, Zone]] = []
        self.log: list[str] = []

    # ------------------------------------------------------------------
    @property
    def turn_player(self) -> PlayerState:
        return self.players[self.turn]

    @property
    def defender(self) -> PlayerState:
        return self.players[1 - self.turn]

    def shuffle(self, zone: Zone, rng: random.Random):
        if self.replay_shuffle is None:
            zone.shuffle(rng)
        else:
            self.replay_shuffle(zone)

    def top_to_bottom(self, zone: Zone):
        zone.cards.insert(0, zone.cards.pop())

    def move(self, card: CardInst, dst: Zone, face_up: bool | None = None):
        if dst.owner is not None and dst.owner != card.owner:
            dst = self.players[card.owner].zones[dst.name]
        src = card.zone
        if src is self.effect_zone and dst is not src:
            card.peek_viewer = None
        was_on_stage = card.on_stage
        on_stage = dst.name in STAGE_SLOTS
        if was_on_stage and not on_stage and card.markers is not None:
            while card.markers.size:
                marker = card.markers.top
                self.move(marker, self.players[marker.owner].wr, face_up=True)
        # Snapshot departure abilities before stage effects are cleared. Any
        # subsequent zone change invalidates this particular encore window.
        card.departure_encore = was_on_stage and dst is self.players[card.owner].wr and any(
            b.label == "Auto" and b.arg == "Encore Discard 1 IsCharacter" and not b.body
            for b in card.static_grants)
        if src is not None:
            src.remove(card)
        dst.add(card)
        card.on_stage = on_stage
        if src is not dst and ((was_on_stage and not on_stage) or (src is not None and src.name == "memory")):
            card.grant_generation += 1
        if src is not None and src.name == "marker":
            self.marker_departures.append((card, src.host, dst))
        if was_on_stage or on_stage or dst.name in ("climax", "marker", "memory") or (
                src is not None and src.name in ("climax", "marker", "memory")):
            self.stage_revision += 1
        card.previous_stage_slot = (src.name if was_on_stage and src is not None
                                    and not card.on_stage else None)
        if card.on_stage and src is self.players[card.owner].hand:
            card.played_from_hand_turn = self.turn_no
        # DeckCard.LeaveStage resets battle position before the next zone's choices.
        # Atomic stage-to-stage moves retain the old position.
        if (was_on_stage and not on_stage) or dst is self.players[card.owner].hand:
            card.pos = Pos.STAND
        if not card.on_stage:
            card.return_exchange = None
            card.counter_power = 0
            card.static_bonus.clear()
            card.extra_triggers.clear()
            card.static_grants.clear()
            card.timed_bonuses.clear()
            card.timed_grants.clear()
            card.temp_labels.clear()
            card.auto_uses.clear()
            card.usage_effects.clear()
            card.static_grant_instances.clear()
            card.played_from_hand_turn = -1
            card.last_revive_trigger_turn = -1
        if face_up is not None:
            card.face_up = face_up
        else:
            # cards in deck/hand are face down for the opponent; keep simple flags
            if dst.name in ("deck", "hand", "stock", "level", "memory"):
                card.face_up = (dst.name in ("level", "memory"))
        return dst

    def attach_marker(self, card: CardInst, host: CardInst, *, face_up: bool):
        if not host.on_stage or card is host:
            return
        if host.markers is None:
            host.markers = Zone("marker", host=host)
        self.move(card, host.markers, face_up=face_up)

    def zone_of(self, card: CardInst) -> Zone | None:
        return card.zone

    def stage_slot_of(self, card: CardInst) -> str | None:
        return card.zone.name if card.on_stage and card.zone is not None else None

    def spawn(self, card, owner_id: int) -> CardInst:
        """Create a fresh CardInst (not placed in any zone)."""
        self.uid += 1
        instance = CardInst(self.uid, card, owner_id)
        self.cards_by_uid[self.uid] = instance
        return instance
