"""Universal Online Within-Turn AlphaZero Search for Real-Time CH-0.7 Play (R172).

Reconstructs an exact, imperfect-information determinized Python `GameState` snapshot directly
from CH-0.7 native `decision` JSON frames (public-zone extension supported,
100% universal across all decks), then runs K independent hidden-deck determinized within-turn
rollouts via `Engine.play_turn_from(...)` and scores end-of-turn states with the neural Value
Network (`model.critic(model.critic_encoder(s))`).

Design guarantees:
- 0% weak teacher / 0% HeuristicDriver (`ZERO_TEACHER_SCOPE`).
- 0% hidden-deck peeking (unseen deck/stock/hand cards are freshly shuffled per determinization).
- Anti-saturation candidate proposal: always evaluates `pass`/`skip` AND top `play_char` /
  front-row `move` alongside policy top-K so premature `p(pass)=0.999` cannot hide from search.
- Fail-safe fallback: any unmatched/unusual frame falls back cleanly to neural prior argmax.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from pathlib import Path
import random
import time
import torch

import arena
import cards
import rules
from state import CardInst, GameState, Pos, STAGE_ORDER
import training_gate as g

PHASE_FOR_DECISION = {
    "clock": "Clock",
    "main_action": "Main",
    "climax_play": "Climax",
    "attack_choice": "Attack",
    "attack_mode": "Attack",
}

FRONT_SLOTS = ("left", "mid", "right")
COLOR_BITS = {"Y": 1, "G": 2, "R": 4, "B": 8}


def load_deck_ids(path: Path) -> list[str]:
    ids = []
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("//") or s.lower() == "cards":
            continue
        ids.append(s)
    return ids


class LegalStockTracker:
    """Bottom to top. Never consult stock identities to repair a gap."""
    def __init__(self):
        self.entries = []

    def reset(self, size=0):
        self.entries = [None] * size

    def push(self, public_id=None):
        self.entries.append(public_id)

    def pay(self):
        return self.entries.pop() if self.entries else None

    def snapshot(self, size):
        if size != len(self.entries):
            self.reset(size)
        return self.entries.copy()


class TrackedState(g.ObservedState):
    def __init__(self, *args, **kwargs):
        self.trackers = [LegalStockTracker(), LegalStockTracker()]
        super().__init__(*args, **kwargs)

        self.free_targets = {}
        # Bottom-to-top slots, tracked independently for each observer.
        self.known_decks = [[[None] * p.deck.size for p in self.players] for _ in self.players]

    def remember_position(self, card, index, viewer):
        for seat, decks in enumerate(self.known_decks):
            if viewer is None or viewer == seat:
                decks[card.owner][index] = (card.uid, card.id)

    def remember_reorder(self, owner, targets):
        for viewer, decks in enumerate(self.known_decks):
            for i, card in enumerate(owner.deck.cards):
                if card.uid in targets:
                    decks[owner.idx][i] = (card.uid, card.id) if viewer == owner.idx else None

    def top_to_bottom(self, zone):
        super().top_to_bottom(zone)
        if zone.name == "deck":
            for decks in self.known_decks:
                slots = decks[zone.owner]
                slots.insert(0, slots.pop())
        if zone.name == "stock":
            tracker = self.trackers[zone.owner]
            tracker.entries.insert(0, tracker.pay())

    def shuffle(self, zone, rng):
        super().shuffle(zone, rng)
        if zone.name == "deck":
            for decks in self.known_decks:
                decks[zone.owner] = [None] * zone.size
        if zone.name == "stock":
            self.trackers[zone.owner].reset(zone.size)

    def move(self, card, dst, face_up=None):
        src = card.zone
        player = self.players[card.owner]
        tracker = self.trackers[card.owner]
        leaving = src is player.stock
        top = leaving and src.top is card
        public = (src is self.trigger_zone or card.on_stage or
                  (src is self.effect_zone and card.face_up) or
                  src in (player.wr, player.level_zone, player.clock, player.climax) or
                  (src is player.memory and card.face_up))
        known = card.id if dst is player.stock and public else None
        if src is player.deck:
            free = self.free_targets.pop(card, None)
            for seat, decks in enumerate(self.known_decks):
                slots = decks[player.idx]
                if free is not None:
                    # Any compatible offset could have disappeared. Only
                    # positions outside that interval are still certain.
                    visible = seat == free[1] or dst in (player.wr, player.clock, player.level_zone,
                                                        player.climax, *player.stage.values()) or (
                        face_up is True and dst in (self.effect_zone, player.memory))
                    possible = [i for i, known_card in enumerate(slots)
                                if not visible or known_card is None or known_card[1] == card.id]
                    if not possible:
                        raise ValueError("search contradicts known deck")
                    lo, hi = possible[0], possible[-1]
                    slots[lo:hi + 1] = [None] * (hi - lo)
                elif src.top is card:
                    slots.pop()
                elif src.bottom is card:
                    slots.pop(0)
                else:
                    # A removal from an unspecified interior position does
                    # not grant the observer the removed card's offset.
                    decks[player.idx] = [None] * (src.size - 1)
        viewer = getattr(card, "peek_viewer", None)
        private = src is player.hand
        result = super().move(card, dst, face_up)
        if card.zone is player.deck:
            for seat, decks in enumerate(self.known_decks):
                visible = public or viewer == seat or (private and seat == player.idx)
                decks[player.idx].append((card.uid, card.id) if visible else None)
        if leaving:
            if top:
                tracker.pay()
            else:
                tracker.reset(player.stock.size)
        if card.zone is player.stock:
            tracker.push(known)
        return result


def sample_replay_world(eng, req, deck_ids, seed):
    """Re-deal unknown slots on a disposable prefix replay before branching.

    Preserve handles held by suspended effect generators. Never use their hidden
    card definitions as the sampling pool. Only legal selection menus can pin
    a particular unknown object, and those menus do not reveal deck order.
    """
    gs = eng.gs
    observer = req["p"] - 1
    rng = random.Random(seed)
    offered = {}
    if req["t"] == "choose":
        offered = dict(zip(req.get("uids", []), req.get("ids", []), strict=True))
        if len(offered) != len(req.get("uids", [])):
            raise PublicFrameMismatch("duplicate offered identity")
    context = getattr(eng, "_replay_choice", None)
    check = None
    if context:
        chooser, picked, check, menu = context
        if chooser != observer or list(offered.items()) != [(c.uid, c.id) for c in menu]:
            raise PublicFrameMismatch("suspended menu mismatch")
        offered.update((c.uid, c.id) for c in picked)
    found = set()
    for player, ids in zip(gs.players, deck_ids, strict=True):
        pool = Counter(gs.db.get(cid).id for cid in ids)
        unknown = []
        def allocate(card, known=None):
            if card.uid in offered:
                if card.uid in found or offered[card.uid] != card.id:
                    raise PublicFrameMismatch("invalid offered identity")
                found.add(card.uid)
                known = offered[card.uid]
            if known is None:
                unknown.append(card)
            else:
                pool[known] -= 1

        for zone in (player.clock, player.level_zone, player.climax, player.wr):
            for card in zone.cards:
                allocate(card, card.id)
        for card in player.hand.cards:
            allocate(card, card.id if player.idx == observer else None)
        for slot in STAGE_ORDER:
            for card in player.stage[slot].cards:
                allocate(card, card.id)
                if card.markers:
                    for marker in card.markers.cards:
                        allocate(marker, marker.id if marker.face_up else None)
        for card in player.memory.cards:
            allocate(card, card.id if card.face_up else None)
        remembered = gs.trackers[player.idx].snapshot(player.stock.size)
        for card, known in zip(player.stock.cards, remembered, strict=True):
            allocate(card, known)
        for zone in (gs.trigger_zone, gs.damage_zone, gs.effect_zone):
            for card in zone.cards:
                if card.owner == player.idx:
                    visible = (zone is not gs.effect_zone or card.face_up
                               or getattr(card, "peek_viewer", None) == observer)
                    if zone is gs.effect_zone and not visible and card.uid not in offered:
                        raise PublicFrameMismatch("unresolved private effect context")
                    allocate(card, card.id if visible else None)
        slots = gs.known_decks[observer][player.idx]
        if len(slots) != player.deck.size:
            raise PublicFrameMismatch("stale deck knowledge")
        handles = {c.uid: c for c in player.deck.cards}
        for entry in slots:
            if entry is not None:
                uid, cid = entry
                if uid not in handles or handles[uid].id != cid:
                    raise PublicFrameMismatch("missing remembered card")
                handles.pop(uid)
        # Neither the input deck order nor the caller's menu order may
        # affect the seeded placement of free handles.
        free = sorted(handles.values(), key=lambda c: c.uid)
        rng.shuffle(free)
        for i, entry in enumerate(slots):
            card = free.pop() if entry is None else gs.cards_by_uid[entry[0]]
            player.deck.cards[i] = card
            allocate(card, None if entry is None else entry[1])
        if any(n < 0 for n in pool.values()) or sum(pool.values()) != len(unknown):
            raise PublicFrameMismatch("unaccounted replay zone or impossible visible cards")
        samples = sorted(pool.elements())
        rng.shuffle(samples)
        if check is not None and check[1] is player.deck:
            # A complete filtered deck menu is also negative evidence. Draw
            # unoffered deck slots only from non-matching remaining copies.
            deck_slots = [c for c in unknown if c.zone is player.deck]
            other = [c for c in unknown if c.zone is not player.deck]
            allowed, excluded = [], []
            for cid in samples:
                probe = CardInst(-1, gs.db.get(cid), player.idx, zone=player.deck, face_up=False)
                (excluded if check[2](probe) else allowed).append(cid)
            if len(allowed) < len(deck_slots):
                raise PublicFrameMismatch("impossible filtered deck menu")
            residual = allowed[len(deck_slots):] + excluded
            rng.shuffle(residual)
            samples = allowed[:len(deck_slots)] + residual
            unknown = deck_slots + other
        for card, cid in zip(unknown, samples, strict=True):
            replacement = CardInst(card.uid, gs.db.get(cid), player.idx, zone=card.zone, face_up=False)
            vars(card).update(vars(replacement))
    if found != offered.keys():
        raise PublicFrameMismatch("missing offered instance")
    gs.rng = random.Random(seed + 7)
    eng.rng = random.Random(seed + 13)
    gs.stage_revision += 1
    eng.recompute_static()
    for player, slots in zip(gs.players, gs.known_decks[observer], strict=True):
        if any(entry is not None and entry != (c.uid, c.id)
               for entry, c in zip(slots, player.deck.cards, strict=True)):
            raise PublicFrameMismatch("revealed deck position changed")
    if check is not None and {c.uid for c in check[0]()} != set(offered):
        raise PublicFrameMismatch("resampled world contradicts search filter")


class SimulationFrame(dict):
    """Keep simulator continuations local. Never execute grants from wire JSON."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Historical pickles lack this attribute. Never infer capabilities from JSON.
        self.act_schema = 1


def _usage(card, blocks):
    by_id = {id(b): card.auto_uses[i] for i,b in enumerate(card.usage_effects) if i in card.auto_uses}
    return [(i, by_id[id(b)]) for i,b in enumerate(blocks) if id(b) in by_id]


def capture_stage(player):
    snapshot = []
    for slot in STAGE_ORDER:
        c = player.stage[slot].top
        if c is None:
            snapshot.append(None)
            continue
        exchange = None
        if c.return_exchange:
            source,generation,turn = c.return_exchange
            if source.zone is player.memory and source.face_up and source.grant_generation == generation:
                public = [m for m in player.memory.cards if m.face_up]
                exchange = (public.index(source),source.id,turn)
        snapshot.append(dict(cid=c.id, exchange=exchange, timed_bonuses=list(c.timed_bonuses),
                             timed_grants=deepcopy(c.timed_grants), temp_labels=dict(c.temp_labels),
                             played_from_hand_turn=c.played_from_hand_turn, dont_stand=c.dont_stand,
                             last_revive_trigger_turn=c.last_revive_trigger_turn, counter_power=c.counter_power,
                             printed=_usage(c, c.card.blocks),
                             granted=_usage(c, [b for b,_ in c.timed_grants]),
                             continuous=[(i, deepcopy(c.static_grants[i]), used)
                                         for i,used in _usage(c, c.static_grants)]))
    return snapshot


def _restore_stage(player, snapshot, *, continuous):
    for slot, saved in zip(STAGE_ORDER, snapshot, strict=True):
        c = player.stage[slot].top
        if saved is None and c is None:
            continue
        if not saved or c is None or c.id != saved["cid"]:
            raise PublicFrameMismatch("stage continuation mismatch")
        if continuous:
            for i, expected, used in saved["continuous"]:
                if i >= len(c.static_grants) or c.static_grants[i] != expected:
                    raise PublicFrameMismatch("continuous grant mismatch")
                c.auto_uses[c.effect_usage_key(c.static_grants[i])] = used
            continue
        for key in ("played_from_hand_turn", "last_revive_trigger_turn", "counter_power", "dont_stand"):
            setattr(c, key, saved[key])
        if saved.get("exchange"):
            i,cid,turn = saved["exchange"]
            public = [m for m in player.memory.cards if m.face_up]
            if i >= len(public) or public[i].id != cid:
                raise PublicFrameMismatch("exchange continuation mismatch")
            c.return_exchange = (public[i],public[i].grant_generation,turn)
        c.timed_bonuses = list(saved["timed_bonuses"])
        c.temp_labels = dict(saved["temp_labels"])
        c.timed_grants = deepcopy(saved["timed_grants"])
        for i, used in saved["printed"]:
            c.auto_uses[c.effect_usage_key(c.card.blocks[i])] = used
        for i, used in saved["granted"]:
            c.auto_uses[c.effect_usage_key(c.timed_grants[i][0])] = used


def _complete_public_player(gs, player, pool, pub, rng, *, own, pending=None):
    if pending is not None:
        for zone, ids in ((gs.trigger_zone, pending.trigger), (gs.effect_zone, pending.peek)):
            for cid in ids:
                zone.add(_pop_card_by_id(pool, cid, player.idx))
    """Lock public instances first, then sample all unknown slots without replacement."""
    owner = player.idx
    player.level = pub.get("lv", len(pub.get("lv_cards", [])))
    for name, count, zone in (("lv_cards", "lv", player.level_zone),
                              ("clk_cards", "clk", player.clock),
                              ("wr_cards", "wr", player.wr),
                              ("clx_cards", "clx", player.climax)):
        ids = pub.get(name) or []
        if len(ids) != pub.get(count, len(ids)):
            raise PublicFrameMismatch(f"inconsistent {name}")
        for cid in ids:
            zone.add(_pop_card_by_id(pool, cid, owner))

    memory = pub.get("mem_cards") or []
    hidden = pub.get("mem", len(memory)) - len(memory)
    if hidden < 0:
        raise PublicFrameMismatch("memory underflow")
    for cid in memory:
        player.memory.add(_pop_card_by_id(pool, cid, owner))

    markers = pub.get("stage_markers", [[] for _ in STAGE_ORDER])
    if not isinstance(markers, list) or len(markers) != len(STAGE_ORDER):
        raise PublicFrameMismatch("invalid marker layout")
    slots = []
    for name, entries in zip(STAGE_ORDER, markers):
        host = player.stage[name].top
        if not isinstance(entries, list) or (entries and host is None):
            raise PublicFrameMismatch("invalid marker host")
        for cid in entries:
            slots.append((host, _pop_card_by_id(pool, cid, owner) if cid else None))

    size = pub.get("stk", 0)
    known = pub.get("known_stock", [None] * size)
    if not isinstance(known, list) or len(known) != size:
        raise PublicFrameMismatch("stock count mismatch")
    reserved = [_pop_card_by_id(pool, cid, owner) if cid else None for cid in known]
    hand = pub.get("hnd", player.hand.size)
    if own and hand != player.hand.size:
        raise PublicFrameMismatch("private hand incomplete")
    need = hidden + sum(c is None for _, c in slots) + reserved.count(None) + (0 if own else hand)
    if hand < 0 or need > len(pool) or pub.get("dk", len(pool)-need) != len(pool)-need:
        raise PublicFrameMismatch("deck multiset does not fit public counts")
    positions = pub.get("known_deck", [None] * (len(pool)-need))
    if getattr(pending, 'revealed', None):
        if not own or not positions or positions[-1] is not None:
            raise PublicFrameMismatch("unexpected public reveal")
        positions = [*positions[:-1], pending.revealed]
    if len(positions) != len(pool)-need:
        raise PublicFrameMismatch("deck knowledge size mismatch")
    fixed = [_pop_card_by_id(pool, cid, owner) if cid else None for cid in positions]
    rng.shuffle(pool)
    for card in reserved:
        instance = card if card is not None else pool.pop()
        instance.face_up = False
        player.stock.add(instance)
    for _ in range(hidden):
        instance = pool.pop()
        instance.face_up = False
        player.memory.add(instance)
    for host, card in slots:
        gs.attach_marker(card if card is not None else pool.pop(), host, face_up=card is not None)
    if not own:
        for _ in range(hand):
            instance = pool.pop()
            instance.face_up = False
            player.hand.add(instance)
    for card in fixed:
        instance = card if card is not None else pool.pop()
        instance.face_up = False
        player.deck.add(instance)


def _slot_from_index(idx) -> str | None:
    if type(idx) is int and 0 <= idx < len(STAGE_ORDER):
        return STAGE_ORDER[idx]
    return None


class CandidateMismatch(ValueError):
    """A rollout cannot replay the requested decision exactly."""


class PublicFrameMismatch(ValueError):
    """Public zones exceed the registered deck. Never invent a new instance."""


def _pop_card_by_id(pool: list[CardInst], card_id: str, owner: int) -> CardInst:
    for i, c in enumerate(pool):
        if c.id == card_id:
            return pool.pop(i)
    raise PublicFrameMismatch(f"seat {owner + 1} public card absent from deck multiset: {card_id}")


def _pop_n(pool: list[CardInst], n: int, pred=None) -> list[CardInst]:
    out = []
    if n <= 0:
        return out
    if pred is not None:
        rem = []
        for c in pool:
            if len(out) < n and pred(c):
                out.append(c)
            else:
                rem.append(c)
        pool[:] = rem
    while len(out) < n and pool:
        out.append(pool.pop())
    return out


def _infer_stage_positions(frame: dict) -> dict[str, str]:
    """Extract known stage positions (Stand/Rest/Reverse) from frame['cards'] metadata."""
    pos_map = {}
    acts = frame.get("actions") or []
    f_cards = frame.get("cards") or []
    for act, cinfo in zip(acts, f_cards):
        if not isinstance(cinfo, dict):
            continue
        sl = _slot_from_index(act.get("slot"))
        if sl is None:
            continue
        if act.get("kind") in ("move", "use_act", "attack_choice"):
            if cinfo.get("rest") or cinfo.get("pos") == 1:
                pos_map[sl] = Pos.REST
            elif cinfo.get("pos") == 2:
                pos_map[sl] = Pos.REVERSE
            elif cinfo.get("arenaStand") == 1 or cinfo.get("pos") == 0:
                pos_map[sl] = Pos.STAND
    return pos_map


def reconstruct_game_state(
    db: cards.CardDB,
    frame: dict,
    me_deck_ids: list[str],
    op_deck_ids: list[str],
    det_seed: int,
) -> tuple[GameState, rules.Engine, int]:
    """Reconstruct a determinized Python GameState + Engine from a live CH-0.7 decision frame."""
    return _restore_world(db, frame, me_deck_ids, op_deck_ids, det_seed, None)


def _restore_world(db, frame, me_deck_ids, op_deck_ids, det_seed, pending):
    seat = int(frame["p"])  # 1 or 2
    me_idx = seat - 1
    op_idx = 1 - me_idx
    me_pub = frame["me"]
    op_pub = frame["op"]
    if not isinstance(frame, SimulationFrame) and any("known_deck" in x for x in (me_pub,op_pub)):
        raise PublicFrameMismatch("unverified deck observation")
    if pending is None and (any(view.get("trigger_cards") or view.get("scry_count") for view in (me_pub, op_pub))
            or (frame.get("sync") or {}).get("effect")):
        raise PublicFrameMismatch("suspended native effect is not a searchable root")
    arena_info = frame.get("arena") or {}

    me_cards = sorted(me_deck_ids)
    op_cards = sorted(op_deck_ids)
    decks_by_seat = [None, None]
    decks_by_seat[me_idx] = me_cards
    decks_by_seat[op_idx] = op_cards

    state_type = TrackedState if getattr(pending, 'revealed', None) else g.ObservedState
    gs = state_type(db, decks_by_seat, seed=det_seed)
    gs.moves = []
    rng = random.Random(det_seed)

    # --- Populate ME ---
    p_me = gs.players[me_idx]
    me_pool = list(p_me.deck.cards)
    p_me.deck.cards.clear()
    for c in me_pool:
        c.zone = None

    # Exact hand
    for cid in me_pub.get("hand") or []:
        ci = _pop_card_by_id(me_pool, cid, me_idx)
        if ci is not None:
            p_me.hand.add(ci)

    # Exact stage + inferred Stand/Rest/Reverse
    pos_map = _infer_stage_positions(frame)
    for s_i, cid in enumerate(me_pub.get("stage") or []):
        if cid:
            sl = STAGE_ORDER[s_i]
            ci = _pop_card_by_id(me_pool, cid, me_idx)
            if ci is not None:
                ci.on_stage = True
                ci.pos = pos_map.get(sl, Pos.STAND)
                p_me.stage[sl].add(ci)

    # Exact public zones (Waiting Room, Clock, Level, Face-up Memory, Climax) when provided by frame!
    has_me_public = any(k in me_pub for k in ("wr_cards", "clk_cards", "lv_cards", "mem_cards", "clx_cards"))
    if has_me_public:
        _complete_public_player(gs, p_me, me_pool, me_pub, rng, own=True, pending=pending)
    else:
        rng.shuffle(me_pool)
        me_colors_mask = int(arena_info.get("meColors", 0))
        color_pred = (lambda c: bool(COLOR_BITS.get(c.card.color[:1], 0) & me_colors_mask)) if me_colors_mask else None
        lv_n = int(me_pub.get("lv", 0))
        clk_n = int(me_pub.get("clk", 0))
        p_me.level = lv_n
        # Respect exact meKnown (visible climaxes out of deck+stock) when distributing public vs deck!
        me_known_clx = arena_info.get("meKnown")
        hand_clx = sum(1 for c in p_me.hand.cards if c.is_climax)
        target_pub_clx = max(0, int(me_known_clx) - hand_clx) if isinstance(me_known_clx, int) else None

        # Fix Level-0 color requirement: populate BOTH level_zone AND clock with meColors!
        for ci in _pop_n(me_pool, lv_n, pred=color_pred):
            p_me.level_zone.add(ci)
        for ci in _pop_n(me_pool, clk_n, pred=color_pred):
            p_me.clock.add(ci)
        for ci in _pop_n(me_pool, int(me_pub.get("clx", 0)), pred=lambda c: c.is_climax):
            p_me.climax.add(ci)
        for ci in _pop_n(me_pool, int(me_pub.get("mem", 0))):
            p_me.memory.add(ci)

        wr_n = int(me_pub.get("wr", 0))
        if target_pub_clx is not None:
            cur_pub_clx = sum(1 for c in (p_me.level_zone.cards + p_me.clock.cards + p_me.climax.cards + p_me.memory.cards) if c.is_climax)
            need_wr_clx = max(0, min(wr_n, target_pub_clx - cur_pub_clx))
            for ci in _pop_n(me_pool, need_wr_clx, pred=lambda c: c.is_climax):
                p_me.wr.add(ci)
            for ci in _pop_n(me_pool, wr_n - need_wr_clx, pred=lambda c: not c.is_climax):
                p_me.wr.add(ci)
        else:
            for ci in _pop_n(me_pool, wr_n):
                p_me.wr.add(ci)

        for ci in _pop_n(me_pool, int(me_pub.get("stk", 0))):
            p_me.stock.add(ci)
        dk_n = int(me_pub.get("dk", len(me_pool)))
        for ci in _pop_n(me_pool, dk_n):
            p_me.deck.add(ci)
        for ci in me_pool:
            p_me.wr.add(ci)

    # --- Populate OP ---
    p_op = gs.players[op_idx]
    op_pool = list(p_op.deck.cards)
    p_op.deck.cards.clear()
    for c in op_pool:
        c.zone = None

    for s_i, cid in enumerate(op_pub.get("stage") or []):
        if cid:
            sl = STAGE_ORDER[s_i]
            ci = _pop_card_by_id(op_pool, cid, op_idx)
            if ci is not None:
                ci.on_stage = True
                ci.pos = Pos.STAND
                p_op.stage[sl].add(ci)

    has_op_public = any(k in op_pub for k in ("wr_cards", "clk_cards", "lv_cards", "mem_cards", "clx_cards"))
    if has_op_public:
        _complete_public_player(gs, p_op, op_pool, op_pub, rng, own=False)
    else:
        rng.shuffle(op_pool)
        op_lv = int(op_pub.get("lv", 0))
        op_clk = int(op_pub.get("clk", 0))
        op_colors_mask = int(arena_info.get("opColors", 0))
        op_color_pred = (lambda c: bool(COLOR_BITS.get(c.card.color[:1], 0) & op_colors_mask)) if op_colors_mask else None
        p_op.level = op_lv
        for ci in _pop_n(op_pool, op_lv, pred=op_color_pred):
            p_op.level_zone.add(ci)
        for ci in _pop_n(op_pool, op_clk, pred=op_color_pred):
            p_op.clock.add(ci)
        for ci in _pop_n(op_pool, int(op_pub.get("clx", 0)), pred=lambda c: c.is_climax):
            p_op.climax.add(ci)
        for ci in _pop_n(op_pool, int(op_pub.get("mem", 0))):
            p_op.memory.add(ci)
        op_wr_n = int(op_pub.get("wr", 0))
        op_known_clx = arena_info.get("opKnown")
        if isinstance(op_known_clx, int):
            cur_op_clx = sum(1 for c in (p_op.level_zone.cards + p_op.clock.cards + p_op.climax.cards + p_op.memory.cards) if c.is_climax)
            need_op_wr_clx = max(0, min(op_wr_n, op_known_clx - cur_op_clx))
            for ci in _pop_n(op_pool, need_op_wr_clx, pred=lambda c: c.is_climax):
                p_op.wr.add(ci)
            for ci in _pop_n(op_pool, op_wr_n - need_op_wr_clx, pred=lambda c: not c.is_climax):
                p_op.wr.add(ci)
        else:
            for ci in _pop_n(op_pool, op_wr_n):
                p_op.wr.add(ci)
        for ci in _pop_n(op_pool, int(op_pub.get("stk", 0))):
            p_op.stock.add(ci)
        for ci in _pop_n(op_pool, int(op_pub.get("hnd", 0))):
            p_op.hand.add(ci)
        op_dk = int(op_pub.get("dk", len(op_pool)))
        for ci in _pop_n(op_pool, op_dk):
            p_op.deck.add(ci)
        for ci in op_pool:
            p_op.wr.add(ci)

    if state_type is TrackedState:
        gs.known_decks = [[[None] * p.deck.size for p in gs.players] for _ in gs.players]
    gs.turn = me_idx
    gs.turn_no = 1 if arena_info.get("firstTurn") else max(2, int(frame.get("turn", 2)))

    eng = g.StrictEngine(gs, det_seed, deck_reorder=True)
    eng.general_acts = isinstance(frame, SimulationFrame) and getattr(frame,"act_schema",0)==1
    eng.clock_audit = True
    eng.slot_enabled = True
    eng.protected_seats = {1, 2}
    eng.rule_audit = Counter()
    eng.episode = f"live-{det_seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *r: None
    sync = frame.get("sync") or {}
    eng.main_actions_this_turn = sync.get("main", frame.get("main_count", 0))
    eng.stage_moves_this_turn = sync.get("moves", frame.get("move_count", 0))
    last = sync.get("last")
    if last:
        src, dst = (STAGE_ORDER[last[k]] for k in ("from", "to"))
        eng.last_main_move = (gs.turn_no, me_idx, src, dst, frozenset(
            p_me.stage[k].top.uid for k in (src, dst) if p_me.stage[k].size))
    for player, pub in ((p_me, me_pub), (p_op, op_pub)):
        for slot, pos in zip(STAGE_ORDER, pub.get("stage_pos") or []):
            if len(player.stage[slot]) and pos in (0, 1, 2):
                player.stage[slot].top.pos = (Pos.STAND, Pos.REST, Pos.REVERSE)[pos]
    if isinstance(frame, SimulationFrame):
        for player, snapshot in zip((p_me,p_op), frame.stage_state, strict=True):
            _restore_stage(player, snapshot, continuous=False)
    eng.recompute_static()
    if isinstance(frame, SimulationFrame):
        for player, snapshot in zip((p_me,p_op), frame.stage_state, strict=True):
            _restore_stage(player, snapshot, continuous=True)
    for player, pub in ((p_me, me_pub), (p_op, op_pub)):
        for slot, stats in zip(STAGE_ORDER, pub.get("stage_stats") or []):
            c = player.stage[slot].top
            if c and stats:
                for key, expected in zip(("level", "power", "soul"), stats, strict=True):
                    delta = int(expected) - getattr(c, key)()
                    if delta:
                        c.timed_bonuses.append((key, delta, gs.turn_no))
    for slot, pair in zip(STAGE_ORDER, arena_info.get("facing") or []):
        facing = p_op.facing(slot)
        if facing and pair and len(pair) >= 2:
            for key, delta in (("power", int(pair[1]) - facing.power()),
                               ("level", int(pair[0]) - facing.level())):
                if delta:
                    facing.timed_bonuses.append((key, delta, gs.turn_no))
    return gs, eng, me_idx


HAND_ACTIONS = ("play_char", "play_event", "clock", "climax_play")
STAGE_ACTIONS = ("attack_choice", "use_act", "move")


def _valid_candidate_types(action):
    return (isinstance(action, dict)
            and all(action.get(key) is None or type(action[key]) is int
                    for key in ("instance", "target", "slot", "destination", "ability_index"))
            and type(action.get("amount", 1)) is int
            and type(action.get("skip", False)) is bool
            and (action.get("source") is None or isinstance(action["source"], str)))


def _identity_index(frame, i):
    action = frame["actions"][i]
    hand = action.get("kind") in HAND_ACTIONS
    zone = "hand" if hand else "stage"
    key = zone + "_uids"
    me = frame.get("me") or {}
    sync = frame.get("sync") or {}
    vectors = [data[key] for data in (frame, me, sync) if key in data]
    if zone in sync:
        vectors.append(sync[zone])
    cards_in_zone = me.get(zone)
    if not vectors or not isinstance(cards_in_zone, list):
        return None
    ids = vectors[0]
    if any(not isinstance(v, list) or len(v) != len(cards_in_zone)
           or any(type(uid) is not int or uid < 0 for uid in v if uid is not None)
           or v != ids for v in vectors):
        return None
    present = [uid for uid in ids if uid is not None]
    other_zone = "stage" if hand else "hand"
    other_key = other_zone + "_uids"
    other_ids = [data[other_key] for data in (frame, me, sync) if other_key in data]
    if other_zone in sync:
        other_ids.append(sync[other_zone])
    if any(not isinstance(v, list) or any(u in present for u in v) for v in other_ids):
        return None
    if len(set(present)) != len(present):
        return None
    uid = action.get("instance")
    if hand:
        if uid is None:
            uid = action.get("target")
        if (action.get("target") is not None and action["target"] != uid
                or None in ids or len(ids) != me.get("hnd", len(ids))):
            return None
    elif (len(ids) != 5 or type(action.get("slot")) is not int
          or any(bool(cid) != (u is not None) for cid, u in zip(cards_in_zone, ids))):
        return None
    if type(uid) is not int or uid not in ids:
        return None
    index = ids.index(uid)
    cards_n = frame.get("cards") or []
    if i >= len(cards_n) or cards_in_zone[index] != (cards_n[i] or {}).get("id"):
        return None
    return index if hand or index == action["slot"] else None


def match_native_action_to_sim(frame: dict, cand_idx: int, sim_acts: list[arena.Action]) -> arena.Action | None:
    """Map CH-0.7 frame['actions'][cand_idx] to the matching Python simulator Action."""
    if type(cand_idx) is not int or not 0 <= cand_idx < len(frame["actions"]):
        return None
    act_n = frame["actions"][cand_idx]
    if not _valid_candidate_types(act_n):
        return None
    card_n = frame["cards"][cand_idx] if cand_idx < len(frame["cards"]) else None
    kind = act_n.get("kind")
    cid = card_n.get("id") if isinstance(card_n, dict) else None
    slot = _slot_from_index(act_n.get("slot"))
    dst = _slot_from_index(act_n.get("destination"))

    if act_n.get("skip") or kind in ("pass", "skip"):
        matches = [sa for sa in sim_acts if sa.skip or sa.kind == "pass"]
        return matches[0] if len(matches) == 1 else None
    if not cid:
        return None
    if kind in ("attack_choice", "use_act", "move", "play_char") and slot is None:
        return None
    if kind in HAND_ACTIONS + STAGE_ACTIONS:
        index = _identity_index(frame, cand_idx)
        if index is None:
            return None
    matches = [sa for sa in sim_acts if sa.kind == kind and not sa.skip
               and (sa.card or {}).get("id") == cid and sa.slot == slot]
    if kind == "move":
        matches = [sa for sa in matches if sa.destination == dst and sa.source == slot]
    if kind == "use_act":
        ability = act_n.get("ability_index")
        if act_n.get("ability"):
            import native_sync
            ability = native_sync.resolve_act(cid, act_n["ability"], card_instance=act_n["instance"],
                                              simulator=isinstance(frame, SimulationFrame))
        matches = [sa for sa in matches if ability is not None and sa.ability_index == ability]
    if kind in HAND_ACTIONS:
        if kind in ("play_char", "play_event"):
            matches = [sa for sa in matches if sa.answer.get("hand") == index]
        else:
            rank = frame["me"]["hand"][:index].count(cid)
            matches = matches[rank:rank+1]
    return matches[0] if len(matches) == 1 else None


class LiveWithinTurnSearcher:
    """Online AlphaZero Within-Turn Search for CH-0.7 live decision frames."""

    def __init__(
        self,
        model,
        db: cards.CardDB,
        me_deck_ids: list[str],
        op_deck_ids: list[str],
        *,
        k_det: int = 3,
        max_cands: int = 4,
    ):
        self.model = getattr(model, "model", model)
        self.db = db
        self.me_deck_ids = list(me_deck_ids)
        self.op_deck_ids = list(op_deck_ids)
        if type(k_det) is not int or type(max_cands) is not int or k_det < 1 or max_cands < 2:
            raise ValueError("search requires a positive sample count and two candidates")
        self.k_det = k_det
        self.max_cands = max_cands
        self.frame_mismatches = 0
        self.total_searched = 0
        self.total_overridden = 0
        self._last_turn = -1
        self._moves_this_turn = 0
        self._last_move_pair: tuple[int, int] | None = None

    def _propose_candidates(self, frame: dict, probs: list[float]) -> list[int]:
        t = frame.get("t")
        acts = frame.get("actions") or []
        order = sorted(range(len(probs)), key=lambda i: -probs[i])

        # For attack_choice, evaluate ALL legal candidates (at most 3 attackers + skip = 4)
        if t == "attack_choice":
            return order[: min(4, len(order))]
        if t == "attack_mode":
            return order[: min(3, len(order))]

        cands = list(order[: min(3, len(order))])

        # Always include pass/skip so search evaluates stopping vs continuing
        for i, a_n in enumerate(acts):
            if (a_n.get("skip") or a_n.get("kind") == "pass") and i not in cands:
                cands.append(i)
                break

        # For main_action: ensure front-row play_char is ALWAYS evaluated alongside pass,
        # and filter out reverse/excessive move actions to eliminate move ping-pong!
        if t == "main_action":
            stage = frame.get("me", {}).get("stage") or ["", "", "", "", ""]
            front_filled = sum(1 for x in stage[:3] if x)
            # Ensure best front-row play_char is included when front row is not full
            if front_filled < 3:
                if not any(acts[i].get("kind") == "play_char" and acts[i].get("slot") in (0, 1, 2) for i in cands):
                    for i in order:
                        if acts[i].get("kind") == "play_char" and acts[i].get("slot") in (0, 1, 2):
                            cands.append(i)
                            break
                # Also ensure best back-to-front move into empty front slot if moves < 2
                if self._moves_this_turn < 2:
                    if not any(acts[i].get("kind") == "move" and acts[i].get("slot") in (3, 4) and acts[i].get("destination") in (0, 1, 2) for i in cands):
                        for i in order:
                            a_n = acts[i]
                            if a_n.get("kind") == "move" and a_n.get("slot") in (3, 4) and a_n.get("destination") in (0, 1, 2):
                                if not stage[a_n["destination"]]:
                                    cands.append(i)
                                    break
            # Filter out reverse moves or excessive moves (>2 per turn)
            filtered = []
            for i in cands:
                a_n = acts[i]
                if a_n.get("kind") == "move":
                    if self._moves_this_turn >= 2:
                        continue
                    pair = (a_n.get("slot"), a_n.get("destination"))
                    if self._last_move_pair is not None and set(pair) == set(self._last_move_pair):
                        continue
                filtered.append(i)
            if not filtered:
                filtered = [i for i in order if acts[i].get("kind") != "move"][:2]
            cands = filtered
        return cands[: max(self.max_cands, 5) if t == "main_action" else self.max_cands]

    @torch.inference_mode()
    def _eval_end_of_turn_value(self, eng: rules.Engine, me_idx: int, *, defer=False):
        gs = eng.gs
        if gs.winner == me_idx:
            return 1.0
        if gs.winner == (1 - me_idx):
            return -1.0
        # Evaluate from opponent's turn-start perspective and negate
        op_idx = 1 - me_idx
        p_op = gs.players[op_idx]
        gs.turn = op_idx
        gs.turn_no += 1
        if p_op.hand.size > 0:
            req = {
                "t": "clock", "p": op_idx + 1, "amt": 1, "opt": 1, "meta": "",
                "cards": [c.id for c in p_op.hand.cards], "uids": [c.uid for c in p_op.hand.cards],
            }
        else:
            req = {"t": "main_action", "p": op_idx + 1, "acts": [{"kind": "pass"}], "cards": [None]}
        acts = arena.enumerate_actions(eng, req)
        if not acts:
            return 0.0
        s, _ = arena.observe(eng, req, acts, action_encoding=2, feature_schema_version=arena.FEATURE_SCHEMA_V3,
                             state_only=True)
        if defer:
            return s
        v_op = float(self.model.critic(self.model.critic_encoder(s.unsqueeze(0))).squeeze().item())
        return -v_op

    @torch.inference_mode()
    def _rollout_candidate(self, frame: dict, cand_idx: int, det_seed: int) -> float | None:
        steps = self._branch_steps(frame, cand_idx, det_seed, getattr(self, 'branch_audit', None))
        try:
            next(steps)
        except StopIteration as done:
            return done.value
        raise RuntimeError('unexpected suspended serial rollout')

    def _branch_steps(self, frame, cand_idx, det_seed, audit, batch=None):
        t = frame["t"]
        start_phase = PHASE_FOR_DECISION[t]
        gs, eng, me_idx = reconstruct_game_state(self.db, frame, self.me_deck_ids, self.op_deck_ids, det_seed)
        p_me = gs.players[me_idx]
        p1 = arena.ArenaDriver(eng, self.model, torch.Generator().manual_seed(det_seed + 1),
                               record=False, greedy=True, model_decisions=arena.ZERO_TEACHER_SCOPE)
        p2 = arena.ArenaDriver(eng, self.model, torch.Generator().manual_seed(det_seed + 2),
                               record=False, greedy=True, model_decisions=arena.ZERO_TEACHER_SCOPE)

        # Only rollout drivers discard values. Keep wire, training and raw paths intact.
        p1.search_actor_only = p2.search_actor_only = type(self.model) is arena.ArenaNetV3
        applied = False
        steps = 0
        gen = eng.play_turn_from(p_me, start_phase, resume=True)
        try:
            req = next(gen)
            if t == "attack_mode":
                # Enter Attack phase, select the attacking character's slot, then apply frontal/side/direct!
                if req is None or req.get("t") != "attack_choice":
                    return None
                try:
                    arena.validate_attack_target(frame)
                except ValueError as exc:
                    raise CandidateMismatch(str(exc)) from exc
                act_n = frame["actions"][cand_idx]
                atk_slot = _slot_from_index(act_n.get("slot"))
                sim_atk_acts = arena.enumerate_actions(eng, req)
                atk_match = next((sa for sa in sim_atk_acts if not sa.skip and sa.slot == atk_slot), None)
                if atk_match is None:
                    raise CandidateMismatch("attacker_unavailable")
                cards = frame.get("cards") or []
                if cards and (cards[cand_idx] or {}).get("id") != (atk_match.card or {}).get("id"):
                    raise CandidateMismatch("attacker_id")
                stage = (frame.get("sync") or {}).get("stage", frame.get("stage_uids"))
                if stage and stage[act_n["slot"]] != act_n.get("instance"):
                    return None
                if audit is not None:
                    audit["prefix"] = True
                req = gen.send(atk_match.answer)
                if req is None or req.get("t") != "attack_mode":
                    return None
                mode_kind = act_n.get("kind")  # "frontal", "side", or "direct"
                mode_map = {"frontal": "frontal", "front": "frontal", "side": "side", "direct": "direct"}
                target_mode = mode_map.get(mode_kind)
                sim_mode_acts = arena.enumerate_actions(eng, req)
                mode_match = next((sa for sa in sim_mode_acts if sa.answer == target_mode), None)
                if mode_match is None:
                    return None
                applied = True
                if audit is not None:
                    audit["applied"] = True
                req = gen.send(mode_match.answer)
            else:
                if req is None or req.get("t") != t:
                    return None
                sim_acts = arena.enumerate_actions(eng, req)
                matched = match_native_action_to_sim(frame, cand_idx, sim_acts)
                if matched is None:
                    raise CandidateMismatch("non_unique_or_missing_action")
                applied = True
                if audit is not None:
                    audit["applied"] = True
                req = gen.send(matched.answer)
            steps = 0
            while req is not None and steps < 60 and not gs.game_over:
                driver = p1 if req["p"] == 1 else p2
                if batch is not None:
                    ans = yield from batch.answer(driver, req, audit)
                elif audit is None:
                    ans = driver.answer(req)
                else:
                    ans, source = self.traced_answer(driver, req)
                    audit["answers"].append([req["p"], req["t"], source])
                # StrictEffects counts responses to distinguish optional last-card
                # searches from automatic selections, including batched rollouts.
                eng.rows.append({"seq": len(eng.rows) - 1})
                req = gen.send(ans)
                steps += 1
        except StopIteration:
            pass

        if audit is not None:
            if steps >= 60 or any("safety limit" in k for k in eng.rule_audit):
                audit["error"] = "safety_limit"
            elif not applied:
                audit["error"] = "unmatched"
        for driver in (p1, p2):
            if any(source not in ("model", "forced") and count
                   for (_, source), count in driver.decision_sources.items()):
                raise RuntimeError("non-model rollout decision")
        if not applied or steps >= 60 or any("safety limit" in k for k in eng.rule_audit):
            return None
        if batch is not None and batch.batch_values:
            return self._eval_end_of_turn_value(eng, me_idx, defer=True)
        return self._eval_end_of_turn_value(eng, me_idx)

    def _candidate_values(self, frame, ci, base_seed):
        for offset in range(1, self.k_det + 1):
            yield self._rollout_candidate(frame, ci, base_seed + offset)

    def _evaluation_order(self, cands):
        return cands

    def _record_move(self, frame, best_idx):
        t = frame["t"]
        # Track move actions to prevent ping-pong loops
        chosen_act = frame["actions"][best_idx]
        if t == "main_action":
            if chosen_act.get("kind") == "move":
                self._moves_this_turn += 1
                self._last_move_pair = (chosen_act.get("slot"), chosen_act.get("destination"))
            else:
                self._last_move_pair = None

    @torch.inference_mode()
    def select_action(self, frame: dict, wire_res: dict) -> tuple[int, dict]:
        arena.validate_attack_target(frame)
        for i, action in enumerate(frame.get("actions", [])):
            if not _valid_candidate_types(action):
                raise ValueError("invalid candidate field type")
            if (not action.get("skip") and action.get("kind") in HAND_ACTIONS + STAGE_ACTIONS
                    and _identity_index(frame, i) is None):
                raise ValueError("invalid action identity")
        t0 = time.time()
        probs = list(wire_res["probabilities"])
        prior_best = max(range(len(probs)), key=lambda i: probs[i])
        t = frame.get("t")
        own_turn = frame.get("arena", {}).get("ownTurn", 1) == 1

        turn = int(frame.get("turn", 0))
        if turn != self._last_turn:
            self._last_turn = turn
            self._moves_this_turn = 0
            self._last_move_pair = None
        sync = frame.get("sync") or {}
        self._moves_this_turn = max(self._moves_this_turn, sync.get("moves", frame.get("move_count", 0)))
        if sync.get("last"):
            self._last_move_pair = (sync["last"]["from"], sync["last"]["to"])

        if sync.get("effect"):
            # A recovered decision menu is insufficient to resume the native stack.
            return prior_best, {"searched": False, "changed": False, "elapsed_ms": 0.0,
                                "reason": "suspended_native_effect"}
        if t not in PHASE_FOR_DECISION or not own_turn or (len(probs) < 2 and t != "main_action"):
            return prior_best, {"searched": False, "changed": False, "elapsed_ms": 0.0}

        cands = self._propose_candidates(frame, probs)
        if not cands:
            raise PublicFrameMismatch("no legal candidate after move guard")
        if t == "main_action" and prior_best not in cands:
            prior_best = cands[0]
        if len(cands) < 2:
            self._record_move(frame, prior_best)
            return prior_best, {"searched": False, "changed": False, "elapsed_ms": 0.0}

        # Common Random Numbers (CRN): ALL candidates share the EXACT same K determinization seeds!
        base_seed = int(frame.get("decision", 1)) * 1009 + turn * 37
        q_scores = {}
        for ci in self._evaluation_order(cands):
            vals = []
            values = self._candidate_values(frame, ci, base_seed)
            for k in range(self.k_det):
                try:
                    v = next(values)
                except (CandidateMismatch, PublicFrameMismatch) as reason:
                    self.frame_mismatches += int(isinstance(reason, PublicFrameMismatch))
                    self._record_move(frame, prior_best)
                    return prior_best, {"searched": False, "changed": False, "reason": str(reason), "candidate": ci, "seed": base_seed+k+1,
                                        "elapsed_ms": (time.time() - t0) * 1000}
                if v is None:
                    self._record_move(frame, prior_best)
                    return prior_best, {"searched": False, "changed": False,
                                        "reason": "unmatched_or_truncated", "candidate": ci,
                                        "seed": base_seed+k+1, "elapsed_ms": (time.time()-t0)*1000}
                vals.append(v)
            if len(vals) == self.k_det:
                q_scores[ci] = sum(vals) / len(vals)

        if len(q_scores) < 2:
            self._record_move(frame, prior_best)
            return prior_best, {"searched": False, "changed": False, "elapsed_ms": round((time.time() - t0) * 1000, 1)}

        # Require a small positive margin (+0.015) over prior_best to override, preventing noisy tie flips
        # Break exact ties in proposal order, independent of evaluation order.
        best_idx = max(cands, key=lambda i: q_scores[i] + 1e-3 * probs[i])
        if prior_best in q_scores and best_idx != prior_best:
            if q_scores[best_idx] - q_scores[prior_best] < 0.015:
                best_idx = prior_best

        self._record_move(frame, best_idx)
        changed = best_idx != prior_best
        self.total_searched += 1
        if changed:
            self.total_overridden += 1
        return best_idx, {
            "searched": True,
            "changed": changed,
            "n_cands": len(q_scores),
            "scores": q_scores,
            "q_best": round(q_scores[best_idx], 4),
            "q_prior": round(q_scores.get(prior_best, 0.0), 4),
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
        }
