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

    def top_to_bottom(self, zone):
        super().top_to_bottom(zone)
        if zone.name == "stock":
            tracker = self.trackers[zone.owner]
            tracker.entries.insert(0, tracker.pay())

    def shuffle(self, zone, rng):
        super().shuffle(zone, rng)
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
        result = super().move(card, dst, face_up)
        if leaving:
            if top:
                tracker.pay()
            else:
                tracker.reset(player.stock.size)
        if card.zone is player.stock:
            tracker.push(known)
        return result


def _fill_stock(player, pool, pub, owner):
    # Reserve all public identities before sampling any blind positions.
    known = pub.get("known_stock")
    size = int(pub.get("stk", 0))
    if not isinstance(known, list) or len(known) != size:
        known = [None] * size
    reserved = [_pop_card_by_id(pool, cid, owner) if cid else None
                for cid in known]
    for card in reserved:
        if card is not None or pool:
            player.stock.add(card if card is not None else pool.pop())


def _slot_from_index(idx) -> str | None:
    if isinstance(idx, int) and 0 <= idx < len(STAGE_ORDER):
        return STAGE_ORDER[idx]
    return None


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
    seat = int(frame["p"])  # 1 or 2
    me_idx = seat - 1
    op_idx = 1 - me_idx
    me_pub = frame["me"]
    op_pub = frame["op"]
    arena_info = frame.get("arena") or {}

    me_cards = [cid for cid in me_deck_ids if db.get(cid) is not None]
    op_cards = [cid for cid in op_deck_ids if db.get(cid) is not None]
    decks_by_seat = [None, None]
    decks_by_seat[me_idx] = me_cards
    decks_by_seat[op_idx] = op_cards

    gs = g.ObservedState(db, decks_by_seat, seed=det_seed)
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
        p_me.level = int(me_pub.get("lv", len(me_pub.get("lv_cards") or [])))
        for cid in me_pub.get("lv_cards") or []:
            ci = _pop_card_by_id(me_pool, cid, me_idx)
            if ci is not None:
                p_me.level_zone.add(ci)
        for cid in me_pub.get("clk_cards") or []:
            ci = _pop_card_by_id(me_pool, cid, me_idx)
            if ci is not None:
                p_me.clock.add(ci)
        for cid in me_pub.get("clx_cards") or []:
            ci = _pop_card_by_id(me_pool, cid, me_idx)
            if ci is not None:
                p_me.climax.add(ci)
        for cid in me_pub.get("mem_cards") or []:
            ci = _pop_card_by_id(me_pool, cid, me_idx)
            if ci is not None:
                p_me.memory.add(ci)
        for cid in me_pub.get("wr_cards") or []:
            ci = _pop_card_by_id(me_pool, cid, me_idx)
            if ci is not None:
                p_me.wr.add(ci)

        # Legal LIFO remembered stock: list of (card_id | None) bottom->top; None = blind stock
        rng.shuffle(me_pool)
        _fill_stock(p_me, me_pool, me_pub, me_idx)
        dk_n = int(me_pub.get("dk", len(me_pool)))
        for ci in _pop_n(me_pool, dk_n):
            p_me.deck.add(ci)
        for ci in me_pool:
            p_me.wr.add(ci)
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
        p_op.level = int(op_pub.get("lv", len(op_pub.get("lv_cards") or [])))
        for cid in op_pub.get("lv_cards") or []:
            ci = _pop_card_by_id(op_pool, cid, op_idx)
            if ci is not None:
                p_op.level_zone.add(ci)
        for cid in op_pub.get("clk_cards") or []:
            ci = _pop_card_by_id(op_pool, cid, op_idx)
            if ci is not None:
                p_op.clock.add(ci)
        for cid in op_pub.get("clx_cards") or []:
            ci = _pop_card_by_id(op_pool, cid, op_idx)
            if ci is not None:
                p_op.climax.add(ci)
        for cid in op_pub.get("mem_cards") or []:
            ci = _pop_card_by_id(op_pool, cid, op_idx)
            if ci is not None:
                p_op.memory.add(ci)
        for cid in op_pub.get("wr_cards") or []:
            ci = _pop_card_by_id(op_pool, cid, op_idx)
            if ci is not None:
                p_op.wr.add(ci)

        rng.shuffle(op_pool)
        _fill_stock(p_op, op_pool, op_pub, op_idx)
        for ci in _pop_n(op_pool, int(op_pub.get("hnd", 0))):
            p_op.hand.add(ci)
        op_dk = int(op_pub.get("dk", len(op_pool)))
        for ci in _pop_n(op_pool, op_dk):
            p_op.deck.add(ci)
        for ci in op_pool:
            p_op.wr.add(ci)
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

    gs.turn = me_idx
    gs.turn_no = 1 if arena_info.get("firstTurn") else max(2, int(frame.get("turn", 2)))

    eng = g.StrictEngine(gs, det_seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = True
    eng.protected_seats = {1, 2}
    eng.rule_audit = Counter()
    eng.episode = f"live-{det_seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *r: None
    eng.recompute_static()
    for player, pub in ((p_me, me_pub), (p_op, op_pub)):
        for slot, pos in zip(STAGE_ORDER, pub.get("stage_pos") or []):
            if len(player.stage[slot]) and pos in (0, 1, 2):
                player.stage[slot].top.pos = (Pos.STAND, Pos.REST, Pos.REVERSE)[pos]
    for slot, pair in zip(STAGE_ORDER, arena_info.get("facing") or []):
        facing = p_op.facing(slot)
        if facing and pair and len(pair) >= 2:
            for key, delta in (("power", int(pair[1]) - facing.power()),
                               ("level", int(pair[0]) - facing.level())):
                if delta:
                    facing.timed_bonuses.append((key, delta, gs.turn_no))
    return gs, eng, me_idx


def match_native_action_to_sim(frame: dict, cand_idx: int, sim_acts: list[arena.Action]) -> arena.Action | None:
    """Map CH-0.7 frame['actions'][cand_idx] to the matching Python simulator Action."""
    act_n = frame["actions"][cand_idx]
    card_n = frame["cards"][cand_idx] if cand_idx < len(frame["cards"]) else None
    kind = act_n.get("kind")
    cid = card_n.get("id") if isinstance(card_n, dict) else None
    slot = _slot_from_index(act_n.get("slot"))
    dst = _slot_from_index(act_n.get("destination"))

    if act_n.get("skip") or kind in ("pass", "skip"):
        for sa in sim_acts:
            if sa.skip or sa.kind == "pass":
                return sa
        return None

    if kind in ("play_char", "play_event"):
        for sa in sim_acts:
            if sa.kind == kind and (sa.card or {}).get("id") == cid and (slot is None or sa.slot == slot):
                return sa
        # Relaxed fallback without slot if slot differs
        for sa in sim_acts:
            if sa.kind == kind and (sa.card or {}).get("id") == cid:
                return sa
        return None

    if kind == "move":
        for sa in sim_acts:
            if sa.kind == "move" and sa.source == slot and sa.destination == dst:
                return sa
        return None

    if kind == "use_act":
        for sa in sim_acts:
            if sa.kind == "use_act" and (sa.card or {}).get("id") == cid and (slot is None or sa.slot == slot):
                return sa
        return None

    if kind in ("clock", "climax_play"):
        for sa in sim_acts:
            if not sa.skip and (sa.card or {}).get("id") == cid:
                return sa
        return None

    if kind == "attack_choice":
        for sa in sim_acts:
            if not sa.skip and sa.slot == slot:
                return sa
        for sa in sim_acts:
            if not sa.skip and (sa.card or {}).get("id") == cid:
                return sa
        return None

    return None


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
                    if self._last_move_pair is not None and pair == (self._last_move_pair[1], self._last_move_pair[0]):
                        continue
                filtered.append(i)
            if not filtered:
                filtered = [i for i in order if acts[i].get("kind") != "move"][:2]
            cands = filtered or cands[:1]
        return cands[: max(self.max_cands, 5) if t == "main_action" else self.max_cands]

    @torch.inference_mode()
    def _eval_end_of_turn_value(self, eng: rules.Engine, me_idx: int) -> float:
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
        s, _ = arena.observe(eng, req, acts, action_encoding=2, feature_schema_version=arena.FEATURE_SCHEMA_V3)
        v_op = float(self.model.critic(self.model.critic_encoder(s.unsqueeze(0))).squeeze().item())
        return -v_op

    @torch.inference_mode()
    def _rollout_candidate(self, frame: dict, cand_idx: int, det_seed: int) -> float | None:
        t = frame["t"]
        start_phase = PHASE_FOR_DECISION[t]
        gs, eng, me_idx = reconstruct_game_state(self.db, frame, self.me_deck_ids, self.op_deck_ids, det_seed)
        p_me = gs.players[me_idx]
        p1 = arena.ArenaDriver(eng, self.model, torch.Generator().manual_seed(det_seed + 1),
                               record=False, greedy=True, model_decisions=arena.ZERO_TEACHER_SCOPE)
        p2 = arena.ArenaDriver(eng, self.model, torch.Generator().manual_seed(det_seed + 2),
                               record=False, greedy=True, model_decisions=arena.ZERO_TEACHER_SCOPE)

        steps = 0
        gen = eng.play_turn_from(p_me, start_phase)
        try:
            req = next(gen)
            if t == "attack_mode":
                # Enter Attack phase, select the attacking character's slot, then apply frontal/side/direct!
                if req is None or req.get("t") != "attack_choice":
                    return None
                act_n = frame["actions"][cand_idx]
                atk_slot = _slot_from_index(act_n.get("slot"))
                sim_atk_acts = arena.enumerate_actions(eng, req)
                atk_match = next((sa for sa in sim_atk_acts if not sa.skip and sa.slot == atk_slot), None)
                if atk_match is None:
                    return None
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
                req = gen.send(mode_match.answer)
            else:
                if req is None or req.get("t") != t:
                    return None
                sim_acts = arena.enumerate_actions(eng, req)
                matched = match_native_action_to_sim(frame, cand_idx, sim_acts)
                if matched is None:
                    return None
                req = gen.send(matched.answer)
            steps = 0
            while req is not None and steps < 60 and not gs.game_over:
                ans = p1.answer(req) if req["p"] == 1 else p2.answer(req)
                req = gen.send(ans)
                steps += 1
        except StopIteration:
            pass

        for driver in (p1, p2):
            if any(source not in ("model", "forced") and count
                   for (_, source), count in driver.decision_sources.items()):
                raise RuntimeError("non-model rollout decision")
        if steps >= 60 or any("safety limit" in k for k in eng.rule_audit):
            return None
        return self._eval_end_of_turn_value(eng, me_idx)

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

        if t not in PHASE_FOR_DECISION or not own_turn or len(probs) < 2:
            return prior_best, {"searched": False, "changed": False, "elapsed_ms": 0.0}

        cands = self._propose_candidates(frame, probs)
        if t == "main_action" and prior_best not in cands and cands:
            prior_best = cands[0]
        if len(cands) < 2:
            self._record_move(frame, prior_best)
            return prior_best, {"searched": False, "changed": False, "elapsed_ms": 0.0}

        # Common Random Numbers (CRN): ALL candidates share the EXACT same K determinization seeds!
        base_seed = int(frame.get("decision", 1)) * 1009 + turn * 37
        q_scores = {}
        for ci in cands:
            vals = []
            for k in range(self.k_det):
                try:
                    v = self._rollout_candidate(frame, ci, base_seed + k + 1)
                except PublicFrameMismatch as reason:
                    self.frame_mismatches += 1
                    self._record_move(frame, prior_best)
                    return prior_best, {"searched": False, "changed": False, "reason": str(reason),
                                        "elapsed_ms": (time.time() - t0) * 1000}
                if v is not None:
                    vals.append(v)
            if len(vals) == self.k_det:
                q_scores[ci] = sum(vals) / len(vals)

        if len(q_scores) < 2:
            self._record_move(frame, prior_best)
            return prior_best, {"searched": False, "changed": False, "elapsed_ms": round((time.time() - t0) * 1000, 1)}

        # Require a small positive margin (+0.015) over prior_best to override, preventing noisy tie flips
        best_idx = max(q_scores, key=lambda i: q_scores[i] + 1e-3 * probs[i])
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
