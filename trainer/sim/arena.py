"""Seat-balanced actor-critic training for the CyberWS simulator."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
import zlib
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from itertools import product, repeat
from pathlib import Path

from contextlib import nullcontext
from contextvars import ContextVar

import numpy as np
import torch
import yesno_policy as yn
from torch import nn
from torch.nn import functional as F

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM.parent / "python"))

import act_map
import python_acts
import cards
import encode
import features
import players
import quest_features as qf
import selfplay
from rules import Engine
from state import GameState, STAGE_ORDER

DECISIONS = ("clock", "level", "main_action", "climax_play", "attack_choice",
             "attack_mode", "end_discard", "yesno", "choose")
LIVE_DECISIONS = frozenset(("clock", "level", "main_action", "climax_play",
                            "attack_choice", "attack_mode"))
STATE_DIM = features.STATE_DIM + len(DECISIONS) + 12
FEATURE_SCHEMA_V1 = 1
FEATURE_SCHEMA_V2 = 2
FEATURE_SCHEMA_V3 = 3
STATE_DIM_V2 = STATE_DIM + 2
STATE_DIM_V3 = STATE_DIM_V2 + qf.STATE_SEMANTIC_DIM
LEGACY_ACTION_DIM = features.CARD_DIM + 10
CHECKPOINT_PROTOCOL_VERSION = 1
DECISION_PROTOCOL_VERSION = CHECKPOINT_PROTOCOL_VERSION
WIRE_PROTOCOL_VERSION = 2
ACT_CONTRACT_VERSION = "act_v1"
ACT_MAP_VERSION = "act_map_v1"
LEGACY_ACTION_ENCODING = 1
ACTION_ENCODING_VERSION = 2
# Private replay extension. No existing checkpoint consumes the extra column.
HAND_REPLAY_ENCODING = 3
MAIN_ACTION_KINDS = ("play_char", "play_event", "move", "use_act", "pass")
ACTION_DIM = LEGACY_ACTION_DIM + len(STAGE_ORDER) + len(MAIN_ACTION_KINDS) + 3
ACTION_DIM_V2 = ACTION_DIM + 1
ACTION_DIM_V3 = ACTION_DIM_V2 + qf.ACTION_SEMANTIC_DIM
POLICY_ARCH_FLAT_V1 = "flat_v1"
POLICY_ARCH_HIERARCHICAL_V1 = "hierarchical_v1"
ACTION_CATEGORIES = (
    "main_play_char",
    "main_play_event",
    "main_use_act",
    "main_move",
    "main_pass",
    "main_hand_action",
    "clock_card",
    "clock_skip",
    "climax_card",
    "climax_skip",
    "attack_select",
    "attack_stop",
    "attack_front",
    "attack_side",
    "attack_direct",
    "level_select",
    "end_discard_select",
    "yesno_accept",
    "yesno_decline",
    "choose_select",
    "choose_skip",
)
CATEGORY_INDEX = {name: i for i, name in enumerate(ACTION_CATEGORIES)}
NUM_ACTION_CATEGORIES = len(ACTION_CATEGORIES)
DECK_NAME = "AI_Emilia Book"
CH07_DECKS = SIM.parents[1] / "decks" / "ch07"
FORMAT_VERSION = 1
CARD_ID_FORMAT_VERSION = 2
SEMANTIC_FORMAT_VERSION = 3
HIERARCHICAL_FORMAT_VERSION = 4
ENGINE_FILES = ("act_map.py", "arena.py", "cards.py", "effects.py", "encode.py", "players.py", "python_acts.py", "rules.py",
                "selfplay.py", "state.py", "conditional_yesno.py", "yesno_policy.py", "../python/features.py")


@dataclass
class Action:
    answer: object
    card: dict | None = None
    slot: str | None = None
    skip: bool = False
    kind: str | None = None
    instance: int | None = None
    source: str | None = None
    destination: str | None = None
    ability_index: int | None = None
    target: int | None = None
    amount: int = 1
    ability_ref: dict | None = None

    @property
    def semantic_key(self):
        """Decision-local identity, independent of the presentation index."""
        ability_id = self.ability_ref.get("id") if self.ability_ref else self.ability_index
        return (self.kind, self.instance, self.source, self.slot, self.destination,
                ability_id, self.target, self.amount)


def validate_attack_target(frame):
    if frame.get("t") != "attack_mode":
        return
    if frame.get("attack_schema", 1) != 1 or any("@" in str(m) for m in frame.get("modes", ())):
        raise ValueError("unrepresented_action: attack_mode target schema")
    op = frame["op"]
    uids = op.get("stage_uids")
    if not isinstance(uids, list) or len(uids) != 5:
        raise ValueError("missing defender identities")
    identities = [u for u in uids if u is not None]
    if (any(type(u) is not int or u < 0 for u in identities)
            or len(set(identities)) != len(identities)
            or any(bool(cid) != (uid is not None) for cid, uid in zip(op["stage"], uids, strict=True))):
        raise ValueError("invalid defender stage")
    own = (frame.get("sync") or {}).get("stage", frame.get("stage_uids"))
    if not isinstance(own, list) or len(own) != 5 or set(identities).intersection(own):
        raise ValueError("invalid attacker stage")
    me = frame["me"]
    hand = me.get("hand_uids", frame.get("hand_uids"))
    if (me.get("stage_uids") != own or frame.get("stage_uids", own) != own
            or len(me["stage"]) != 5 or len(me.get("stage_pos", [])) != 5
            or not isinstance(hand, list) or frame.get("hand_uids", hand) != hand
            or len(hand) != me.get("hnd") or len(hand) != len(me.get("hand", []))
            or any(bool(cid) != (uid is not None) for cid, uid in zip(me["stage"], own))):
        raise ValueError("inconsistent attack identity fields")
    visible = identities + hand + [u for u in own if u is not None]
    if any(type(u) is not int or u < 0 for u in visible) or len(set(visible)) != len(visible):
        raise ValueError("overlapping public identities")
    modes = set()
    origin = None
    if not frame.get("actions") or len(frame.get("cards", [])) != len(frame["actions"]):
        raise ValueError("missing attack cards")
    for action, card in zip(frame["actions"], frame["cards"], strict=True):
        slot = action["slot"]
        if (type(slot) is not int or not 0 <= slot < 3 or own[slot] is None
                or own[slot] != action["instance"]):
            raise ValueError("invalid attack origin")
        mode = action["kind"]
        if (not card or not card.get("id") or frame["me"]["stage"][slot] != card["id"]
                or me["stage_pos"][slot] != 0 or card.get("arenaStand") != 1
                or card.get("pos", 0) != 0 or card.get("rest", 0) != 0
                or action.get("source") != STAGE_ORDER[slot] or action.get("skip")
                or mode not in ("direct", "side", "frontal") or mode in modes
                or type(action["instance"]) is not int):
            raise ValueError("invalid attack menu")
        if origin is not None and origin != slot:
            raise ValueError("mixed attack origins")
        origin = slot
        modes.add(mode)
        target = uids[2-slot]
        if (action["target"] != target or type(action["target"]) is not type(target)
                or (action["kind"] == "direct") != (target is None)):
            raise ValueError("invalid defender identity")


def enumerate_actions(eng, req):
    """Return Arena-controllable candidates in the request's execution order.

    The rule request is authoritative for legality. V6 considerations are
    separate and must come from an instrumented V6 decision.
    """
    kind = req["t"]
    if kind == "main_action":
        p = eng.gs.players[req["p"] - 1]
        actions = []
        for answer, encoded in zip(req["acts"], req["cards"], strict=True):
            action_kind, slot = answer["kind"], answer.get("slot")
            source = (p.hand.cards[answer["hand"]] if "hand" in answer else
                      p.stage[slot].top if slot is not None else None)
            ability = None
            if action_kind == "hand_action":
                ability = answer["ability"]
                if source.uid != answer["uid"] or ability != 0:
                    raise ValueError("invalid hand identity")
            if action_kind == "use_act":
                ability = answer.get("ability")
                legal = eng.supported_main_acts(p, source)
                if ability is None:
                    ability = legal[0][0] if legal else None
                elif type(ability) is not int or all(index != ability for index, _ in legal):
                    ability = None
            actions.append(Action(answer, encoded, slot, action_kind == "pass",
                                  kind=action_kind, instance=source.uid if source else None,
                                  source="hand" if "hand" in answer else slot,
                                  destination=answer.get("destination", slot if action_kind == "play_char" else None),
                                  ability_index=ability))
        return actions
    if kind == "attack_mode":
        if req.get("attack_schema", 1) != 1:
            raise ValueError("unrepresented_action: attack_mode target schema")
        attacker = eng.gs.players[req["p"] - 1].stage[req["slot"]].top
        return [Action(mode, card, req["slot"], kind=mode, source=req["slot"],
                       instance=attacker.uid if attacker else None)
                for mode, card in zip(req["modes"], req["cards"], strict=True)]
    if kind == "slot_place" and getattr(eng, "slot_enabled", False):
        card = eng.gs.cards_by_uid[req["uid"]] if "uid" in req else None
        return [Action(slot, encode.card_json(card) if card is not None else None, slot, kind=kind,
                       instance=card.uid if card is not None else None,
                       source=card.zone.name if card is not None else None, destination=slot)
                for slot in req["slots"]]
    if kind == "yesno":
        return [Action(False, skip=True, kind="decline", amount=0), Action(True, kind="accept")]
    if kind == "choose" and req.get("amt", 1) != 1:
        return None
    if kind in DECISIONS and req.get("uids"):
        visible = players.uid_map(eng)
        encoded = [encode.card_json(visible[uid], i) for i, uid in enumerate(req["uids"])]
        slots = req.get("slots") or [None] * len(encoded)
        actions = []
        for i, (card, slot, uid) in enumerate(zip(encoded, slots, req["uids"], strict=True)):
            if kind == "attack_choice":
                actions.append(Action([i], card, slot, kind=kind, source=slot, instance=uid))
            else:
                actions.append(Action([i], card, slot, kind=kind, target=uid))
        if req.get("opt") or kind == "attack_choice":
            actions.append(Action([], skip=True, kind="skip", amount=0))
        return actions
    return None


def public_snapshot(p, own):
    public = p.clock.cards + p.level_zone.cards + p.wr.cards + p.climax.cards
    public += [c for c in p.memory.cards if c.face_up]
    visible = public + (p.hand.cards if own else [])
    return {
        "lv": p.level, "clk": p.clock.size, "stk": p.stock.size, "hnd": p.hand.size,
        "dk": p.deck.size, "wr": p.wr.size, "mem": p.memory.size, "clx": p.climax.size,
        "stage": [p.stage[s].top.id if p.stage[s].size else "" for s in STAGE_ORDER],
    }, sum(c.is_climax for c in visible)


def action_category(decision_type: str, action: Action) -> int:
    """Map a (decision_type, Action) pair to its stage-conditioned category index."""
    if decision_type == "main_action":
        mapping = {
            "play_char": "main_play_char",
            "play_event": "main_play_event",
            "use_act": "main_use_act",
            "move": "main_move",
            "pass": "main_pass",
            "hand_action": "main_hand_action",
        }
        if action.kind not in mapping:
            raise ValueError(f"unsupported main_action kind: {action.kind!r}")
        return CATEGORY_INDEX[mapping[action.kind]]
    if decision_type == "clock":
        return CATEGORY_INDEX["clock_skip" if action.skip else "clock_card"]
    if decision_type == "climax_play":
        return CATEGORY_INDEX["climax_skip" if action.skip else "climax_card"]
    if decision_type == "attack_choice":
        return CATEGORY_INDEX["attack_stop" if action.skip else "attack_select"]
    if decision_type == "attack_mode":
        mapping = {"frontal": "attack_front", "front": "attack_front", "side": "attack_side", "direct": "attack_direct"}
        if action.kind not in mapping:
            raise ValueError(f"unsupported attack_mode kind: {action.kind!r}")
        return CATEGORY_INDEX[mapping[action.kind]]
    if decision_type == "level":
        return CATEGORY_INDEX["level_select"]
    if decision_type == "end_discard":
        return CATEGORY_INDEX["end_discard_select"]
    if decision_type == "yesno":
        return CATEGORY_INDEX["yesno_decline" if action.skip else "yesno_accept"]
    if decision_type == "slot_place":
        # One legal category. Only the shared within-category scorer selects the slot.
        return CATEGORY_INDEX["choose_select"]
    if decision_type == "choose":
        return CATEGORY_INDEX["choose_skip" if action.skip else "choose_select"]
    raise ValueError(f"unsupported decision_type: {decision_type!r}")


def action_categories(decision_type: str, actions: list[Action]) -> list[int]:
    return [action_category(decision_type, action) for action in actions]


def is_reverse_of_last_move(action: Action, last_main_move, turn_no: int, seat: int,
                            stage_uids: dict[str, int | None]) -> bool:
    """Return True iff executing `action` reverses the immediately preceding main-phase move."""
    if action.kind != "move" or last_main_move is None:
        return False
    prev_turn, prev_seat, prev_src, prev_dst, prev_uids = last_main_move
    if prev_turn != turn_no or prev_seat != seat or not prev_uids:
        return False
    cand_src, cand_dst = action.slot, action.destination
    if cand_src is None or cand_dst is None:
        return False
    cand_uids = frozenset(uid for uid in (stage_uids.get(cand_src), stage_uids.get(cand_dst)) if uid is not None)
    if cand_uids != prev_uids:
        return False
    if len(prev_uids) == 1:
        return cand_src == prev_dst and cand_dst == prev_src
    if len(prev_uids) == 2:
        return {cand_src, cand_dst} == {prev_src, prev_dst}
    return False


# Scoped retry only for a failed native normalization check. Normal inference,
# training and other threads retain their original arithmetic.
precise_hierarchy = ContextVar("precise_hierarchy", default=False)


def hierarchical_log_probs(cat_logits: torch.Tensor, cand_logits: torch.Tensor,
                           categories: torch.Tensor, mask: torch.Tensor,
                           *, category_mix_eps: float = 0.0):
    """Compute exact P(a|s) = P_mix(c|s) * P(a|c,s) in log-space without candidate-count bias.

    When category_mix_eps > 0:
      pi_mix(c|s) = (1 - eps) * pi_theta(c|s) + eps * U_legal(c|s)
    applied strictly over active legal categories (cat_mask) as a differentiable target-policy layer.
    """
    if not (0.0 <= category_mix_eps <= 1.0):
        raise ValueError(f"category_mix_eps must be in [0, 1], got {category_mix_eps}")
    if precise_hierarchy.get() and cat_logits.dtype == cand_logits.dtype == torch.float32:
        # Evaluate the SAME category logits and within-category logsumexp in
        # double before subtraction. Casting rounded log probabilities is too late.
        out = hierarchical_log_probs(cat_logits.double(), cand_logits.double(), categories, mask,
                                     category_mix_eps=category_mix_eps)
        return tuple(x.float() for x in out)
    bsz, num_cats = cat_logits.shape
    num_cands = cand_logits.shape[1]
    safe_cats = categories.clamp(0, num_cats - 1)
    cat_counts = torch.zeros((bsz, num_cats), dtype=torch.long, device=cat_logits.device)
    cat_counts.scatter_add_(1, safe_cats, mask.long())
    cat_mask = cat_counts > 0
    masked_cat_logits = cat_logits.masked_fill(~cat_mask, float("-inf"))
    raw_cat_log_probs = F.log_softmax(masked_cat_logits, dim=-1)
    raw_cat_log_probs = torch.where(cat_mask, raw_cat_log_probs, torch.full_like(raw_cat_log_probs, float("-inf")))

    if category_mix_eps > 0.0:
        safe_raw_probs = torch.where(cat_mask, raw_cat_log_probs.exp(), torch.zeros_like(raw_cat_log_probs))
        legal_cat_count = cat_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        u_legal = cat_mask.float() / legal_cat_count
        mixed_probs = (1.0 - category_mix_eps) * safe_raw_probs + category_mix_eps * u_legal
        safe_for_log = torch.where(cat_mask, mixed_probs.clamp_min(1e-12), torch.ones_like(mixed_probs))
        cat_log_probs = torch.where(cat_mask, safe_for_log.log(), torch.full_like(raw_cat_log_probs, float("-inf")))
    else:
        cat_log_probs = raw_cat_log_probs

    # Within-category log_softmax: normalize ONLY over legal candidates in the same category.
    same_cat = (safe_cats.unsqueeze(2) == safe_cats.unsqueeze(1)) & mask.unsqueeze(1) & mask.unsqueeze(2)
    pair_logits = cand_logits.unsqueeze(1).expand(bsz, num_cands, num_cands)
    masked_pair = pair_logits.masked_fill(~same_cat, float("-inf"))
    has_peer = same_cat.any(dim=-1)
    safe_pair = torch.where(has_peer.unsqueeze(-1), masked_pair, torch.zeros_like(masked_pair))
    denom = torch.logsumexp(safe_pair, dim=-1)
    within_log_probs = torch.where(mask, cand_logits - denom, torch.full_like(cand_logits, float("-inf")))

    gathered_cat = cat_log_probs.gather(1, safe_cats)
    action_log_probs = torch.where(mask, gathered_cat + within_log_probs, torch.full_like(cand_logits, float("-inf")))
    return action_log_probs, cat_log_probs, within_log_probs


def observe(eng, req, actions, *, action_encoding=ACTION_ENCODING_VERSION,
            feature_schema_version=FEATURE_SCHEMA_V1, state_only=False):
    seat = req["p"] - 1
    p, opp = eng.gs.players[seat], eng.gs.players[1 - seat]
    me, known_me = public_snapshot(p, own=True)
    op, known_op = public_snapshot(opp, own=False)
    colors = [{c.card.color[:1] for c in player.clock.cards + player.level_zone.cards}
              for player in (p, opp)]
    if state_only:
        semantic = (qf.extract_semantic_features(eng, req, (), state_only=True)[0]
                    if feature_schema_version >= FEATURE_SCHEMA_V3 else None)
        return encode_decision(req, (), me, op, own_turn=eng.gs.turn == seat,
                               first_turn=eng.gs.turn_no == 1, known=(known_me, known_op),
                               colors=colors, facing=(), feature_schema_version=feature_schema_version,
                               main_actions_this_turn=getattr(eng, 'main_actions_this_turn', 0),
                               stage_moves_this_turn=getattr(eng, 'stage_moves_this_turn', 0),
                               semantic_state=semantic, state_only=True)
    facing = [opp.facing(slot) for slot in STAGE_ORDER]
    stage_uids = {slot: (p.stage[slot].top.uid if p.stage[slot].size else None) for slot in STAGE_ORDER}
    last_move = getattr(eng, "last_main_move", None)
    reverse_flags = [
        is_reverse_of_last_move(action, last_move, eng.gs.turn_no, seat, stage_uids)
        for action in actions
    ] if feature_schema_version >= FEATURE_SCHEMA_V2 else None
    semantic_state, semantic_cands = (
        qf.extract_semantic_features(eng, req, actions)
        if feature_schema_version >= FEATURE_SCHEMA_V3 else (None, None)
    )
    state, choices = encode_decision(req, actions, me, op, own_turn=eng.gs.turn == seat,
                           first_turn=eng.gs.turn_no == 1, known=(known_me, known_op),
                           colors=colors, facing=[(c.level(), c.power()) if c else None for c in facing],
                           action_encoding=action_encoding,
                           feature_schema_version=feature_schema_version,
                           main_actions_this_turn=getattr(eng, "main_actions_this_turn", 0),
                           stage_moves_this_turn=getattr(eng, "stage_moves_this_turn", 0),
                           reverse_flags=reverse_flags,
                           semantic_state=semantic_state,
                           semantic_cands=semantic_cands)
    # v2 ability code is otherwise non-negative. Transport the prior through
    # sampling, the audited transition and PPO without changing tensor widths.
    if req["t"] == "slot_place":
        preferred = (req["empty_slots"] or req["slots"])[0]
        for j, action in enumerate(actions):
            choices[j, PRIOR_COLUMN] = -1 if action.slot == preferred else -3
    elif (req["t"] == "choose" and req.get("meta") == "SearchDeck"
          and getattr(eng, "optional_last", False)):
        if len(actions) != 2 or not actions[1].skip:
            raise ValueError("last-card menu mismatch")
        choices[1, PRIOR_COLUMN] = -2
    return state, choices


PRIOR_COLUMN = ACTION_DIM - 3


def encode_decision(req, actions, me, op, *, own_turn, first_turn, known, colors, facing,
                    action_encoding=ACTION_ENCODING_VERSION,
                    feature_schema_version=FEATURE_SCHEMA_V1,
                    main_actions_this_turn=0, stage_moves_this_turn=0, reverse_flags=None,
                    semantic_state=None, semantic_cands=None, state_only=False):
    """Encode a seat-relative public frame from either environment."""
    state = features.state_features(dict(req, p=1, me=me, op=op))
    state += [float(req["t"] == kind) for kind in DECISIONS]
    state += [float(own_turn), float(first_turn), *(min(count, 8) / 8 for count in known)]
    for active in colors:
        state += [float(color in active) for color in "YGRB"]
    if feature_schema_version >= FEATURE_SCHEMA_V2:
        state += [min(max(int(main_actions_this_turn), 0), 60) / 60.0,
                  min(max(int(stage_moves_this_turn), 0), 10) / 10.0]
    if feature_schema_version >= FEATURE_SCHEMA_V3:
        sem_s = semantic_state if semantic_state is not None else [0.0] * qf.STATE_SEMANTIC_DIM
        if len(sem_s) != qf.STATE_SEMANTIC_DIM:
            raise ValueError("semantic_state width mismatch")
        state += [float(v) for v in sem_s]
    if state_only:
        return torch.tensor(state, dtype=torch.float32), None
    slots = dict(zip(STAGE_ORDER, zip(me["stage"], facing, strict=True), strict=True))
    candidates = []
    flags = reverse_flags if reverse_flags is not None else [False] * len(actions)
    sem_cs = semantic_cands if semantic_cands is not None else [[0.0] * qf.ACTION_SEMANTIC_DIM for _ in actions]
    for action, is_rev, sem_c in zip(actions, flags, sem_cs, strict=True):
        vector = features.card_features(action.card) if action.card else [0.0] * features.CARD_DIM
        extras = [float(action.skip)] + [float(action.slot == slot) for slot in STAGE_ORDER]
        occupant, defender = slots.get(action.slot, ("", None))
        extras += [float(bool(occupant)), float(defender is not None),
                   max(0, defender[0]) / 4 if defender else 0.0,
                   min(defender[1], 16000) / 16000 if defender else 0.0]
        if action.kind == "hand_action" and action_encoding != HAND_REPLAY_ENCODING:
            raise ValueError("hand_action requires replay encoding 3")
        if action_encoding in (ACTION_ENCODING_VERSION, HAND_REPLAY_ENCODING):
            extras += [float(action.destination == slot) for slot in STAGE_ORDER]
            extras += [float(action.kind == kind) for kind in MAIN_ACTION_KINDS]
            extras += [0.0 if action.ability_index is None else float(action.ability_index + 1),
                       float(req.get("amt", 1)), float(bool(req.get("opt")))]
        if action_encoding == HAND_REPLAY_ENCODING:
            extras.append(float(action.kind == "hand_action"))
        if feature_schema_version >= FEATURE_SCHEMA_V2:
            extras.append(float(bool(is_rev)))
        if feature_schema_version >= FEATURE_SCHEMA_V3:
            if len(sem_c) != qf.ACTION_SEMANTIC_DIM:
                raise ValueError("semantic_cand width mismatch")
            extras.extend(float(v) for v in sem_c)
        candidates.append(vector + extras)
    return torch.tensor(state, dtype=torch.float32), torch.tensor(candidates, dtype=torch.float32)


ATTACK_RISK_PARAMS = 5
ATTACK_RISK_KEY = "category_head.attack_risk_v1"


def with_attack_risk(checkpoint):
    """Opt in on a separate in-memory parent. Old checkpoint keys remain unchanged."""
    if checkpoint.get("attack_risk_version", 0) != 0 or ATTACK_RISK_KEY in checkpoint["model"]:
        raise ValueError("attack risk already configured")
    return dict(checkpoint, attack_risk_version=1,
                model={**checkpoint["model"], ATTACK_RISK_KEY: torch.zeros(ATTACK_RISK_PARAMS)})


def attack_risk_features(candidates, categories, mask):
    """Public pre-trigger tradeoff for a single legal front/side pair."""
    front = mask & (categories == CATEGORY_INDEX["attack_front"])
    side = mask & (categories == CATEGORY_INDEX["attack_side"])
    pair = (front.sum(1) == 1) & (side.sum(1) == 1) & (mask.sum(1) == 2)
    d = features.CARD_DIM
    fields = candidates[:, :, [2, 3, d + 8, d + 9]]
    a, soul, level, b = fields.masked_fill(~front.unsqueeze(-1), 0.).sum(1).unbind(1)
    diff = (a * 12000).round() - (b * 16000).round()
    # At saturation the power ordering can be ambiguous. Do not invent a tie.
    known = (a < 1) & (b < 1)
    signal = torch.stack((diff / 16000 * known, (diff < 0) & known, (diff == 0) & known,
                          level, torch.minimum(soul, level * (4 / 6))), dim=1)
    return signal.masked_fill(~pair.unsqueeze(-1), 0.)


class _Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.block = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                   nn.SiLU(), nn.Linear(width, width))

    def forward(self, x):
        return x + self.block(x)


class ArenaNet(nn.Module):
    network_version = 1
    width = 96
    def __init__(self, card_vocab=(), *, action_encoding=ACTION_ENCODING_VERSION,
                 feature_schema_version=FEATURE_SCHEMA_V1,
                 policy_arch_version=POLICY_ARCH_FLAT_V1,
                 independent_critic_encoder: bool = False,
                 candidate_residual_version: int = 0, yesno_mode: str = "off",
                 attack_risk_version: int = 0, clock_isolation_version: int = 0):
        super().__init__()
        if feature_schema_version not in (FEATURE_SCHEMA_V1, FEATURE_SCHEMA_V2, FEATURE_SCHEMA_V3):
            raise ValueError(f"unsupported feature_schema_version: {feature_schema_version}")
        if policy_arch_version not in (POLICY_ARCH_FLAT_V1, POLICY_ARCH_HIERARCHICAL_V1):
            raise ValueError(f"unsupported policy_arch_version: {policy_arch_version}")
        self.action_encoding = action_encoding
        self.feature_schema_version = feature_schema_version
        if type(candidate_residual_version) is not int or candidate_residual_version not in (0, 1):
            raise ValueError("invalid candidate residual version")
        if candidate_residual_version and policy_arch_version != POLICY_ARCH_HIERARCHICAL_V1:
            raise ValueError("candidate residual requires hierarchical policy")
        self.candidate_residual_version = candidate_residual_version
        self.policy_arch_version = policy_arch_version
        self.independent_critic_encoder = bool(independent_critic_encoder)
        self.card_vocab = tuple(card_vocab)
        self.card_lookup = {cid: index for index, cid in enumerate(self.card_vocab, start=1)}
        state_dim = (STATE_DIM_V3 if feature_schema_version >= FEATURE_SCHEMA_V3
                     else (STATE_DIM_V2 if feature_schema_version >= FEATURE_SCHEMA_V2 else STATE_DIM))
        base_action_dim = LEGACY_ACTION_DIM if action_encoding == LEGACY_ACTION_ENCODING else ACTION_DIM
        if action_encoding == HAND_REPLAY_ENCODING:
            base_action_dim += 1
        action_dim = (base_action_dim
                      + (1 if feature_schema_version >= FEATURE_SCHEMA_V2 else 0)
                      + (qf.ACTION_SEMANTIC_DIM if feature_schema_version >= FEATURE_SCHEMA_V3 else 0))
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.state_encoder = nn.Sequential(nn.Linear(state_dim, 96), nn.Tanh())
        self.critic_encoder = (
            nn.Sequential(nn.Linear(state_dim, 96), nn.Tanh())
            if self.independent_critic_encoder else None
        )
        self.action_encoder = nn.Sequential(nn.Linear(action_dim, 96), nn.Tanh())
        self.action_bias = nn.Linear(96, 1)
        self.critic = nn.Sequential(nn.Linear(96, 64), nn.Tanh(), nn.Linear(64, 1))
        self.category_head = (
            nn.Linear(96, NUM_ACTION_CATEGORIES)
            if policy_arch_version == POLICY_ARCH_HIERARCHICAL_V1 else None
        )
        if (type(attack_risk_version) is not int or attack_risk_version not in (0, 1)
                or (attack_risk_version and (self.category_head is None or feature_schema_version != FEATURE_SCHEMA_V2))):
            raise ValueError("invalid attack risk version or architecture")
        self.attack_risk_version = attack_risk_version
        if attack_risk_version:
            self.category_head.register_parameter("attack_risk_v1", nn.Parameter(torch.zeros(ATTACK_RISK_PARAMS)))
        if candidate_residual_version:
            # Part of the actor's existing category head, including its optimizer and fingerprint.
            self.category_head.register_parameter("candidate_residual_v1", nn.Parameter(torch.zeros(192)))
        if yesno_mode not in yn.MODES or (yesno_mode != "off" and (
                self.category_head is None or feature_schema_version not in (FEATURE_SCHEMA_V2, FEATURE_SCHEMA_V3))):
            raise ValueError("unsupported yesno mode")
        self.yesno_mode = yesno_mode
        if yesno_mode == "learned_v1":
            self.category_head.register_parameter("yesno_learned_v1", nn.Parameter(torch.zeros(yn.PARAMS)))
        elif yesno_mode == "center_v1":
            self.category_head.register_buffer("yesno_center_v1", torch.zeros(1))
        if (type(clock_isolation_version) is not int or clock_isolation_version not in (0, 1)
                or (clock_isolation_version and yesno_mode != "learned_v1")):
            raise ValueError("invalid clock isolation")
        self.clock_isolation_version = clock_isolation_version
        if clock_isolation_version:
            for name, key in yn.ANCHOR.items():
                self.register_buffer(name, self.get_parameter(key).detach().clone())
        self.card_embedding = None
        if self.card_vocab:
            self.card_embedding = nn.Embedding(len(self.card_vocab) + 1, 96, padding_idx=0)
            nn.init.zeros_(self.card_embedding.weight)

    def encode_critic_state(self, states):
        return self.critic_encoder(states) if self.critic_encoder is not None else self.state_encoder(states)

    def init_critic_encoder_from_shared(self):
        if self.critic_encoder is None:
            raise ValueError("independent_critic_encoder is False; critic_encoder does not exist")
        with torch.no_grad():
            for p_dst, p_src in zip(self.critic_encoder.parameters(), self.state_encoder.parameters(), strict=True):
                p_dst.copy_(p_src.detach().clone())

    def forward(self, states, candidates, card_ids=None):
        s = self.state_encoder(states)
        sc = self.encode_critic_state(states)
        return self.score_actions(s, candidates, card_ids), self.critic(sc).squeeze(-1)

    def encode_candidates(self, candidates, card_ids=None):
        a = self.action_encoder(candidates)
        if self.card_embedding is not None and card_ids is not None:
            a = a + self.card_embedding(card_ids)
        return a

    def score_actions(self, encoded_states, candidates, card_ids=None):
        return self._scores(encoded_states, self.encode_candidates(candidates, card_ids))

    def _scores(self, encoded_states, a):
        return (a * encoded_states.unsqueeze(1)).sum(-1) / 96 ** 0.5 + self.action_bias(a).squeeze(-1)

    def policy_distribution(self, states, candidates, card_ids=None, *, categories=None, mask=None,
                            category_mix_eps: float = 0.0, yesno_v1=None, actor_only=False):
        """Return (action_log_probs, cat_log_probs, within_log_probs, values).

        For hierarchical_v1: P(a|s) = P_mix(c|s) * P(a|c,s), optionally conditioned on legal candidates.
        For flat_v1: standard masked log_softmax over all legal candidates.
        """
        s = self.state_encoder(states)
        values = None if actor_only else self.critic(self.encode_critic_state(states)).squeeze(-1)
        mode = getattr(self, "placement_mode", 0)
        if mode:
            prior = candidates[:, :, PRIOR_COLUMN]
            candidates = candidates.clone()
            candidates[:, :, PRIOR_COLUMN] = prior.clamp_min(0)
        encoded = self.encode_candidates(candidates, card_ids)
        if self.network_version >= 2:
            if self.network_version >= 3 and categories is not None:
                s, cand_logits = self.interact(s, encoded, mask, categories=categories)
            else:
                s, cand_logits = self.interact(s, encoded, mask)
        else:
            cand_logits = self._scores(s, encoded)
        if mode == 2:
            # Soft start from first-empty teacher. Keep all legal alternatives.
            strength = getattr(self, "eval_slot_prior", 3.0)
            if strength != 3.0 and (strength != 1.5 or self.training or torch.is_grad_enabled()):
                raise ValueError("alternate slot prior requires frozen inference")
            cand_logits = cand_logits + strength * (prior == -1)
        if mask is None:
            mask = torch.ones_like(cand_logits, dtype=torch.bool)
        if self.policy_arch_version == POLICY_ARCH_HIERARCHICAL_V1:
            if categories is None:
                raise ValueError("hierarchical_v1 requires action category indices")
            cat_logits = self.category_head(s)
            if self.attack_risk_version:
                signal = attack_risk_features(candidates, categories, mask)
                cat_logits[:, CATEGORY_INDEX["attack_side"]] += signal @ self.category_head.attack_risk_v1
            if self.candidate_residual_version:
                for name in ("main_use_act", "main_play_event"):
                    cid = CATEGORY_INDEX[name]
                    valid = (mask & (categories == cid)).unsqueeze(-1)
                    count = valid.sum(1)
                    mean = encoded.masked_fill(~valid, 0.).sum(1) / count.clamp_min(1)
                    maximum = encoded.masked_fill(~valid, -torch.inf).amax(1)
                    maximum = maximum.masked_fill(count == 0, 0.)
                    signal = torch.cat((mean * s, maximum * s), dim=1)
                    cat_logits[:, cid] += signal @ self.category_head.candidate_residual_v1
            cat_logits = yn.adjust(self.category_head, self.yesno_mode, cat_logits, categories, mask,
                                   yesno_v1, CATEGORY_INDEX["yesno_accept"], CATEGORY_INDEX["yesno_decline"])
            if self.clock_isolation_version and yesno_v1 is not None:
                cat_logits = yn.isolate(self, states, cat_logits, categories, mask, yesno_v1,
                                        CATEGORY_INDEX["yesno_accept"], CATEGORY_INDEX["yesno_decline"])
            if mode:
                # Conditional skip prior only for optional last-card retrieval.
                danger = ((prior == -2) & mask & (categories == CATEGORY_INDEX["choose_skip"])).any(1)
                cat_logits[:, CATEGORY_INDEX["choose_skip"]] += 12.0 * danger
            action_log_probs, cat_log_probs, within_log_probs = hierarchical_log_probs(
                cat_logits, cand_logits, categories, mask, category_mix_eps=category_mix_eps,
            )
            if getattr(self, "direct_clock_version", 0):
                action_log_probs, cat_log_probs = yn.guard_distribution(
                    states, yesno_v1, categories, mask, action_log_probs, cat_log_probs,
                    CATEGORY_INDEX["yesno_accept"], CATEGORY_INDEX["yesno_decline"])
            return action_log_probs, cat_log_probs, within_log_probs, values
        if category_mix_eps != 0.0:
            raise ValueError("category_mix_eps is only supported for hierarchical_v1")
        masked = cand_logits.masked_fill(~mask, float("-inf"))
        action_log_probs = F.log_softmax(masked, dim=-1)
        action_log_probs = torch.where(mask, action_log_probs, torch.full_like(action_log_probs, float("-inf")))
        return action_log_probs, None, None, values


class ArenaNetV2(ArenaNet):
    """State-conditioned set attention, without positional encodings or shared critic parameters."""
    network_version = 2
    width = 192

    def __init__(self, card_vocab=(), **kwargs):
        super().__init__(card_vocab, **kwargs)
        if (not self.independent_critic_encoder or self.policy_arch_version != POLICY_ARCH_HIERARCHICAL_V1
                or self.feature_schema_version not in (FEATURE_SCHEMA_V2, FEATURE_SCHEMA_V3)
                or self.action_encoding != ACTION_ENCODING_VERSION
                or self.attack_risk_version or self.clock_isolation_version or self.candidate_residual_version):
            raise ValueError("unsupported ArenaNet v2 configuration")
        w = self.width

        def encoder(dim):
            return nn.Sequential(nn.Linear(dim, w), _Residual(w), nn.LayerNorm(w))

        self.state_encoder = encoder(self.state_dim)
        self.action_encoder = encoder(self.action_dim)
        self.critic_encoder = encoder(self.state_dim)
        self.critic = nn.Sequential(nn.Linear(w, 64), nn.SiLU(), nn.Linear(64, 1))
        if self.card_vocab:
            self.card_embedding = nn.Embedding(len(self.card_vocab) + 1, w, padding_idx=0)
            nn.init.zeros_(self.card_embedding.weight)
        self.query = nn.Linear(w, w)
        self.key = nn.Linear(w, w)
        self.value = nn.Linear(w, w)
        self.menu_norm = nn.LayerNorm(w)
        self.pool_score = nn.Linear(w, 1, bias=False)
        self.fuse = nn.Sequential(nn.Linear(2*w, w), nn.SiLU(), nn.LayerNorm(w))
        self.action_bias = nn.Sequential(nn.Linear(w, 64), nn.SiLU(), nn.Linear(64, 1))
        self.category_head = nn.Linear(w, NUM_ACTION_CATEGORIES)
        if self.yesno_mode == "learned_v1":
            self.category_head.register_parameter("yesno_learned_v1", nn.Parameter(torch.zeros(yn.PARAMS)))
        elif self.yesno_mode == "center_v1":
            self.category_head.register_buffer("yesno_center_v1", torch.zeros(1))

    @staticmethod
    def clean_menu(candidates, ids, mask):
        if mask.dtype != torch.bool or mask.shape != candidates.shape[:2] or not mask.any(1).all():
            raise ValueError("missing legal candidates")
        return (candidates.masked_fill(~mask.unsqueeze(-1), 0.),
                None if ids is None else ids.masked_fill(~mask, 0))

    def interact(self, state, actions, mask):
        query = self.query(actions + state[:, None])
        context = F.scaled_dot_product_attention(query[:, None], self.key(actions)[:, None],
                                                 self.value(actions)[:, None], attn_mask=mask[:, None, None, :])
        h = self.menu_norm(actions + context[:, 0])
        w = self.pool_score(torch.tanh(h + state[:, None])).squeeze(-1).masked_fill(~mask, -torch.inf)
        pooled = torch.bmm(w.softmax(1)[:, None], h).squeeze(1)
        fused = self.fuse(torch.cat((state, pooled), -1))
        score = self._scores(fused, h)
        return fused, score.masked_fill(~mask, -torch.inf)

    def _scores(self, state, h):
        return (state[:, None] * h).sum(-1) / self.width**0.5 + self.action_bias(h).squeeze(-1)

    def canonical_menu(self, candidates, ids, mask, categories=None):
        # Remove padding before GEMMs. Lexicographic ranks make reductions reproducible
        # even when otherwise equivalent menus arrive in a different order.
        if mask is None:
            mask = torch.ones(candidates.shape[:2], device=candidates.device, dtype=torch.bool)
        x, ids = self.clean_menu(candidates, ids, mask)
        keys = [x.detach()]
        for part in (ids, categories):
            if part is not None:
                keys.append(part.masked_fill(~mask, 0).unsqueeze(-1).to(x.dtype))
        key = torch.cat(keys, dim=-1)
        _, ranks = torch.unique(key.flatten(0, 1), dim=0, sorted=True, return_inverse=True)
        ranks = ranks.reshape_as(mask).masked_fill(~mask, -1)
        width = int(mask.sum(1).max())
        order = ranks.argsort(dim=1, descending=True, stable=True)
        take = order[:, :width]
        rows = torch.arange(len(x), device=x.device)[:, None]
        def compact(t):
            return None if t is None else t[rows, take]

        def restore(t):
            return F.pad(t, (0, mask.shape[1] - width), value=-torch.inf).gather(1, order.argsort(1))

        return compact(x), compact(ids), compact(mask), compact(categories), restore

    def policy_distribution(self, states, candidates, card_ids=None, *, categories=None, mask=None,
                            category_mix_eps=0.0, yesno_v1=None, actor_only=False):
        x, ids, valid, cats, restore = self.canonical_menu(candidates, card_ids, mask, categories)
        lp, cp, within, value = super().policy_distribution(
            states, x, ids, categories=cats, mask=valid, category_mix_eps=category_mix_eps, yesno_v1=yesno_v1,
            actor_only=actor_only)
        return restore(lp), cp, restore(within), value

    def score_actions(self, encoded_states, candidates, card_ids=None, *, mask=None):
        x, ids, valid, _, restore = self.canonical_menu(candidates, card_ids, mask)
        return restore(self.interact(encoded_states, self.encode_candidates(x, ids), valid)[1])

    def forward(self, states, candidates, card_ids=None, *, mask=None):
        logits = self.score_actions(self.state_encoder(states), candidates, card_ids, mask=mask)
        return logits, self.critic(self.critic_encoder(states)).squeeze(-1)


# Semantic decision groups for ArenaNetV3 decoupled heads (21 ACTION_CATEGORIES -> 6 groups):
# 0: main_action (0..5), 1: clock (6..7), 2: climax (8..9),
# 3: attack (10..14), 4: yesno (17..18), 5: choose_other (15, 16, 19, 20).
DECISION_GROUP_NAMES = ("main_action", "clock", "climax", "attack", "yesno", "choose_other")
DECISION_GROUP_FOR_CATEGORY = (
    0, 0, 0, 0, 0, 0,  # main_play_char .. main_hand_action
    1, 1,              # clock_card, clock_skip
    2, 2,              # climax_card, climax_skip
    3, 3, 3, 3, 3,     # attack_select .. attack_direct
    5, 5,              # level_select, end_discard_select
    4, 4,              # yesno_accept, yesno_decline
    5, 5,              # choose_select, choose_skip
)
assert len(DECISION_GROUP_FOR_CATEGORY) == NUM_ACTION_CATEGORIES


class ArenaNetV3(ArenaNetV2):
    """Decoupled decision-group residual adapters + semantic-gated card representation.

    Preserves exact permutation equivariance, padding isolation, independent critic encoder,
    and zero-error warm-start equivalence from ArenaNetV2 checkpoints.
    """
    network_version = 3
    width = 192
    num_decision_groups = len(DECISION_GROUP_NAMES)

    def __init__(self, card_vocab=(), *, card_id_dropout_p: float = 0.0, **kwargs):
        super().__init__(card_vocab, **kwargs)
        w = self.width
        self.card_id_dropout_p = float(card_id_dropout_p)
        if not (0.0 <= self.card_id_dropout_p < 1.0):
            raise ValueError("card_id_dropout_p must be in [0, 1)")
        self.register_buffer(
            "_cat_to_group",
            torch.tensor(DECISION_GROUP_FOR_CATEGORY, dtype=torch.long),
            persistent=False,
        )
        self.group_adapters = nn.ModuleList()
        for _ in range(self.num_decision_groups):
            fc1 = nn.Linear(w, 64)
            fc2 = nn.Linear(64, w)
            nn.init.zeros_(fc2.weight)
            nn.init.zeros_(fc2.bias)
            self.group_adapters.append(nn.Sequential(fc1, nn.SiLU(), fc2))
        self.card_id_gate = nn.Sequential(nn.Linear(w, 64), nn.SiLU(), nn.Linear(64, w))
        nn.init.zeros_(self.card_id_gate[-1].weight)
        nn.init.zeros_(self.card_id_gate[-1].bias)

    def encode_candidates(self, candidates, card_ids=None):
        a_sem = self.action_encoder(candidates)
        if self.card_embedding is not None and card_ids is not None:
            if self.training and self.card_id_dropout_p > 0.0:
                drop = torch.rand(card_ids.shape, device=card_ids.device) < self.card_id_dropout_p
                card_ids = card_ids.masked_fill(drop, 0)
            gate = 1.0 + torch.tanh(self.card_id_gate(a_sem))
            a_sem = a_sem + gate * self.card_embedding(card_ids)
        return a_sem

    def interact(self, state, actions, mask, categories=None):
        query = self.query(actions + state[:, None])
        context = F.scaled_dot_product_attention(
            query[:, None], self.key(actions)[:, None],
            self.value(actions)[:, None], attn_mask=mask[:, None, None, :],
        )
        h = self.menu_norm(actions + context[:, 0])
        w = self.pool_score(torch.tanh(h + state[:, None])).squeeze(-1).masked_fill(~mask, -torch.inf)
        pooled = torch.bmm(w.softmax(1)[:, None], h).squeeze(1)
        fused = self.fuse(torch.cat((state, pooled), -1))
        if categories is not None:
            rows = torch.arange(fused.shape[0], device=fused.device)
            first_valid = mask.to(torch.int64).argmax(dim=1)
            grp = self._cat_to_group[categories[rows, first_valid]]
            if grp.numel() == 1 and grp.device.type == 'cpu' and not self.training and torch.is_inference_mode_enabled():
                # One valid row belongs to exactly one adapter.
                delta = self.group_adapters[int(grp[0])](fused)
            else:
                delta = torch.zeros_like(fused)
                for g_idx in range(self.num_decision_groups):
                    sel = (grp == g_idx)
                    if sel.any():
                        delta[sel] = self.group_adapters[g_idx](fused[sel])
            fused = fused + delta
        score = self._scores(fused, h)
        return fused, score.masked_fill(~mask, -torch.inf)

    @classmethod
    def from_v2_checkpoint(cls, checkpoint, *, card_id_dropout_p: float = 0.0, extra_vocab=()):
        """Warm-start an ArenaNetV3 with exact 0.0 initial policy equivalence to a v2 checkpoint.

        Optional extra_vocab appends new unseen card IDs (zero-initialized embedding rows) while
        preserving exact 1:1 embedding indices and 0.0 initial output drift on all original cards.
        """
        v2 = build_model_from_checkpoint(checkpoint)
        if getattr(v2, "network_version", 1) != 2:
            raise ValueError("from_v2_checkpoint requires an ArenaNetV2 checkpoint")
        old_vocab = list(checkpoint.get("card_vocab", ()))
        old_set = set(old_vocab)
        if any(not isinstance(cid, str) or not cid for cid in extra_vocab):
            raise ValueError("invalid extra_vocab")
        added = [cid for cid in extra_vocab if cid not in old_set]
        if len(set(added)) != len(added):
            raise ValueError("duplicate entries in extra_vocab")
        full_vocab = old_vocab + added
        v3 = cls(
            card_vocab=full_vocab,
            card_id_dropout_p=card_id_dropout_p,
            action_encoding=checkpoint_action_encoding(checkpoint),
            feature_schema_version=checkpoint_feature_schema(checkpoint),
            policy_arch_version=checkpoint_policy_arch(checkpoint),
            independent_critic_encoder=True,
            yesno_mode=checkpoint.get("yesno_mode", "off"),
            attack_risk_version=checkpoint.get("attack_risk_version", 0),
            clock_isolation_version=checkpoint.get("clock_isolation_version", 0),
            candidate_residual_version=checkpoint.get("candidate_residual_version", 0),
        )
        mode = getattr(v2, "placement_mode", 0)
        if mode:
            v3.placement_mode = mode
            v3.register_buffer("placement_pin", torch.tensor([mode]))
        dcv = getattr(v2, "direct_clock_version", 0)
        if dcv:
            v3.direct_clock_version = dcv
            v3.register_buffer("direct_clock_pin", torch.tensor([dcv]))
        sd = dict(v2.state_dict())
        if added and "card_embedding.weight" in sd:
            old_emb = sd["card_embedding.weight"]
            new_emb = torch.zeros(len(full_vocab) + 1, old_emb.shape[1], dtype=old_emb.dtype)
            new_emb[:old_emb.shape[0]].copy_(old_emb)
            sd["card_embedding.weight"] = new_emb
        missing, unexpected = v3.load_state_dict(sd, strict=False)
        if unexpected:
            raise ValueError(f"unexpected keys loading v2 into v3: {unexpected}")
        allowed_prefixes = ("group_adapters.", "card_id_gate.")
        bad_missing = [k for k in missing if not k.startswith(allowed_prefixes)]
        if bad_missing:
            raise ValueError(f"missing core keys loading v2 into v3: {bad_missing}")
        return v3

    @classmethod
    def expand_vocab(cls, checkpoint, extra_vocab=(), *, card_id_dropout_p: float = 0.0):
        """Expand a v2 or v3 checkpoint into an ArenaNetV3 with additional unseen card IDs.

        New embedding rows are zero-initialized so all original cards keep exact 0.0 initial drift.
        """
        old = build_model_from_checkpoint(checkpoint)
        nv = getattr(old, "network_version", 1)
        if nv == 2:
            return cls.from_v2_checkpoint(
                checkpoint, card_id_dropout_p=card_id_dropout_p, extra_vocab=extra_vocab
            )
        if nv != 3:
            raise ValueError(f"expand_vocab requires ArenaNetV2 or ArenaNetV3 checkpoint, got v{nv}")
        old_vocab = list(checkpoint.get("card_vocab", ()))
        old_set = set(old_vocab)
        if any(not isinstance(cid, str) or not cid for cid in extra_vocab):
            raise ValueError("invalid extra_vocab")
        added = [cid for cid in extra_vocab if cid not in old_set]
        if len(set(added)) != len(added):
            raise ValueError("duplicate entries in extra_vocab")
        full_vocab = old_vocab + added
        v3 = cls(
            card_vocab=full_vocab,
            card_id_dropout_p=card_id_dropout_p,
            action_encoding=checkpoint_action_encoding(checkpoint),
            feature_schema_version=checkpoint_feature_schema(checkpoint),
            policy_arch_version=checkpoint_policy_arch(checkpoint),
            independent_critic_encoder=True,
            yesno_mode=checkpoint.get("yesno_mode", "off"),
            attack_risk_version=checkpoint.get("attack_risk_version", 0),
            clock_isolation_version=checkpoint.get("clock_isolation_version", 0),
            candidate_residual_version=checkpoint.get("candidate_residual_version", 0),
        )
        mode = getattr(old, "placement_mode", 0)
        if mode:
            v3.placement_mode = mode
            v3.register_buffer("placement_pin", torch.tensor([mode]))
        dcv = getattr(old, "direct_clock_version", 0)
        if dcv:
            v3.direct_clock_version = dcv
            v3.register_buffer("direct_clock_pin", torch.tensor([dcv]))
        sd = dict(old.state_dict())
        if added and "card_embedding.weight" in sd:
            old_emb = sd["card_embedding.weight"]
            new_emb = torch.zeros(len(full_vocab) + 1, old_emb.shape[1], dtype=old_emb.dtype)
            new_emb[:old_emb.shape[0]].copy_(old_emb)
            sd["card_embedding.weight"] = new_emb
        v3.load_state_dict(sd, strict=True)
        return v3

    @classmethod
    def upgrade_to_schema_v3(cls, checkpoint, *, card_id_dropout_p: float = 0.0):
        """Losslessly upgrade an ArenaNetV3 (feature_schema_version=2) checkpoint to schema v3.

        Zero-pads the new semantic input columns in state_encoder, critic_encoder, and action_encoder
        so initial policy log-probs and critic values have exact 0.0 drift vs the parent checkpoint.
        """
        old = build_model_from_checkpoint(checkpoint)
        if getattr(old, "network_version", 1) != 3:
            raise ValueError("upgrade_to_schema_v3 requires an ArenaNetV3 checkpoint")
        if old.feature_schema_version == FEATURE_SCHEMA_V3:
            return old
        if old.feature_schema_version != FEATURE_SCHEMA_V2:
            raise ValueError(f"unsupported source schema: {old.feature_schema_version}")
        v3 = cls(
            card_vocab=list(checkpoint.get("card_vocab", ())),
            card_id_dropout_p=card_id_dropout_p,
            action_encoding=checkpoint_action_encoding(checkpoint),
            feature_schema_version=FEATURE_SCHEMA_V3,
            policy_arch_version=checkpoint_policy_arch(checkpoint),
            independent_critic_encoder=True,
            yesno_mode=checkpoint.get("yesno_mode", "off"),
            attack_risk_version=checkpoint.get("attack_risk_version", 0),
            clock_isolation_version=checkpoint.get("clock_isolation_version", 0),
            candidate_residual_version=checkpoint.get("candidate_residual_version", 0),
        )
        mode = getattr(old, "placement_mode", 0)
        if mode:
            v3.placement_mode = mode
            v3.register_buffer("placement_pin", torch.tensor([mode]))
        dcv = getattr(old, "direct_clock_version", 0)
        if dcv:
            v3.direct_clock_version = dcv
            v3.register_buffer("direct_clock_pin", torch.tensor([dcv]))
        sd = dict(old.state_dict())
        for key, new_in in (
            ("state_encoder.0.weight", STATE_DIM_V3),
            ("critic_encoder.0.weight", STATE_DIM_V3),
            ("action_encoder.0.weight", ACTION_DIM_V3),
        ):
            w_old = sd[key]
            w_new = torch.zeros(w_old.shape[0], new_in, dtype=w_old.dtype)
            w_new[:, :w_old.shape[1]].copy_(w_old)
            sd[key] = w_new
        v3.load_state_dict(sd, strict=True)
        return v3


@dataclass
class Decision:
    state: torch.Tensor
    candidates: torch.Tensor
    index: int
    card_ids: torch.Tensor | None = None


ZERO_TEACHER_SCOPE = frozenset((
    "mulligan", "level", "clock", "main_action", "climax_play",
    "attack_choice", "attack_mode", "counter", "encore", "end_discard",
    "yesno", "choose", "choose_multi", "slot_place", "multi", "number", "deck_reorder",
))


class ArenaDriver:
    def __init__(self, eng, model, rng, *, record=False, greedy=False, model_decisions=None,
                 record_lookup=None, action_encoding=ACTION_ENCODING_VERSION,
                 category_mix_eps: float = 0.0):
        self.eng = eng
        self.model = model
        self.rng = rng
        self.record = record
        self.greedy = greedy
        self.model_decisions = model_decisions
        self.category_mix_eps = float(category_mix_eps)
        self.heuristic = players.HeuristicDriver(eng)
        self.trajectory = []
        self.card_lookup = model.card_lookup if model is not None else record_lookup
        self.action_encoding = model.action_encoding if model is not None else action_encoding
        self.feature_schema_version = (
            getattr(model, "feature_schema_version", FEATURE_SCHEMA_V1) if model is not None else FEATURE_SCHEMA_V1
        )
        self.decision_sources = Counter()
        self.search_actor_only = False

    def _score_and_pick(self, dec_type, sub_req, actions):
        state, candidates = observe(
            self.eng, sub_req, actions,
            action_encoding=self.action_encoding,
            feature_schema_version=self.feature_schema_version,
        )
        card_ids = None
        if self.card_lookup:
            card_ids = torch.tensor([self.card_lookup.get((action.card or {}).get("id"), 0)
                                     for action in actions], dtype=torch.long)
        with (nullcontext() if torch.is_inference_mode_enabled() else torch.inference_mode()):
            if getattr(self.model, "policy_arch_version", POLICY_ARCH_FLAT_V1) == POLICY_ARCH_HIERARCHICAL_V1:
                cats = torch.tensor([action_categories(dec_type, actions)], dtype=torch.long)
                mask = torch.ones((1, len(actions)), dtype=torch.bool)
                logp, _, _, _ = yield dict(
                    states=state.unsqueeze(0), candidates=candidates.unsqueeze(0),
                    card_ids=card_ids.unsqueeze(0) if card_ids is not None else None,
                    categories=cats, mask=mask,
                    category_mix_eps=self.category_mix_eps,
                    **(dict(actor_only=True) if self.search_actor_only else {}),
                    yesno_v1=yn.batch([yn.live(self.model, self.eng, sub_req)]),
                )
                index = int(logp[0].argmax()) if self.greedy else int(torch.multinomial(logp[0].exp(), 1, generator=self.rng))
            else:
                encoded_state = self.model.state_encoder(state.unsqueeze(0))
                logits = self.model.score_actions(encoded_state, candidates.unsqueeze(0),
                                                  card_ids.unsqueeze(0) if card_ids is not None else None)
                index = int(logits[0].argmax()) if self.greedy else int(torch.multinomial(logits[0].softmax(0), 1, generator=self.rng))
        return index, state, candidates, card_ids

    def _answer_mulligan(self, req):
        uids = list(req.get("uids") or [])
        if not uids:
            self.decision_sources["mulligan", "forced"] += 1
            return []
        visible = players.uid_map(self.eng)
        remaining = list(range(len(uids)))
        discarded = []
        while remaining:
            sub_uids = [uids[i] for i in remaining]
            encoded = [encode.card_json(visible[u], k) for k, u in enumerate(sub_uids)]
            actions = [Action([k], card, None, kind="choose", target=u) for k, (card, u) in enumerate(zip(encoded, sub_uids))]
            actions.append(Action([], skip=True, kind="skip", amount=0))
            sub_req = dict(req, t="choose", amt=1, opt=1, meta="mulligan", uids=sub_uids)
            index, state, candidates, card_ids = yield from self._score_and_pick("choose", sub_req, actions)
            if self.record:
                self.trajectory.append(Decision(state, candidates, index, card_ids))
            if actions[index].skip:
                break
            discarded.append(remaining.pop(index))
        self.decision_sources["mulligan", "model"] += 1
        return sorted(discarded)

    def _answer_choose_multi(self, req):
        uids = list(req.get("uids") or [])
        amt = int(req.get("amt", 1))
        opt = bool(req.get("opt", False))
        if not uids or amt <= 0:
            self.decision_sources["choose", "forced"] += 1
            return []
        max_picks = min(amt, len(uids))
        if not opt and max_picks == len(uids):
            self.decision_sources["choose", "forced"] += 1
            return list(range(len(uids)))
        visible = players.uid_map(self.eng)
        remaining = list(range(len(uids)))
        picked = []
        while remaining and len(picked) < max_picks:
            sub_uids = [uids[i] for i in remaining]
            encoded = [encode.card_json(visible[u], k) for k, u in enumerate(sub_uids)]
            actions = [Action([k], card, None, kind="choose", target=u) for k, (card, u) in enumerate(zip(encoded, sub_uids))]
            if opt:
                actions.append(Action([], skip=True, kind="skip", amount=0))
            if len(actions) == 1:
                if not actions[0].skip:
                    picked.append(remaining.pop(0))
                break
            sub_req = dict(req, t="choose", amt=1, opt=int(opt), uids=sub_uids)
            index, state, candidates, card_ids = yield from self._score_and_pick("choose", sub_req, actions)
            if self.record:
                self.trajectory.append(Decision(state, candidates, index, card_ids))
            if actions[index].skip:
                break
            picked.append(remaining.pop(index))
        self.decision_sources["choose", "model"] += 1
        return picked

    def _answer_counter(self, req):
        uids = list(req.get("uids") or [])
        if not uids:
            self.decision_sources["counter", "forced"] += 1
            return []
        visible = players.uid_map(self.eng)
        encoded = [encode.card_json(visible[u], k) for k, u in enumerate(uids)]
        actions = [Action([k], card, None, kind="choose", target=u) for k, (card, u) in enumerate(zip(encoded, uids))]
        actions.append(Action([], skip=True, kind="skip", amount=0))
        sub_req = dict(req, t="choose", amt=1, opt=1, uids=uids)
        index, state, candidates, card_ids = yield from self._score_and_pick("choose", sub_req, actions)
        if self.record:
            self.trajectory.append(Decision(state, candidates, index, card_ids))
        self.decision_sources["counter", "model"] += 1
        return actions[index].answer

    def _answer_encore(self, req):
        actions = [Action(False, skip=True, kind="decline", amount=0), Action(True, kind="accept")]
        sub_req = dict(req, t="yesno", amt=1, opt=1)
        index, state, candidates, card_ids = yield from self._score_and_pick("yesno", sub_req, actions)
        if self.record:
            self.trajectory.append(Decision(state, candidates, index, card_ids))
        self.decision_sources["encore", "model"] += 1
        return actions[index].answer

    def _answer_multi_or_number(self, req):
        t = req["t"]
        if t == "multi":
            choices = list(req.get("choices") or [])
            if len(choices) <= 1:
                self.decision_sources["multi", "forced"] += 1
                return [0] if choices else []
            actions = [Action([i], None, None, kind="choose", amount=i) for i in range(len(choices))]
            sub_req = dict(req, t="choose", amt=1, opt=0, uids=[])
            index, state, candidates, card_ids = yield from self._score_and_pick("choose", sub_req, actions)
            if self.record:
                self.trajectory.append(Decision(state, candidates, index, card_ids))
            self.decision_sources["multi", "model"] += 1
            return [index]
        lo, hi = int(req.get("minimum", 0)), int(req.get("maximum", 0))
        vals = list(range(lo, hi + 1))
        if len(vals) <= 1:
            self.decision_sources["number", "forced"] += 1
            return lo
        actions = [Action(v, None, None, kind="choose", amount=v) for v in vals]
        sub_req = dict(req, t="choose", amt=1, opt=0, uids=[])
        index, state, candidates, card_ids = yield from self._score_and_pick("choose", sub_req, actions)
        if self.record:
            self.trajectory.append(Decision(state, candidates, index, card_ids))
        self.decision_sources["number", "model"] += 1
        return vals[index]

    def _answer_deck_reorder(self, req):
        uids = list(req.get("uids") or [])
        if len(uids) <= 1:
            self.decision_sources["deck_reorder", "forced"] += 1
            return []
        visible = players.uid_map(self.eng)
        encoded = [encode.card_json(visible[u], k) for k, u in enumerate(uids)]
        actions = [Action([k], card, None, kind="choose", target=u) for k, (card, u) in enumerate(zip(encoded, uids))]
        actions.append(Action([], skip=True, kind="skip", amount=0))
        sub_req = dict(req, t="choose", amt=1, opt=1, uids=uids)
        index, state, candidates, card_ids = yield from self._score_and_pick("choose", sub_req, actions)
        if self.record:
            self.trajectory.append(Decision(state, candidates, index, card_ids))
        self.decision_sources["deck_reorder", "model"] += 1
        if actions[index].skip or index == 0:
            return []
        return [[uids[0], uids[index]]]

    def answer(self, req):
        steps = self.answer_steps(req)
        result = None
        while True:
            try:
                request = steps.send(result)
            except StopIteration as done:
                return done.value
            result = self.model.policy_distribution(
                request.pop('states'), request.pop('candidates'), request.pop('card_ids'), **request)

    def answer_steps(self, req):
        # A multi-pick answer may suspend more than once before recording its source.
        if self.model is None and not self.record:
            self.decision_sources[req["t"], "heuristic"] += 1
            return self.heuristic.answer(req)
        if self.model_decisions is not None and req["t"] not in self.model_decisions:
            self.decision_sources[req["t"], "fallback"] += 1
            return self.heuristic.answer(req)
        if self.model is not None and self.model_decisions is not None:
            if req["t"] == "mulligan" and "mulligan" in self.model_decisions:
                return (yield from self._answer_mulligan(req))
            if req["t"] == "counter" and "counter" in self.model_decisions:
                return (yield from self._answer_counter(req))
            if req["t"] == "encore" and "encore" in self.model_decisions:
                return (yield from self._answer_encore(req))
            if req["t"] == "deck_reorder" and "deck_reorder" in self.model_decisions:
                return (yield from self._answer_deck_reorder(req))
            if req["t"] in ("multi", "number") and req["t"] in self.model_decisions:
                return (yield from self._answer_multi_or_number(req))
            if req["t"] == "end_discard" and req.get("amt", 1) > 1 and "end_discard" in self.model_decisions:
                return (yield from self._answer_choose_multi(dict(req, opt=0)))
            if req["t"] == "choose" and req.get("amt", 1) > 1 and "choose_multi" in self.model_decisions:
                return (yield from self._answer_choose_multi(req))
        actions = enumerate_actions(self.eng, req)
        if not actions:
            self.decision_sources[req["t"], "fallback"] += 1
            return self.heuristic.answer(req)
        if len(actions) == 1:
            self.decision_sources[req["t"], "forced"] += 1
            return actions[0].answer
        state, candidates = observe(
            self.eng, req, actions,
            action_encoding=self.action_encoding,
            feature_schema_version=self.feature_schema_version,
        )
        card_ids = None
        if self.card_lookup:
            card_ids = torch.tensor([self.card_lookup.get((action.card or {}).get("id"), 0)
                                     for action in actions], dtype=torch.long)
        if self.model is None:
            answer = self.heuristic.answer(req)
            index = next((i for i, a in enumerate(actions) if a.answer == answer), None)
            if index is None:
                self.decision_sources[req["t"], "unrepresented_teacher"] += 1
                return answer
        else:
            with (nullcontext() if torch.is_inference_mode_enabled() else torch.inference_mode()):
                if getattr(self.model, "policy_arch_version", POLICY_ARCH_FLAT_V1) == POLICY_ARCH_HIERARCHICAL_V1:
                    cats = torch.tensor([action_categories(req["t"], actions)], dtype=torch.long)
                    mask = torch.ones((1, len(actions)), dtype=torch.bool)
                    logp, _, _, _ = yield dict(
                        states=state.unsqueeze(0), candidates=candidates.unsqueeze(0),
                        card_ids=card_ids.unsqueeze(0) if card_ids is not None else None,
                        categories=cats, mask=mask,
                        category_mix_eps=self.category_mix_eps,
                        **(dict(actor_only=True) if self.search_actor_only else {}),
                        yesno_v1=yn.batch([yn.live(self.model, self.eng, req)]),
                    )
                    if self.greedy:
                        index = int(logp[0].argmax())
                    else:
                        index = int(torch.multinomial(logp[0].exp(), 1, generator=self.rng))
                else:
                    encoded_state = self.model.state_encoder(state.unsqueeze(0))
                    logits = self.model.score_actions(encoded_state, candidates.unsqueeze(0),
                                                      card_ids.unsqueeze(0) if card_ids is not None else None)
                    if self.greedy:
                        index = int(logits[0].argmax())
                    else:
                        index = int(torch.multinomial(logits[0].softmax(0), 1, generator=self.rng))
        self.decision_sources[req["t"], "teacher" if self.model is None else "model"] += 1
        if self.record:
            self.trajectory.append(Decision(state, candidates, index, card_ids))
        return actions[index].answer


def rollout(db, deck, seed, seat, learner, opponent, *, record=False, greedy=False,
            model_decisions=None, main_acts=True, act_stats=None, opponent_deck=None,
            rule_audit=None, record_lookup=None, action_encoding=ACTION_ENCODING_VERSION,
            stage_moves=False):
    other_deck = deck if opponent_deck is None else opponent_deck
    seat_decks = (deck, other_deck) if seat == 1 else (other_deck, deck)
    gs = GameState(db, seat_decks, seed=seed)
    eng = Engine(gs, None, seed=seed, main_acts=main_acts, stage_moves=stage_moves)
    eng.rule_audit = rule_audit
    rng = torch.Generator().manual_seed(seed)
    left = ArenaDriver(eng, learner, rng, record=record, greedy=greedy,
                       model_decisions=model_decisions, record_lookup=record_lookup,
                       action_encoding=action_encoding)
    right = ArenaDriver(eng, opponent, rng, greedy=greedy)
    drivers = {seat: left, 3 - seat: right}
    game = eng.play_game()
    try:
        req = next(game)
        while True:
            req = game.send(drivers[req["p"]].answer(req))
    except StopIteration:
        pass
    if selfplay.conservation(gs) != {idx: len(cards) for idx, cards in enumerate(seat_decks)}:
        raise RuntimeError(f"deck conservation failed on seed {seed}, seat {seat}")
    if act_stats is not None:
        for role, driver in (("learner", left), ("opponent", right)):
            act_stats[role]["decision_sources"].update(
                {f"{kind}/{source}": count for (kind, source), count in driver.decision_sources.items()})
        for (idx, cid), count in eng.main_act_uses.items():
            role = "learner" if idx == seat - 1 else "opponent"
            act_stats[role]["uses"][cid] += count
            act_stats[role]["cards_added"][cid] += eng.main_act_cards_added[idx, cid]
    result = None if gs.winner is None else (1 if gs.winner == seat - 1 else -1)
    return result, left.trajectory


def new_act_stats():
    return {role: {"uses": Counter(), "cards_added": Counter(), "decision_sources": Counter()}
            for role in ("learner", "opponent")}


@dataclass(frozen=True)
class RolloutJob:
    seed: int
    seat: int
    learner_deck: str
    opponent_deck: str
    opponent_index: int = 0


def init_worker(definitions, decks):
    global _worker_db, _worker_decks
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _worker_db = definitions
    _worker_decks = decks


def snapshot_weights(model):
    if model is None:
        return None
    return (model.card_vocab, model.action_encoding,
            {name: value.detach().numpy() for name, value in model.state_dict().items()})


def load_snapshot(snapshot):
    if snapshot is None:
        return None
    vocab, action_encoding, weights = snapshot
    model = ArenaNet(vocab, action_encoding=action_encoding).eval()
    model.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    return model


def rollout_job(db, decks, job, learner, opponents, **options):
    return rollout(db, decks[job.learner_deck], job.seed, job.seat, learner,
                   opponents[job.opponent_index], opponent_deck=decks[job.opponent_deck], **options)


def rollout_batch(jobs, learner_weights, opponent_weights, options, audit_rules):
    learner = load_snapshot(learner_weights)
    opponents = {i: load_snapshot(opponent_weights[i]) for i in {job.opponent_index for job in jobs}}
    act_stats = new_act_stats()
    rule_audit = Counter() if audit_rules else None
    results = []
    trajectory = []
    for job in jobs:
        result, decisions = rollout_job(_worker_db, _worker_decks, job, learner, opponents,
                                        act_stats=act_stats, rule_audit=rule_audit, **options)
        results.append((result, len(decisions)))
        trajectory.extend(decisions)
    packed = None
    if trajectory:
        states = torch.stack([d.state for d in trajectory]).numpy()
        candidates = torch.cat([d.candidates for d in trajectory]).numpy()
        card_ids = None
        if trajectory[0].card_ids is not None:
            card_ids = zlib.compress(torch.cat([d.card_ids for d in trajectory]).numpy().tobytes(), level=1)
        packed = (zlib.compress(states, level=1), zlib.compress(candidates, level=1),
                  [len(d.candidates) for d in trajectory],
                  [d.index for d in trajectory], card_ids)
    return results, act_stats, packed, rule_audit


class RolloutPool:
    def __init__(self, workers, db, decks):
        self.workers = workers
        if not isinstance(decks, dict):
            decks = {DECK_NAME: decks}
        definitions = {cid: db.get(cid) for cid in {cid for deck in decks.values() for cid in deck}}
        self.executor = ProcessPoolExecutor(max_workers=workers, initializer=init_worker,
                                            initargs=(definitions, decks))

    def run(self, jobs, learner, opponents, *, rule_audit=None, **options):
        batch_size = (len(jobs) + self.workers - 1) // self.workers
        batches = [jobs[i:i + batch_size] for i in range(0, len(jobs), batch_size)]
        batches_out = self.executor.map(rollout_batch, batches, repeat(snapshot_weights(learner)),
                                        repeat([snapshot_weights(net) for net in opponents]), repeat(options),
                                        repeat(rule_audit is not None))
        episodes = []
        stats = new_act_stats()
        for results, batch_stats, packed, batch_audit in batches_out:
            decisions = []
            if packed is not None:
                states, candidates, counts, indices, raw_card_ids = packed
                states = np.frombuffer(zlib.decompress(states), dtype=np.float32).copy()
                candidates = np.frombuffer(zlib.decompress(candidates), dtype=np.float32).copy()
                card_ids = repeat(None, len(counts))
                if raw_card_ids is not None:
                    ids = np.frombuffer(zlib.decompress(raw_card_ids), dtype=np.int64).copy()
                    card_ids = torch.from_numpy(ids).split(counts)
                decisions = [Decision(state, actions, index, ids) for state, actions, index, ids in
                             zip(torch.from_numpy(states).reshape(-1, STATE_DIM),
                                 torch.from_numpy(candidates).reshape(sum(counts), -1).split(counts),
                                 indices, card_ids, strict=True)]
            start = 0
            for result, count in results:
                episodes.append((result, decisions[start:start + count]))
                start += count
            for role, metrics in stats.items():
                for metric, counter in metrics.items():
                    counter.update(batch_stats[role][metric])
            if rule_audit is not None:
                rule_audit.update(batch_audit)
        return episodes, stats

    def close(self):
        self.executor.shutdown(cancel_futures=True)


def batch_mask(count, width):
    if count.ndim != 1 or (count <= 0).any() or (count > width).any():
        raise ValueError("invalid candidate count")
    return torch.arange(width, device=count.device)[None, :] < count[:, None]


def prepare_update_batch(model, episodes):
    """Tensor utility only. Neither admission nor proof of action provenance."""
    rows = [(d, result) for result, traj in episodes if result is not None for d in traj]
    if not rows:
        return None
    states = torch.stack([d.state for d, _ in rows])
    candidates = nn.utils.rnn.pad_sequence([d.candidates for d, _ in rows], batch_first=True)
    card_ids = None
    if model.card_vocab:
        card_ids = nn.utils.rnn.pad_sequence([d.card_ids for d, _ in rows], batch_first=True)
    count = torch.tensor([len(d.candidates) for d, _ in rows])
    mask = batch_mask(count, candidates.shape[1])
    indices = torch.tensor([d.index for d, _ in rows])
    if ((indices < 0) | (indices >= count)).any():
        raise ValueError('selection outside legal prefix')
    returns = torch.tensor([result for _, result in rows], dtype=torch.float32)
    return states, candidates, card_ids, mask, indices, returns


def update(model, optimizer, episodes, imitation, entropy_coef):
    # No episode format (including legacy tuples) conveys update authority.
    raise PermissionError("parameter updates disabled")


@torch.inference_mode()
def diagnostic_loss(model, episodes, imitation, entropy_coef):
    """Original loss formula without any optimization capability (flat_v1 only)."""
    if getattr(model, "policy_arch_version", POLICY_ARCH_FLAT_V1) != POLICY_ARCH_FLAT_V1:
        raise ValueError(
            f"diagnostic_loss only supports {POLICY_ARCH_FLAT_V1}; "
            f"use hierarchical_bc_loss / policy_distribution for {model.policy_arch_version}"
        )
    batch = prepare_update_batch(model, episodes)
    if batch is None:
        return None
    states, candidates, card_ids, mask, indices, returns = batch
    logits, values = model(states, candidates, card_ids)
    logp = F.log_softmax(logits.masked_fill(~mask, -1e9), dim=1)
    selected = logp.gather(1, indices[:, None]).squeeze(1)
    entropy = -(logp.exp() * logp).sum(1).mean()
    if imitation:
        actor_loss = -selected.mean()
    else:
        advantage = (returns - values.detach()).clamp(-2, 2)
        actor_loss = -(advantage * selected).mean() - entropy_coef * entropy
    loss = actor_loss + 0.5 * F.smooth_l1_loss(values, returns)
    if not torch.isfinite(loss).item():
        raise FloatingPointError("non-finite training loss")
    return float(loss.detach())


def evaluate(db, deck, model, opponent, seed, pairs, *, model_decisions=None,
             main_acts=True, parallel=None, audit_rules=False, stage_moves=False):
    decks = deck if isinstance(deck, dict) else {DECK_NAME: deck}
    matchups = list(product(decks, repeat=2))
    jobs = [RolloutJob(seed + i, seat, own, other)
            for own, other in matchups for i in range(pairs) for seat in (1, 2)]
    options = {"greedy": True, "model_decisions": model_decisions, "main_acts": main_acts,
               "stage_moves": stage_moves}
    rule_audit = Counter() if audit_rules else None
    if parallel is None:
        act_stats = new_act_stats()
        results = (rollout_job(db, decks, job, model, [opponent],
                               act_stats=act_stats, rule_audit=rule_audit, **options) for job in jobs)
    else:
        results, act_stats = parallel.run(jobs, model, [opponent], rule_audit=rule_audit, **options)
    breakdown = {(own, other): {"learner_deck": own, "opponent_deck": other, "games": pairs * 2,
                                "p1_wins": 0, "p2_wins": 0, "learner_losses": 0, "timeouts": 0,
                                "first_seat_wins": 0, "second_seat_wins": 0}
                 for own, other in matchups}
    for job, (result, _) in zip(jobs, results, strict=True):
        row = breakdown[job.learner_deck, job.opponent_deck]
        row[f"p{job.seat}_wins"] += result == 1
        row["learner_losses"] += result == -1
        row["timeouts"] += result is None
        if result is not None:
            winner = job.seat if result == 1 else 3 - job.seat
            row["first_seat_wins" if winner == 1 else "second_seat_wins"] += 1
    for row in breakdown.values():
        row["learner_wins"] = row["p1_wins"] + row["p2_wins"]
        row["decisive_games"] = row["learner_wins"] + row["learner_losses"]
        row["learner_win_rate"] = row["learner_wins"] / row["decisive_games"] if row["decisive_games"] else None
    report = {key: sum(row[key] for row in breakdown.values())
              for key in ("p1_wins", "p2_wins", "learner_wins", "learner_losses", "decisive_games",
                          "games", "timeouts", "first_seat_wins", "second_seat_wins")}
    report["learner_win_rate"] = report["learner_wins"] / report["decisive_games"] if report["decisive_games"] else None
    report["main_acts"] = act_stats
    report["decision_protocol_version"] = DECISION_PROTOCOL_VERSION
    report["action_encoding_version"] = model.action_encoding if model is not None else None
    report["stage_moves"] = stage_moves
    if len(decks) > 1:
        report["matchups"] = list(breakdown.values())
    if rule_audit is not None:
        report["rule_gaps"] = dict(rule_audit.most_common())
    return report


def network_class(data):
    version = data.get("network_version", 1)
    if type(version) is not int or version not in (1, 2, 3):
        raise ValueError("invalid ArenaNet version")
    if version == 2:
        if (data.get("arena_version") != HIERARCHICAL_FORMAT_VERSION
                or data.get("independent_critic_encoder") is not True
                or data.get("d_model") != ArenaNetV2.width):
            raise ValueError("incompatible ArenaNet v2 metadata")
        return ArenaNetV2
    if version == 3:
        if (data.get("arena_version") != HIERARCHICAL_FORMAT_VERSION
                or data.get("independent_critic_encoder") is not True
                or data.get("d_model") != ArenaNetV3.width):
            raise ValueError("incompatible ArenaNet v3 metadata")
        return ArenaNetV3
    return ArenaNet


def load_checkpoint(path, deck_signature=None):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict):
        raise ValueError("checkpoint must be a dictionary")
    if data.get("arena_version") not in (
            FORMAT_VERSION, CARD_ID_FORMAT_VERSION, SEMANTIC_FORMAT_VERSION, HIERARCHICAL_FORMAT_VERSION):
        raise ValueError("checkpoint format is not compatible with this arena")
    if not isinstance(data.get("deck_signature"), str) or not data["deck_signature"]:
        raise ValueError("checkpoint requires a deck signature")
    hidden = network_class(data).width
    weights = data.get("model")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("checkpoint requires model weights")
    if any(not isinstance(key, str) or not isinstance(value, torch.Tensor)
           or not torch.isfinite(value).all().item() for key, value in weights.items()):
        raise ValueError("checkpoint model weights must be finite tensors")
    yn.validate_anchor(data)
    mode = data.get("yesno_mode", "off")
    keys = [k for k in weights if k.startswith("category_head.yesno_")]
    if (mode not in yn.MODES or keys != ([] if mode == "off" else ["category_head.yesno_" + mode])
            or (keys and (data["arena_version"] != HIERARCHICAL_FORMAT_VERSION
                          or weights[keys[0]].shape != (yn.PARAMS if mode == "learned_v1" else 1,)))):
        raise ValueError("yesno mode or shape mismatch")
    attack = data.get("attack_risk_version", 0)
    if (type(attack) is not int or attack not in (0, 1)
            or (ATTACK_RISK_KEY in weights) != bool(attack)
            or (attack and (data["arena_version"] != HIERARCHICAL_FORMAT_VERSION
                            or checkpoint_feature_schema(data) != FEATURE_SCHEMA_V2
                            or weights[ATTACK_RISK_KEY].shape != (ATTACK_RISK_PARAMS,)))):
        raise ValueError("attack risk version or shape mismatch")
    residual = data.get("candidate_residual_version", 0)
    key = "category_head.candidate_residual_v1"
    if (type(residual) is not int or residual not in (0, 1)
            or (key in weights) != bool(residual)
            or (residual and (data["arena_version"] != HIERARCHICAL_FORMAT_VERSION
                              or tuple(weights[key].shape) != (192,)))):
        raise ValueError("candidate residual version or shape mismatch")
    pool = data.get("deck_pool", [DECK_NAME])
    if not isinstance(pool, list) or not pool or any(not isinstance(name, str) or not name for name in pool):
        raise ValueError("checkpoint requires a nonempty list of deck selectors")
    if len(set(pool)) != len(pool):
        raise ValueError("checkpoint has duplicate deck selectors")
    if data["arena_version"] == HIERARCHICAL_FORMAT_VERSION:
        schema = data.get("feature_schema_version")
        if (data.get("decision_protocol_version") != DECISION_PROTOCOL_VERSION
                or data.get("action_encoding_version") != ACTION_ENCODING_VERSION
                or schema not in (FEATURE_SCHEMA_V2, FEATURE_SCHEMA_V3)
                or data.get("policy_arch_version") != POLICY_ARCH_HIERARCHICAL_V1):
            raise ValueError("hierarchical checkpoint schema or architecture version is incompatible")
        exp_state_dim = STATE_DIM_V3 if schema == FEATURE_SCHEMA_V3 else STATE_DIM_V2
        state_w = weights.get("state_encoder.0.weight")
        if state_w is None or tuple(state_w.shape) != (hidden, exp_state_dim):
            raise ValueError("hierarchical checkpoint state encoder shape mismatch")
        cat_w = weights.get("category_head.weight")
        if cat_w is None or tuple(cat_w.shape) != (NUM_ACTION_CATEGORIES, hidden):
            raise ValueError("hierarchical checkpoint category head shape mismatch")
    elif data["arena_version"] == SEMANTIC_FORMAT_VERSION:
        if (data.get("decision_protocol_version") != DECISION_PROTOCOL_VERSION
                or data.get("action_encoding_version") != ACTION_ENCODING_VERSION):
            raise ValueError("checkpoint decision protocol or action encoding is incompatible")
        if data.get("policy_arch_version") not in (None, POLICY_ARCH_FLAT_V1):
            raise ValueError("legacy semantic checkpoint cannot declare hierarchical architecture")
        if data.get("feature_schema_version") not in (None, FEATURE_SCHEMA_V1):
            raise ValueError("legacy semantic checkpoint cannot declare v2 feature schema")
    else:
        if ("decision_protocol_version" in data or "action_encoding_version" in data
                or "feature_schema_version" in data or "policy_arch_version" in data):
            raise ValueError("legacy checkpoint must use the original action encoding")
    enc = checkpoint_action_encoding(data)
    schema = checkpoint_feature_schema(data)
    width = (
        (ACTION_DIM_V3 if schema == FEATURE_SCHEMA_V3 else (ACTION_DIM_V2 if schema >= FEATURE_SCHEMA_V2 else ACTION_DIM))
        if enc == ACTION_ENCODING_VERSION else LEGACY_ACTION_DIM
    )
    action_weights = weights.get("action_encoder.0.weight")
    if action_weights is None or tuple(action_weights.shape) != (hidden, width):
        raise ValueError("checkpoint action encoder shape does not match its declared format")
    if data["arena_version"] == CARD_ID_FORMAT_VERSION or data.get("card_vocab"):
        vocab = data.get("card_vocab")
        if not isinstance(vocab, list) or not vocab or any(not isinstance(cid, str) or not cid for cid in vocab):
            raise ValueError("card ID checkpoint requires a nonempty vocabulary")
        if len(set(vocab)) != len(vocab):
            raise ValueError("card ID checkpoint has duplicate vocabulary entries")
    if deck_signature is not None and data["deck_signature"] != deck_signature:
        raise ValueError("checkpoint was produced with different deck or card data")
    return data


def checkpoint_action_encoding(checkpoint):
    if checkpoint is None or checkpoint["arena_version"] in (SEMANTIC_FORMAT_VERSION, HIERARCHICAL_FORMAT_VERSION):
        return ACTION_ENCODING_VERSION
    return LEGACY_ACTION_ENCODING


def checkpoint_feature_schema(checkpoint):
    if checkpoint is not None and checkpoint.get("arena_version") == HIERARCHICAL_FORMAT_VERSION:
        return checkpoint.get("feature_schema_version", FEATURE_SCHEMA_V2)
    return FEATURE_SCHEMA_V1


def checkpoint_policy_arch(checkpoint):
    if checkpoint is not None and checkpoint.get("arena_version") == HIERARCHICAL_FORMAT_VERSION:
        return checkpoint.get("policy_arch_version", POLICY_ARCH_HIERARCHICAL_V1)
    return POLICY_ARCH_FLAT_V1


def build_model_from_checkpoint(checkpoint):
    """Instantiate ArenaNet matching the checkpoint's declared architecture and schema."""
    yn.validate_anchor(checkpoint)
    indep_critic = bool(
        checkpoint.get("independent_critic_encoder", False)
        or any(k.startswith("critic_encoder.") for k in checkpoint.get("model", ()))
    )
    model = network_class(checkpoint)(
        card_vocab=checkpoint.get("card_vocab", ()),
        action_encoding=checkpoint_action_encoding(checkpoint),
        feature_schema_version=checkpoint_feature_schema(checkpoint),
        policy_arch_version=checkpoint_policy_arch(checkpoint),
        independent_critic_encoder=indep_critic,
        yesno_mode=checkpoint.get("yesno_mode", "off"),
        attack_risk_version=checkpoint.get("attack_risk_version", 0),
        clock_isolation_version=checkpoint.get("clock_isolation_version", 0),
        candidate_residual_version=checkpoint.get("candidate_residual_version", 0),
    )
    mode = checkpoint.get("placement_mode", 0)
    if type(mode) is not int or mode not in (0, 1, 2):
        raise ValueError("invalid placement mode")
    if mode:
        pin = checkpoint["model"].get("placement_pin")
        if (model.policy_arch_version != POLICY_ARCH_HIERARCHICAL_V1
                or pin is None or pin.dtype != torch.int64 or pin.shape != (1,) or pin.item() != mode):
            raise ValueError("placement identity mismatch")
        model.placement_mode = mode  # 1 safety only, 2 safety + placement
        model.register_buffer("placement_pin", torch.tensor([mode]))
    version = checkpoint.get("direct_clock_version", 0)
    if type(version) is not int or version not in (0, 1):
        raise ValueError("invalid direct clock version")
    if version:
        pin = checkpoint["model"].get("direct_clock_pin")
        if (not mode or model.yesno_mode != "learned_v1" or pin is None
                or pin.dtype != torch.int64 or pin.shape != (1,) or pin.item() != version):
            raise ValueError("direct clock identity mismatch")
        model.direct_clock_version = version
        model.register_buffer("direct_clock_pin", torch.tensor([version]))
    model.load_state_dict(checkpoint["model"], strict=True)
    return model


TRAINING_CONFIG_VERSION = 1
RESUME_PARAMETERS = ("batch_games", "eval_every", "warmup_games", "entropy")


def training_config(args):
    return {key: getattr(args, key) for key in (*RESUME_PARAMETERS, "lr")}


def validate_resume(checkpoint, args):
    if checkpoint.get("training_config_version") != TRAINING_CONFIG_VERSION:
        raise ValueError("--resume requires a versioned training configuration; use --init for legacy checkpoints")
    old = checkpoint.get("training_config")
    if not isinstance(old, dict):
        raise ValueError("checkpoint training configuration is missing")
    changed = [key for key in RESUME_PARAMETERS if old.get(key) != getattr(args, key)]
    if changed:
        raise ValueError("--resume requires unchanged training parameters: " + ", ".join(changed)
                         + "; use the saved settings or --init")
    if (type(checkpoint.get("games")) is not int or checkpoint["games"] < 0
            or type(checkpoint.get("seed")) is not int or checkpoint["seed"] != args.seed
            or checkpoint["games"] >= args.games):
        raise ValueError("resume requires the same --seed and a larger --games total")
    if not isinstance(checkpoint.get("optimizer"), dict) or not isinstance(checkpoint.get("league"), list):
        raise ValueError("resume requires optimizer and league state")
    if checkpoint.get("resume_safe_boundary") is not True:
        raise ValueError("checkpoint stopped within a partial training batch; use --init for a new schedule")


@contextmanager
def training_output(path, resume=None):
    path = path.resolve()
    same_resume = resume is not None and path == resume.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise ValueError(f"training output is locked: {lock}; verify the owning process before removing a stale lock") from exc
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "output": str(path)}, stream)
        if path.exists() and not same_resume:
            raise ValueError(f"training output already exists: {path}; choose a new --out or resume that checkpoint")
        yield
    finally:
        lock.unlink(missing_ok=True)


def save_checkpoint(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(data, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def deck_fingerprint(db, deck):
    # Keep the card data fingerprint used by existing checkpoints.
    definitions = [db.get(cid) for cid in sorted(set(deck))]
    legacy_definitions = [{k: v for k, v in vars(c).items() if k != "backup_power"
                           and (k not in ("event_counter", "play_requirement") or v)}
                          | {"blocks": [{"label": b.label, "arg": b.arg, "body": b.body}
                                        for b in c.blocks]} for c in definitions]
    return sha256(repr((deck, legacy_definitions)).encode("utf-8")).hexdigest()


EFFECT_SIGNATURE_VERSION = 3


def effect_fingerprint(db, decks):
    """Versioned card semantics, including nested grants and turn limits."""
    def block_data(block):
        return {"label": block.label, "arg": block.arg, "body": block.body,
                "granted": block.granted, "uses_per_turn": block.uses_per_turn, "alarm": block.alarm,
                "activation_requirement": block.activation_requirement, "rules_text": block.rules_text,
                "grants": [(index, [block_data(child) for child in children])
                           for index, children in sorted(block.grants.items())]}

    definitions = []
    for cid in sorted({cid for deck in decks.values() for cid in deck}):
        card = db.get(cid)
        definitions.append(dict(vars(card), blocks=[block_data(block) for block in card.blocks]))
    data = {"version": EFFECT_SIGNATURE_VERSION, "decks": decks, "cards": definitions,
            "python_act_fingerprints": python_acts.FINGERPRINTS,
            "native_act_map_sha256": act_map.describe()["sha256"],
            "native_python_bindings": [(cid, key, entry["block_index"], entry["python_sha256"])
                                       for (cid, key), entry in sorted(act_map.ENTRIES.items())]}
    return sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def effect_signature_matches(checkpoint, signature):
    if checkpoint.get("effect_signature_version") != EFFECT_SIGNATURE_VERSION or not checkpoint.get("effect_signature"):
        return None
    return checkpoint["effect_signature"] == signature


def engine_fingerprint():
    checksums = [(name, sha256((SIM / name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()) for name in ENGINE_FILES]
    return sha256(repr(checksums).encode("utf-8")).hexdigest()


def load_decks(db, game_root, selectors):
    decks = {}
    for name in selectors:
        if name in decks:
            raise ValueError(f"duplicate deck selector: {name}")
        path = Path(name)
        if path.suffix.lower() == ".txt":
            deck = db.load_deck(path)
        elif path.name == name:
            saved_deck = CH07_DECKS / f"{name}.txt"
            deck = db.load_deck(saved_deck) if saved_deck.is_file() else selfplay.load_deck(name, game_root)
        else:
            raise ValueError(f"expected a default deck name or a .txt path: {name}")
        missing = sorted({cid for cid in deck if not db.get(cid).name})
        if len(deck) != 50 or missing:
            raise ValueError(f"{name}: expected 50 recognized cards; found {len(deck)} cards, unknown IDs: {missing}")
        climaxes = [db.get(cid) for cid in deck if db.get(cid).is_climax]
        if len(climaxes) > 8:
            raise ValueError(f"{name}: expected no more than eight climax cards")
        if name == DECK_NAME and sum("Book" in c.trigger for c in climaxes) != 8:
            raise ValueError(f"{name}: expected all eight Book climax cards to have their trigger data")
        decks[name] = deck
    return decks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-root", type=Path, required=True)
    ap.add_argument("--deck", action="append", help="bundled deck name, game AI deck name or .txt path; repeat to select a pool")
    ap.add_argument("--out", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--init", type=Path, help="initialize weights with a checkpoint and start a new training schedule")
    mode.add_argument("--evaluate", type=Path, help="evaluate an arena checkpoint and exit")
    ap.add_argument("--card-id-embedding", action="store_true",
                    help="add a learned candidate-card embedding when starting a new training run")
    ap.add_argument("--eval-live-decisions", action="store_true",
                    help="evaluate Arena on the six live decision types and use the simulator heuristic for the rest")
    ap.add_argument("--eval-stage-moves", action="store_true",
                    help="include Python stage moves when comparing encoding v2 checkpoints")
    ap.add_argument("--eval-disable-main-acts", action="store_true",
                    help="evaluate without the two Emilia main-phase ACTs for a paired comparison")
    ap.add_argument("--audit-rules", action="store_true", help="report unsupported rule paths encountered in evaluation")
    ap.add_argument("--opponent", type=Path, help="arena checkpoint for evaluation; default is heuristic")
    ap.add_argument("--games", type=int, default=2048, help="total games including warmup")
    ap.add_argument("--warmup-games", type=int, default=256)
    ap.add_argument("--batch-games", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=512)
    ap.add_argument("--eval-pairs", type=int, default=128, help="paired seed count for each ordered deck matchup")
    ap.add_argument("--eval-warmup-pairs", type=int, default=0,
                    help="run these pairs before timing the evaluation")
    ap.add_argument("--workers", type=int, default=1,
                    help="number of CPU processes for training rollouts and evaluations")
    ap.add_argument("--seed", type=int, default=1208)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--entropy", type=float, default=0.01)
    args = ap.parse_args()
    if not args.evaluate:
        ap.error("parameter updates disabled")
    if min(args.games, args.batch_games, args.eval_every, args.eval_pairs, args.workers) < 1:
        ap.error("game, batch, evaluation and worker counts must be positive")
    if args.eval_warmup_pairs < 0:
        ap.error("--eval-warmup-pairs must be nonnegative")
    if not (0 <= args.warmup_games <= args.games and args.seed >= 0
            and math.isfinite(args.lr) and args.lr > 0
            and math.isfinite(args.entropy) and args.entropy >= 0):
        ap.error("require 0 <= warmup <= games, a nonnegative seed and entropy, and positive lr")
    if args.opponent and not args.evaluate:
        ap.error("--opponent is used with --evaluate")
    if (args.eval_live_decisions or args.eval_disable_main_acts or args.eval_warmup_pairs
            or args.eval_stage_moves) and not args.evaluate:
        ap.error("evaluation options require --evaluate")
    if args.card_id_embedding and (args.resume or args.evaluate):
        ap.error("the checkpoint defines the model architecture during evaluation and resume")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    root = args.game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards"
    db = cards.CardDB(root)
    source = args.evaluate or args.resume or args.init
    try:
        checkpoint = load_checkpoint(source) if source else None
        default_pool = checkpoint.get("deck_pool", [DECK_NAME]) if checkpoint else [DECK_NAME]
        decks = load_decks(db, args.game_root, args.deck or default_pool)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    signatures = [(name, deck_fingerprint(db, deck)) for name, deck in decks.items()]
    signature = signatures[0][1] if len(signatures) == 1 else sha256(repr(signatures).encode("utf-8")).hexdigest()
    engine_signature = engine_fingerprint()
    effect_signature = effect_fingerprint(db, decks)
    if args.resume and effect_signature_matches(checkpoint, effect_signature) is not True:
        ap.error("--resume requires matching versioned effect metadata; use --init to rebaseline legacy weights")
    if args.resume and signature != checkpoint["deck_signature"]:
        ap.error("--resume requires the original deck pool and card data; use --init to start training with a new pool")
    if args.resume and checkpoint.get("engine_signature") != engine_signature:
        ap.error("--resume requires the original engine source; use --init after changing engine rules")
    if args.evaluate and not args.deck and signature != checkpoint["deck_signature"]:
        ap.error("checkpoint card data differs; pass --deck explicitly to evaluate a different pool")
    if args.resume:
        try:
            validate_resume(checkpoint, args)
        except ValueError as exc:
            ap.error(str(exc))
    if args.out is None:
        filename = ("arena_card_ids.pt" if args.card_id_embedding else
                    "arena_transfer.pt" if args.init else
                    "arena_multi.pt" if len(decks) > 1 else "emilia_arena.pt")
        args.out = args.resume if args.resume else SIM.parent / "models" / filename
    if args.init and args.out.resolve() == args.init.resolve():
        ap.error("--out must differ from --init so the source checkpoint is preserved")
    parallel = RolloutPool(args.workers, db, decks) if args.workers > 1 else None
    try:
        if args.evaluate:
            run_arena(args, db, decks, signature, engine_signature, checkpoint, parallel)
        else:
            with training_output(args.out, args.resume):
                run_arena(args, db, decks, signature, engine_signature, checkpoint, parallel)
    except ValueError as exc:
        ap.error(str(exc))
    finally:
        if parallel is not None:
            parallel.close()


def run_arena(args, db, decks, signature, engine_signature, checkpoint, parallel):
    if not args.evaluate or args.init or args.resume:
        raise PermissionError("parameter updates disabled")
    effect_signature = effect_fingerprint(db, decks)
    vocab = checkpoint.get("card_vocab", []) if checkpoint is not None else []
    if args.card_id_embedding and not vocab:
        vocab = sorted({db.get(cid).id for deck in decks.values() for cid in deck})
    action_encoding = checkpoint_action_encoding(checkpoint)
    model = ArenaNet(vocab, action_encoding=action_encoding)
    if checkpoint is not None:
        initial_embedding = bool(vocab) and not checkpoint.get("card_vocab")
        loaded = model.load_state_dict(checkpoint["model"], strict=not initial_embedding)
        if initial_embedding and (loaded.missing_keys != ["card_embedding.weight"] or loaded.unexpected_keys):
            raise ValueError("source checkpoint does not match the base Arena model")
    if args.evaluate:
        opponent = None
        if args.opponent:
            opponent_checkpoint = load_checkpoint(args.opponent, None if args.deck else signature)
            opponent = ArenaNet(opponent_checkpoint.get("card_vocab", []),
                                action_encoding=checkpoint_action_encoding(opponent_checkpoint))
            opponent.load_state_dict(opponent_checkpoint["model"])
        model_decisions = LIVE_DECISIONS if args.eval_live_decisions else None
        if args.eval_stage_moves and any(net.action_encoding != ACTION_ENCODING_VERSION
                                         for net in (model, opponent) if net is not None):
            raise ValueError("--eval-stage-moves requires action encoding v2 for both models")
        options = {"model_decisions": model_decisions, "main_acts": not args.eval_disable_main_acts,
                   "parallel": parallel, "audit_rules": args.audit_rules or len(decks) > 1,
                   "stage_moves": args.eval_stage_moves}
        if args.eval_warmup_pairs:
            evaluate(db, decks, model, opponent, 2_000_000_000 + args.seed, args.eval_warmup_pairs, **options)
        start = time.perf_counter()
        result = evaluate(db, decks, model, opponent, 1_000_000_000 + args.seed, args.eval_pairs,
                          **options)
        elapsed = time.perf_counter() - start
        if options["audit_rules"]:
            result["unexpanded_card_macros"] = {
                c.id: pending for c in (db.get(cid) for cid in sorted({cid for deck in decks.values() for cid in deck}))
                if (pending := [keyword for keyword in c.kws
                                if keyword.partition("(")[0] in db.macros
                                and keyword.partition("(")[0] not in cards.MACROS_BY_CATEGORY.get(c.cat, ())])
            }
        checkpoint_engine = checkpoint.get("engine_signature")
        print(json.dumps(result | {"deck_pool": list(decks), "training_pool_matches": signature == checkpoint["deck_signature"],
                                  "checkpoint_sha256": sha256(args.evaluate.read_bytes()).hexdigest(),
                                  "opponent_kind": "arena_checkpoint" if opponent is not None else "python_heuristic",
                                  "live_decisions_only": args.eval_live_decisions,
                                  "effect_signature_version": EFFECT_SIGNATURE_VERSION,
                                  "effect_signature": effect_signature,
                                  "training_effect_matches": effect_signature_matches(checkpoint, effect_signature),
                                  "deck_signature": signature, "engine_signature": engine_signature,
                                  "training_engine_matches": engine_signature == checkpoint_engine if checkpoint_engine else None,
                                  "card_vocabulary_size": len(vocab),
                                  "unseen_card_ids": sorted({db.get(cid).id for deck in decks.values() for cid in deck}
                                                            .difference(vocab)) if vocab else [],
                                  "seed": args.seed, "workers": args.workers, "warmup_pairs": args.eval_warmup_pairs,
                                  "evaluation_seconds": round(elapsed, 3),
                                  "games_per_second": round(result["games"] / elapsed, 2)}), flush=True)
        return

    # Also fail closed if the evaluation branch ever falls through.
    raise PermissionError("parameter updates disabled")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    league = deque(maxlen=4)
    done = 0
    resume_safe_boundary = True
    if args.resume:
        done = checkpoint["games"]
        optimizer.load_state_dict(checkpoint["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        for state in checkpoint["league"]:
            snapshot = ArenaNet(vocab, action_encoding=action_encoding)
            snapshot.load_state_dict(state)
            league.append(snapshot)

    def evaluate_and_save():
        result = evaluate(db, decks, model, None, 1_000_000_000 + args.seed, args.eval_pairs, parallel=parallel,
                          audit_rules=args.audit_rules or len(decks) > 1)
        print(json.dumps({"evaluation": done, "engine_signature": engine_signature, **result}), flush=True)
        save_checkpoint(args.out, {
            "training_config_version": TRAINING_CONFIG_VERSION,
            "training_config": training_config(args),
            "resume_safe_boundary": resume_safe_boundary,
            "effect_signature_version": EFFECT_SIGNATURE_VERSION,
            "effect_signature": effect_signature,
            **({"arena_version": SEMANTIC_FORMAT_VERSION,
                "decision_protocol_version": DECISION_PROTOCOL_VERSION,
                "action_encoding_version": ACTION_ENCODING_VERSION}
               if action_encoding == ACTION_ENCODING_VERSION else
               {"arena_version": CARD_ID_FORMAT_VERSION if vocab else FORMAT_VERSION}),
            "card_vocab": vocab, "deck_signature": signature, "deck_pool": list(decks), "games": done,
            "engine_signature": engine_signature,
            "seed": args.seed, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "league": [net.state_dict() for net in league], "eval_vs_heuristic": result,
        })

    boundary = (done // args.eval_every + 1) * args.eval_every
    matchups = list(product(decks, repeat=2))
    while done < args.games:
        imitation = done < args.warmup_games
        scheduled_end = min(done + args.batch_games, boundary)
        if imitation:
            scheduled_end = min(scheduled_end, args.warmup_games)
        end = min(args.games, scheduled_end)
        resume_safe_boundary = end == scheduled_end
        if not imitation and not league:
            snapshot = ArenaNet(vocab, action_encoding=action_encoding)
            snapshot.load_state_dict(model.state_dict())
            league.append(snapshot)
        opponents = [None, *league]
        jobs = []
        for i in range(done, end):
            sweep, matchup = divmod(i // 2, len(matchups))
            own, other = matchups[matchup]
            use_history = i % 4 >= 2 if len(matchups) == 1 else (sweep + matchup) % 2 == 1
            opponent_index = 1 + (i // 4) % len(league) if league and use_history else 0
            jobs.append(RolloutJob(args.seed + i, 1 + i % 2, own, other, opponent_index))
        learner = None if imitation else model
        options = {"record": True, "record_lookup": model.card_lookup if imitation and vocab else None,
                   "action_encoding": action_encoding}
        batch_start = time.perf_counter()
        if parallel is None:
            episodes = [rollout_job(db, decks, job, learner, opponents, **options) for job in jobs]
        else:
            episodes, _ = parallel.run(jobs, learner, opponents, **options)
        rollout_elapsed = time.perf_counter() - batch_start
        loss = update(model, optimizer, episodes, imitation, args.entropy)
        batch_elapsed = time.perf_counter() - batch_start
        done = end
        print(json.dumps({"games": done, "phase": "imitation" if imitation else "selfplay",
                          "wins": sum(r == 1 for r, _ in episodes),
                          "timeouts": sum(r is None for r, _ in episodes), "loss": loss,
                          "rollout_games_per_second": round(len(jobs) / rollout_elapsed, 2),
                          "training_games_per_second": round(len(jobs) / batch_elapsed, 2)}), flush=True)
        if done == boundary or done == args.games:
            if not imitation and done == boundary:
                snapshot = ArenaNet(vocab, action_encoding=action_encoding)
                snapshot.load_state_dict(model.state_dict())
                league.append(snapshot)
            evaluate_and_save()
            boundary += args.eval_every


if __name__ == "__main__":
    main()
