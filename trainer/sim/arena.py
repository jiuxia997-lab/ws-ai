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

import numpy as np
import torch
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
import selfplay
from rules import Engine
from state import GameState, STAGE_ORDER

DECISIONS = ("clock", "level", "main_action", "climax_play", "attack_choice",
             "attack_mode", "end_discard", "yesno", "choose")
LIVE_DECISIONS = frozenset(("clock", "level", "main_action", "climax_play",
                            "attack_choice", "attack_mode"))
STATE_DIM = features.STATE_DIM + len(DECISIONS) + 12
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
DECK_NAME = "AI_Emilia Book"
CH07_DECKS = SIM.parents[1] / "decks" / "ch07"
FORMAT_VERSION = 1
CARD_ID_FORMAT_VERSION = 2
SEMANTIC_FORMAT_VERSION = 3
ENGINE_FILES = ("act_map.py", "arena.py", "cards.py", "effects.py", "encode.py", "players.py", "python_acts.py", "rules.py",
                "selfplay.py", "state.py", "../python/features.py")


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
        attacker = eng.gs.players[req["p"] - 1].stage[req["slot"]].top
        return [Action(mode, card, req["slot"], kind=mode, source=req["slot"],
                       instance=attacker.uid if attacker else None)
                for mode, card in zip(req["modes"], req["cards"], strict=True)]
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


def observe(eng, req, actions, *, action_encoding=ACTION_ENCODING_VERSION):
    seat = req["p"] - 1
    p, opp = eng.gs.players[seat], eng.gs.players[1 - seat]
    me, known_me = public_snapshot(p, own=True)
    op, known_op = public_snapshot(opp, own=False)
    colors = [{c.card.color[:1] for c in player.clock.cards + player.level_zone.cards}
              for player in (p, opp)]
    facing = [opp.facing(slot) for slot in STAGE_ORDER]
    return encode_decision(req, actions, me, op, own_turn=eng.gs.turn == seat,
                           first_turn=eng.gs.turn_no == 1, known=(known_me, known_op),
                           colors=colors, facing=[(c.level(), c.power()) if c else None for c in facing],
                           action_encoding=action_encoding)


def encode_decision(req, actions, me, op, *, own_turn, first_turn, known, colors, facing,
                    action_encoding=ACTION_ENCODING_VERSION):
    """Encode a seat-relative public frame from either environment."""
    state = features.state_features(dict(req, p=1, me=me, op=op))
    state += [float(req["t"] == kind) for kind in DECISIONS]
    state += [float(own_turn), float(first_turn), *(min(count, 8) / 8 for count in known)]
    for active in colors:
        state += [float(color in active) for color in "YGRB"]
    slots = dict(zip(STAGE_ORDER, zip(me["stage"], facing, strict=True), strict=True))
    candidates = []
    for action in actions:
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
        candidates.append(vector + extras)
    return torch.tensor(state, dtype=torch.float32), torch.tensor(candidates, dtype=torch.float32)


class ArenaNet(nn.Module):
    def __init__(self, card_vocab=(), *, action_encoding=ACTION_ENCODING_VERSION):
        super().__init__()
        self.action_encoding = action_encoding
        self.card_vocab = tuple(card_vocab)
        self.card_lookup = {cid: index for index, cid in enumerate(self.card_vocab, start=1)}
        self.state_encoder = nn.Sequential(nn.Linear(STATE_DIM, 96), nn.Tanh())
        action_dim = LEGACY_ACTION_DIM if action_encoding == LEGACY_ACTION_ENCODING else ACTION_DIM
        self.action_encoder = nn.Sequential(nn.Linear(action_dim, 96), nn.Tanh())
        self.action_bias = nn.Linear(96, 1)
        self.critic = nn.Sequential(nn.Linear(96, 64), nn.Tanh(), nn.Linear(64, 1))
        self.card_embedding = None
        if self.card_vocab:
            self.card_embedding = nn.Embedding(len(self.card_vocab) + 1, 96, padding_idx=0)
            nn.init.zeros_(self.card_embedding.weight)

    def forward(self, states, candidates, card_ids=None):
        s = self.state_encoder(states)
        return self.score_actions(s, candidates, card_ids), self.critic(s).squeeze(-1)

    def score_actions(self, encoded_states, candidates, card_ids=None):
        a = self.action_encoder(candidates)
        if self.card_embedding is not None and card_ids is not None:
            a = a + self.card_embedding(card_ids)
        return (a * encoded_states.unsqueeze(1)).sum(-1) / 96 ** 0.5 + self.action_bias(a).squeeze(-1)


@dataclass
class Decision:
    state: torch.Tensor
    candidates: torch.Tensor
    index: int
    card_ids: torch.Tensor | None = None


class ArenaDriver:
    def __init__(self, eng, model, rng, *, record=False, greedy=False, model_decisions=None,
                 record_lookup=None, action_encoding=ACTION_ENCODING_VERSION):
        self.eng = eng
        self.model = model
        self.rng = rng
        self.record = record
        self.greedy = greedy
        self.model_decisions = model_decisions
        self.heuristic = players.HeuristicDriver(eng)
        self.trajectory = []
        self.card_lookup = model.card_lookup if model is not None else record_lookup
        self.action_encoding = model.action_encoding if model is not None else action_encoding
        self.decision_sources = Counter()

    def answer(self, req):
        if self.model is None and not self.record:
            self.decision_sources[req["t"], "heuristic"] += 1
            return self.heuristic.answer(req)
        if self.model_decisions is not None and req["t"] not in self.model_decisions:
            self.decision_sources[req["t"], "fallback"] += 1
            return self.heuristic.answer(req)
        actions = enumerate_actions(self.eng, req)
        if not actions:
            self.decision_sources[req["t"], "fallback"] += 1
            return self.heuristic.answer(req)
        if len(actions) == 1:
            self.decision_sources[req["t"], "forced"] += 1
            return actions[0].answer
        state, candidates = observe(self.eng, req, actions, action_encoding=self.action_encoding)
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
            with torch.inference_mode():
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
    """Original loss formula without any optimization capability."""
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


def load_checkpoint(path, deck_signature=None):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict):
        raise ValueError("checkpoint must be a dictionary")
    if data.get("arena_version") not in (FORMAT_VERSION, CARD_ID_FORMAT_VERSION, SEMANTIC_FORMAT_VERSION):
        raise ValueError("checkpoint format is not compatible with this arena")
    if not isinstance(data.get("deck_signature"), str) or not data["deck_signature"]:
        raise ValueError("checkpoint requires a deck signature")
    weights = data.get("model")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("checkpoint requires model weights")
    if any(not isinstance(key, str) or not isinstance(value, torch.Tensor)
           or not torch.isfinite(value).all().item() for key, value in weights.items()):
        raise ValueError("checkpoint model weights must be finite tensors")
    pool = data.get("deck_pool", [DECK_NAME])
    if not isinstance(pool, list) or not pool or any(not isinstance(name, str) or not name for name in pool):
        raise ValueError("checkpoint requires a nonempty list of deck selectors")
    if len(set(pool)) != len(pool):
        raise ValueError("checkpoint has duplicate deck selectors")
    if data["arena_version"] == SEMANTIC_FORMAT_VERSION:
        if (data.get("decision_protocol_version") != DECISION_PROTOCOL_VERSION
                or data.get("action_encoding_version") != ACTION_ENCODING_VERSION):
            raise ValueError("checkpoint decision protocol or action encoding is incompatible")
    else:
        if ("decision_protocol_version" in data or "action_encoding_version" in data):
            raise ValueError("legacy checkpoint must use the original action encoding")
    width = ACTION_DIM if checkpoint_action_encoding(data) == ACTION_ENCODING_VERSION else LEGACY_ACTION_DIM
    action_weights = weights.get("action_encoder.0.weight")
    if action_weights is None or tuple(action_weights.shape) != (96, width):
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
    if checkpoint is None or checkpoint["arena_version"] == SEMANTIC_FORMAT_VERSION:
        return ACTION_ENCODING_VERSION
    return LEGACY_ACTION_ENCODING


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
