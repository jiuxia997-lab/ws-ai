"""Replay a private CH-0.7 native V6 tape through the Python rules engine."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from hashlib import sha256
from pathlib import Path

from arena import engine_fingerprint
from cards import CardDB
from rules import Engine
import python_acts
from effects import Ctx, EffectRuntime
from selfplay import conservation
from state import GameState, Pos, STAGE_ORDER


ZONES = ("deck", "hand", "stock", "clock", "level", "wr", "memory", "climax")
POSITIONS = {Pos.STAND: 0, Pos.REST: 1, Pos.REVERSE: 2}
CARD_DECISIONS = frozenset(("mulligan", "counter", "clock", "level", "climax_play", "attack_choice", "choose", "end_discard"))


class Divergence(Exception):
    def __init__(self, detail):
        self.detail = detail


def canonical_action(action):
    return tuple(action.get(field) for field in ("kind", "card", "slot", "destination"))


def forced_choice(row):
    return (row["type"] == "decision" and row["decision"] == "choose" and row.get("detail")
            and row["detail"].get("cost") not in ("StageSend", "HandClock")
            and not row["detail"]["optional"] and len(row["options"]) == 1
            and row["answer"] == row["options"])


def preplay_swap(intent, swap, following):
    """Return the observed movement only when both surrounding frames corroborate it."""
    if swap.get("phase") != "Main":
        return None
    if swap.get("type") == "stage_swap":
        source, destination = swap["from"], swap["to"]
    elif (swap.get("type") == "decision" and swap.get("decision") == "main_action"
          and swap["answer"].get("kind") == "move"):
        source, destination = swap["answer"]["slot"], swap["answer"]["destination"]
    else:
        return None
    if any(swap.get(key) != intent.get(key) for key in ("seat", "turn", "game")):
        return None
    if any(following.get(key) != intent.get(key) for key in ("turn", "game", "phase")):
        return None
    if (source != intent["answer"]["slot"] or destination not in STAGE_ORDER
            or destination == source or intent["state"] != swap["state"]):
        return None
    before = next(s for s in swap["state"] if s["seat"] == swap["seat"])
    after = next((s for s in following.get("state", ()) if s["seat"] == swap["seat"]), None)
    if after is None:
        return None
    incoming = intent["answer"]["card"]
    displaced = before["stage"][source]["cards"]
    new_slot = after["stage"][source]["cards"]
    if (displaced and incoming in before["hand"] and incoming not in after["hand"]
            and new_slot and new_slot[-1] == incoming
            and after["stage"][destination] == before["stage"][source]):
        return source, destination
    return None


class Tape:
    def __init__(self, db, rows):
        self.rows = rows
        self.attack_receipts = rows[0].get("phaseMenus") is True or any(r.get("name") == "attack_rest" for r in rows)
        self.cursor = 0
        self.matched = Counter()
        self.boundaries = Counter()
        self.gs = GameState(db, [[], []])
        self.by_native = {}
        self.native_keys = {}
        self.ids = {}
        self.pending_main_play = None
        start = self.take("initial")
        self.first = start["first"] - 1
        definitions = {card["uid"]: card for card in start["cards"]}
        if len(definitions) != len(start["cards"]) or self.first not in (0, 1):
            self.fail("invalid_initial_cards", start)
        for snapshot in start["state"]:
            p = self.gs.players[snapshot["seat"] - 1]
            for native_id in snapshot["deck"]:
                data = definitions[native_id]
                if data["owner"] != p.idx + 1 or native_id in self.by_native:
                    self.fail("invalid_initial_owner", start, card=data)
                card = self.gs.spawn(db.get(data["id"]), p.idx)
                self.gs.move(card, p.deck, face_up=False)
                self.by_native[native_id] = card
                self.native_keys[card.uid] = native_id
                self.ids[native_id] = data["id"]
        if len(self.by_native) != len(definitions) or conservation(self.gs) != {0: 50, 1: 50}:
            self.fail("invalid_initial_deck_size", start)
        self.gs.replay_shuffle = self.shuffle
        self.compare_state(start)

    def fail(self, kind, row=None, **fields):
        location = {key: row[key] for key in ("seq", "game", "type", "seat", "turn", "phase", "decision", "name")
                    if row is not None and key in row}
        if row is not None and row.get("type") == "decision":
            fields.setdefault("native_options", row.get("options"))
            fields.setdefault("native_answer", row.get("answer"))
        raise Divergence({"kind": kind, "native_location": location,
                          "python_location": {"turn": self.gs.turn_no, "phase": self.gs.phase}, **fields})

    def take(self, kind):
        self.skip_forced()
        row = self.rows[self.cursor] if self.cursor < len(self.rows) else None
        if row is None:
            self.fail("native_record_missing", expected=kind)
        if row["type"] != kind:
            self.fail("different_event", row, expected=kind)
        self.cursor += 1
        return row

    def skip_forced(self):
        while self.cursor < len(self.rows) and forced_choice(self.rows[self.cursor]):
            self.boundaries["recorded_forced_choices"] += 1
            self.cursor += 1

    def native_ids(self, cards):
        return [self.native_keys.get(card.uid, f"python:{card.uid}") for card in cards]

    def describe(self, native_ids):
        return [{"uid": uid, "id": self.ids.get(uid)} for uid in native_ids]

    def compare_state(self, row):
        for snapshot in row["state"]:
            p = self.gs.players[snapshot["seat"] - 1]
            if snapshot["lv"] != p.level:
                self.fail("state_difference", row, field=f"p{p.idx + 1}.lv", native=snapshot["lv"], python=p.level)
            zones = {name: self.native_ids(p.zones[name].cards) for name in ZONES}
            for name, zone in (("trigger", self.gs.trigger_zone), ("damage", self.gs.damage_zone),
                               ("buffer", self.gs.effect_zone)):
                zones[name] = self.native_ids(card for card in zone.cards if card.owner == p.idx)
            native_zones = {name: snapshot[name] for name in (*ZONES, "trigger", "damage")}
            native_zones["buffer"] = sorted(snapshot["scry"] + snapshot["flipped"] + snapshot["effect"])
            zones["buffer"] = sorted(zones["buffer"])
            for name, keys in zones.items():
                if native_zones[name] != keys:
                    native = native_zones[name]
                    first = next((i for i, pair in enumerate(zip(native, keys)) if pair[0] != pair[1]),
                                 min(len(native), len(keys)))
                    self.fail("state_difference", row, field=f"p{p.idx + 1}.{name}",
                              index=first, native_size=len(native), python_size=len(keys),
                              native=self.describe(native[first:first + 4]), python=self.describe(keys[first:first + 4]))
            for slot in STAGE_ORDER:
                host = p.stage[slot].top
                cards = [] if host is None else (list(host.markers.cards) if host.markers else []) + [host]
                expected = snapshot["stage"][slot]
                actual = {"cards": self.native_ids(cards), "pos": POSITIONS[host.pos] if host is not None else None}
                if expected != actual:
                    self.fail("state_difference", row, field=f"p{p.idx + 1}.stage.{slot}",
                              native=expected, python=actual)

    def boundary(self, p):
        row = self.take("boundary")
        if row["name"] != "start_turn" or row["seat"] != p.idx + 1 or row["turn"] != self.gs.turn_no:
            self.fail("different_turn_boundary", row, python_seat=p.idx + 1)
        self.compare_state(row)
        self.boundaries["start_turn"] += 1

    def check_stage_payment(self, owner):
        if not self.rows or self.rows[0].get("transferEvidence") != 1:
            return
        request = self.rows[self.cursor - 1]
        if (request.get("detail") or {}).get("cost") != "StageSend":
            return
        row = self.take("boundary")
        actor = row.get("actor")
        if (row.get("name") != "stage_payment" or row.get("request") != request["seq"]
                or request["answer"] != [actor] or actor not in self.native_ids(owner.wr.cards)
                or row.get("seat") != owner.idx + 1 or row.get("turn") != self.gs.turn_no
                or row.get("phase") != self.gs.phase):
            self.fail("stage_payment_identity", row)
        self.compare_state(row)
        self.boundaries["stage_payment"] += 1

    def shuffle(self, zone):
        row = self.take("shuffle")
        expected = row["order"]
        cards = {self.native_keys.get(c.uid): c for c in zone.cards}
        if zone.name != "deck" or row["seat"] != zone.owner + 1 or Counter(expected) != Counter(cards.keys()):
            self.fail("shuffle_inventory_difference", row, python_owner=zone.owner,
                      native=self.describe(expected), python=self.describe(cards))
        zone.cards[:] = [cards[uid] for uid in expected]
        self.boundaries["shuffle"] += 1

    def check_empty_scry(self, row, req):
        # PeekTop moves the card out before ScryQuestion(deck.topCard).
        # Only accept an observed last-card return, never synthesize the AI argument.
        def snapshot(event):
            seats = [s for s in event.get("state", []) if s.get("seat") == req["p"]]
            return seats[0] if len(seats) == 1 else {}

        viewed = snapshot(row).get("scry")
        previous = snapshot(self.rows[self.cursor - 2]) if self.cursor >= 2 else {}
        following = snapshot(self.rows[self.cursor]) if self.cursor < len(self.rows) else {}
        if (row["answer"] is not False or not req["meta"].startswith("是否将此卡放到卡组底?")
                or not isinstance(viewed, list) or len(viewed) != 1 or type(viewed[0]) is not int
                or previous.get("deck") != viewed or previous.get("scry") != []
                or snapshot(row).get("deck") != [] or following.get("deck") != viewed
                or following.get("scry") != []
                or self.native_ids(c for c in self.gs.effect_zone.cards if c.owner == req["p"] - 1) != viewed):
            self.fail("scry_identity_difference", row, python_prompt=req["meta"])
        self.boundaries["empty_deck_scry_return"] += 1

    def compare_options(self, row, expected, actual):
        expected, actual = Counter(expected), Counter(actual)
        missing = list((expected - actual).elements())
        extra = list((actual - expected).elements())
        if missing or extra:
            self.fail("candidate_difference", row, missing_in_python=missing, extra_in_python=extra,
                      python_options=list(actual.elements()))

    def main_action(self, req, row):
        if row.get("menu_failure") == "unsupported_action:HandAction":
            self.fail("unsupported_hand_action", row)
        p = self.gs.players[req["p"] - 1]
        options = {}
        for act in req["acts"]:
            kind, slot = act["kind"], act.get("slot")
            card = None
            if "hand" in act:
                card = p.hand.cards[act["hand"]]
            elif slot is not None:
                card = p.stage[slot].top
            key = (kind, self.native_keys[card.uid] if card else None, slot, act.get("destination"))
            if key in options:
                self.fail("ambiguous_legacy_action", row, duplicate=key)
            options[key] = act
        self.compare_options(row, map(canonical_action, row["options"]), options.keys())
        action = options.get(canonical_action(row["answer"]))
        if action is None:
            self.fail("native_answer_not_legal", row, answer=row["answer"])
        # Schema 1 can log the V6 iterator's intent before its first
        # SwapContents call. Replay the observed primitives in their order.
        if action["kind"] == "play_char" and self.cursor + 1 < len(self.rows):
            swap, following = self.rows[self.cursor:self.cursor + 2]
            movement = preplay_swap(row, swap, following)
            if movement is not None:
                source, destination = movement
                occupant = p.stage[source].top
                replacement = p.stage[destination].top
                move_key = ("move", self.native_keys[occupant.uid], source, destination)
                move = options.get(move_key)
                if move is None or (replacement is not None and replacement.bonus("cannot_move")):
                    self.fail("preplay_swap_not_legal", swap, native_intent=row["answer"],
                              python_options=list(options))
                if swap["type"] == "decision":
                    self.compare_options(swap, map(canonical_action, swap["options"]), options.keys())
                    if canonical_action(swap["answer"]) != move_key:
                        self.fail("preplay_swap_actor_difference", swap, python_action=move_key)
                    self.matched["main_action"] += 1
                self.compare_state(swap)
                self.cursor += 1
                self.pending_main_play = row
                self.boundaries["normalized_preplay_swaps"] += 1
                return move
        return action

    def finish_preplay(self, req):
        row = self.pending_main_play
        intent = row["answer"]
        if req["t"] == "main_action" and req["p"] == row["seat"]:
            p = self.gs.players[req["p"] - 1]
            for action in req["acts"]:
                if (action["kind"] == "play_char" and action["slot"] == intent["slot"]
                        and self.native_keys[p.hand.cards[action["hand"]].uid] == intent["card"]):
                    self.pending_main_play = None
                    return action
        self.fail("preplay_card_no_longer_legal", row, python_decision=req["t"],
                  python_options=req.get("acts"))

    def card_choice(self, req, row):
        if req["t"] == "counter":
            detail = row.get("detail") or {}
            picks = row["answer"]
            if (not isinstance(picks, list) or len(picks) > 1
                    or len(set(row["options"])) != len(row["options"])
                    or detail.get("attacker") != self.native_keys[req["attacker"]]
                    or detail.get("defender") != self.native_keys[req["defender"]]
                    or detail.get("stock") != req["stock"] or detail.get("reversed") is not req["reversed"]):
                self.fail("counter_identity_difference", row)
            path = "v6_decline"
            if picks:
                chosen = self.by_native.get(picks[0])
                if chosen is None or req["reversed"]:
                    self.fail("invalid_counter_selection", row)
                path = "PlayEvent" if chosen.is_event else "UseBackup"
            if detail.get("path") != path:
                self.fail("counter_invocation_difference", row)
        if req["t"] == "end_discard":
            detail = row.get("detail") or {}
            if (detail.get("amount") != req["amt"] or detail.get("optional") is not False
                    or len(row["answer"]) != req["amt"]):
                self.fail("end_discard_cardinality", row)
        if req["t"] == "choose":
            if "source_uid" in req:
                source = self.native_keys.get(req["source_uid"])
                if source is None or source != (row.get("detail") or {}).get("source"):
                    self.fail("choice_source_identity", row)
                if len(row["answer"]) > req["amt"]:
                    self.fail("choice_over_limit", row)
            stage_send = (row.get("detail") or {}).get("cost") == "StageSend"
            if stage_send != (req.get("meta") == "Pay: StageSend"):
                self.fail("cost_choice_identity", row, python_prompt=req.get("meta"))
            if stage_send and len(row["answer"]) != req.get("amt", 1):
                self.fail("invalid_stage_send_payment", row)
            hand_clock = (row.get("detail") or {}).get("cost") == "HandClock"
            if hand_clock != (req.get("meta") == "Pay: HandClock"):
                self.fail("cost_choice_identity", row, python_prompt=req.get("meta"))
            if hand_clock and len(row["answer"]) != 1:
                self.fail("invalid_hand_clock_payment", row)
        options = [self.native_keys.get(uid) for uid in req.get("uids", ())]
        self.compare_options(row, row["options"], options)
        selected = row["answer"]
        if len(selected) != len(set(selected)) or any(uid not in options for uid in selected):
            self.fail("native_answer_not_legal", row, answer=selected)
        if req["t"] == "choose" and row.get("detail"):
            opts = (bool(req.get("opt")), req.get("amt", 1))
            native_opts = (row["detail"]["optional"], row["detail"]["amount"])
            if opts != native_opts:
                self.fail("choice_cardinality_difference", row, native=native_opts, python=opts)
        return [options.index(uid) for uid in selected]

    def answer(self, req):
        if self.pending_main_play is not None:
            return self.finish_preplay(req)
        kind = req["t"]
        self.skip_forced()
        if (kind == "yesno" and req.get("meta", "").startswith("Pay ")
                and self.cursor < len(self.rows) and self.rows[self.cursor]["type"] == "decision"):
            row = self.rows[self.cursor]
            prompt = (row.get("detail") or {}).get("prompt", "")
            spec = req["meta"][4:].removesuffix("?")
            parts = spec.split()
            if (len(parts) == 2 and parts[0].isdecimal() and parts[1] == "Clock"
                    and row.get("decision") == "choose"):
                original = self.gs
                matches = []
                try:
                    for paid in (False, True):
                        self.gs = deepcopy(original)
                        player = self.gs.players[req["p"] - 1]
                        count = int(parts[0]) if paid else 0
                        if player.stock.size < count or (paid and (player.deck.size <= 1 or player.clock.size >= 6)):
                            continue
                        for _ in range(count):
                            self.gs.move(player.stock.top, player.wr, face_up=True)
                        if paid:
                            self.gs.move(player.deck.top, player.clock, face_up=True)
                        try:
                            self.compare_state(row)
                        except Divergence:
                            continue
                        matches.append(paid)
                finally:
                    self.gs = original
                if len(matches) == 1:
                    self.boundaries["inferred_unlogged_stock_clock_cost"] += 1
                    return matches[0]
            if spec.isdecimal() and ("抽1张卡" in prompt or "draw a card" in prompt.lower()):
                original = self.gs
                matches = []
                try:
                    for paid in (False, True):
                        self.gs = deepcopy(original)
                        player = self.gs.players[req["p"] - 1]
                        count = int(spec) if paid else 0
                        if player.stock.size < count or player.deck.size <= 1:
                            continue
                        for _ in range(count):
                            self.gs.move(player.stock.top, player.wr, face_up=True)
                        self.gs.move(player.deck.top, self.gs.trigger_zone)
                        try:
                            self.compare_state(row)
                        except Divergence:
                            continue
                        matches.append(paid)
                finally:
                    self.gs = original
                if len(matches) == 1:
                    self.boundaries["inferred_unlogged_stock_cost"] += 1
                    return matches[0]
        if (kind == "choose" and req.get("meta") == "Discard" and req.get("amt") == 1
                and not req.get("opt") and self.cursor < len(self.rows)
                and self.rows[self.cursor]["type"] in ("decision", "boundary", "winner")
                and not (self.rows[self.cursor]["type"] == "decision"
                         and self.rows[self.cursor].get("decision") == "choose")):
            row = self.rows[self.cursor]
            snapshots = [s for s in row.get("state", ()) if s.get("seat") == req["p"]]
            if len(snapshots) == 1:
                snapshot = snapshots[0]
                before = self.native_ids(self.gs.players[req["p"] - 1].hand.cards)
                after = snapshot["hand"]
                removed = [uid for uid in before if uid not in after]
                current_wr = set(self.native_ids(self.gs.players[req["p"] - 1].wr.cards))
                added_wr = [uid for uid in snapshot["wr"] if uid not in current_wr]
                candidates = [self.native_keys.get(uid) for uid in req.get("uids", ())]
                if (len(removed) == 1 and added_wr == removed and removed[0] in candidates
                        and len(before) == len(after) + 1 and set(after) == set(before) - set(removed)):
                    self.boundaries["inferred_unlogged_discards"] += 1
                    return [candidates.index(removed[0])]
        if kind == "choose" and req.get("hand_discard"):
            row = self.rows[self.cursor] if self.cursor < len(self.rows) else None
            if not row or (row.get("detail") or {}).get("prompt") != "Discard":
                self.fail("hand_discard_difference", row)
        if kind == "encore":
            row = self.rows[self.cursor] if self.cursor < len(self.rows) else None
            automatic = (row and row["type"] == "auto_decline" and row.get("cost") == "Encore3"
                         and row.get("evidence") == "payable_ai_false")
            asked = row and row["type"] == "decision" and row.get("decision") == "encore"
            if not (automatic or asked):
                self.fail("missing_encore_evidence", row, python_decision=kind)
            source = row.get("source") if automatic else (row.get("detail") or {}).get("source")
            player = self.gs.players[req["p"] - 1]
            if (row["seat"] != req["p"] or row["turn"] != self.gs.turn_no
                    or row["phase"] != self.gs.phase or player.stock.size < 3
                    or type(source) is not int or source not in self.native_ids(player.wr.cards)
                    or [self.native_keys.get(uid) for uid in req.get("uids", ())] != [source]):
                self.fail("encore_identity_difference", row)
            if automatic:
                self.compare_state(row)
                self.cursor += 1
                self.boundaries["observed_auto_decline_encore"] += 1
                return False
        if kind == "choose" and req.get("meta") == "Pay: StageSend":
            row = self.rows[self.cursor] if self.cursor < len(self.rows) else None
            if (not row or row.get("decision") != "choose"
                    or (row.get("detail") or {}).get("cost") != "StageSend"):
                self.fail("missing_stage_send_evidence", row, python_decision=kind)
        if kind == "slot_place" and self.cursor < len(self.rows) and self.rows[self.cursor]["type"] == "stage_swap":
            row = self.rows[self.cursor]
            if row["seat"] != req["p"] or row["to"] not in req["slots"]:
                self.fail("stage_destination_difference", row, python_options=req["slots"])
            return row["to"]
        if self.cursor < len(self.rows) and self.rows[self.cursor]["type"] != "decision":
            self.fail("different_event", self.rows[self.cursor], expected="decision", python_decision=kind,
                      python_seat=req["p"], python_prompt=req.get("meta"))
        row = self.take("decision")
        # CardLibrary.choiceEffect: Answer 0 -> Hand, Answer 1 -> Stock.
        # Engine asks the equivalent binary question after the WR selection.
        choice_trigger = (kind == "yesno" and row["decision"] == "multi"
                          and req.get("meta") == "Choice: stock this card instead of taking it to hand?")
        if choice_trigger:
            detail = row.get("detail") or {}
            trigger = self.gs.trigger_zone.top
            if (trigger is None or self.native_keys[trigger.uid] != detail.get("source")
                    or detail.get("prompt") != "将这张卡返回手牌还是放置到费用区?"):
                self.fail("choice_trigger_identity", row)
            kind = "multi"
            req = dict(req, choices=["手牌", "费用区"])
        phase = "start" if row["phase"] == "StartingHand" else row["phase"]
        if (row["decision"] != kind or row["seat"] != req["p"] or row["turn"] != self.gs.turn_no
                or phase != self.gs.phase):
            self.fail("decision_difference", row, python_decision=kind, python_seat=req["p"],
                      python_prompt=req.get("meta"), python_cards=req.get("ids", req.get("cards")))
        self.compare_state(row)
        if kind in CARD_DECISIONS:
            answer = self.card_choice(req, row)
        elif kind == "main_action":
            answer = self.main_action(req, row)
        elif kind == "attack_mode":
            self.compare_options(row, row["options"], req["modes"])
            answer = row["answer"]
            if answer not in req["modes"]:
                self.fail("native_answer_not_legal", row, answer=answer)
        elif kind in ("yesno", "encore") and isinstance(row["answer"], bool):
            self.compare_options(row, row["options"], [False, True])
            prompt = (row.get("detail") or {}).get("prompt", "")
            python_prompt = req.get("meta", "")
            detail = row.get("detail") or {}
            if req.get("effect_source") is not None and "scry" not in detail:
                source = self.native_keys.get(req["effect_source"])
                if source is None or detail.get("source") != source:
                    self.fail("decision_source_difference", row, python_prompt=python_prompt)
                if python_prompt.startswith("Pay ") != ("effect" in detail):
                    self.fail("decision_prompt_difference", row, python_prompt=python_prompt)
            scry = (python_prompt.startswith("是否将此卡放到卡组底?")
                    or python_prompt == "是否将此卡送入控室? (选择 否 此卡将放在卡组顶)")
            if scry and "scry" not in detail:
                self.fail("missing_scry_evidence", row)
            if "scry" in detail:
                top = self.gs.players[req["p"] - 1].deck.top
                if scry and top is None and detail["scry"] is None:
                    self.check_empty_scry(row, req)
                elif top is None or self.native_keys[top.uid] != detail["scry"] or not scry:
                    self.fail("scry_identity_difference", row, python_prompt=python_prompt)
            native_book = "抽1张卡" in prompt or "draw a card" in prompt.lower()
            if native_book and python_prompt.startswith("Pay "):
                self.fail("decision_prompt_difference", row, native_prompt=prompt,
                          python_prompt=python_prompt)
            answer = row["answer"]
        elif kind == "slot_place" and row["answer"] in req["slots"]:
            self.compare_options(row, row["options"], req["slots"])
            answer = row["answer"]
        elif kind == "multi" and type(row["answer"]) is int and 0 <= row["answer"] < len(row["options"]):
            choices = req.get("choices")
            if choices is None:
                self.fail("missing_python_candidates", row, python_decision=kind)
            if row["options"] != choices:
                self.fail("candidate_difference", row, native_options=row["options"], python_options=choices)
            answer = (row["answer"] == 1) if choice_trigger else [row["answer"]]
        else:
            self.fail("unsupported_decision", row, python_decision=kind)
        self.matched[kind] += 1
        return answer

    def finish_clock_tail(self, source):
        """Drain an already-paid auto after rule defeat. Never call Engine.ask."""
        owner = self.gs.players[source.owner]
        if owner.level != 4 or self.gs.winner != 1 - owner.idx or not self.gs.game_over:
            self.fail("terminal_cost_context")
        if any(row.get("turn") != self.gs.turn_no or row.get("phase") != self.gs.phase
               or forced_choice(row) for row in self.rows[self.cursor:]):
            self.fail("terminal_tail_order")
        if source.id == "BRD/W139-080":
            if self.gs.phase != "Main" or not source.on_stage or owner.deck.size < 2:
                self.fail("terminal_stock_context")
            self.gs.move(owner.deck.top, owner.stock, face_up=False)
            self.boundaries["terminal_stock"] += 1
            return
        if source.id != "SFN/S108-T13r" or self.gs.phase != "Encore" or source.zone is not owner.wr:
            self.fail("terminal_encore_context")

        def search(pool, destination):
            if not pool:
                return
            row = self.take("decision")
            if (row.get("decision") != "choose" or row["seat"] != owner.idx + 1
                    or row["phase"] != self.gs.phase or row["turn"] != self.gs.turn_no
                    or (row.get("detail") or {}).get("optional") is not True
                    or type(row["detail"].get("amount")) is not int):
                self.fail("terminal_choice_context", row)
            self.compare_state(row)
            indices = Tape.card_choice(self, dict(t="choose", p=row["seat"], amt=1, opt=True,
                                                source_uid=source.uid, uids=[c.uid for c in pool]), row)
            if indices:
                self.gs.move(pool[indices[0]], destination)
            self.boundaries["terminal_choice"] += 1

        search([c for c in owner.deck.cards if {"冒険者", "魔法"}.intersection(c.card.traits)], owner.hand)
        self.shuffle(owner.deck)
        if owner.memory.size <= 2:
            search([c for c in owner.wr.cards if c.card.name == "蒼月草 ヒンメル"], owner.memory)

    def winner(self):
        if getattr(self, "clock_tail", None) is not None:
            self.finish_clock_tail(self.clock_tail)
        # Replay only after Engine.play_game has stopped, never query the policy.
        source = getattr(self, "terminal_search", None)
        if source and self.cursor < len(self.rows) and self.rows[self.cursor]["type"] == "decision":
            row = self.take("decision")
            owner = self.gs.players[source.owner]
            if (self.gs.winner != 1 - owner.idx or row["seat"] != owner.idx + 1
                    or row["turn"] != self.gs.turn_no or row["phase"] != self.gs.phase
                    or row["phase"] != ("Attack" if source.id == "BRD/W139-054" else "Main")
                    or row.get("decision") != "choose" or not source.on_stage):
                self.fail("terminal_search_identity", row)
            self.compare_state(row)
            pool = [c for c in owner.deck.cards if c.is_character and
                    ("RPG" in c.card.traits if source.id in ("BRD/W139-075", "BRD/W139-054") else c.level() <= 1)]
            indices = Tape.card_choice(self, dict(t="choose", p=row["seat"], amt=1, opt=True,
                                            source_uid=source.uid, uids=[c.uid for c in pool]), row)
            if indices:
                self.gs.move(pool[indices[0]], owner.hand)
            self.shuffle(owner.deck)
            self.boundaries["terminal_coroutine_search"] += 1
        row = self.take("winner")
        if self.gs.winner is None or row["winner"] != self.gs.winner + 1:
            self.fail("winner_difference", row, native=row["winner"], python=self.gs.winner)
        self.compare_state(row)
        if self.cursor != len(self.rows):
            self.fail("events_after_winner", self.rows[self.cursor])
        self.boundaries["winner"] += 1


class ReplayEffects(EffectRuntime):
    def _pay_effect_cost(self, spec, ctx, optional, *, defer=False):
        start = self.eng.tape.cursor
        paid = yield from super()._pay_effect_cost(spec, ctx, optional, defer=defer)
        # StageSend may follow a discard in a compound cost. Validate the
        # recorded payment request and its immediate transfer, not a text prefix.
        if paid and self.eng.tape.cursor > start:
            self.eng.tape.check_stage_payment(ctx.owner)
        if paid and self.gs.game_over and ctx.owner.level == 4 and ctx.source:
            tails = {
                "BRD/W139-080": ("OnPlay", "SendFromWaitingRoomToBottom 1 Clock HasTrait RPG",
                                 ["TargetTop Deck 1", "MoveCard Stock"]),
                "SFN/S108-T13r": ("OnSentFromStageToWaitingRoom", "HandClock Any", [
                    "SearchLocationForTargets Deck 0 1 HasTrait 冒険者|魔法", "RevealTargets",
                    "MoveCard Hand", "ShuffleLocation Deck", "If LocationContainsOrLess Memory 2 Any",
                    "{", "SearchLocationForTargets WaitingRoom 0 1 NameEquals 蒼月草 ヒンメル",
                    "MoveCard Memory", "}"]),
            }
            if ctx.source.id in tails:
                trigger, cost, body = tails[ctx.source.id]
                if cost == spec and sum(
                        b.label == "Auto" and b.arg == trigger and not b.granted
                        and [line.strip() for line in b.body] == ["PayCost " + spec, "{", *body, "}"]
                        for b in ctx.source.card.blocks) == 1:
                    self.eng.tape.clock_tail = ctx.source
            # Replay only the observed remaining search of the current iteration.
            # Never ask for a new payment or advance production after level four.
            if (spec == "HandClock Any" and self.gs.phase == "Attack"
                    and ctx.source.id == "BRD/W139-054" and self.eng.attacking is ctx.source
                    and ctx.source.played_from_hand_turn == self.gs.turn_no
                    and any(b.label == "Auto" and b.arg == "OnAttack" and not b.granted
                            and [s.strip() for s in b.body] == [
                                "If PlayedThisTurn", "{", "Repeat 2", "{", "PayCost HandClock Any", "{",
                                "SearchLocationForTargets Deck 0 1 IsCharacter && HasTrait RPG",
                                "RevealTargets", "MoveCard Hand", "ShuffleLocation Deck", "}", "}", "}"]
                            for b in ctx.source.card.blocks)):
                self.eng.tape.terminal_search = ctx.source
            expected = {"STS/W140-001": "1 SendFromWaitingRoomToBottom 1 Clock HasTrait 巡遊者|魔王",
                        "SFN/S136-002": "1 Clock", "BRD/W139-075": "1 Clock"}
            search = ("SearchDeck IsCharacter && HasTrait RPG" if ctx.source.id == "BRD/W139-075"
                      else "SearchDeck IsCharacter && Compare ThatCardsLevel 1 OrLower")
            if expected.get(ctx.source.id) == spec and any(
                    b.label == "Auto" and b.arg == "OnPlay" and not b.granted
                    and [line.strip() for line in b.body] == [
                        "PayCost " + spec, "{", search, "}"]
                    for b in ctx.source.card.blocks):
                self.eng.tape.terminal_search = ctx.source
        return paid

    def _deck_reorder(self, ctx):
        tape = self.eng.tape
        tape.skip_forced()
        row = tape.rows[tape.cursor] if tape.cursor < len(tape.rows) else None
        if not row or row.get("decision") != "deck_reorder" or row.get("type") != "decision":
            tape.fail("missing_reorder_evidence", row, amount=len(ctx.targets))
        if (row["seat"] != ctx.owner.idx + 1 or row["turn"] != tape.gs.turn_no
                or row["phase"] != tape.gs.phase):
            tape.fail("reorder_identity_difference", row)
        tape.compare_state(row)
        targets = tape.native_ids(ctx.targets)
        cards = list(ctx.owner.deck.cards)
        before = tape.native_ids(cards)
        if (targets != row["options"] or len(set(targets)) != len(targets)
                or set(targets) != set(before[-len(targets):])
                or len(set(before)) != len(before)):
            tape.fail("reorder_target_difference", row)
        # Only the observed swap requests drive Python. The native deck
        # after resolution is an assertion, never a source of ordering.
        from effects import reorder_cards
        try:
            cards = reorder_cards(cards, before, targets, row["answer"])
        except ValueError:
            tape.fail("invalid_reorder_request", row)
        if tape.native_ids(cards) != (row.get("detail") or {}).get("deck_after"):
            tape.fail("reorder_execution_difference", row)
        ctx.owner.deck.cards[:] = cards
        tape.cursor += 1
        tape.matched["deck_reorder"] += 1

    def _choose(self, ctx, options, minimum, maximum, label, *, chooser=None, refresh_options=None):
        if (getattr(self, "hand_source", None) is not None and ctx.source is not None
                and ctx.source.uid == self.hand_source and label in ("Discard", "SearchLocationForTargets")):
            req = dict(t="choose", p=ctx.owner.idx + 1, amt=maximum, opt=minimum == 0,
                       meta=label, ids=[c.id for c in options], uids=[c.uid for c in options])
            if label != "Discard":
                req["source_uid"] = ctx.source.uid
            elif len(options) == 1:
                return list(options)
            else:
                req["hand_discard"] = True
            indices = yield from self.eng.ask(req)
            if not minimum <= len(indices) <= maximum:
                self.eng.tape.fail("hand_cardinality_difference", self.eng.tape.rows[self.eng.tape.cursor - 1])
            return [options[i] for i in indices]
        if label in ("Pay: StageSend", "Pay: HandClock") and minimum == maximum and maximum > 0:
            # V6 calls the payment chooser even for one mandatory option.
            indices = yield from self.eng.ask({
                "t": "choose", "p": ctx.owner.idx + 1, "amt": maximum, "opt": False,
                "meta": label, "ids": [c.id for c in options], "uids": [c.uid for c in options],
            })
            return [options[i] for i in indices]
        # Player.ChooseCardsFromListWithDeckViewer clamps both bounds to
        # options.Count when the mandatory search has insufficient matches.
        # It calls V6 only when the unfiltered location is nonempty.
        if (label == "SearchLocationForTargets" and refresh_options is not None
                and ctx.owner.wr.size and not options and minimum == maximum == 1
                and ctx.source is not None and (chooser is None or chooser is ctx.owner)):
            yield from self.eng.ask(dict(t="choose", p=ctx.owner.idx + 1, amt=0, opt=True,
                                         meta=label, source_uid=ctx.source.uid, ids=[], uids=[]))
            return []
        # DeckCard_EffectResolution invokes V6 when the original target list
        # exists, even if its predicate removes every option.
        trigger_search = (label == "SearchLocationForTargets" and ctx.source is not None
                          and ctx.source is self.gs.trigger_zone.top and refresh_options is not None
                          and ctx.owner.wr.size > 0)
        if ((label == "ChooseCardsFromTargets" and ctx.targets or trigger_search) and not options
                and (minimum, maximum) == (0, 1) and ctx.source is not None):
            yield from self.eng.ask({"t": "choose", "p": ctx.owner.idx + 1, "amt": 1,
                                     "opt": True, "meta": label, "source_uid": ctx.source.uid,
                                     "ids": [], "uids": []})
            return []
        # V6 records optional searches even when the independently filtered pool is empty.
        # Consume only a corroborated no-op from this exact source at this exact state.
        tape = self.eng.tape
        if (label in ("SearchWaitingRoom", "SearchDeck", "SearchLocationForTargets") and not options and (minimum, maximum) == (0, 1)
                and ctx.source is not None and tape.cursor < len(tape.rows)):
            row = tape.rows[tape.cursor]
            detail = row.get("detail") or {}
            if (row["type"] == "decision" and row["decision"] == "choose"
                    and row["seat"] == (chooser or ctx.owner).idx + 1
                    and row["turn"] == self.gs.turn_no and row["phase"] == self.gs.phase
                    and row["options"] == [] and row["answer"] == []
                    and detail.get("optional") is True and detail.get("amount") == 1
                    and detail.get("source") == tape.native_keys[ctx.source.uid]):
                tape.cursor += 1
                tape.compare_state(row)
                tape.boundaries["empty_optional_search"] += 1
        return (yield from super()._choose(ctx, options, minimum, maximum, label,
                                          chooser=chooser, refresh_options=refresh_options))


# Independent calibration for comparing captures. Python playability is
# registered in python_acts, native execution separately in act_map.
REPLAY_BLOCKS = {
    "OSK/S133-079": (1, "a5184ba0fa50c765ef6295428caf652fb9372429a63e6755442015860006ed53"),
    "STS/W140-018": (1, "9643d44a0a1ee0877f51ddec8e1cb71dcef2de4a312bd00f7aeb64a9445479d3"),
    "OSK/S133-046": (1, "50835d1732fe2911843ae685a420db59be912d0946f318ca17fdb5fdcd5b9bb8"),
    "STS/W140-072": (1, "b30e573f410d02ecafd180424d8a6f641958f17d1b741541a34eb2193db394f5"),
    "OSK/S107-070": (1, "781bf2f605d859328246331f63dcbb0852d89c86f7b95df3ea42e4f50df31c66"),
}


def replay_blocks(card):
    bound = python_acts.legacy_blocks(card)
    if bound or card.id not in REPLAY_BLOCKS:
        return bound
    index, digest = REPLAY_BLOCKS[card.id]
    matches = [b for b in card.blocks if b.label == "Act" and python_acts.fingerprint(card, b) == digest]
    return ((index, matches[0]),) if len(matches) == 1 else ()


def hand_block(card):
    # Scope: a single self-granted, unrestricted in-hand action. The native
    # cost names the card, while the effect separately discards a second card.
    grants = [x for x in card.static_grants if x.label == "HandAction"]
    if len(grants) != 1 or card.card.cat != "Character":
        return None
    block = grants[0]
    parents = [p for p in card.card.blocks if p.label == "Cont" and p.arg == "InHand"
               and any(block is b for group in p.grants.values() for b in group)]
    if (len(parents) != 1 or block.activation_requirement or block.uses_per_turn
            or block.arg != "Discard 1 NameEquals " + card.card.name
            or [line.strip() for line in block.body if line.strip()] != [
                "Discard 1 Any", "SearchLocationForTargets WaitingRoom 0 1 HasTrait RPG", "MoveCard Hand"]):
        return None
    return block


class NativeReplayEngine(Engine):
    def clock_phase(self, p):
        # Player_Phases.ClockingIsDeadly has a separate AI-only safety margin.
        if p.level == 3 and p.clock.size == 5 and p.deck.size <= 5:
            return
        yield from super().clock_phase(p)

    def ask(self, req):
        # ChooseCharactersFromTargets passes min==max to V6's optional flag.
        # The printed 0..2 bound remains optional in the formal engine.
        if req.get("meta") == "ChooseCharactersFromTargets" and req.get("amt") == 2:
            req = dict(req, opt=False)
        # DeckCard_EffectResolution: AI inspects up to the limit, without
        # crossing an empty deck. Human / training choices remain available.
        if req["t"] == "yesno" and req.get("meta") == "Reveal one more card from the deck?":
            return bool(self.gs.players[req["p"] - 1].deck.size)
        return (yield from super().ask(req))

    def fire(self, label, p, targets=None, source=None, **kwargs):
        if label == "OnAttack" and self.tape.attack_receipts:
            row = self.tape.take("boundary")
            if (row.get("name") != "attack_rest" or row.get("actor") != self.tape.native_keys[source.uid]
                    or row["seat"] != p.idx + 1 or row["turn"] != self.gs.turn_no
                    or row["phase"] != self.gs.phase or source.pos != Pos.REST):
                self.tape.fail("attack_receipt_difference", row)
            self.tape.compare_state(row)
            self.tape.boundaries["attack_rest"] += 1
        yield from super().fire(label, p, targets=targets, source=source, **kwargs)

    def counter_step(self, defender, attacker, facing):
        # Let the real engine decide whether a prompt exists, even on old tapes.
        # An absent answer must never be converted into a decline.
        routine = super().counter_step(defender, attacker, facing)
        try:
            req = next(routine, None)
            if req is None:
                return
            if req["t"] != "counter" or facing is None or not facing.on_stage:
                self.tape.fail("counter_context_unavailable")
            req = dict(req, attacker=attacker.uid, defender=facing.uid,
                       reversed=facing.pos == Pos.REVERSE, stock=defender.stock.size)
            selected = yield req
            before = self.tape.rows[self.tape.cursor-1]
            card = self.gs.cards_by_uid[req["uids"][selected[0]]] if selected else None
            cost = card.cost() if card else 0
            stock = defender.stock.size
            nxt = routine.send(selected)
            while True:
                nxt = routine.send((yield nxt))
        except StopIteration:
            pass
        finally:
            routine.close()
        row = self.tape.take("boundary")
        if (row.get("name") != "counter_return" or row["seat"] != req["p"]
                or row["turn"] != self.gs.turn_no or row["phase"] != self.gs.phase):
            self.tape.fail("counter_return_identity", row)
        if not card and row["state"] != before["state"]:
            self.tape.fail("counter_decline_mutation", row)
        self.tape.compare_state(row)
        if card is not None and (card.zone is defender.hand or stock - defender.stock.size != cost
                                 or (card.id == "BRD/W139-020" and card.zone is not defender.wr)):
            self.tape.fail("counter_payment_unverified", row)
        if card is not None and hasattr(self.tape, "confirm_counter"):
            self.tape.confirm_counter(before, row)
        self.tape.boundaries["counter_used" if card else "counter_declined"] += 1

    def hand_actions(self, p):
        if p.hand.size < 2:
            return
        for index, card in enumerate(p.hand.cards):
            block = hand_block(card)
            if block and self.fx.cost_plan(block.arg, Ctx(card, p)).is_valid:
                yield dict(kind="hand_action", hand=index, uid=card.uid, ability=0)

    def execute_hand_action(self, p, ans):
        self.hand_continuous(p)
        if ans not in self.hand_actions(p):
            self.tape.fail("stale_hand_action")
        card = p.hand.cards[ans["hand"]]
        block = hand_block(card)
        if sum(c.card.name == card.card.name for c in p.hand.cards) != 1:
            self.tape.fail("ambiguous_hand_payment")
        paid = yield from self.fx._pay_effect_cost(block.arg, Ctx(card, p), optional=False)
        if not paid or card.zone is not p.wr or self.gs.game_over:
            self.tape.fail("hand_payment_difference")
        self.fx.hand_source = card.uid
        try:
            yield from self.fx.run(block.body, card, p)
        finally:
            self.fx.hand_source = None
        row = self.tape.take("boundary")
        if (row.get("name") != "hand_action_return" or row["seat"] != p.idx + 1
                or row["phase"] != "Main" or row["turn"] != self.gs.turn_no):
            self.tape.fail("hand_return_difference", row)
        self.tape.compare_state(row)
        self.tape.boundaries["hand_action_return"] += 1
        if hasattr(self.tape, "frames"):
            self.tape.frames[-1].update(execution=True, next_state=row["seq"])

    def main_act_blocks(self, card):
        return replay_blocks(card)

    def __init__(self, tape):
        super().__init__(tape.gs, None, stage_moves=True)
        self.tape = tape
        self.general_acts = False
        self.fx = ReplayEffects(self)
        tape.engine = self

    def play_turn(self, p):
        self.tape.boundary(p)
        yield from super().play_turn(p)

    def move_to_open_stage(self, card, destination):
        row = self.tape.take("stage_swap")
        if (row["seat"] != card.owner + 1 or row["from"] != card.zone.name
                or row["to"] != destination.name):
            self.tape.fail("stage_swap_difference", row, python_from=card.zone.name,
                           python_to=destination.name, python_seat=card.owner + 1)
        self.tape.compare_state(row)
        self.tape.boundaries["stage_swap"] += 1
        super().move_to_open_stage(card, destination)


def compare_game(db, game, rows, *, tape_type=Tape):
    tape = None
    routine = None
    difference = None
    try:
        tape = tape_type(db, rows)
        engine = NativeReplayEngine(tape)
        routine = engine.play_game(first_player=tape.first)
        try:
            request = next(routine)
            while True:
                request = routine.send(tape.answer(request))
        except StopIteration:
            pass
        tape.winner()
    except Divergence as exc:
        difference = exc.detail
    finally:
        if routine is not None:
            routine.close()
    decisions = sum(row["type"] == "decision" and not forced_choice(row) for row in rows)
    matched = dict(tape.matched) if tape is not None else {}
    return {"game": game, "native_events": len(rows), "native_decisions": decisions, "matched_decisions": matched,
            "matched_boundaries": dict(tape.boundaries) if tape else {}, "first_difference": difference,
            **({"card_frames": tape.card_frames} if hasattr(tape, "card_frames") else {}),
            **({"frames": tape.frames} if hasattr(tape, "frames") else {})}


def read_tape(path, raw=None):
    grouped = defaultdict(list)
    raw = path.read_bytes() if raw is None else raw
    last = 0
    for line_no, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        row = json.loads(line)
        if row["schema"] != 1 or row["seq"] != last + 1:
            raise ValueError(f"{path}:{line_no}: invalid replay schema or sequence")
        last = row["seq"]
        grouped[row["game"]].append(row)
    return grouped


def sample_class(grouped):
    kinds = set()
    for rows in grouped.values():
        if not rows or rows[0].get("type") != "initial":
            return "invalid"
        if any("directed" in row for row in rows[1:]):
            return "invalid"
        header = rows[0]
        if "directed" not in header:
            kinds.add("legacy")
        elif type(header["directed"]) is bool:
            kinds.add("directed" if header["directed"] else "natural")
        else:
            return "invalid"
    return kinds.pop() if len(kinds) == 1 else "invalid"


def run_evidence(path, grouped, expected=None):
    """Reject the whole process if a fault cannot be attributed to one game."""
    import re
    errors = set()
    kind = sample_class(grouped)
    if expected is not None and (kind == "invalid" or kind != expected):
        errors.add("sample_class_mismatch")
    hashes = {}
    logs = {}
    for name in ("summary.json", "unity-player.log", "ws_train.log", "LogOutput.log"):
        try:
            data = (path.parent / name).read_bytes()
            if not data.strip():
                raise ValueError
            hashes[name] = sha256(data).hexdigest()
            logs[name] = data.decode("utf-8-sig", errors="replace")
        except (OSError, ValueError):
            errors.add("missing:" + name)
    if not errors:
        try:
            summary = json.loads(logs.pop("summary.json"))
            if not (summary["status"] == "requested_terminals" and
                    summary["terminal_count"] == summary["games_requested"] == len(grouped)):
                errors.add("incomplete_run")
        except (ValueError, KeyError, TypeError):
            errors.add("invalid_summary")
        for name, log in logs.items():
            if name != "LogOutput.log":
                results = [(int(i), int(w)) for i,w in re.findall(
                    r"\bNATIVE_RESULT game=(\d+) winner=p([12])\b", log)]
                expected = [(i, rows[-1].get("winner")) for i, rows in grouped.items()]
                if not expected or results != expected or any(rows[-1]["type"] != "winner" for rows in grouped.values()):
                    errors.add("terminal_mismatch:" + name)
            lines = log.splitlines()
            for i, line in enumerate(lines):
                if re.search(r"\b\w*Exception\b", line):
                    # Only the known two-frame console initialization before game start.
                    if (name == "unity-player.log" and line.startswith("NullReferenceException:")
                            and i+3 < len(lines) and not lines[i+3].strip()
                            and lines[i+1].strip().startswith("at DebugConsole.Close ()")
                            and lines[i+2].strip().startswith("at DebugConsole.Start ()")
                            and "GAME_START" not in "\n".join(lines[:i])):
                        continue
                    errors.add("counter_exception" if "AICounterStep" in " ".join(lines[i:i+4])
                               else "exception:" + name)
                if re.search(r"REPLAY_\w*FAIL|Parameters of SearchLocationForTargets|COUNTER_NULL|REPLAY_INVALID", line):
                    errors.add("probe_or_rule_error")
    return dict(errors=sorted(errors), logs=hashes, sample_class=kind, training_eligible=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-root", type=Path, required=True)
    parser.add_argument("--tape", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-class", choices=("natural", "directed", "legacy"), default="natural")
    args = parser.parse_args()
    inputs = [path.resolve() for path in args.tape]
    if len(set(inputs)) != len(inputs):
        parser.error("duplicate --tape inputs would double-count games")
    if args.output.resolve() in inputs:
        parser.error("--output must differ from every input tape")
    root = args.game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards"
    if not root.is_dir():
        parser.error(f"card data not found: {root}")
    db = CardDB(root)
    runs = []
    quarantined = []
    seen_hashes = set()
    for path in args.tape:
        raw = path.read_bytes()
        digest = sha256(raw).hexdigest()
        if digest in seen_hashes:
            parser.error("duplicate tape contents would double-count games")
        seen_hashes.add(digest)
        grouped = read_tape(path, raw)
        evidence = run_evidence(path, grouped, args.sample_class)
        if evidence["errors"]:
            quarantined.append(dict(tape_sha256=digest, **evidence))
            continue
        runs.append({"tape": str(path), "tape_sha256": digest, "evidence": evidence,
                     "games": [compare_game(db, game, rows) for game, rows in grouped.items()]})
    games = [game for run in runs for game in run["games"]]
    matched = sum(sum(game["matched_decisions"].values()) for game in games)
    inferred_keys = ("inferred_unlogged_discards", "inferred_declined_encore", "inferred_unlogged_stock_cost",
                     "inferred_unlogged_stock_clock_cost", "normalized_preplay_swaps")
    complete = sum(game["first_difference"] is None and not any(
        game["matched_boundaries"].get(key, 0) for key in inferred_keys) for game in games)
    reconciled = sum(game["first_difference"] is None and any(
        game["matched_boundaries"].get(key, 0) for key in inferred_keys) for game in games)
    report = {"engine_signature": engine_fingerprint(), "completed": complete,
              "completed_with_inferences": reconciled, "replays": len(games),
              "matched_prefix_decisions": matched, "native_decisions": sum(g["native_decisions"] for g in games),
              "runs": runs, "quarantined": quarantined}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{complete}/{len(games)} full replays matched; {matched}/{report['native_decisions']} decisions matched before first divergence")
    for run in runs:
        for game in run["games"]:
            diff = game["first_difference"]
            if diff is not None:
                print(f"{run['tape']} game={game['game']} {diff['kind']} {diff['native_location']} {diff.get('field', '')}")
    return int(bool(quarantined) or not games or complete != len(games))


if __name__ == "__main__":
    raise SystemExit(main())
