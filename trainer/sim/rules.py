"""Rules engine (mechanics only, effects TODO).

Ported from the CyberWS C# source (Player.cs / Player_Actions.cs /
Player_Phases.cs / Player_Attacks.cs / GameManager.cs).
"""
from __future__ import annotations

import random
import re
from collections import Counter

from state import (ZONE_NAMES, STAGE_ORDER, CardInst, GameState, Pos,
                   PlayerState, Zone)
from effects import Ctx, EffectRuntime, stage_only_continuous
import python_acts
import encode

MAX_LEVEL = 3
SUPPORTED_MAIN_ACTS = {
    "RZ/S55-E065": "1 RestSelf",
    "RZ/SE35-E08": "1 SendSelf Memory",
    "RZ/SE35-E07": "RestSelf",
    "BRD/W139-001": "1 RestSelf",
    "OSK/S133-P01": "1 RestSelf",
    "SFN/S108-017": "1 SendSelf Memory",
    "SFN/S136-001": "1 RestSelf",
    "SFN/S136-005": "Send 1 WaitingRoom Other &&& SendSelf WaitingRoom",
    "STS/W140-001": "Send 1 Memory Other && With RECALL",
    "STS/W140-024": "SendSelf Memory",
    "STS/W140-077": "Discard 1 Any &&& SendSelf WaitingRoom",
}
AUTO_TIMING_ALIASES = {"OnOpponentReverse": "OnReverseOpponent", "OnOtherAttacks": "OnOtherCharacterAttacks"}
TRIGGER_EFFECTS = {
    "Door": ["SearchLocationForTargets WaitingRoom 0 1 IsCharacter", "MoveCard Hand"],
    "Gate": ["SearchLocationForTargets WaitingRoom 0 1 IsClimax", "MoveCard Hand"],
    "Standby": ["SetXValue MyLevel", "AddToXValue 1",
                "SearchLocationForTargets WaitingRoom 0 1 IsCharacter && Compare ThatCardsLevel X OrLess",
                "PlaceOnStage false true true true"],
    "Wind": ["TargetLocation OpponentStage", "ChooseCardsFromTargets 0 1 IsCharacter", "MoveCard OpponentHand"],
    "Focus": ["SearchWaitingRoom IsEvent || IsCharacter && Compare ThatCardsCost 0 OrLess"],
}


class Engine:
    def __init__(self, gs: GameState, decider, seed: int = 0, *, main_acts: bool = True,
                 stage_moves: bool = False, legacy_acts: bool = False, deck_reorder: bool = False):
        self.deck_reorder = deck_reorder
        self.gs = gs
        self.decider = decider
        self.rng = random.Random(seed)
        self.soul_mod = {}          # uid -> extra soul this attack
        self.events = []            # debug log
        self.fx = EffectRuntime(self)
        self.attacking = None
        self.battle_defender = None
        self.attack_trigger_checks = 1
        self.main_acts = main_acts
        self.general_acts = True
        self.terminal = None
        self.engine_v2 = getattr(getattr(gs, "db", None), "engine_v2", False)
        self.hand_action_encoding = None  # Explicit opt-in, never projected onto v2.
        self.ability_trace = None
        self.stage_moves = stage_moves
        self.legacy_acts = legacy_acts
        self.main_act_uses = Counter()
        self.main_act_cards_added = Counter()
        self._static_stamp = None
        self.rule_audit = None
        self.attack_observer = None
        self.main_actions_this_turn = 0
        self.stage_moves_this_turn = 0
        self.last_main_move = None

    def move_to_open_stage(self, card, destination):
        self.gs.move(card, destination, face_up=True)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def recompute_static(self):
        # A reverse-triggered defeat ends play before any new static sweep.
        if self.gs.game_over:
            return
        stamp = (self.gs.turn, self.gs.turn_no, self.gs.stage_revision)
        if stamp == self._static_stamp:
            return
        cacheable = True
        for p in self.gs.players:
            for c in (*p.all_stage_cards(), *p.climax.cards):
                c.static_bonus.clear()
                if getattr(self, "sweep", None):
                    self.sweep.cleared(c)
                c.extra_triggers.clear()
                c.static_grants.clear()
        for p in self.gs.players:
            for c in list(p.all_stage_cards()) + p.climax.cards:
                for b in c.card.blocks:
                    if b.label != "Cont" or b.granted:
                        continue
                    if b.arg in ("InHand", "GiveHand", "GiveWaitingRoom", "MemoryGiveHand", "Memory",
                                 "GiveSelfInWaitingRoom", "GiveSelfInLevel", "MarkerGiveOwner"):
                        continue
                    if self.general_acts and b.arg == "Assist" and (
                            all(line.strip().split(" ")[0] in
                                ("If","{","}","GainPower","SetXValue","MultiplyXValue","") for line in b.body)
                            or ([line.strip() for line in b.body if line.strip()] ==
                                ["GainPower 500","GainEffect","{","Tag Encore","}"]
                                and len(b.grants.get(1, [])) == 1
                                and b.grants[1][0].arg == "Encore Discard 1 IsCharacter")):
                        cacheable = False
                        lanes = {"leftback":("left","mid"), "rightback":("mid","right")}
                        for slot in lanes.get(c.zone.name,()):
                            if p.stage[slot].top:
                                list(self.fx.run(b.body,c,p,targets=[p.stage[slot].top],
                                                 mode="static",grants=b.grants))
                        continue
                    if b.arg not in ("GiveSelf", "GiveAll"):
                        if self.rule_audit is not None:
                            self.rule_audit[f"{c.id} continuous scope: {b.arg}"] += 1
                        continue
                    effect_is_cacheable = stage_only_continuous(tuple(b.body))
                    cacheable = cacheable and effect_is_cacheable
                    targets = [c] if b.arg == "GiveSelf" else list(p.all_stage_cards())
                    has_condition = any(line.lstrip().startswith("If") for line in b.body)
                    # Evaluate target filters such as "Other" separately for each recipient.
                    groups = ([target] for target in targets) if effect_is_cacheable and has_condition else (targets,)
                    for group in groups:
                        for _ in self.fx.run(b.body, c, p, targets=group, mode="static", grants=b.grants):
                            pass
                if c.marker_count:
                    for marker in c.markers.cards:
                        if marker.face_up:
                            self.apply_continuous(p, marker, "MarkerGiveOwner", [c])
                    cacheable = False
            for source in p.memory.cards:
                if source.face_up and self.apply_continuous(p, source, "Memory", [
                        c for player in self.gs.players for c in (*player.all_stage_cards(), *player.climax.cards)]):
                    cacheable = False
        for p in self.gs.players:
            for c in p.all_stage_cards():
                grants = [block for block in c.static_grants if block.label == "Cont"]
                grants.extend(block for block, expiry in c.timed_grants
                              if block.label == "Cont" and self.gs.turn_no <= expiry)
                next_grant = 0
                known_static = len(c.static_grants)
                while next_grant < min(len(grants), 64):
                    block = grants[next_grant]
                    next_grant += 1
                    if block.arg == "GiveAllYourCards" and any(line.strip().startswith("GainTriggerIcon ")
                                                               for line in block.body):
                        continue  # Evaluate trigger grants on the revealed card.
                    if (self.general_acts and block.arg == "GiveFacing"
                            and block.body == ["GainSpecialEffect CannotSideAttack"]):
                        if c.zone.name in ("left", "mid", "right"):
                            facing = self.gs.players[1-p.idx].facing(c.zone.name)
                            if facing:
                                list(self.fx.run(block.body, c, p, targets=[facing], mode="static"))
                        continue
                    if block.arg != "GiveSelf":
                        if self.rule_audit is not None:
                            self.rule_audit[f"{c.id} granted continuous scope: {block.arg}"] += 1
                        continue
                    list(self.fx.run(block.body, c, p, targets=[c], mode="static", grants=block.grants))
                    cacheable = cacheable and stage_only_continuous(tuple(block.body))
                    grants.extend(b for b in c.static_grants[known_static:] if b.label == "Cont")
                    known_static = len(c.static_grants)
                if next_grant < len(grants) and self.rule_audit is not None:
                    self.rule_audit[f"{c.id} safety limit: continuous grants"] += 1
        for player in self.gs.players:
            for card in player.all_stage_cards():
                card.static_grant_instances[:] = [entry for entry in card.static_grant_instances
                                                  if any(effect is entry[3] for effect in card.static_grants)]
        self._static_stamp = stamp if cacheable else None

    def apply_continuous(self, p: PlayerState, source: CardInst, scope: str, targets: list[CardInst]):
        applied = False
        for b in source.card.blocks:
            if b.label == "Cont" and b.arg == scope and not b.granted:
                applied = True
                for target in targets:
                    list(self.fx.run(b.body, source, p, targets=[target], mode="static", grants=b.grants))
        return applied

    def experience_total(self, p: PlayerState) -> int:
        total = 0
        for c in p.level_zone.cards:
            c.static_bonus.clear()
            self.apply_continuous(p, c, "GiveSelfInLevel", [c])
            total += max(0, c.card.level + c.static_bonus.get("level", 0))
        return total

    def hand_continuous(self, p: PlayerState):
        hand = p.hand.cards
        for c in hand:
            c.static_bonus.clear()
            if getattr(self, "sweep", None):
                self.sweep.cleared(c)
            c.static_grants.clear()
            self.apply_continuous(p, c, "InHand", [c])
        for c in p.all_stage_cards():
            self.apply_continuous(p, c, "GiveHand", hand)
        for c in p.memory.cards:
            if c.face_up:
                self.apply_continuous(p, c, "MemoryGiveHand", hand)

    def fire(self, label: str, p: PlayerState, targets=None, source=None, *, mode="active", other=None, exclude=None):
        if self.gs.game_over:
            return
        if label == "OnPlayedNormally" and (source is None or not source.on_stage
                or source.played_from_hand_turn != self.gs.turn_no):
            return
        pending = []
        sources = [source] if source is not None else list(p.all_stage_cards())
        clock_top = p.clock.top
        if source is None and clock_top is not None:
            sources.append(clock_top)
        for c in sources:
            if c is exclude:
                continue
            if c.id == "OSK/S107-035" and label == "OnThisTriggerCheck":
                continue  # This card's double trigger and stock loss are resolved as one attack action.
            effects = [b for b in c.card.blocks if not b.granted] + c.static_grants
            effects += [b for b, expiry in c.timed_grants if self.gs.turn_no <= expiry]
            pending.extend((c, b) for b in effects if b.label == "Auto" and b.alarm == (c is clock_top)
                           and (b.arg == label or AUTO_TIMING_ALIASES.get(b.arg) == label
                                or "|" in b.arg and label in b.arg.split("|")))
        # Same attack declaration: already triggered abilities (including grants)
        # precede Encore generated later by their costs. Keep the queue local.
        encore_queue = [] if label == "OnAttack" and len(pending) > 1 else None
        for c, b in pending:
            if c.id == "RZ/S46-E061" and label == "OnReverseOpponent" and not b.granted:
                if (c.played_from_hand_turn != self.gs.turn_no
                        or c.last_revive_trigger_turn == self.gs.turn_no):
                    continue
                c.last_revive_trigger_turn = self.gs.turn_no
            if label == "OnPlayedNormally" and any(x.strip().startswith("Bond ") for x in b.body):
                # Global memory grants are also expanded on excluded recipients.
                if any(name in c.card.name for line in b.body if line.startswith("NarrowTargets With ")
                       for name in re.findall(r"卡名不包含「([^」]+)」", line)):
                    continue
            usage_key = None
            if b.uses_per_turn:
                usage_key = c.effect_usage_key(b)
                turn = self.gs.turn_no
                last_turn, used = c.auto_uses.get(usage_key, (turn, 0))
                if last_turn != turn:
                    used = 0
                if used >= b.uses_per_turn:
                    continue
                c.auto_uses[usage_key] = (turn, used + 1)
            if self.ability_trace is not None:
                self.ability_trace.append(dict(player=p.idx,card=c.id,uid=c.uid,trigger=label,
                                               granted=b.granted,turn=self.gs.turn_no))
            yield from self.fx.run(b.body, c, p, targets=targets or [c],
                                   mode=mode, grants=b.grants, other=other, from_auto=True,
                                   usage_key=usage_key, encore_queue=encore_queue)
            if self.gs.game_over:
                return
        for card, slot in encore_queue or ():
            yield from self.offer_encore(card, slot)

    def stage_waiting_triggers(self, card: CardInst):
        owner = self.gs.players[card.owner]
        opponent = self.gs.players[1 - owner.idx]
        yield from self.marker_departure_triggers()
        self.recompute_static()
        yield from self.fire("OnSentFromStageToWaitingRoom", owner, source=card)
        if not self.gs.game_over:
            yield from self.fire("OnOtherSentFromStageToWaitingRoom", owner, targets=[card])
        if not self.gs.game_over:
            yield from self.fire("OnOpponentSentFromStageToWaitingRoom", opponent, targets=[card])

    def marker_departure_triggers(self):
        while self.gs.marker_departures and not self.gs.game_over:
            departures = self.gs.marker_departures[:]
            self.gs.marker_departures.clear()
            for marker, host, destination in departures:
                owner = self.gs.players[marker.owner]
                if destination is owner.wr:
                    yield from self.fire("OnSentFromAToB Marker WaitingRoom", owner, source=marker, other=host)
                    if self.gs.game_over:
                        return

    def stage_entry_triggers(self, p: PlayerState, card: CardInst):
        for source in list(p.memory.cards):
            if source.zone is p.memory and source.face_up:
                yield from self.fire("OnCardEntersLocation Stage", p, targets=[card], source=source)
                if self.gs.game_over:
                    return

    def waiting_room_climax_triggers(self, p: PlayerState, climax: CardInst):
        for c in list(p.wr.cards):
            if c.zone is not p.wr:
                continue
            c.static_grants.clear()
            self.apply_continuous(p, c, "GiveSelfInWaitingRoom", [c])
            if c.static_grants:
                yield from self.fire("OnClimaxPlay", p, source=c, other=climax)
                if self.gs.game_over:
                    return

    def log(self, msg: str):
        self.events.append(msg)
        if len(self.events) > 500:
            self.events.pop(0)

    def ask(self, req: dict):
        """Yield a decision request to the driver and receive the answer."""
        if self.gs.game_over:
            raise RuntimeError("decision requested after terminal state")
        return (yield req)

    def draw(self, p: PlayerState):
        if p.deck.size == 0:
            yield from self.refresh(p)
        if self.gs.game_over:
            return
        if p.deck.size == 0:
            self.end_game(1 - p.idx)
            return
        self.gs.move(p.deck.top, p.hand)
        if not p.deck.size:
            yield from self.refresh(p)

    def refresh(self, p: PlayerState):
        if p.wr.size == 0:
            if p.deck.size == 0 and not any(c.is_climax for c in self.gs.damage_zone.cards):
                self.end_game(1 - p.idx)
            return
        while p.wr.size:
            self.gs.move(p.wr.take_bottom(), p.deck)
        self.gs.shuffle(p.deck, self.rng)
        # penalty: top of new deck goes to clock (uncancellable damage)
        if p.deck.size:
            self.gs.move(p.deck.top, p.clock, face_up=True)
        # CyberWS MoveCard -> CheckForEmptyDeck: if penalty emptied the last card and WR is empty,
        # declare deck-out immediately unless damage_zone currently holds a climax (Rule 9.2.2.1).
        if not p.deck.size and not p.wr.size and not any(c.is_climax for c in self.gs.damage_zone.cards):
            self.end_game(1 - p.idx)
            return
        yield from self.level_check(p)

    def level_check(self, p: PlayerState):
        while p.clock.size >= 7:
            clock_group = p.clock.cards[:7]
            options = clock_group
            chosen = options[0]
            if p.level < MAX_LEVEL and len(options) > 1:
                req = {"t": "level", "p": p.idx + 1, "amt": 1, "opt": 0,
                       "meta": "", "cards": [c.id for c in options],
                       "uids": [c.uid for c in options]}
                ans = yield from self.ask(req)
                idx = ans[0] if ans else 0
                if 0 <= idx < len(options):
                    chosen = options[idx]
            self.gs.move(chosen, p.level_zone, face_up=True)
            p.level += 1
            for c in clock_group:
                if c is not chosen:
                    self.gs.move(c, p.wr)
            if p.level > MAX_LEVEL:
                self.end_game(1 - p.idx)
                return

            if self.engine_v2:
                for source in list(p.memory.cards):
                    if source.zone is p.memory and source.face_up:
                        yield from self.fire("OnLevelUp", p, source=source)
                        if self.gs.game_over:
                            return

    def end_game(self, winner: int):
        if not self.gs.game_over:
            self.gs.game_over = True
            self.gs.winner = winner
            self.terminal = dict(winner=winner, move=len(getattr(self.gs, "moves", ())),
                                 answers=len(getattr(self, "rows", ())),
                                 turn=self.gs.turn_no, phase=self.gs.phase,
                                 damage=self.gs.damage_zone.size, trigger=self.gs.trigger_zone.size)

    # ------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------
    def setup(self, first_player=0):
        gs = self.gs
        for _ in range(5):
            for p in gs.players:
                if p.deck.size:
                    gs.move(p.deck.top, p.hand)
        for seat in (first_player, 1 - first_player):
            p = gs.players[seat]
            hand_ids = [c.id for c in p.hand.cards]
            req = {"t": "mulligan", "p": p.idx + 1, "amt": 0, "opt": 1,
                   "meta": "", "cards": hand_ids,
                   "uids": [c.uid for c in p.hand.cards]}
            ans = yield from self.ask(req)
            chosen = [p.hand.cards[i] for i in ans]
            for c in chosen:
                gs.move(c, p.wr)
            for _ in chosen:
                yield from self.draw(p)

    # ------------------------------------------------------------------
    # turn
    # ------------------------------------------------------------------
    def play_game(self, first_player=0):
        self.gs.turn = first_player
        yield from self.setup(first_player)
        return (yield from self.play_remaining(first_player))

    def play_remaining(self, turn_idx):
        gs = self.gs
        while not gs.game_over:
            gs.turn = turn_idx
            gs.turn_no += 1
            if gs.turn_no > 200:
                gs.game_over = True
                break
            yield from self.play_turn(gs.players[turn_idx])
            turn_idx = 1 - turn_idx
            if gs.game_over:
                break
        return gs.winner

    def play_turn(self, p: PlayerState):
        for player in self.gs.players:
            player.played_names.clear()
        self.main_actions_this_turn = 0
        self.stage_moves_this_turn = 0
        self.last_main_move = None
        self.gs.phase = "Stand"
        self.stand_phase(p)
        yield from self.play_turn_from(p, "Draw")

    def play_turn_from(self, p: PlayerState, start_phase: str, *, resume=False):
        phases = (("Draw", self.draw_phase), ("Clock", self.clock_phase), ("Main", self.main_phase),
                  ("Climax", self.climax_phase), ("Attack", self.attack_phase))
        names = [name for name, _ in phases]
        for name, phase in phases[names.index(start_phase):]:
            if self.gs.game_over:
                return
            self.gs.phase = name
            if resume and name == start_phase and name in ("Main", "Climax", "Attack"):
                yield from phase(p, resume=True)
            else:
                yield from phase(p)
            if self.gs.game_over:
                return
        self.gs.phase = "Encore"
        yield from self.return_exchanges(p)
        if self.general_acts and not self.gs.game_over:
            yield from self.fire("StartEncoreStep", p)
            if not self.gs.game_over:
                yield from self.fire("StartMyEncoreStep", p)
        if not self.gs.game_over:
            yield from self.fire("StartMyEncorePhase", p)
        if self.gs.game_over:
            return
        yield from self.encore_phase(p)
        if self.gs.game_over:
            return
        yield from self.encore_phase(self.gs.players[1 - p.idx])
        if self.gs.game_over:
            return
        self.gs.phase = "End"
        yield from self.end_phase(p)

    def stand_phase(self, p: PlayerState):
        self.recompute_static()
        for c in p.all_stage_cards():
            if not c.dont_stand and not c.bonus("cannot_stand"):
                c.pos = Pos.STAND
        p.soul_mod_this_turn = 0

    def draw_phase(self, p: PlayerState):
        if self.engine_v2:
            for c in list(p.wr.cards):
                if c.zone is p.wr and any(b.arg == "StartDrawPhase" and
                        "休息室" in b.rules_text for b in c.card.blocks):
                    yield from self.fire("StartDrawPhase", p, source=c)
                    if self.gs.game_over:
                        return
        yield from self.draw(p)

    def clock_phase(self, p: PlayerState):
        if p.hand.size == 0:
            return
        if p.level >= MAX_LEVEL and (p.clock.size >= 6 or
                                     (p.clock.size == 5 and p.deck.size <= 2)):
            return  # clocking would kill
        self.hand_continuous(p)
        options = p.hand.cards
        req = {"t": "clock", "p": p.idx + 1, "amt": 1, "opt": 1,
               "meta": "", "cards": [c.id for c in options],
               "uids": [c.uid for c in options]}
        ans = yield from self.ask(req)
        if not ans:
            return
        card = options[ans[0]]
        self.gs.move(card, p.clock, face_up=True)
        yield from self.level_check(p)
        if self.gs.game_over:
            return
        yield from self.draw(p)
        if not self.gs.game_over:
            yield from self.draw(p)

    # ------------------------------------------------------------------
    # main phase (play characters / events)
    # ------------------------------------------------------------------
    def can_play(self, p: PlayerState, card: CardInst) -> bool:
        if card.level() > p.level or card.cost() > p.stock.size:
            return False
        if card.is_event and card.card.play_requirement and not self.fx.cond(
                card.card.play_requirement, Ctx(card, p), card):
            return False
        if (card.level() <= 0 and not card.is_climax) or card.bonus("ignore_color"):
            return True
        return any(c.card.color == card.card.color and c.card.color
                   for c in p.clock.cards + p.level_zone.cards)

    def hand_program(self, card):
        blocks = [b for b in card.card.blocks if not b.granted] + card.static_grants
        blocks += [b for b,end in card.timed_grants if end >= self.gs.turn_no]
        hand = [b for b in blocks if b.label=="HandAction"]
        if len(hand)!=1 or not card.is_character:
            return None
        b = hand[0]
        if (b.arg=="Discard 1 NameEquals "+card.card.name and not b.alarm and
                not b.grants and not b.uses_per_turn and not b.activation_requirement and
                [l.strip() for l in b.body]==["DrawCard"]):
            return b

    def hand_actions(self, p):
        if self.hand_action_encoding == 3:
            for i,c in enumerate(p.hand.cards):
                if self.hand_program(c):
                    yield dict(kind="hand_action", hand=i, uid=c.uid, ability=0)

    def execute_hand_action(self, p, ans):
        if ans not in self.hand_actions(p) or type(ans["uid"]) is not int:
            raise ValueError("stale hand action")
        c = p.hand.cards[ans["hand"]]
        block = self.hand_program(c)
        self.gs.move(c,p.wr,face_up=True)
        yield from self.fx.run(block.body,c,p)
        yield from self.fire("OnUseAct",p,other=c)

    def legal_main_actions(self, p: PlayerState):
        self.hand_continuous(p)
        acts = []
        for i, c in enumerate(p.hand.cards):
            if not self.can_play(p, c):
                continue
            if c.card.cat == "Character":
                for s in STAGE_ORDER:
                    acts.append({"kind": "play_char", "hand": i, "slot": s})
            elif c.card.cat == "Event":
                acts.append({"kind": "play_event", "hand": i})
        acts.extend(self.hand_actions(p))
        if self.main_acts:
            for slot in STAGE_ORDER:
                source = p.stage[slot].top
                for ability_id, _ in self.supported_main_acts(p, source):
                    acts.append({"kind": "use_act", "slot": slot, "uid": source.uid,
                                 "ability": ability_id})
        if self.stage_moves:
            for slot in STAGE_ORDER:
                source = p.stage[slot].top
                if source is not None and not source.bonus("cannot_move"):
                    acts.extend({"kind": "move", "slot": slot, "destination": destination}
                                for destination in STAGE_ORDER if destination != slot
                                and not (p.stage[destination].top and p.stage[destination].top.bonus("cannot_move")))
        acts.append({"kind": "pass"})
        return acts

    def main_act_blocks(self, card):
        return python_acts.bound_blocks(card) if self.general_acts else python_acts.legacy_blocks(card)

    def supported_main_acts(self, p: PlayerState, source: CardInst | None):
        """Return legal (encoding identity, current block) pairs for a source."""
        if source is None or source.owner != p.idx or not source.on_stage or source.bonus("cannot_use_own_act"):
            return []
        # CH-0.7 macros hoist Emilia's ACT. The source's grant requires an all-Spirit stage.
        if source.id == "RZ/S55-E065" and any("精霊" not in c.card.traits for c in p.all_stage_cards()):
            return []
        # The self-grant on this card counts both memory and allied markers.
        if source.id == "STS/W140-001" and p.memory.size + sum(c.marker_count for c in p.all_stage_cards()) > 1:
            return []
        candidates = list(self.main_act_blocks(source.card))
        if self.general_acts and not hasattr(self, "tape"):
            candidates.extend(python_acts.active_grants(source, self.gs.turn_no, candidates))
        if self.legacy_acts and (cost := SUPPORTED_MAIN_ACTS.get(source.id)) is not None:
            indices = {index for index, _ in candidates}
            blocks = {id(effect) for _, effect in candidates}
            candidates.extend((index, effect) for index, effect in enumerate(source.card.blocks)
                              if effect.label == "Act" and effect.arg == cost
                              and index not in indices and id(effect) not in blocks)
        out = []
        context = Ctx(source, p)
        for ability_id, effect in candidates:
            if (effect.activation_requirement
                    and not self.fx.cond(effect.activation_requirement, context, source)):
                continue
            if not self.fx.cost_plan(effect.arg, context).is_valid:
                continue
            if effect.uses_per_turn:
                index = next((i for i,b in enumerate(source.usage_effects) if b is effect), None)
                turn, used = source.auto_uses.get(index, (self.gs.turn_no, 0))
                if turn == self.gs.turn_no and used >= effect.uses_per_turn:
                    continue
            out.append((ability_id, effect))
        return out

    def supported_main_act(self, p: PlayerState, source: CardInst | None, ability_id=None):
        """Look up an offered ACT. Calls without an identity use the first legal ACT."""
        return next((effect for index, effect in self.supported_main_acts(p, source)
                     if ability_id is None or index == ability_id), None)

    def pay_cost(self, p: PlayerState, amount: int) -> bool:
        if self.gs.game_over or p.stock.size < amount:
            return False
        for _ in range(amount):
            self.gs.move(p.stock.top, p.wr)
        return True

    def play_event(self, p: PlayerState, card: CardInst):
        if not self.pay_cost(p, card.cost()):
            return False
        self.gs.move(card, self.gs.effect_zone, face_up=True)
        if self.ability_trace is not None:
            self.ability_trace.append(dict(player=p.idx,event=card.id,uid=card.uid,turn=self.gs.turn_no,
                                           paid=True,cost=card.card.cost))
        p.played_names.add(card.card.name)
        for block in card.card.blocks:
            if block.label in ("Effect", "Event") and not block.granted:
                yield from self.fx.run(block.body, card, p, targets=[card], grants=block.grants)
                if self.gs.game_over:
                    break
        if card.zone is self.gs.effect_zone:
            self.gs.move(card, p.wr, face_up=True)
        if not self.gs.game_over:
            self.recompute_static()
            yield from self.fire("OnUseEvent", p, targets=[card])
        if not self.gs.game_over:
            yield from self.fire("OnOpponentUseEvent", self.gs.players[1 - p.idx], targets=[card])
        return True

    def _act_card(self, c, i, slot=None, mode=None) -> dict:
        d = encode.card_json(c, i)
        if slot is not None:
            d["slot"] = slot
        if mode is not None:
            d["mode"] = mode
        return d

    def main_phase(self, p: PlayerState, *, resume=False):
        if not resume and self.engine_v2:
            yield from self.fire("StartMainPhase", p)
        if not resume:
            self.main_actions_this_turn = 0
            self.stage_moves_this_turn = 0
            self.last_main_move = None
        guard = 0
        while not self.gs.game_over:
            guard += 1
            if guard > 60:
                # An execution limit is a truncation, never a legal phase transition.
                self.gs.game_over = True
                self.gs.winner = None
                if self.rule_audit is not None:
                    self.rule_audit["safety limit: main actions"] += 1
                return
            # OnPlay and stage-entry effects may attach markers after placement.
            self.recompute_static()
            acts = self.legal_main_actions(p)
            cards = []
            for i, a in enumerate(acts):
                if a["kind"] == "play_char":
                    cards.append(self._act_card(p.hand.cards[a["hand"]], i, slot=a["slot"]))
                elif a["kind"] in ("play_event", "hand_action"):
                    cards.append(self._act_card(p.hand.cards[a["hand"]], i))
                elif a["kind"] in ("use_act", "move"):
                    cards.append(self._act_card(p.stage[a["slot"]].top, i, slot=a["slot"]))
                else:
                    cards.append({"i": i, "id": "", "lv": 0, "co": 0, "pw": 0,
                                  "so": 0, "col": 4, "cat": "H", "tr": "",
                                  "st": False, "pos": 0, "rest": False,
                                  "fa": False, "slot": "pass"})
            req = {"t": "main_action", "p": p.idx + 1, "acts": acts, "cards": cards}
            ans = yield from self.ask(req)
            if ans is None or ans.get("kind") == "pass":
                return
            if ans not in acts:
                return
            if ans["kind"] == "hand_action":
                yield from self.execute_hand_action(p, ans)
                self.main_actions_this_turn += 1
                self.last_main_move = None
            elif ans["kind"] == "play_char":
                c = p.hand.cards[ans["hand"]]
                if not self.pay_cost(p, c.cost()):
                    continue
                self.main_actions_this_turn += 1
                self.last_main_move = None
                slot = p.stage[ans["slot"]]
                incumbent = slot.top
                if incumbent is not None:
                    self.gs.move(incumbent, p.wr, face_up=True)
                self.gs.move(c, slot)
                p.played_names.add(c.card.name)
                c.pos = Pos.STAND
                self.recompute_static()
                if incumbent is not None:
                    yield from self.stage_waiting_triggers(incumbent)
                    if self.gs.game_over:
                        return
                if self.engine_v2:
                    yield from self.fire("OnOtherPlacedOnStageFromHand", p, targets=[c], other=c, exclude=c)
                    if self.gs.game_over:
                        return
                # Player.MoveCard queues OnCardEntersLocation before
                # PlaceOnStage checks OnPlay. Follow the unprioritized order.
                yield from self.stage_entry_triggers(p, c)
                if not self.gs.game_over and c.on_stage:
                    generation = c.grant_generation
                    yield from self.fire("OnPlay", p, targets=[c], source=c)
                    if self.general_acts and generation == c.grant_generation:
                        yield from self.fire("OnPlayedNormally", p, targets=[c], source=c)
            elif ans["kind"] == "play_event":
                c = p.hand.cards[ans["hand"]]
                played = yield from self.play_event(p, c)
                if played:
                    self.main_actions_this_turn += 1
                    self.last_main_move = None
                if self.gs.game_over:
                    return
            elif ans["kind"] == "move":
                source = p.stage[ans["slot"]]
                destination = p.stage[ans["destination"]]
                mover = source.top
                occupant = destination.top
                moved_uids = frozenset(card.uid for card in (mover, occupant) if card is not None)
                self.gs.move(mover, destination)
                if occupant is not None:
                    self.gs.move(occupant, source)
                self.main_actions_this_turn += 1
                self.stage_moves_this_turn += 1
                self.last_main_move = (self.gs.turn_no, p.idx, ans["slot"], ans["destination"], moved_uids)
                self.recompute_static()
            elif ans["kind"] == "use_act":
                source = p.stage[ans["slot"]].top
                ability_id = ans["ability"]
                if (source is None or type(ans["uid"]) is not int or source.uid != ans["uid"]
                        or type(ability_id) is not int):
                    return
                effect = self.supported_main_act(p, source, ability_id)
                if effect is None:
                    return
                generation = source.grant_generation
                payment = Ctx(source, p)
                paid = yield from self.fx._pay_effect_cost(effect.arg, payment, optional=False, defer=True)
                if self.gs.game_over:
                    return
                if not paid:
                    continue
                self.main_actions_this_turn += 1
                self.last_main_move = None
                usage_key = None
                if effect.uses_per_turn and source.on_stage and generation == source.grant_generation:
                    usage_key = source.effect_usage_key(effect)
                    turn, used = source.auto_uses.get(usage_key, (self.gs.turn_no, 0))
                    source.auto_uses[usage_key] = (self.gs.turn_no, used + 1 if turn == self.gs.turn_no else 1)
                key = (p.idx, source.id)
                self.main_act_uses[key] += 1
                hand_before = p.hand.size
                self.recompute_static()
                body = effect.body
                if source.id not in python_acts.FINGERPRINTS:
                    body = python_acts.resolution(effect)
                # The frozen SearchWaitingRoom opcode requests an optional pick.
                # A standalone ACT may explicitly require one pick in its printed text.
                if source.id in python_acts.FINGERPRINTS and len(body) == 1 and re.search(
                    r"从自己的休息室选择\s*1\s*张[^。]*返回手牌", effect.rules_text
                ):
                    command, _, selector = body[0].strip().partition(" ")
                    if command == "SearchWaitingRoom" and selector and not selector[0].isdigit():
                        if "角色卡" in effect.rules_text:
                            selector = f"{selector} &&& IsCharacter"
                        body = [f"SearchWaitingRoom WaitingRoom 1 1 {selector}"]
                yield from self.fx.run(body, source, p, grants=effect.grants, usage_key=usage_key,
                                       payment=payment)
                if self.ability_trace is not None:
                    self.ability_trace.append(dict(player=p.idx, uid=source.uid, card=source.id,
                        ability=ability_id, digest=python_acts.fingerprint(source.card,effect),
                        cost=effect.arg, turn=self.gs.turn_no, paid=True, resolved=not self.gs.game_over))
                self.main_act_cards_added[key] += p.hand.size - hand_before
                if self.general_acts and not self.gs.game_over:
                    yield from self.fire("OnUseAct", p, other=source)
                if self.gs.game_over:
                    return
                self.recompute_static()

    def climax_phase(self, p: PlayerState, *, resume=False):
        self.recompute_static()
        if not resume:
            yield from self.fire("StartClimaxPhase", p)
        while True:
            self.hand_continuous(p)
            options = [c for c in p.hand.cards if c.is_climax and self.can_play(p, c)]
            if not options:
                return
            req = {"t": "climax_play", "p": p.idx + 1, "amt": 1, "opt": 1,
                   "meta": "", "cards": [c.id for c in options],
                   "uids": [c.uid for c in options]}
            ans = yield from self.ask(req)
            if not ans:
                return
            c = options[ans[0]]
            if not self.pay_cost(p, c.cost()):
                return
            self.gs.move(c, p.climax)
            p.played_names.add(c.card.name)
            self.recompute_static()
            yield from self.fire("OnPlay", p, targets=[c], source=c)
            if not self.gs.game_over:
                yield from self.fire("OnClimaxPlay", p, targets=[c])
            if not self.gs.game_over:
                yield from self.fire("OnSpecificClimaxPlay " + c.card.name, p, targets=[c])
            if not self.gs.game_over:
                yield from self.waiting_room_climax_triggers(p, c)
            return

    # ------------------------------------------------------------------
    # attack phase
    # ------------------------------------------------------------------
    def attackers(self, p: PlayerState):
        out = []
        for s in ["left", "mid", "right"]:
            z = p.stage[s]
            if len(z) and z.top.pos == Pos.STAND and not z.top.bonus("cannot_attack"):
                out.append((s, z.top))
        return out

    @staticmethod
    def attack_modes(facing: CardInst | None):
        return ["direct"] if facing is None else ["frontal", "side"]

    def attack_phase(self, p: PlayerState, *, resume=False):
        opponent = self.gs.players[1 - p.idx]
        if not resume:
            yield from self.fire("StartAttackPhase", p)
            if self.gs.game_over:
                return
            yield from self.fire("StartOpponentAttackPhase", opponent)
            if self.gs.game_over:
                return
        first_turn = self.gs.turn_no == 1
        guard = 0
        while True:
            guard += 1
            if guard > 40:
                if self.rule_audit is not None:
                    self.rule_audit["safety limit: attacks"] += 1
                return
            # The previous attack may have removed a continuous-effect source.
            self.recompute_static()
            att = self.attackers(p)
            if not att:
                return
            req = {"t": "attack_choice", "p": p.idx + 1,
                   "slots": [s for s, _ in att],
                   "ids": [c.id for _, c in att],
                   "uids": [c.uid for _, c in att]}
            ans = yield from self.ask(req)
            if not ans:
                return
            slot, card = att[ans[0]]
            yield from self.perform_attack(p, slot, card)
            if self.gs.game_over or first_turn:
                return

    def perform_attack(self, p: PlayerState, slot: str, card: CardInst):
        try:
            yield from self._resolve_attack(p, slot, card)
        finally:
            self.attacking = None
            self.battle_defender = None

    def _resolve_attack(self, p, slot, card):
        gs = self.gs
        if gs.game_over:
            return
        o = gs.players[1 - p.idx]
        facing = o.facing(slot)
        self.soul_mod = {}
        modes = self.attack_modes(facing)
        if card.bonus("cannot_side_attack"):
            modes = [m for m in modes if m != "side"] or ["frontal"]
        rear = {}
        if card.bonus("attack_backstage"):
            for dst in ("leftback", "rightback"):
                defender = o.stage[dst].top
                if defender and not defender.bonus("cannot_be_chosen"):
                    rear["frontal@" + dst] = defender
        modes.extend(rear)
        if len(modes) == 1:
            mode = modes[0]
        else:
            req = {"t": "attack_mode", "p": p.idx + 1,
                   "attacker": card.id, "facing": facing.id if facing else None, "modes": modes, "slot": slot,
                   "cards": [self._act_card(card, i, mode=m) for i, m in enumerate(modes)]}
            if rear:
                actor_generation = card.grant_generation
                generations = {k:v.grant_generation for k,v in rear.items()}
                req.update(attack_schema=2, attacker_uid=card.uid, mask=[True]*len(modes),
                           defenders={k: dict(slot=v.zone.name, card=v.id, uid=v.uid)
                                      for k,v in rear.items()})
            ans = yield from self.ask(req)
            if isinstance(ans, str) and ans in modes:
                mode = ans
            elif (isinstance(ans, (list,tuple)) and len(ans)==1 and type(ans[0]) is int
                  and 0 <= ans[0] < len(modes)):
                mode = modes[ans[0]]
            elif not ans and not rear:
                mode = "frontal"
            else:
                raise ValueError("invalid attack mode")
            if mode in rear:
                facing = rear[mode]
                if (o.stage[mode.partition("@")[2]].top is not facing
                        or generations[mode] != facing.grant_generation
                        or actor_generation != card.grant_generation or p.stage[slot].top is not card
                        or not card.bonus("attack_backstage") or facing.bonus("cannot_be_chosen")):
                    raise ValueError("stale rear defender")
                mode = "frontal"
        if (mode in ("frontal", "direct") and slot != "mid"
                and o.stage["mid"].top is not None
                and o.stage["mid"].top.pos != Pos.REVERSE
                and o.stage["mid"].top.bonus("great_performance")):
            facing = o.stage["mid"].top
            mode = "frontal"
        self.log(f"attack {card.id} {mode} face={facing.id if facing else '-'}")
        attack_zone = card.zone
        generation = card.grant_generation
        rear_target = facing is not None and facing in rear.values()
        defender_generation = facing.grant_generation if rear_target else None

        def same_attacker():
            return card.zone is attack_zone and generation == card.grant_generation

        def present():
            return (not rear_target or (facing is not None and facing.zone is defending_zone
                    and facing.grant_generation == defender_generation))

        defending_zone = facing.zone if mode == "frontal" and facing is not None else None
        soul_modifier = (
            1 if mode == "direct"
            else (0 if (mode == "side" and card.bonus("free_side_attack"))
                  else (-max(0, facing.level()) if mode == "side" else 0))
        )
        card.pos = Pos.REST
        if self.attack_observer is not None:
            self.attack_observer(card.uid, slot, mode, card.pos)
        if soul_modifier:
            card.timed_bonuses.append(("soul", soul_modifier, gs.turn_no))
        self.attacking = card
        self.battle_defender = facing if mode == "frontal" else None
        stock_after_double = card.id == "OSK/S107-035"
        self.attack_trigger_checks = 2 if stock_after_double else 1
        self.recompute_static()
        yield from self.fire("OnAttack", p, targets=[card], source=card)
        if self.engine_v2 and mode == "direct" and not gs.game_over and same_attacker():
            yield from self.fire("OnDirectAttack", p, source=card)
        if not gs.game_over and same_attacker():
            yield from self.fire("OnOtherCharacterAttacks", p, targets=[card], exclude=card)
        if not gs.game_over and present() and mode == "frontal" and facing is not None and facing.on_stage:
            if self.general_acts:
                yield from self.fire("OnFrontalAttacked", o, source=facing, other=card)
            if not gs.game_over and present():
                yield from self.fire("OnOtherFrontalAttacked", o, targets=[facing], exclude=facing)
        if gs.game_over or not same_attacker():
            self.attacking = None
            return
        if defending_zone is not None:
            facing = (facing if present() else None) if rear_target else defending_zone.top
            self.battle_defender = facing
        self.recompute_static()
        # trigger check
        triggered_cards = []
        for _ in range(self.attack_trigger_checks):
            extra = yield from self.trigger_check(p, card, o, pending=triggered_cards)
            # WhenTriggered applies ChangeSoul to the instance through turn end.
            # It remains observable in later costs even after this attack ends.
            if extra and same_attacker():
                card.timed_bonuses.append(("soul", extra, gs.turn_no))
            if gs.game_over:
                break
        if not gs.game_over and stock_after_double and len(triggered_cards) == 2 and p.stock.size:
            gs.move(p.stock.top, p.wr, face_up=True)
        for triggered in triggered_cards:
            if gs.game_over:
                break
            yield from self.trigger_autos(p, o, card, triggered)
        if gs.game_over or not same_attacker():
            self.attacking = None
            return
        if mode == "frontal":
            if not present():
                self.battle_defender = facing = None
            yield from self.counter_step(o, card, facing)
            if gs.game_over or not same_attacker():
                self.attacking = None
                return
        dmg = card.soul()
        if dmg > 0 and card.on_stage:
            yield from self.take_damage(o, dmg, card)
        if self.gs.game_over:
            self.attacking = None
            return
        # battle step (frontal only)
        if mode == "frontal" and present() and facing is not None and facing in o.all_stage_cards() and card in p.all_stage_cards():
            atk_power = card.power()
            def_power = facing.power()
            reverse_attacker = atk_power <= def_power and card.pos != Pos.REVERSE
            reverse_defender = atk_power >= def_power and facing.pos != Pos.REVERSE
            if reverse_attacker:
                card.pos = Pos.REVERSE
            if reverse_defender:
                facing.pos = Pos.REVERSE
            if reverse_attacker:
                yield from self.fire("OnReversed", p, targets=[card], source=card, other=facing)
                if self.general_acts and not self.gs.game_over:
                    yield from self.fire("OnReversedInBattle", p, source=card, other=facing)
            # Both reversals are established before normal effects. GameManager
            # gives the turn player's simultaneous ordinary triggers priority.
            if reverse_defender and not gs.game_over:
                yield from self.fire("OnReverseOpponent", p, targets=[facing], source=card)
                if not gs.game_over:
                    yield from self.fire("OnOtherOpponentReversed", p, targets=[card], exclude=card)
            if reverse_attacker and not gs.game_over:
                yield from self.fire("OnReverseOpponent", o, targets=[card], source=facing)
                if not gs.game_over:
                    yield from self.fire("OnOtherOpponentReversed", o, targets=[facing], exclude=facing)
            if reverse_defender and not gs.game_over:
                yield from self.fire("OnReversed", o, targets=[facing], source=facing, other=card)
                if self.general_acts and not self.gs.game_over:
                    yield from self.fire("OnReversedInBattle", o, source=facing, other=card)
            self.recompute_static()
        if same_attacker() and not gs.game_over:
            yield from self.fire("OnEndOfAttack", p, source=card)
        self.attacking = None
        self.battle_defender = None

    def counter_step(self, defender: PlayerState, attacker: CardInst, facing: CardInst | None):
        self.hand_continuous(defender)
        # CH-0.7 GetActionList checks backup bans and cost even when the
        # defending character has left. Only the power target disappears.
        if facing is not None and not facing.on_stage:
            facing = None
        allow_backup = not attacker.bonus("no_backup")
        allow_events = not attacker.bonus("no_events")
        options = [c for c in defender.hand.cards
                   if (allow_backup and c.card.backup_power and c.level() <= defender.level
                       and c.cost() <= defender.stock.size)
                   or (allow_events and c.is_event and c.card.event_counter and self.can_play(defender, c))]
        if not options:
            return
        reply = yield from self.ask({
            "t": "counter", "p": defender.idx + 1, "amt": 1, "opt": 1,
            "cards": [c.id for c in options], "uids": [c.uid for c in options],
            "power_needed": attacker.power() - facing.power() if allow_backup and facing else 0,
        })
        if not reply or not 0 <= reply[0] < len(options):
            return
        choice = options[reply[0]]
        self.gs.battle_opponent = facing
        try:
            if choice.is_event:
                yield from self.play_event(defender, choice)
            else:
                self.pay_cost(defender, choice.cost())
                self.gs.move(choice, defender.wr, face_up=True)
                if facing is not None:
                    facing.counter_power += choice.card.backup_power
                yield from self.fire("OnUseThisCardsBackup", defender, targets=[facing] if facing else [],
                                     source=choice, mode="counter")
        finally:
            self.gs.battle_opponent = None
        self.recompute_static()

    def trigger_check(self, p: PlayerState, card: CardInst | None, o: PlayerState, *, pending=None) -> int:
        gs = self.gs
        trig_soul = 0
        if p.deck.size == 0:
            yield from self.refresh(p)
        if gs.game_over or p.deck.size == 0:
            return 0
        tc = p.deck.top
        gs.move(tc, gs.trigger_zone)
        if not p.deck.size:
            yield from self.refresh(p)
            if gs.game_over:
                # Player_Attacks finishes a plain trigger before the loss check.
                # Do not stock on deck-out or assume an unresolved special icon.
                if (p.level > MAX_LEVEL and tc.zone is gs.trigger_zone
                        and all(i in ("Soul", "DoubleSoul", "None") for i in self.trigger_icons(tc))):
                    gs.move(tc, p.stock)
                return 0
        self.recompute_static()
        for source in p.all_stage_cards():
            for b in source.static_grants:
                if b.label == "Cont" and b.arg == "GiveAllYourCards" and any(
                        line.strip().startswith("GainTriggerIcon ") for line in b.body):
                    list(self.fx.run(b.body, source, p, targets=[tc], mode="static", grants=b.grants))
        for icon in self.trigger_icons(tc):
            trig_soul += yield from self.resolve_trigger_icon(p, tc, icon)
            if gs.game_over:
                return trig_soul
        if tc.zone is gs.trigger_zone:
            gs.move(tc, p.stock)
        if pending is None:
            yield from self.trigger_autos(p, o, card, tc)
        else:
            pending.append(tc)
        return trig_soul

    def resolve_trigger_icon(self, p: PlayerState, tc: CardInst, icon: str) -> int:
        """Resolve one icon before the revealed card is sent to stock by the trigger step."""
        gs = self.gs
        base_icon = icon.removeprefix("Lone")
        if icon == "Soul":
            return 1
        if icon == "DoubleSoul":
            return 2
        if icon == "Bar":
            gs.move(tc, p.hand)
            if p.deck.size and (yield from self.ask({
                    "t": "yesno", "p": p.idx + 1, "opt": 1,
                    "meta": "Bar: place the top card into stock?"})):
                gs.move(p.deck.top, p.stock)
                if not p.deck.size:
                    yield from self.refresh(p)
        elif icon == "Choice":
            for target in p.wr.cards:
                target.static_bonus.pop("choice_target", None)
            for source in p.all_stage_cards():
                self.apply_continuous(p, source, "GiveWaitingRoom", p.wr.cards)
            selected = yield from self.fx.run(
                ["SearchLocationForTargets WaitingRoom 0 1 ChoiceTarget"], tc, p)
            if selected.targets:
                # Choice reveals its target in the temporary area before asking
                # for a destination (CardLibrary.choiceEffect, RevealTargets).
                gs.move(selected.targets[0], gs.effect_zone, face_up=True)
                to_stock = yield from self.ask({"t": "yesno", "p": p.idx + 1, "opt": 1,
                                                 "meta": "Choice: stock this card instead of taking it to hand?"})
                gs.move(selected.targets[0], p.stock if to_stock else p.hand)
        elif base_icon in TRIGGER_EFFECTS:
            yield from self.fx.run(TRIGGER_EFFECTS[base_icon], tc, p)
            return int(icon in ("Gate", "Standby", "Wind"))
        elif icon in ("Draw", "Book"):
            draw = yield from self.ask({"t": "yesno", "p": p.idx + 1, "opt": 1,
                                        "meta": "Book: draw a card?"})
            if draw:
                yield from self.draw(p)
        elif icon == "Stock":
            if p.deck.size == 0:
                yield from self.refresh(p)
            if not gs.game_over and p.deck.size:
                gs.move(p.deck.top, p.stock)
        elif icon not in ("None", ""):
            self.log(f"trigger {icon} unsupported")
            if self.rule_audit is not None:
                self.rule_audit[f"{tc.id} trigger: {icon}"] += 1
        return 0

    def trigger_autos(self, p: PlayerState, opponent: PlayerState, attacker: CardInst | None, revealed: CardInst):
        if revealed.is_climax:
            yield from self.fire("OnTriggerCheck_Climax", p, targets=[revealed])
            if not self.gs.game_over:
                yield from self.fire("OnTriggerCheckClimax", p, targets=[revealed])
        if not self.gs.game_over:
            yield from self.fire("OnTriggerCheck", p, targets=[revealed])
        if not self.gs.game_over:
            yield from self.fire("OnOpponentTriggerCheck", opponent, targets=[revealed])
        if attacker is not None and attacker.on_stage and not self.gs.game_over:
            yield from self.fire("OnThisTriggerCheck", p, targets=[revealed], source=attacker)

    @staticmethod
    def trigger_icons(card: CardInst):
        t = (card.card.trigger or "").strip()
        return [x.strip() for x in t.split(",") if x.strip()] + card.extra_triggers

    def take_damage(self, p: PlayerState, damage: int, dealer: CardInst | None, *, from_auto=False):
        gs = self.gs
        # A refresh loss inside this loop must still settle the current packet.
        if gs.game_over or damage <= 0:
            return
        if from_auto and dealer is not None and dealer.owner != p.idx and dealer.is_character:
            self.recompute_static()
            if any(card.bonus("no_auto_damage") for card in p.all_stage_cards()):
                return
        for _ in range(damage):
            if p.deck.size == 0:
                yield from self.refresh(p)
                if gs.game_over:
                    return
            if p.deck.size == 0:
                return
            c = p.deck.top
            gs.move(c, gs.damage_zone)
            # With no other cards to refresh, a revealed climax can still cancel.
            if not p.deck.size and (p.wr.size or not c.is_climax):
                yield from self.refresh(p)
                # TakeDamage completes the current damage packet after a
                # refresh penalty levels to four. Deck-out still stops it.
                if gs.game_over and (p.level <= MAX_LEVEL or not p.deck.size):
                    return
            if c.is_climax:
                # cancel: all damage zone cards go to waiting room
                while gs.damage_zone.size:
                    gs.move(gs.damage_zone.bottom, p.wr)
                self.log(f"damage canceled p{p.idx+1}")
                if self.engine_v2 and dealer is not None and dealer.on_stage and not gs.game_over:
                    yield from self.fire("OnDamageCancel", gs.players[dealer.owner], source=dealer)
                return
        while gs.damage_zone.size:
            gs.move(gs.damage_zone.bottom, p.clock, face_up=True)
        if not gs.game_over:
            yield from self.level_check(p)

    # ------------------------------------------------------------------
    def offer_encore(self, card, slot):
        owner = self.gs.players[card.owner]
        if self.gs.game_over or card.zone is not owner.wr or card.previous_stage_slot != slot.name:
            return
        if self.general_acts and getattr(card, "departure_encore", False):
            card.departure_encore = False
            ctx = Ctx(card, owner)
            if (yield from self.fx._pay_effect_cost("Discard 1 IsCharacter", ctx, optional=True)):
                ctx.targets = [card]
                yield from self.fx._revive(ctx)
                return
        if owner.stock.size < 3:
            return
        accepted = yield from self.ask({
            "t": "encore", "p": owner.idx + 1, "opt": 1, "amt": 1,
            "cards": [card.id], "uids": [card.uid], "meta": "Pay three stock to encore",
        })
        if (not accepted or card.zone is not owner.wr or owner.stock.size < 3
                or card.previous_stage_slot != slot.name):
            return
        self.pay_cost(owner, 3)
        ctx = Ctx(card, owner)
        ctx.targets = [card]
        yield from self.fx._revive(ctx)

    def encore_phase(self, p: PlayerState):
        for s in STAGE_ORDER:
            z = p.stage[s]
            if len(z) and z.top.pos == Pos.REVERSE:
                card = z.top
                self.gs.move(card, p.wr, face_up=True)
                yield from self.stage_waiting_triggers(card)
                if self.gs.game_over:
                    return
                yield from self.offer_encore(card, z)
                if self.gs.game_over:
                    return

    def return_exchanges(self,p):
        for target in list(p.all_stage_cards()):
            if self.gs.game_over:
                return
            pending = target.return_exchange
            if not pending:
                continue
            target.return_exchange = None
            source, generation, turn = pending
            if (target.on_stage and source.zone is p.memory and source.grant_generation == generation
                    and turn == self.gs.turn_no):
                slot = target.zone.name
                self.gs.move(target,p.memory,face_up=True)
                yield from self.fx._put_on_stage(source,p,slot,rested=False)
                if not self.gs.game_over:
                    yield from self.fire("OnCustomEvent exch",p)

    def end_phase(self, p: PlayerState):
        self.recompute_static()
        limit = 7 + sum(c.bonus("max_hand") for c in p.all_stage_cards())
        while p.hand.size > limit:
            req = {"t": "end_discard", "p": p.idx + 1, "amt": p.hand.size - limit,
                   "opt": 0, "meta": "", "cards": [c.id for c in p.hand.cards],
                   "uids": [c.uid for c in p.hand.cards]}
            ans = yield from self.ask(req)
            if not ans:
                break
            # Resolve the whole selection against the original hand. V6 returns
            # ordered instances, not indices into a progressively shrinking list.
            if (len(ans) > req["amt"] or len(set(ans)) != len(ans)
                    or any(type(i) is not int or not 0 <= i < p.hand.size for i in ans)):
                raise ValueError("invalid end discard selection")
            for card in [p.hand.cards[i] for i in ans]:
                self.gs.move(card, p.wr)
        # climax to waiting room
        if p.climax.size:
            while p.climax.size:
                self.gs.move(p.climax.top, p.wr)
        yield from self.fire("EndOfMyTurn", p)
        if self.gs.game_over:
            return
        # Stand restrictions are tracked on the current turn player's cards.
        for c in p.all_stage_cards():
            c.dont_stand = False
        for player in self.gs.players:
            for c in player.all_stage_cards():
                c.counter_power = 0
                c.timed_bonuses[:] = [bonus for bonus in c.timed_bonuses if bonus[2] > self.gs.turn_no]
                if any(block.label == "Cont" and expiry <= self.gs.turn_no for block, expiry in c.timed_grants):
                    self._static_stamp = None
                c.timed_grants[:] = [grant for grant in c.timed_grants if grant[1] > self.gs.turn_no]
        self.recompute_static()
