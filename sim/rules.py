"""Rules engine (mechanics only, effects TODO).

Ported from the CyberWS C# source (Player.cs / Player_Actions.cs /
Player_Phases.cs / Player_Attacks.cs / GameManager.cs).
"""
from __future__ import annotations

import random

from state import (ZONE_NAMES, STAGE_ORDER, CardInst, GameState, Pos,
                   PlayerState, Zone)
from effects import EffectRuntime
import encode

MAX_LEVEL = 3


class Engine:
    def __init__(self, gs: GameState, decider, seed: int = 0):
        self.gs = gs
        self.decider = decider
        self.rng = random.Random(seed)
        self.soul_mod = {}          # uid -> extra soul this attack
        self.events = []            # debug log
        self.fx = EffectRuntime(self)
        self.attacking = None

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def recompute_static(self):
        for p in self.gs.players:
            for c in p.all_stage_cards():
                c.static_bonus.clear()
        for p in self.gs.players:
            for c in list(p.all_stage_cards()):
                for b in c.card.blocks:
                    if b.label != "Cont":
                        continue
                    targets = ([c] if b.arg == "GiveSelf"
                               else list(p.all_stage_cards()))
                    gen = self.fx.run(b.body, c, p, targets=targets, mode="static")
                    try:
                        while True:
                            next(gen)
                    except StopIteration:
                        pass

    def fire(self, label: str, p: PlayerState, targets=None):
        for c in list(p.all_stage_cards()):
            for b in c.card.blocks:
                if b.label == "Auto" and b.arg == label:
                    yield from self.fx.run(b.body, c, p, targets=targets or [c],
                                           mode="active")

    def log(self, msg: str):
        self.events.append(msg)
        if len(self.events) > 500:
            self.events.pop(0)

    def ask(self, req: dict):
        """Yield a decision request to the driver and receive the answer."""
        return (yield req)

    def draw(self, p: PlayerState):
        if p.deck.size == 0:
            self.refresh(p)
        if p.deck.size == 0:
            self.end_game(1 - p.idx)
            return
        self.gs.move(p.deck.top, p.hand)

    def refresh(self, p: PlayerState):
        if p.wr.size == 0:
            if p.deck.size == 0:
                self.end_game(1 - p.idx)
            return
        while p.wr.size:
            self.gs.move(p.wr.take_bottom(), p.deck)
        p.deck.shuffle(self.rng)
        # penalty: top of new deck goes to clock (uncancellable damage)
        if p.deck.size:
            self.gs.move(p.deck.top, p.clock, face_up=True)
        self.level_check(p)

    def level_check(self, p: PlayerState):
        while p.clock.size >= 7:
            if p.level >= MAX_LEVEL:
                # comprehensive rules: bottom card of clock goes to level
                self.gs.move(p.clock.bottom, p.level_zone, face_up=True)
            else:
                options = p.clock.cards[:7]
                req = {"t": "level", "p": p.idx + 1, "amt": 1, "opt": 0,
                       "meta": "", "cards": [c.id for c in options],
                       "uids": [c.uid for c in options]}
                ans = yield from self.ask(req)
                idx = ans[0] if ans else 0
                self.gs.move(options[idx], p.level_zone, face_up=True)
            p.level += 1
            # move down to 6 cards in clock
            while p.clock.size > 6:
                self.gs.move(p.clock.bottom, p.wr)
            if p.level > MAX_LEVEL:
                self.end_game(1 - p.idx)
                return
        # clock == 6 is fine

    def end_game(self, winner: int):
        if not self.gs.game_over:
            self.gs.game_over = True
            self.gs.winner = winner

    # ------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------
    def setup(self):
        gs = self.gs
        for _ in range(5):
            for p in gs.players:
                if p.deck.size:
                    gs.move(p.deck.top, p.hand)
        for p in gs.players:
            hand_ids = [c.id for c in p.hand.cards]
            req = {"t": "mulligan", "p": p.idx + 1, "amt": 0, "opt": 1,
                   "meta": "", "cards": hand_ids,
                   "uids": [c.uid for c in p.hand.cards]}
            ans = yield from self.ask(req)
            chosen = [p.hand.cards[i] for i in ans]
            for c in chosen:
                gs.move(c, p.wr)
            for _ in chosen:
                self.draw(p)

    # ------------------------------------------------------------------
    # turn
    # ------------------------------------------------------------------
    def play_game(self):
        yield from self.setup()
        turn_idx = 0
        gs = self.gs
        while not gs.game_over:
            gs.turn = turn_idx
            gs.turn_no += 1
            if gs.turn_no > 200:
                self.end_game(0)
                break
            yield from self.play_turn(gs.players[turn_idx])
            turn_idx = 1 - turn_idx
            if gs.game_over:
                break
        return gs.winner

    def play_turn(self, p: PlayerState):
        self.stand_phase(p)
        self.draw_phase(p)
        yield from self.clock_phase(p)
        yield from self.main_phase(p)
        yield from self.climax_phase(p)
        yield from self.attack_phase(p)
        self.encore_phase(p)
        yield from self.end_phase(p)

    def stand_phase(self, p: PlayerState):
        for c in p.all_stage_cards():
            if not c.dont_stand:
                c.pos = Pos.STAND
        p.soul_mod_this_turn = 0

    def draw_phase(self, p: PlayerState):
        self.draw(p)

    def clock_phase(self, p: PlayerState):
        if p.hand.size == 0:
            return
        if p.level >= MAX_LEVEL and (p.clock.size >= 6 or
                                     (p.clock.size == 5 and p.deck.size <= 2)):
            return  # clocking would kill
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
        self.draw(p)
        if not self.gs.game_over:
            self.draw(p)

    # ------------------------------------------------------------------
    # main phase (play characters / events)
    # ------------------------------------------------------------------
    def legal_main_actions(self, p: PlayerState):
        acts = []
        empty = [s for s in ["left", "mid", "right"] if p.stage[s].size == 0]
        for i, c in enumerate(p.hand.cards):
            if c.card.cost > p.stock.size:
                # Cannot pay: offering it would create a no-op choice and,
                # with a deterministic policy, an infinite main phase.
                continue
            if c.card.cat == "Character":
                for s in empty:
                    acts.append({"kind": "play_char", "hand": i, "slot": s})
            elif c.card.cat == "Event":
                acts.append({"kind": "play_event", "hand": i})
        acts.append({"kind": "pass"})
        return acts

    def pay_cost(self, p: PlayerState, amount: int) -> bool:
        if p.stock.size < amount:
            return False
        for _ in range(amount):
            self.gs.move(p.stock.top, p.wr)
        return True

    def _act_card(self, c, i, slot=None, mode=None) -> dict:
        d = encode.card_json(c, i)
        if slot is not None:
            d["slot"] = slot
        if mode is not None:
            d["mode"] = mode
        return d

    def main_phase(self, p: PlayerState):
        guard = 0
        while True:
            guard += 1
            if guard > 60:
                # Safety net: never let a deterministic policy stall the turn.
                return
            acts = self.legal_main_actions(p)
            cards = []
            for i, a in enumerate(acts):
                if a["kind"] == "play_char":
                    cards.append(self._act_card(p.hand.cards[a["hand"]], i, slot=a["slot"]))
                elif a["kind"] == "play_event":
                    cards.append(self._act_card(p.hand.cards[a["hand"]], i))
                else:
                    cards.append({"i": i, "id": "", "lv": 0, "co": 0, "pw": 0,
                                  "so": 0, "col": 4, "cat": "H", "tr": "",
                                  "st": False, "pos": 0, "rest": False,
                                  "fa": False, "slot": "pass"})
            req = {"t": "main_action", "p": p.idx + 1, "acts": acts, "cards": cards}
            ans = yield from self.ask(req)
            if ans is None or ans.get("kind") == "pass":
                return
            if ans["kind"] == "play_char":
                c = p.hand.cards[ans["hand"]]
                if not self.pay_cost(p, c.card.cost):
                    continue
                self.gs.move(c, p.stage[ans["slot"]])
                c.pos = Pos.REST          # characters enter rested
                c.on_stage = True
                self.recompute_static()
                yield from self.fire("OnPlay", p, targets=[c])
            elif ans["kind"] == "play_event":
                c = p.hand.cards[ans["hand"]]
                if not self.pay_cost(p, c.card.cost):
                    continue
                for b in c.card.blocks:
                    yield from self.fx.run(b.body, c, p, targets=[])
                self.gs.move(c, p.wr)
                self.recompute_static()

    def climax_phase(self, p: PlayerState):
        self.recompute_static()
        yield from self.fire("StartClimaxPhase", p)
        while True:
            options = [c for c in p.hand.cards if c.card.cat == "Climax"]
            if not options:
                return
            req = {"t": "climax_play", "p": p.idx + 1, "amt": 1, "opt": 1,
                   "meta": "", "cards": [c.id for c in options],
                   "uids": [c.uid for c in options]}
            ans = yield from self.ask(req)
            if not ans:
                return
            c = options[ans[0]]
            if not self.pay_cost(p, c.card.cost):
                return
            self.gs.move(c, p.climax)
            return

    # ------------------------------------------------------------------
    # attack phase
    # ------------------------------------------------------------------
    def attackers(self, p: PlayerState):
        out = []
        for s in ["left", "mid", "right"]:
            z = p.stage[s]
            if len(z) and z.top.pos == Pos.STAND:
                out.append((s, z.top))
        return out

    def attack_phase(self, p: PlayerState):
        guard = 0
        while True:
            guard += 1
            if guard > 40:
                return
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
            if self.gs.game_over:
                return

    def perform_attack(self, p: PlayerState, slot: str, card: CardInst):
        gs = self.gs
        o = gs.players[1 - p.idx]
        facing = o.facing(slot)
        card.pos = Pos.REST
        self.soul_mod = {}
        self.attacking = card
        self.recompute_static()
        yield from self.fire("OnAttack", p, targets=[card])
        self.recompute_static()
        if facing is None:
            mode = "direct"
        else:
            modes = ["frontal", "side"]
            req = {"t": "attack_mode", "p": p.idx + 1,
                   "attacker": card.id, "facing": facing.id, "modes": modes,
                   "cards": [self._act_card(card, i, mode=m) for i, m in enumerate(modes)]}
            ans = yield from self.ask(req)
            if isinstance(ans, str):
                mode = ans
            elif ans:
                mode = modes[ans[0]]
            else:
                mode = "frontal"
        self.log(f"attack {card.id} {mode} face={facing.id if facing else '-'}")
        if mode == "direct":
            extra_soul = 1
            dmg = card.soul() + extra_soul
        elif mode == "side":
            lv = facing.level()
            dmg = card.soul() - (lv if lv > 0 else 0)
        else:
            dmg = card.soul()
        # trigger check
        trig_soul = yield from self.trigger_check(p, card, o)
        dmg += trig_soul
        if dmg > 0:
            yield from self.take_damage(o, dmg, card)
        if self.gs.game_over:
            return
        # battle step (frontal only)
        if mode == "frontal" and facing is not None and facing in o.all_stage_cards() and card in p.all_stage_cards():
            atk_power = card.power()
            def_power = facing.power()
            if atk_power <= def_power:
                card.pos = Pos.REVERSE
            if atk_power >= def_power:
                facing.pos = Pos.REVERSE
            if card.pos == Pos.REVERSE:
                yield from self.fire("OnReversed", p, targets=[card])
            if facing.pos == Pos.REVERSE:
                yield from self.fire("OnReverseOpponent", p)
        self.attacking = None

    def trigger_check(self, p: PlayerState, card: CardInst, o: PlayerState) -> int:
        gs = self.gs
        trig_soul = 0
        if p.deck.size == 0:
            self.refresh(p)
        if p.deck.size == 0:
            return 0
        tc = p.deck.top
        gs.move(tc, gs.trigger_zone)
        if tc.card.cat == "Climax":
            yield from self.fire("OnTriggerCheckClimax", p, targets=[tc])
        icons = self.trigger_icons(tc)
        for icon in icons:
            if icon in ("Soul",):
                trig_soul += 1
            elif icon == "DoubleSoul":
                trig_soul += 2
            elif icon == "Draw":
                self.draw(p)
            elif icon == "Stock":
                if p.deck.size == 0:
                    self.refresh(p)
                if p.deck.size:
                    gs.move(p.deck.top, p.stock)
            elif icon in ("None", ""):
                pass
            else:
                self.log(f"trigger {icon} unsupported")
        if p.deck.size == 0 and gs.trigger_zone.size:
            pass
        while gs.trigger_zone.size:
            gs.move(gs.trigger_zone.top, p.stock)
        return trig_soul

    @staticmethod
    def trigger_icons(card: CardInst):
        t = (card.card.trigger or "").strip()
        if not t:
            return []
        return [x.strip() for x in t.split(",") if x.strip()]

    def take_damage(self, p: PlayerState, damage: int, dealer: CardInst | None):
        gs = self.gs
        if damage <= 0:
            return
        for _ in range(damage):
            if p.deck.size == 0:
                self.refresh(p)
                if gs.game_over:
                    return
            if p.deck.size == 0:
                return
            c = p.deck.top
            gs.move(c, gs.damage_zone)
            if c.card.cat == "Climax":
                # cancel: all damage zone cards go to waiting room
                while gs.damage_zone.size:
                    gs.move(gs.damage_zone.top, p.wr)
                self.log(f"damage canceled p{p.idx+1}")
                return
        while gs.damage_zone.size:
            gs.move(gs.damage_zone.top, p.clock, face_up=True)
        yield from self.level_check(p)

    # ------------------------------------------------------------------
    def encore_phase(self, p: PlayerState):
        for s in STAGE_ORDER:
            z = p.stage[s]
            if len(z) and z.top.pos == Pos.REVERSE:
                self.gs.move(z.top, p.wr)

    def end_phase(self, p: PlayerState):
        # discard to 7
        while p.hand.size > 7:
            req = {"t": "end_discard", "p": p.idx + 1, "amt": p.hand.size - 7,
                   "opt": 0, "meta": "", "cards": [c.id for c in p.hand.cards],
                   "uids": [c.uid for c in p.hand.cards]}
            ans = yield from self.ask(req)
            if not ans:
                break
            c = p.hand.cards[ans[0]]
            self.gs.move(c, p.wr)
        # climax to waiting room
        if p.climax.size:
            while p.climax.size:
                self.gs.move(p.climax.top, p.wr)
        # temporary bonuses expire at the end of the owner's turn
        for c in p.all_stage_cards():
            c.temp_bonus.clear()
            c.dont_stand = False
        self.recompute_static()
