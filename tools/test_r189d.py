"""Single process, controlled states only."""
import os
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path

import arena
import live_search
import python_acts
from cards import Block, Card, CardDB
from rules import Engine
from state import GameState, Pos


def database():
    return CardDB(Path(os.environ["WS_GAME_ROOT"])/"Weiss Schwarz_Data/StreamingAssets/Cards",engine_v2=True)


class Rules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = database()

    def setUp(self):
        self.gs = GameState(self.db,[[],[]])
        self.gs.turn_no = 3
        self.p,self.o = self.gs.players
        self.e = Engine(self.gs,None)
        self.e.rule_audit = Counter()
        self.e.ability_trace = []
        for p in self.gs.players:
            for i in range(6):
                self.add(p,p.deck)

    def add(self,p,zone,card=None,**kw):
        c = self.gs.spawn(card or Card("fixture",**kw),p.idx)
        self.gs.move(c,zone,face_up=True)
        return c

    def tearDown(self):
        for uid,c in self.gs.cards_by_uid.items():
            self.assertEqual(c.zone.cards.count(c),1,uid)
        self.assertFalse(self.gs.effect_zone.size)
        self.assertFalse(self.e.rule_audit,self.e.rule_audit)

    def bond(self, hand=1, target=1, face=True, normal=True, name="recipient", special=False,
             names=None, copies=1):
        b = deepcopy(next(b for b in self.db.get("PRS/S138-001").blocks if b.arg=="OnPlayedNormally"))
        origin = b.body[1].partition("With ")[2]
        for _ in range(copies):
            grant = self.add(self.p,self.p.memory,text=origin)
            grant.face_up = face
        if names:
            b.body[21] = "Bond "+names
        names = b.body[21][5:].split("|")
        c = self.add(self.p,self.p.hand if normal else self.p.wr,blocks=[b],name=name)
        self.gs.move(c,self.p.stage["mid"])
        text = b.body[13].partition("With ")[2] if special else ""
        for _ in range(hand):
            self.add(self.p,self.p.hand,text=text)
        self.add(self.p,self.p.wr,name=names[0]+"!")
        targets = [self.add(self.p,self.p.wr,name=names[-1]) for _ in range(target)]
        return self.e.fire("OnPlayedNormally",self.p,source=c),targets

    def test_bond(self):
        it,cards = self.bond()
        self.assertEqual(next(it)["t"],"yesno")
        self.assertIsNone(next_after(it,[0]))
        self.assertIs(self.p.hand.top,cards[0])

    def test_missing_hand(self):
        self.assertFalse(list(self.bond(hand=0)[0]))

    def test_missing_memory(self):
        self.assertFalse(list(self.bond(copies=0)[0]))

    def test_facedown_memory(self):
        self.assertFalse(list(self.bond(face=False)[0]))

    def test_exclusion(self):
        self.assertFalse(list(self.bond(name="P4 主人公")[0]))

    def test_not_from_hand(self):
        self.assertFalse(list(self.bond(normal=False)[0]))

    def test_decline(self):
        it,targets = self.bond()
        next(it)
        self.assertIsNone(next_after(it,[]))
        self.assertIs(targets[0].zone,self.p.wr)
        self.assertEqual(self.p.hand.size,1)

    def test_empty_recovery(self):
        it,_ = self.bond(target=0)
        next(it)
        self.assertIsNone(next_after(it,[0]))
        self.assertEqual(self.p.hand.size,0)

    def test_unknown_print_names_and_duplicates(self):
        it,targets = self.bond(target=2,names="Wind|River")
        next(it)
        self.assertEqual(it.send([0])["uids"],[c.uid for c in targets])
        self.assertIsNone(next_after(it,[1]))
        self.assertIs(targets[1].zone,self.p.hand)

    def test_bond_special_payment(self):
        it,targets = self.bond(special=True)
        high = self.add(self.o,self.o.stage["mid"],level=2)
        low = self.add(self.o,self.o.stage["left"])
        next(it)
        self.assertIsNone(next_after(it,[0]))
        self.assertIs(high.zone,self.o.hand)
        self.assertTrue(low.on_stage)

    def test_many_sources(self):
        it,targets = self.bond(copies=2)
        next(it)
        self.assertEqual(it.send([])["t"],"yesno")
        self.assertIsNone(next_after(it,[0]))
        self.assertIs(self.p.hand.top,targets[0])

    def test_bond_other_cost(self):
        c = self.add(self.p,self.p.stage["mid"])
        t = self.add(self.p,self.p.wr,name="Cloud")
        self.add(self.p,self.p.stock)
        it = self.e.fx.run(["PayCost 1","{","Bond Cloud","}"],c,self.p)
        self.assertEqual(next(it)["t"],"yesno")
        self.assertIsNone(next_after(it,[0]))
        self.assertEqual(self.p.stock.size,0)
        self.assertIs(t.zone,self.p.hand)

    def test_bond_preflight(self):
        self.add(self.p,self.p.stock)
        with self.assertRaisesRegex(ValueError,"unsupported_target"):
            list(self.e.fx.run(["ForcePayCost 1","Bond Missing|"],None,self.p))
        self.assertEqual(self.p.stock.size,1)

    def rear(self,permission=True):
        c = self.add(self.p,self.p.stage["mid"],power=3000,soul=1)
        if permission:
            list(self.e.fx.run(["TargetSelf","GainSpecialEffect CanAttackBackstage"],c,self.p))
        d = self.add(self.o,self.o.stage["leftback"],power=1000)
        return c,d,self.e.perform_attack(self.p,"mid",c)

    def test_rear_frontal(self):
        c,d,it = self.rear()
        req = next(it)
        self.assertEqual(req["modes"],["direct","frontal@leftback"])
        self.assertEqual(req["defenders"]["frontal@leftback"]["uid"],d.uid)
        with self.assertRaisesRegex(ValueError,"unrepresented_action"):
            arena.enumerate_actions(self.e,req)
        with self.assertRaisesRegex(ValueError,"unrepresented_action"):
            arena.validate_attack_target(req)
        self.assertIsNone(next_after(it,[1]))
        self.assertEqual((self.o.clock.size,self.p.stock.size),(1,1))
        self.assertEqual((c.pos,d.pos),(Pos.REST,Pos.REVERSE))
        self.assertFalse(self.e.attackers(self.p))
        self.assertIsNone(self.e.battle_defender)

    def test_front_still_legal(self):
        c,d,it = self.rear()
        self.add(self.o,self.o.stage["mid"],level=1)
        self.add(self.o,self.o.stage["rightback"])
        self.assertEqual(next(it)["modes"],["frontal","side","frontal@leftback","frontal@rightback"])
        self.assertIsNone(next_after(it,"side"))
        self.assertEqual(self.o.clock.size,0)

    def test_no_permission(self):
        c,d,it = self.rear(False)
        self.assertFalse(list(it))
        self.assertEqual(self.o.clock.size,2)
        self.assertEqual(d.pos,Pos.STAND)
        self.assertFalse(self.e.attackers(self.o))

    def test_no_retarget(self):
        c,d,it = self.rear()
        next(it)
        self.gs.move(d,self.o.wr)
        self.add(self.o,self.o.stage["leftback"])
        with self.assertRaisesRegex(ValueError,"stale"):
            it.send([1])
        self.assertEqual(c.pos,Pos.STAND)

    def test_counter_and_departure(self):
        c,d,it = self.rear()
        self.add(self.o,self.o.hand,backup_power=2000)
        next(it)
        self.assertEqual(it.send([1])["t"],"counter")
        self.gs.move(d,self.o.wr)
        self.gs.move(d,self.o.stage["leftback"])
        self.assertIsNone(next_after(it,[]))
        self.assertEqual(d.pos,Pos.STAND)

    def test_attack_close(self):
        c,d,it = self.rear()
        self.add(self.o,self.o.hand,backup_power=2000)
        next(it)
        it.send([1])
        it.close()
        self.assertIsNone(self.e.battle_defender)
        self.assertIsNone(self.e.attacking)

    def test_real_reveal(self):
        c = self.add(self.p,self.p.stage["mid"],self.db.get("5HY/WE43-34"))
        self.assertFalse(self.e.supported_main_acts(self.p,c))
        cost = self.add(self.p,self.p.hand,traits=("Quintuplets",))
        top = self.add(self.p,self.p.deck,traits=("Quintuplets",))
        it = self.e.main_phase(self.p)
        act = next(a for a in next(it)["acts"] if a["kind"]=="use_act")
        req = it.send(act)
        self.assertEqual(req["t"],"main_action")
        self.assertIs(cost.zone,self.p.wr)
        self.assertIs(top.zone,self.p.deck)
        self.assertTrue(c.bonus("attack_backstage"))
        it.close()
        list(self.e.end_phase(self.p))
        self.assertFalse(c.bonus("attack_backstage"))

    def test_reveal_miss(self):
        c = self.add(self.p,self.p.stage["mid"],self.db.get("5HY/WE43-34"))
        b = next(b for b in c.card.blocks if b.label=="Act")
        list(self.e.fx.run(b.body,c,self.p))
        self.assertFalse(c.bonus("attack_backstage"))

    def test_snapshot(self):
        c,d,_ = self.rear()
        snap = live_search.capture_stage(self.p)
        c.timed_bonuses.clear()
        live_search._restore_stage(self.p,snap,continuous=False)
        self.assertTrue(c.bonus("attack_backstage"))
        self.gs.move(c,self.p.wr)
        self.gs.move(c,self.p.stage["mid"])
        self.assertFalse(c.bonus("attack_backstage"))
        self.assertTrue(any(x and x["timed_bonuses"] for x in snap))

    def test_grants(self):
        src = self.add(self.p,self.p.stage["left"])
        c = self.add(self.p,self.p.stage["mid"])
        b = Block("Auto","OnAttack",["DrawCard"],granted=True,uses_per_turn=1)
        for origin in (src,c):
            list(self.e.fx.run(["GainEffect","{","}"],origin,self.p,targets=[c],grants={0:[b]}))
        self.assertEqual(c.timed_grants[0][0].public_origin,(src.id,"left"))
        self.gs.move(src,self.p.wr)
        for _ in range(2):
            list(self.e.fire("OnAttack",self.p,source=c))
        self.assertEqual(self.p.hand.size,2)
        snap = live_search.capture_stage(self.p)
        c.timed_grants.clear()
        live_search._restore_stage(self.p,snap,continuous=False)
        list(self.e.fire("OnAttack",self.p,source=c))
        self.assertEqual(self.p.hand.size,2)
        self.gs.move(c,self.p.wr)
        self.assertFalse(c.timed_grants)

    def test_packet(self):
        b = next(b for b in self.db.get("BDY/W135-029").blocks if b.arg=="OnThisTriggerCheck" and "造成1点伤害" in b.body[0])
        self.assertIn("Burn 1",b.body)
        self.add(self.p,self.p.stock)
        self.add(self.p,self.p.hand,traits=("音楽",))
        source = self.add(self.p,self.p.stage["mid"],blocks=[b])
        other = self.add(self.p,self.p.stock,text=b.body[0].split("With ")[1].split(" &&&")[0])
        it = self.e.trigger_autos(self.p,self.o,source,other)
        self.assertEqual(next(it)["t"],"yesno")
        self.assertIsNone(next_after(it,[0]))
        self.assertEqual(self.o.clock.size,1)

    def test_peek_fork(self):
        event = self.db.get("STS/W140-030")
        body = next(b for b in event.blocks if b.label=="Effect").body
        self.assertEqual(body.count("PutTheRestIntoTheWaitingRoom"),2)
        outer = self.add(self.p,self.gs.effect_zone)
        c = self.add(self.p,self.p.hand)
        for _ in range(4):
            self.add(self.p,self.p.deck,cat="Event")
        it = self.e.fx.run(body[2:-3],c,self.p)
        req = next(it)
        self.assertEqual(self.gs.effect_zone.size,5)
        self.assertEqual(req["t"],"choose")
        it.send([0])
        it.send([0])
        self.assertIsNone(next_after(it,[1]))
        self.assertEqual((self.p.stock.size,self.p.wr.size,self.p.hand.size),(1,2,2))
        self.assertEqual(self.gs.effect_zone.cards,[outer])
        self.gs.move(outer,self.p.wr)


    def test_charges_survive_capture(self):
        b = Block("Act","1",["DrawCard"],granted=True,uses_per_turn=1)
        c = self.add(self.p,self.p.stage["mid"],blocks=[b])
        for _ in range(2):
            self.add(self.p,self.p.stock)
            list(self.e.fx.run(["GainEffect","{","}"],c,self.p,targets=[c],grants={0:[b]}))
        it = self.e.main_phase(self.p)
        req = next(it)
        for _ in range(2):
            act, = [a for a in req["acts"] if a["kind"]=="use_act"]
            req = it.send(act)
        self.assertEqual(self.p.hand.size,2)
        self.assertEqual(len(c.auto_uses),2)
        self.assertFalse(self.e.supported_main_acts(self.p,c))
        it.close()

    def test_self_departure(self):
        b = Block("Act","SendSelf WaitingRoom",["DrawCard"],uses_per_turn=1)
        c = self.add(self.p,self.p.stage["mid"],blocks=[b])
        it = self.e.main_phase(self.p)
        act = next(a for a in next(it)["acts"] if a["kind"]=="use_act")
        it.send(act)
        self.assertIs(c.zone,self.p.wr)
        self.assertFalse(c.auto_uses)
        self.assertEqual(self.p.hand.size,1)
        it.close()

    def test_bond_branch_isolation(self):
        it,targets = self.bond()
        branch = deepcopy(self.e,{id(self.db):self.db})
        p = branch.gs.players[0]
        fork = branch.fire("OnPlayedNormally",p,source=p.stage["mid"].top)
        self.assertEqual(next(fork),next(it))
        self.assertIsNone(next_after(fork,[0]))
        self.assertIsNone(next_after(it,[]))
        self.assertIs(targets[0].zone,self.p.wr)
        self.assertEqual(p.hand.top.uid,targets[0].uid)

    def test_bond_play_timing(self):
        it,_ = self.bond()
        c = self.p.stage["mid"].top
        self.gs.move(c,self.p.hand)
        it = self.e.main_phase(self.p)
        req = next(it)
        act = next(a for a in req["acts"] if a["kind"]=="play_char" and a["hand"]==1)
        self.assertEqual(it.send(act)["t"],"yesno")
        self.assertEqual(it.send([])["t"],"main_action")
        it.close()

    def test_no_hidden_dependency(self):
        c,d,it = self.rear()
        first = next(it)
        it.close()
        self.add(self.o,self.o.hand,name="hidden")
        self.o.deck.cards.reverse()
        again = self.e.perform_attack(self.p,"mid",c)
        self.assertEqual(first,next(again))
        self.assertEqual(first["mask"],[True,True])
        again.close()

    def test_protected_target(self):
        c,d,it = self.rear()
        d.timed_bonuses.append(("cannot_be_chosen",1,3))
        self.assertFalse(list(it))
        self.assertEqual(self.o.clock.size,2)

    def test_legacy_front(self):
        c,d,it = self.rear(False)
        self.add(self.o,self.o.stage["mid"])
        req = next(it)
        self.assertEqual([a.kind for a in arena.enumerate_actions(self.e,req)],["frontal","side"])
        it.close()

    def test_attacker_gone(self):
        c,d,it = self.rear()
        self.add(self.o,self.o.hand,backup_power=2000)
        next(it)
        self.assertEqual(it.send([1])["t"],"counter")
        self.gs.move(c,self.p.wr)
        self.gs.move(c,self.p.stage["mid"])
        self.assertIsNone(next_after(it,[]))
        self.assertFalse(self.o.clock.size)
        self.assertIsNone(self.e.attacking)

    def test_unbound_timing(self):
        with self.assertRaisesRegex(ValueError,"unsupported_timing"):
            list(self.e.fx.run(["DrawCard","ManualTimingTrigger OnDamageCancel"],None,self.p))
        self.assertEqual(self.p.hand.size,0)

    def test_clear_preserves_saved(self):
        c = self.add(self.p,self.p.stage["mid"])
        it = self.e.fx.run(["TargetSelf","SaveTargets","ClearTargets","AddSavedToCurrentTargets",
                            "GainPower 500"],c,self.p)
        self.assertFalse(list(it))
        self.assertEqual(c.power(),500)

    def test_rear_synthetic(self):
        b = Block("Act","Discard 1 HasTrait River",["TargetTop Deck 1","Reveal",
            "IfTarget HasTrait River","{","TargetSelf","GainSpecialEffect CanAttackBackstage","}"])
        self.assertIsNone(python_acts.unsupported(b))
        b.body[2] = "IfTarget HasTrait River && Unknown"
        self.assertIsNotNone(python_acts.unsupported(b))


    def test_scry_area(self):
        self.add(self.p,self.p.deck,cat="Climax")
        list(self.e.fx.run(["Peek Deck 2","TargetLocation ScryArea","PutTheRestIntoTheWaitingRoom",
            "If TargetsContain 1 IsClimax","{","DrawCard","}"],None,self.p))
        self.assertEqual((self.p.wr.size,self.p.hand.size),(2,1))

    def test_abandoned_peek_rejected(self):
        it = self.e.fx.run(["Peek Deck 1","Question continue"],None,self.p)
        next(it)
        self.assertFalse(self.e.rule_audit)
        it.close()
        self.assertEqual(self.e.rule_audit.pop("effect command: unresolved private selection"),1)
        self.assertEqual(self.gs.effect_zone.size,1)
        self.gs.move(self.gs.effect_zone.top,self.p.deck)

    def test_double_trigger_grant(self):
        src = self.add(self.p,self.p.stage["left"],self.db.get("CPK/WE53-47"))
        c = self.add(self.p,self.p.stage["mid"],color="Blue")
        cx = self.add(self.p,self.p.climax,cat="Climax",trigger="Book")
        self.assertTrue(next(b for b in src.card.blocks if b.arg=="OnAttack").granted)
        it = self.e.fire("OnClimaxPlay",self.p,source=src,targets=[cx])
        req = next(it,None)
        if req:
            self.assertIsNone(next_after(it,[req["uids"].index(c.uid)]))
        self.assertEqual(len(c.timed_grants),1)
        self.gs.move(src,self.p.wr)
        self.add(self.p,self.p.stock)
        self.e.attacking = c
        self.e.attack_trigger_checks = 1
        it = self.e.fire("OnAttack",self.p,source=c)
        self.assertEqual(next(it)["t"],"yesno")
        self.assertIsNone(next_after(it,[0]))
        self.assertEqual(self.e.attack_trigger_checks,2)
        list(self.e.end_phase(self.p))
        self.assertFalse(c.timed_grants)

    def test_reverse_grant(self):
        src = self.add(self.p,self.p.stage["left"],self.db.get("BDY/W135-022"))
        c = self.add(self.p,self.p.stage["mid"])
        d = self.add(self.o,self.o.stage["mid"],level=2)
        old = self.add(self.o,self.o.stock)
        self.assertTrue(next(b for b in src.card.blocks if b.arg=="OnReversed").granted)
        it = self.e.fire("OnPlay",self.p,source=src)
        req = next(it)
        self.assertIsNotNone(it.send([req["uids"].index(c.uid)]))
        self.assertIsNone(next_after(it,[]))
        self.assertEqual(len(c.timed_grants),1)
        self.e.attacking,self.e.battle_defender = c,d
        it = self.e.fire("OnReversed",self.p,source=c,other=d)
        self.assertEqual(next(it)["t"],"yesno")
        self.assertIsNone(next_after(it,[0]))
        self.assertIs(old.zone,self.o.wr)
        self.assertIs(d.zone,self.o.stock)


def next_after(it,answer):
    try:
        return it.send(answer)
    except StopIteration:
        return None
