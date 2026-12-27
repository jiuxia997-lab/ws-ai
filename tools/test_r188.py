import unittest
from collections import Counter
from copy import deepcopy
import arena
from cards import Card,Block
from effects import Ctx
from rules import Engine
from state import Pos,GameState
from r188 import init, r, pa, inventory, DECKS
from r188_controls import drive


class Coverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init()

    def setUp(self):
        self.g = GameState(r._DB,[[],[]],188)
        self.p,self.o = self.g.players
        self.e = Engine(self.g,None)
        self.e.rule_audit = Counter()
        self.e.ability_trace = []
        for p in self.g.players:
            for _ in range(15):
                self.put(p.deck,"5HY/W101-E028")
        self.g.turn_no = 3

    def put(self,z,i):
        owner = int(z.owner==1 or z in self.o.stage.values())
        c = self.g.spawn(r._DB.cards[i] if isinstance(i,str) else i,owner)
        self.g.move(c,z)
        return c

    def stock(self,n):
        for _ in range(n):
            self.put(self.p.stock,"LHS/W122-050")

    def act(self,c,index):
        main = self.e.main_phase(self.p)
        req = next(main)
        a = next(x for x in req["acts"] if x.get("uid")==c.uid and x.get("ability")==index)
        drive(main,main.send(a))
        main.close()

    def test_inventory(self):
        data = inventory()
        self.assertEqual(len(data),12)
        self.assertEqual([len(data[k]["cards"]) for k in DECKS[-4:]],[21,16,21,17])
        self.assertEqual(sum(v["qty"] for v in data["wuyue"]["mapping"].values()),44)
        self.assertEqual(sum(c["n"] for c in data["tdc"]["cards"].values() if c["trigger"]=="Standby"),8)

    def test_decl_and_self_only(self):
        c = self.put(self.p.stage["mid"],"DCT/S86-081")
        other = self.put(self.p.stage["left"],"DCT/S86-076")
        self.assertFalse(self.e.supported_main_acts(self.p,c))
        self.stock(1)
        c.pos = Pos.REST
        self.assertFalse(self.e.supported_main_acts(self.p,c))
        c.pos = Pos.STAND
        self.assertFalse(self.e.supported_main_acts(self.o,c))
        self.act(c,1)
        self.assertIs(c.zone,self.p.memory)
        self.assertTrue(other.on_stage)
        self.assertEqual(self.p.stock.size,0)

    def test_recovery(self):
        c = self.put(self.p.stage["mid"],"DCT/S86-081")
        t = self.put(self.p.wr,"DCT/S86-T15")
        self.stock(1)
        self.act(c,1)
        self.assertIs(t.zone,self.p.hand)

    def exchange(self):
        p = self.p
        c = self.put(p.stage["mid"],"DCT/S86-011")
        m = self.put(p.stage["left"],"DCT/S86-076")
        self.put(p.wr,"DCT/S86-016")
        drive(self.e.fire("OnPlay",p,source=m))
        self.assertEqual(m.marker_count,1)
        self.put(p.climax,"DCT/S86-098")
        target = self.put(p.memory,"DCT/S86-006")
        drive(self.e.fire("StartAttackPhase",p))
        self.assertIs(c.zone,p.memory)
        self.assertIs(target.zone,p.stage["mid"])
        self.assertEqual(m.marker_count,0)
        self.assertEqual(p.stock.size,1)
        self.assertEqual(target.bonus("power"),3000)
        self.assertEqual(m.bonus("level"),1)
        return c,target

    def test_exchange(self):
        c,t = self.exchange()
        drive(self.e.return_exchanges(self.p))
        self.assertIs(c.zone,self.p.stage["mid"])
        self.assertIs(t.zone,self.p.memory)

    def test_expired_exchange(self):
        c,t = self.exchange()
        self.g.move(c,self.p.wr)
        self.g.move(c,self.p.memory)
        drive(self.e.return_exchanges(self.p))
        self.assertTrue(t.on_stage)

    def test_act_chain(self):
        p = self.p
        c = self.put(p.stage["mid"],"5HY/W101-E055")
        s = self.put(p.stage["left"],"5HY/W101-E028")
        t = self.put(p.stage["right"],"5HY/W90-E050")
        self.stock(1)
        self.e.recompute_static()
        self.assertEqual(c.bonus("max_hand"),1)
        ids = [i for i,_ in self.e.supported_main_acts(p,c)]
        self.assertEqual(ids,[1,2])
        self.act(c,1)
        self.assertEqual((s.bonus("soul"),t.bonus("power")),(1,1500))
        self.assertTrue(any(x.timed_grants for x in p.all_stage_cards()))
        c.pos = Pos.STAND
        self.put(p.level_zone,"5HY/W101-E053")
        self.act(c,2)
        self.assertEqual((s.bonus("soul"),t.bonus("power")),(1,1500))
        self.assertEqual(sum(x.bonus("power") for x in p.all_stage_cards()),3500)
        self.g.turn_no+=1
        drive(self.e.fire("OnUseAct",p))
        self.assertEqual(s.auto_uses[0],(4,1))

    def test_marker(self):
        c = self.put(self.p.stage["mid"],"5HY/W101-P08")
        drive(self.e.fire("OnPlay",self.p,source=c))
        self.e.recompute_static()
        self.assertEqual((c.marker_count,c.bonus("power")),(1,3000))

    def test_standby(self):
        p = self.p
        p.level = 2
        self.put(p.clock,"LHS/W122-050")
        t = self.put(p.wr,"LHS/W122-034")
        cx = self.put(p.climax,"LHS/W122-069")
        drive(self.e.resolve_trigger_icon(p,cx,"Standby"))
        self.assertTrue(t.on_stage)
        self.assertEqual(t.pos,Pos.REST)
        self.assertFalse(p.clock.size)

    def test_events(self):
        p = self.p
        self.stock(10)
        self.put(p.wr,"SFN/S136-001")
        self.put(self.o.stock,"SFN/S108-P02")
        for i in ("SFN/S108-066","SFN/S136-019","SFN/S108-107","SFN/S108-105"):
            c = self.put(p.hand,i)
            before = p.stock.size
            drive(self.e.play_event(p,c))
            self.assertIs(c.zone,p.wr)
            self.assertEqual(before-p.stock.size,c.card.cost)
        self.assertEqual(self.o.clock.size,3)
        self.assertEqual(self.o.stock.size,1)
        self.assertFalse(self.e.rule_audit)

    def test_counter(self):
        p = self.p
        p.level = 3
        self.stock(5)
        c = self.put(p.hand,"DCT/S86-096")
        self.put(p.clock,c.id)
        self.put(p.hand,"DCT/S86-T18")
        target = self.put(self.o.stage["mid"],"DCT/S86-076")
        gen = self.e.counter_step(p,target,None)
        self.assertEqual(next(gen)["uids"],[c.uid])
        self.finish_counter(gen)
        self.assertEqual(target.pos,Pos.REST)

    def finish_counter(self,gen):
        try:
            drive(gen,gen.send([0]))
        except StopIteration:
            pass

    def test_dynamic(self):
        b = Block("Act","1",["DrawCard"],granted=True,uses_per_turn=1)
        card = Card("synthetic",blocks=[b])
        p = self.p
        self.stock(3)
        x,y = [self.put(p.stage[z],card) for z in ("mid","left")]
        for c in (x,y):
            c.timed_grants.append((deepcopy(b),4))
        self.assertEqual(len(self.e.supported_main_acts(p,x)),1)
        self.assertFalse(x.usage_effects)
        self.act(x,0)
        self.assertFalse(self.e.supported_main_acts(p,x))
        self.assertTrue(self.e.supported_main_acts(p,y))
        self.g.turn_no = 4
        self.assertTrue(self.e.supported_main_acts(p,x))
        self.g.move(x,p.wr)
        self.assertFalse(x.timed_grants)
        self.g.turn_no = 5
        self.assertFalse(self.e.supported_main_acts(p,y))

    def test_hand_opt_in(self):
        c = self.put(self.p.hand,Card("synthetic",name="Example",blocks=[
            Block("HandAction","Discard 1 NameEquals Example",["DrawCard"])]))
        self.assertFalse(list(self.e.hand_actions(self.p)))
        self.e.hand_action_encoding = arena.HAND_REPLAY_ENCODING
        main = self.e.main_phase(self.p)
        req = next(main)
        actions = arena.enumerate_actions(self.e,req)
        a = next(x for x in actions if x.kind=="hand_action")
        arena.observe(self.e,req,actions,action_encoding=3)
        with self.assertRaises(ValueError):
            arena.observe(self.e,req,actions,action_encoding=2)
        main.send(a.answer)
        self.assertIs(c.zone,self.p.wr)
        self.assertEqual(self.p.hand.size,1)

    def test_generalization(self):
        for code in ("first","second"):
            card = Card(code,blocks=[Block("Act","1 RestSelf",["DrawCard"])])
            self.assertEqual(len(pa.bound_blocks(card)),1)
        for cost,body in [("RestSelf",["DrawCard","Unknown"]),("Maybe",["DrawCard"]),
                          ("RestSelf",["If Unknown","{","DrawCard","}"]),
                          ("1",["MoveCard OpponentMemory"]),("1",["Brainstorm 100"])]:
            self.assertFalse(pa.bound_blocks(Card("new",blocks=[Block("Act",cost,body)])))

    def test_invalid_target(self):
        p = self.p
        gen = self.e.fx._choose(Ctx(None,p),p.deck.cards,1,1,"choose")
        next(gen)
        with self.assertRaises(ValueError):
            gen.send([-1])


    def test_event_link_and_return(self):
        p = self.p
        self.e.deck_reorder = True
        self.stock(5)
        self.put(p.stage["left"],"SFN/S136-010")
        target = self.put(p.wr,"SFN/S136-001")
        event = self.put(p.hand,"SFN/S108-105")
        original = self.put(self.o.stock,"SFN/S108-P02")
        drive(self.e.play_event(p,event),choose=lambda q: [] if q["t"]=="deck_reorder" else None)
        self.assertIs(target.zone,p.hand)
        self.assertIs(event.zone,p.wr)
        self.assertEqual(self.o.stock.size,1)
        self.assertTrue(any(a.get("trigger")=="OnUseEvent" for a in self.e.ability_trace))
        self.assertFalse(self.e.rule_audit)

    def test_clock_recovery_and_discard(self):
        p = self.p
        c = self.put(p.stage["mid"],"LHS/W122-043")
        self.stock(2)
        x = self.put(p.clock,"LHS/W122-052")
        self.assertFalse(self.e.supported_main_acts(p,c))
        y = self.put(p.hand,"LHS/W122-050")
        self.act(c,2)
        self.assertEqual(c.pos,Pos.REST)
        self.assertIs(y.zone,p.wr)
        self.assertIs(x.zone,p.hand)
        self.assertEqual(p.stock.size,0)

    def test_stand_and_missing_target(self):
        p = self.p
        self.e.deck_reorder = True
        self.stock(2)
        self.put(p.stage["left"],"LHS/W122-050")
        target = self.put(p.stage["mid"],"LHS/W122-041")
        target.pos = Pos.REST
        drive(self.e.fire("StartAttackPhase",p),choose=lambda q: [] if q["t"]=="deck_reorder" else None)
        self.assertEqual(target.pos,Pos.STAND)
        self.g.move(target,p.wr)
        drive(self.e.fire("StartAttackPhase",p),choose=lambda q: [] if q["t"]=="deck_reorder" else None)
        self.assertIs(target.zone,p.wr)
        self.assertEqual(p.stock.size,0)

    def test_multi_burn(self):
        p = self.p
        self.stock(3)
        self.put(p.hand,"LHS/W122-041")
        c = self.put(p.stage["mid"],"LHS/W122-004")
        for _ in range(2):
            self.put(self.o.deck,"LHS/W122-069")
            self.g.top_to_bottom(self.o.deck)
        drive(self.e.fire("OnAttack",p,source=c))
        self.assertEqual(self.o.clock.size,2)
        self.assertEqual(self.o.wr.size,6)
        self.assertEqual(p.hand.size+p.stock.size,0)

    def test_brainstorm_count(self):
        p = self.p
        c = self.put(p.stage["mid"],"DCT/S86-076")
        self.stock(1)
        for _ in range(2):
            self.put(p.wr,"DCT/S86-006")
            self.put(p.deck,"DCT/S86-098")
        self.act(c,2)
        self.assertEqual(p.hand.size,2)
        self.assertEqual(c.pos,Pos.REST)

    def test_source_replaced(self):
        p = self.p
        self.stock(1)
        old = self.put(p.stage["mid"],"DCT/S86-081")
        gen = self.e.main_phase(p)
        reply = next(a for a in next(gen)["acts"] if a["kind"]=="use_act")
        self.g.move(old,p.wr)
        self.put(p.stage["mid"],old.id)
        with self.assertRaises(StopIteration):
            gen.send(reply)
        self.assertEqual(p.stock.size,1)
        self.assertFalse(p.memory.size)

    def test_alternative_payment(self):
        p = self.p
        self.stock(1)
        c = self.put(p.stage["mid"],"LHS/W122-033")
        self.e.attacking = c
        for index in (1,0):
            self.e.attack_trigger_checks = 1
            drive(self.e.fire("OnAttack",p,source=c),choose=lambda q:[index] if q["t"]=="multi" else True)
            self.assertEqual(self.e.attack_trigger_checks,2)
            self.assertEqual(p.stock.size,index)
            self.assertEqual(p.clock.size,1)
        drive(self.e.fire("OnAttack",p,source=c),choose=lambda q:False)
        self.assertEqual(p.clock.size,1)

    def test_shuffle_cost(self):
        p = self.p
        c = self.put(p.stage["mid"],"DCT/S86-008")
        for _ in range(2):
            self.put(p.wr,"DCT/S86-016")
        drive(self.e.fire("OnPlay",p,source=c))
        self.assertEqual((p.wr.size,p.deck.size,c.bonus("soul")),(0,17,1))

    def test_choice_moves_only_one_card(self):
        p = self.p
        c = self.put(p.stage["mid"],"5HY/WE43-13")
        for _ in range(3):
            self.put(p.hand,"5HY/W101-E028")
        drive(self.e.fire("OnPlay",p,source=c))
        self.assertEqual((p.hand.size,p.stock.size),(2,1))
