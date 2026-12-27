import unittest
from copy import deepcopy
from collections import Counter

import cards
import test_r188
import training_cert as cert
from r188 import init, pa, r, DECKS
from r188_controls import drive
from r189 import execution, schedule
from state import Pos


class Mechanisms(unittest.TestCase):
    setUp = test_r188.Coverage.setUp
    put = test_r188.Coverage.put
    stock = test_r188.Coverage.stock

    @classmethod
    def setUpClass(cls):
        init()

    def test_private_selection(self):
        c = self.put(self.p.stage["mid"],"LHS/W122-053")
        b = next(b for b in c.card.blocks if b.arg=="OnPlay")
        self.assertIn("PutTheRestIntoTheWaitingRoom",b.body)
        drive(self.e.fire("OnPlay",self.p,source=c),choose=lambda q:[0])
        self.assertEqual((self.p.deck.size,self.p.wr.size,self.p.hand.size,self.g.effect_zone.size),(12,2,1,0))

    def test_no_guessed_remainder(self):
        b = cards.Block("Auto","OnPlay",["Peek Deck 2","ChooseCardsFromTargets 0 1 Any","MoveCard Hand"])
        cards.close_private_selection(b)
        self.assertEqual(len(b.body),3)

    def test_facing(self):
        c = self.put(self.o.stage["left"],"PRS/S138-007")
        a = self.put(self.p.stage["right"],"LHS/W122-041")
        self.e.recompute_static()
        self.assertTrue(a.bonus("cannot_side_attack"))
        self.g.move(c,self.o.stage["leftback"])
        self.e.recompute_static()
        self.assertFalse(a.bonus("cannot_side_attack"))

    def test_assist_and_departure(self):
        p = self.p
        self.put(p.stage["leftback"],"PRS/S138-024")
        target = self.put(p.stage["mid"],"LHS/W122-041")
        other = self.put(p.stage["right"],"LHS/W122-041")
        self.put(p.hand,"LHS/W122-033")
        self.e.recompute_static()
        self.assertEqual(target.power()-other.power(),500)
        self.assertFalse(other.static_grants)
        self.g.move(target,p.wr)
        drive(self.e.offer_encore(target,p.stage["mid"]))
        self.assertIs(target.zone,p.stage["mid"])
        self.assertEqual((target.pos,p.hand.size),(Pos.REST,0))

    def test_level_assist(self):
        p = self.p
        self.put(p.stage["leftback"],"ALL/S127-016")
        target = self.put(p.stage["left"],"PRS/S138-024")
        self.g.turn = 0
        self.e.recompute_static()
        self.assertEqual(target.bonus("power"),2000)
        self.g.turn = 1
        self.e.recompute_static()
        self.assertFalse(target.bonus("power"))

    def test_change_rested(self):
        p = self.p
        self.stock(1)
        c = self.put(p.stage["mid"],"LHS/W122-041")
        dest = deepcopy(c.card)
        dest.name = "織姫草紙 大沢 瑠璃乃"
        dest.blocks = []
        other = self.put(p.wr,dest)
        self.g.move(c,p.wr)
        drive(self.e.stage_waiting_triggers(c))
        self.assertIs(p.stage["mid"].top,other)
        self.assertEqual((other.pos,p.stock.size),(Pos.REST,0))

    def test_multi_target(self):
        c = self.put(self.p.stage["mid"],"BDY/W135-036")
        for cid in ["BDY/W135-036"]*3+["BDY/W135-062","BDY/W135-026"]:
            self.put(self.p.deck,cid)
        b = dict(pa.bound_blocks(c.card))[1]
        drive(self.e.fx.run(b.body,c,self.p))
        self.assertEqual(self.p.hand.size,2)
        self.assertEqual(len(set(self.p.hand.cards)),2)

    def test_macro_scope(self):
        c = r._DB.cards["SFN/S108-T01"]
        self.assertEqual(len(pa.bound_blocks(c)),2)
        self.assertTrue(c.blocks[0].grants[7][0].granted)
        self.assertFalse(any(b.arg=="GiveSelf" and not b.granted for b in c.blocks))

    def test_backstage_stays_closed(self):
        self.assertFalse(pa.bound_blocks(r._DB.cards["5HY/WE43-34"]))


class Admission(unittest.TestCase):
    def test_event_execution(self):
        event = dict(player=1,event="SFN/S108-066",uid=83,turn=13,paid=True,cost=1)
        self.assertEqual(execution(event),dict(card=event["event"],kind="event",
                         uid=83,player=1,turn=13,paid=True,cost=1))
        self.assertEqual(execution(dict(card="source",ability=0,uid=2,player=0,turn=2,
                         cost="1",digest="abc",paid=True,resolved=True))["ability"],0)
        for bad in ({},dict(event,card="duplicate")):
            with self.assertRaises(ValueError):
                execution(bad)

    def test_schedule(self):
        s = schedule(DECKS,1891000000,24,True)
        for mode in ("v4","raw"):
            self.assertEqual(Counter(d for g in s if g[-1]==mode for d in g[1:3]),{d:4 for d in DECKS})
        for a,b in zip(s[::2],s[1::2]):
            self.assertEqual(b,[a[0],a[2],a[1],*a[3:]])

    def test_forged_status(self):
        self.assertEqual(cert.classify(dict(data_status=cert.READY))["status"],"UNCERTIFIED")
        g = dict(valid=True,bad=[],rules={},issues={},data_status=cert.READY)
        self.assertEqual(cert.classify(g)["status"],"UNCERTIFIED")
        self.assertEqual(cert.classify(dict(g,fb=1))["status"],"REJECT")
        self.assertEqual(cert.classify(dict(g,issues={"opcode":1}))["status"],"EXCLUDE_INCOMPLETE")
        self.assertEqual(cert.classify(dict(g,rules={"unverified menu: x":1}))["status"],"REVIEW")

    def test_mask_and_unsearched(self):
        x = dict(actions=[{}, {}, {}],state=[1],candidates=[[1]]*3,card_ids=[0]*3,mask=[True]*3)
        y = dict(prior=[.3,.5,.2],worlds=[[1]*6,[0]*6,None],pick=0,seeds=list(range(6)),mean=[1,0,None])
        cert.validate(x,y)
        for bad in (dict(x,mask=[True,False,True]),dict(x,winner=1)):
            with self.assertRaises(ValueError):
                cert.validate(bad,y)
        with self.assertRaises(ValueError):
            cert.validate(x,dict(y,mean=[1,0,0]))
