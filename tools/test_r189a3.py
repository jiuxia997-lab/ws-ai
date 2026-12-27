"""Terminal settlement, deliberately independent of specific print numbers."""
import unittest
from collections import Counter

from cards import Block, Card
from effects import Ctx
from rules import Engine
from state import GameState
from training_cert import terminal_valid
from r189_c2 import schedule, POOL


class Terminal(unittest.TestCase):
    def setUp(self):
        self.gs = GameState(None,[[],[]])
        self.p,self.op = self.gs.players
        self.e = Engine(self.gs,None,deck_reorder=True)
        self.e.ability_trace = []
        self.c = self.add(self.p,self.p.stage["mid"])
        for player in self.gs.players:
            for _ in range(8):
                self.add(player,player.deck)
        self.op.level = 3
        for _ in range(6):
            self.add(self.op,self.op.clock)

    def add(self,player,zone,cat="Character"):
        c = self.gs.spawn(Card(id="fixture",cat=cat),player.idx)
        self.gs.move(c,zone)
        return c

    def resolve(self,lines):
        self.assertEqual(list(self.e.fx.run(lines,self.c,self.p,targets=[self.c])),[])

    def test_burn_reorder(self):
        self.resolve(["Burn 1","TargetTop Deck 2","Reorder"])
        self.assertEqual(self.gs.winner,0)
        self.assertEqual(self.p.deck.size,8)

    def test_nested_repeat(self):
        self.resolve(["Repeat 3","{","If Compare MyLevel 0 OrMore","{","Repeat 2",
                      "{","Burn 1","Question invalid","}","}","DrawCard","}","DrawCard"])
        self.assertEqual((self.op.deck.size,self.p.hand.size,self.gs.winner),(7,0,0))

    def test_per_climax(self):
        for _ in range(2):
            self.add(self.p,self.p.deck,"Climax")
        self.resolve(["Brainstorm 2","PerClimax","{","Burn 1","}","DrawCard"])
        self.assertEqual((self.op.deck.size,self.p.hand.size,self.gs.winner),(7,0,0))

    def test_nonterminal(self):
        self.op.level=0
        self.gs.move(self.op.clock.top,self.op.wr)
        self.gs.move(self.op.clock.top,self.op.wr)
        self.resolve(["Repeat 2","{","Burn 1","}","DrawCard"])
        self.assertEqual((self.op.deck.size,self.p.hand.size),(6,1))

    def test_cancel_continues(self):
        self.add(self.op,self.op.deck,"Climax")
        self.resolve(["Burn 2","DrawCard"])
        self.assertFalse(self.gs.game_over)
        self.assertEqual(self.p.hand.size,1)

    def test_cleanup(self):
        self.resolve(["Peek Deck 2","Burn 1","EndPeek"])
        self.assertEqual((self.gs.effect_zone.size,self.p.wr.size,self.gs.damage_zone.size),(0,2,0))
        self.assertEqual(self.p.deck.size+self.p.wr.size,8)

    def test_queue_and_payment(self):
        self.add(self.p,self.p.stock)
        self.c.card.blocks = [Block("Auto","OnAttack",["Burn 1","PayCost 1","{","DrawCard","}"]),
                              Block("Auto","OnAttack",["DrawCard"])]
        self.assertEqual(list(self.e.fire("OnAttack",self.p,source=self.c)),[])
        self.assertEqual(len(self.e.ability_trace),1)
        self.assertEqual(self.p.stock.size,1)
        self.assertFalse(self.e.pay_cost(self.p,1))
        self.assertEqual(list(self.e.fx._pay_effect_cost("1",Ctx(self.c,self.p),True)),[])

    def test_later_stage_and_winner(self):
        self.resolve(["Burn 1"])
        self.e.end_game(1)
        self.assertEqual(list(self.e.play_turn_from(self.p,"Main")),[])
        self.assertEqual(list(self.e.take_damage(self.p,2,self.c)),[])
        self.assertEqual(list(self.e.perform_attack(self.p,"mid",self.c)),[])
        self.assertEqual((self.gs.winner,self.p.deck.size),(0,8))
        with self.assertRaises(RuntimeError):
            next(self.e.ask({"t":"yesno"}))

    def test_refresh_in_packet(self):
        while self.op.deck.size>1:
            self.gs.move(self.op.deck.top,self.op.wr)
        self.resolve(["Repeat 2","{","Burn 2","}"])
        self.assertEqual((self.gs.winner,self.gs.damage_zone.size,self.op.clock.size),(0,0,2))
        self.assertEqual(self.op.deck.size,5)

    def test_terminal_evidence(self):
        t = dict(winner=0,tail=[],post_answers=0,conserved=True,damage=0,trigger=0)
        self.assertTrue(terminal_valid(t,0))
        self.assertFalse(terminal_valid(dict(t,post_answers=1),0))
        self.assertFalse(terminal_valid(dict(t,tail=[["deck","damage"]]),0))
        self.assertFalse(terminal_valid(t,1))

    def test_schedule(self):
        games,splits = schedule()
        self.assertEqual(len(games),384)
        self.assertEqual(Counter(splits),dict(train=154,dev=19,diagnostic=19))
        counts = Counter(tuple(sorted(g[1:3])) for g in games[::2])
        self.assertEqual(Counter(counts.values()),{4:33,5:12})
        self.assertEqual(Counter(Counter(g[1] for g in games).values()),{38:6,39:4})
        self.assertEqual(set(g[1] for g in games),set(POOL))
        for a,b in zip(games[::2],games[1::2]):
            self.assertEqual(b,[a[0],a[2],a[1],*a[3:]])

    def test_terminal_world_batch(self):
        import pickle
        import torch
        import benchmark_live_search_v4 as bench
        from r189_c2 import run, r
        run.init()
        spec,_,(frame,prior,_) = next(x for x in bench.roots()
            if x[0][0]==1749000006 and x[1]["decision"]==72)
        frame.act_schema = 1
        args = r._MODEL,r._DB,r._DECK_IDS[spec[2]],r._DECK_IDS[spec[1]],r.POLICIES["v4"]
        serial = r.make_search(*args,backend="serial")
        batch = r.make_search(*args)
        before = pickle.dumps(frame)
        with torch.inference_mode():
            a,_ = serial.select_action(frame,prior)
            self.assertEqual(before,pickle.dumps(frame))
            b,_ = batch.select_action(frame,prior)
        self.assertEqual(before,pickle.dumps(frame))
        self.assertEqual(a,b)
        self.assertTrue(any(abs(x["value"])==1 for x in serial.branches))
        self.assertEqual(serial.branches,batch.branches)

    def test_no_static_sweep_after_reverse_burn(self):
        from training_gate import StrictEngine
        for engine in (Engine,StrictEngine):
            with self.subTest(engine=engine):
                self.setUp()
                e = engine(self.gs,1)
                list(e.take_damage(self.op,1,self.c))
                self.assertTrue(self.gs.game_over)
                stamp = e._static_stamp
                e.recompute_static()
                self.assertEqual(e._static_stamp,stamp)
                self.assertIsNone(getattr(e,"sweep",None))
                self.assertEqual(self.gs.winner,0)
