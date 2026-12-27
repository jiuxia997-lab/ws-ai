import tempfile
import unittest
from pathlib import Path

import test_r188
from r188 import init
from r188_controls import drive
from r189 import collect, execution, put, read
import training_cert as cert


def inject(job):
    plan,i = job
    folder = Path(plan["path"])
    if i==1:
        raise RuntimeError("worker test")
    if i==2:
        execution({"event":"missing"})
    if i==3:
        put(folder/"existing.json",{})
    if i==4:
        put(folder/"bad.json",{"bad":object()})
    put(folder/f"{i}.json",{"ok":i})
    return dict(status="UNCERTIFIED",category="complete")


class Records(unittest.TestCase):
    def test_independent_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            put(root/"existing.json",{"original":True})
            plan = dict(workers=2,stage="I",games=list(range(6)),path=tmp)
            jobs = collect(plan,0,6,root,inject)
            self.assertEqual(len(list(root.glob("*.terminal.json"))),6)
            self.assertEqual([i for i in range(6) if jobs[i]["category"]=="complete"],[0,5])
            self.assertTrue(all("Traceback" in jobs[i]["stack"] for i in range(1,5)))
            self.assertEqual(read(root/"5.json"),{"ok":5})
            self.assertTrue(read(root/"existing.json")["original"])
            self.assertFalse((root/"bad.json").exists())

    def test_invalid_shapes(self):
        for row in ([],None,{},dict(uid=1,player=2,turn=1,card="c",grant="g",expiry=1),
                    dict(uid=1,player=0,turn=1,event="e",cost=1,paid=1)):
            with self.assertRaises(ValueError):
                execution(row)

    def test_partial_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"verified").mkdir()
            put(root/"verified/dictionary.json",{})
            spec = [1893100000,"a","b"]
            plan = dict(stage="C",schema=2,freeze="test",rules=cert.RULES,version=cert.VERSION,games=[spec],dictionary=cert.digest(root/"verified/dictionary.json"))
            path = root/"manifest.json"
            put(path,dict(plan=plan,shards=[dict(id="C0000",split="train",spec=spec,sha=[])]))
            with self.assertRaises(FileNotFoundError):
                list(cert.load(root,cert.digest(path)))
            with self.assertRaises(ValueError):
                list(cert.load(root,"invalid"))

    def test_dynamic_mask(self):
        def item(n):
            x = dict(state=[1],candidates=[[1]]*n,card_ids=[1]*n,categories=[0]*n,mask=[True]*n)
            return x,dict(evaluated=[True,True]+[False]*(n-2))
        inputs,evaluated,_ = next(cert.batches([item(2),item(4)]))
        self.assertEqual(inputs["mask"].sum().item(),6)
        self.assertEqual(evaluated.sum().item(),4)

    def test_legacy_status(self):
        g = dict(valid=True,issues={},bad=[],rules={},data_status=cert.READY)
        self.assertEqual(cert.classify(g,dict(rules="old"))["status"],"UNCERTIFIED")


class Rules(unittest.TestCase):
    setUp = test_r188.Coverage.setUp
    put = test_r188.Coverage.put
    stock = test_r188.Coverage.stock

    @classmethod
    def setUpClass(cls):
        init()

    def test_memory_level_up(self):
        p = self.p
        self.stock(2)
        c = self.put(p.memory,"OSK/S107-070")
        c.face_up = True
        for _ in range(7):
            self.put(p.clock,"LHS/W122-033")
        drive(self.e.level_check(p),choose=lambda q:[0] if q["t"]=="level" else None)
        self.assertEqual((p.level,p.stock.size,c.face_up,p.hand.size,self.g.effect_zone.size),(1,0,False,1,0))

    def test_memory_insufficient(self):
        p = self.p
        self.stock(1)
        c = self.put(p.memory,"OSK/S107-070")
        c.face_up = True
        drive(self.e.fire("OnLevelUp",p,source=c))
        self.assertTrue(c.face_up)
        self.assertEqual(p.stock.size,1)

    def test_first_draw(self):
        self.g.turn_no = 2
        c = self.put(self.p.wr,"CPK/WE53-10")
        drive(self.e.draw_phase(self.p))
        self.assertIs(c.zone,self.p.hand)
        self.g.turn_no = 3
        self.g.move(c,self.p.wr)
        drive(self.e.draw_phase(self.p))
        self.assertIs(c.zone,self.p.wr)

    def test_alarm_once(self):
        self.put(self.p.clock,"CPK/WE53-63")
        gen = self.e.main_phase(self.p)
        req = next(gen)
        self.assertEqual(req["t"],"multi")
        self.assertEqual(gen.send([2])["t"],"main_action")
        self.assertEqual((self.g.effect_zone.size,self.p.wr.size),(0,1))
        self.assertEqual(next(self.e.main_phase(self.p,resume=True))["t"],"main_action")

    def test_cancel(self):
        c = self.put(self.p.stage["mid"],"CPK/WE53-16")
        self.put(self.p.climax,"CPK/WE53-30")
        drive(self.e.fire("OnAttack",self.p,source=c))
        self.assertTrue(c.timed_grants)
        self.put(self.o.deck,"OSK/S133-059")
        drive(self.e.take_damage(self.o,1,c),choose=lambda q:False)
        self.assertIn("OnDamageCancel",[a.get("trigger") for a in self.e.ability_trace])

    def test_macro_scope(self):
        p = self.p
        c = self.put(p.hand,"ALL/S127-073")
        for slot in ("mid","left","right","leftback"):
            self.put(p.stage[slot],"ALL/S127-007")
        self.e.hand_continuous(p)
        self.assertEqual(c.level(),c.card.level-1)
        self.e.recompute_static()
        a = p.stage["left"].top
        self.assertGreaterEqual(a.bonus("power"),6000)
        self.g.turn = 1
        self.e.recompute_static()
        self.assertLess(a.bonus("power"),6000)

    def test_facing_power(self):
        c = self.put(self.p.stage["left"],"BDY/W135-092")
        self.put(self.o.stage["right"],"ALL/S127-073")
        drive(self.e.fire("OnAttack",self.p,source=c))
        self.assertEqual(c.bonus("power"),6000)

    def test_battle_removal(self):
        c = self.put(self.p.stage["mid"],"SFN/S108-T11")
        a = self.put(self.o.stage["mid"],"LHS/W122-033")
        self.e.attacking,self.e.battle_defender = c,a
        drive(self.e.fire("OnReversedInBattle",self.p,source=c))
        self.assertIs(self.o.deck.bottom,a)
