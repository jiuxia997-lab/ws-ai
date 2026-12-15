"""Real rules with small artificial card definitions. No model update."""
from unittest import TestCase
from unittest.mock import patch

import arena
import continuous_gate as cg
from cards import Card, Block
from training_gate import ObservedState
from training_gate import StrictEngine


def fixture(body, scope="GiveAll", doubles=False):
    b = Block("Cont",scope,body)
    db = {"s":Card(id="s",name="same",traits=("Music",),blocks=[b]),
          "t":Card(id="t",name="same",traits=("Music",),power=500,soul=1)}
    gs = ObservedState(db,[["s","s" if doubles else "t","t"],["t"]])
    gs.moves=[]
    e = StrictEngine(gs,1)
    e.episode="test"
    p,q = gs.players
    a,c,t,opp = gs.cards_by_uid.values()
    for inst,slot in ((a,"left"),(c,"mid"),(t,"right")):
        gs.move(inst,p.stage[slot])
    gs.move(opp,q.stage["left"])
    return e,p,a,c,t,opp


class ContinuousTests(TestCase):
    def test_same_template_stacking_revocation(self):
        e,p,a,b,t,opp=fixture(["If Other && HasTrait Music","{","GainPower 1000","}"],doubles=True)
        t.timed_bonuses.append(("power",250,2))
        for _ in range(2):
            e.recompute_static()
            self.assertEqual([a.power(),b.power(),t.power(),opp.power()],[1000,1000,2750,500])
        self.assertEqual(len(e.continuous),6)
        e._static_stamp=None
        e.recompute_static()
        self.assertEqual(t.power(),2750)
        e.gs.move(a,p.wr)
        e.recompute_static()
        self.assertEqual(t.power(),1750)
        e.gs.move(b,p.wr)
        e.recompute_static()
        self.assertEqual(t.power(),750)
        self.assertEqual(len(t.timed_bonuses),1)

    def test_turn_count_slot_phase_and_position(self):
        e,p,a,b,t,_=fixture(["If StageContains 2 Other && HasTrait Music","{",
                            "If MyTurn","{","GainPower 4000","}","}"],"GiveSelf")
        e.recompute_static()
        self.assertEqual(a.power(),4000)
        a.pos="Rest"
        e.gs.phase="Attack"
        e.recompute_static()
        self.assertEqual(a.power(),4000)
        self.assertNotIn(a,[c for _,c in e.attackers(p)])
        e.gs.turn=1
        e.recompute_static()
        self.assertEqual(a.power(),0)
        e.gs.turn=0
        e.gs.move(a,p.stage["leftback"])
        e.recompute_static()
        self.assertEqual(a.power(),4000)
        e.gs.move(t,p.wr)
        e.recompute_static()
        self.assertEqual(a.power(),0)

    def test_hand_and_menu(self):
        e,p,a,b,t,_=fixture(["If Compare ClimaxInWaitingRoom 2 OrLess || If Compare ClimaxInWaitingRoom 6 OrMore",
                             "{","LoseLevel 1","}"],"InHand")
        e.gs.move(a,p.hand)
        a.card.level=1
        def allowed():
            menu=e.legal_main_actions(p)
            req=dict(t="main_action",acts=menu,cards=[{}]*len(menu),p=1)
            return any(x.kind=="play_char" and x.instance==a.uid for x in arena.enumerate_actions(e,req))
        self.assertTrue(allowed())
        for i in range(3):
            e.gs.move(e.gs.spawn(Card(id=str(i),cat="Climax"),0),p.wr)
        self.assertFalse(allowed())
        self.assertEqual(a.level(),1)
        for i in range(3,6):
            e.gs.move(e.gs.spawn(Card(id=str(i),cat="Climax"),0),p.wr)
        self.assertTrue(allowed())

    def test_memory_cost_and_marker(self):
        e,p,a,b,t,_=fixture(["If Not CardNamePlayedThisTurn same && NameEquals same",
                             "{","ChangeCost -1","}"],"MemoryGiveHand")
        e.gs.move(a,p.memory)
        e.gs.move(t,p.hand)
        t.card.cost=1
        e.hand_continuous(p)
        self.assertEqual(t.cost(),0)
        self.assertTrue(e.can_play(p,t))
        p.played_names.add("same")
        e.hand_continuous(p)
        self.assertEqual(t.cost(),1)
        self.assertFalse(e.can_play(p,t))
        e,p,a,b,t,_=fixture(["If HasTrait Music","{","GainPower 500","}"],"MarkerGiveOwner")
        e.gs.attach_marker(a,t,face_up=True)
        e.recompute_static()
        self.assertEqual((t.power(),b.power()),(1000,500))
        e.gs.move(a,p.wr)
        e.recompute_static()
        self.assertEqual(t.power(),500)

    def test_no_supported_prefix_or_grant(self):
        for body in (["If Unknown","{","GainPower 1000","}"],
                     ["GainPower 1000","GainEffect","{","}"],["GainPower X"],
                     ["GainSpecialEffect CannotAttack"],["GainSpecialEffect CannotMove"]):
            e,p,a,*_=fixture(body,"GiveSelf")
            e.recompute_static()
            self.assertFalse(e.continuous)
            self.assertTrue(any(" static " in k and v for k,v in e.rule_audit.items()))
            if body==["GainSpecialEffect CannotAttack"]:
                self.assertNotIn(a,[c for _,c in e.attackers(p)])
            if body==["GainSpecialEffect CannotMove"]:
                self.assertFalse(any(x["kind"]=="move" and "left" in (x["slot"],x["destination"])
                                     for x in e.legal_main_actions(p)))

    def test_cached_result_and_inputs(self):
        for mutation in ("value","filter","grant","recipient"):
            e,p,a,b,t,_=fixture(["If Other && HasTrait Music","{","GainPower 1000","}"])
            e.recompute_static()
            if mutation=="value":
                t.static_bonus["power"]+=1
            elif mutation=="filter":
                t.card.traits=()
            elif mutation=="grant":
                t.static_grants.append(Block("Auto","A",[]))
            else:
                a.zone.cards[0],b.zone.cards[0]=b,a
            with self.assertRaisesRegex(ValueError,"continuous: cache"):
                e.recompute_static()

    def test_conditions_and_contributions(self):
        for amount in (0,999,2000):
            e,p,a,*_=fixture(["GainPower 1000"],"GiveSelf")
            with patch.object(e.fx,"_numeric",side_effect=lambda *_:a.static_bonus.update(power=amount)):
                with self.assertRaisesRegex(ValueError,"continuous: numeric total"):
                    e.recompute_static()
        e,*_=fixture(["If MyTurn","{","GainPower 1000","}"],"GiveSelf")
        with patch("effects.EffectRuntime.cond",return_value=False):
            with self.assertRaisesRegex(ValueError,"continuous: condition or path"):
                e.recompute_static()

    def test_reset_and_source(self):
        e,p,a,b,t,_=fixture(["GainPower 1000"],"GiveSelf")
        sweep=cg.Sweep(e)
        sweep.cleared(a)
        with self.assertRaisesRegex(ValueError,"continuous: target set"):
            sweep.start(a.card.blocks[0].body,a,p,[t],"test")
        with self.assertRaisesRegex(ValueError,"continuous: scope"):
            sweep.start(a.card.blocks[0].body,a,e.gs.players[1],[a],"test")
        e.gs.cards_by_uid[a.uid]=t
        with self.assertRaisesRegex(ValueError,"continuous: source"):
            e.recompute_static()

    def test_stale_and_missing(self):
        e,p,a,b,t,_=fixture(["GainPower 1000"],"GiveSelf")
        e.recompute_static()
        with self.assertRaisesRegex(ValueError,"continuous: reset"):
            cg.Sweep(e).cleared(a)
        a.static_bonus.clear()
        sweep=cg.Sweep(e)
        for c in sweep.members:
            sweep.cleared(c)
        with self.assertRaisesRegex(ValueError,"continuous: missing contribution"):
            sweep.close()

    def test_no_timed_suppression(self):
        e,p,a,b,t,_=fixture(["GainPower 1000"],"GiveSelf")
        a.timed_bonuses.append(("power",100,2))
        original=e.fx._numeric
        def broken(*args):
            original(*args)
            a.timed_bonuses.clear()
        with patch.object(e.fx,"_numeric",side_effect=broken):
            with self.assertRaisesRegex(ValueError,"continuous: temporary effect changed"):
                e.recompute_static()

    def test_same_count_changed_grant_and_active_isolation(self):
        e,p,a,b,t,_=fixture(["GainPower 1000"],"GiveSelf")
        a.timed_grants.append((Block("Cont","GiveSelf",["GainSoul 1"]),3))
        e.recompute_static()
        a.timed_grants[0][0].body[:]=["GainSoul 2"]
        with self.assertRaisesRegex(ValueError,"continuous: cache"):
            e.recompute_static()
        e._static_stamp=None
        list(e.fx.run(a.card.blocks[0].body,a,p,targets=[a]))
        e.recompute_static()
        self.assertEqual(sum(v for k,v in e.rule_audit.items() if " active " in k),1)

    def test_end_phase_invalidates_expired_timed_cont_grant(self):
        e,p,a,b,t,_=fixture(["GainPower 1000"],"GiveSelf")
        e.gs.turn_no=6
        e.gs.turn=p.idx
        a.timed_grants.append((Block("Cont","GiveSelf",["GainSoul 1"]),6))
        e._static_stamp=None
        e.recompute_static()
        self.assertEqual(a.static_bonus.get("soul"),1)
        # End phase expires timed_grants with expiry <= turn_no without moving any card.
        list(e.end_phase(p))
        self.assertEqual(a.timed_grants,[])
        self.assertNotIn("soul",a.static_bonus)
        # Subsequent cache hit must remain valid.
        e.recompute_static()
