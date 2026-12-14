import copy
import unittest

import arena
import effect_contracts as ec
import training_gate as g


class PublicEffects(unittest.TestCase):
    def payment(self, answer=True, eligible=True):
        body = ["PayCost SendFromWaitingRoomToBottom 1 Clock HasTrait Music",
                "{","TargetTop Deck 1","MoveCard Stock","}"]
        auto = arena.cards.Block("Auto","OnPlay",body)
        db = {"s":arena.cards.Card(id="s",blocks=[auto]),
              "m":arena.cards.Card(id="m",traits=("Music",) if eligible else ())}
        gs = g.ObservedState(db,[["s"]*5+["m"]*2,["s"]],seed=5)
        gs.moves = []
        p = gs.players[0]
        e = g.StrictEngine(gs,5)
        e.episode,e.rows = "test",[]
        c = gs.cards_by_uid[1]
        gs.move(c,p.stage["left"])
        c.played_from_hand_turn = gs.turn_no
        for i in (6,7):
            gs.move(gs.cards_by_uid[i],p.wr)
        game = e.fire("OnPlay",p,targets=[c],source=c)
        value = None
        while True:
            try:
                q = game.send(value)
            except StopIteration:
                break
            e.rows.append(dict(seq=len(e.rows)))
            value = answer if q["t"]=="yesno" else [1]
        return e.programs[0]

    def test_payment_paths(self):
        for accept,eligible,n in ((True,True,2),(False,True,0),(True,False,0)):
            tx = self.payment(accept,eligible)
            self.assertEqual(len(tx["moves"]),n)
            self.assertEqual(ec.prove(tx),"optional bottom clock and top stock")

    def test_parent_and_choice(self):
        tx = self.payment()
        for reason, mutate in [
            ("incomplete parent",lambda t:t.update(returned=False)),
            ("incomplete parent",lambda t:t.update(children=[2])),
            ("teacher ownership",lambda t:t["requests"][0].update(tx=2)),
            ("teacher ownership",lambda t:t["requests"].append(t["requests"][0])),
            ("target domain",lambda t:t["requests"][1].update(uids=[6])),
            ("target domain",lambda t:t["requests"][1].update(amt=0)),
            ("choice index",lambda t:t["requests"][1].update(answer=[])),
            ("choice index",lambda t:t["requests"][1].update(answer=[1,1])),
            ("confirmation",lambda t:t["requests"][0].update(answer=1)),
            ("payment branch",lambda t:t.update(paid=[False])),
            ("state delta",lambda t:t["moves"].pop()),
            ("state delta",lambda t:t["after"]["clock"].clear()),
            ("state delta",lambda t:t["after"]["hand"].append(6)),
            ("choice consumption",lambda t:t.update(targets=[7]))]:
            bad = copy.deepcopy(tx)
            mutate(bad)
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError,reason):
                ec.prove(bad)

    def test_decline_cannot_pay(self):
        tx = self.payment(False)
        tx["moves"].append([6,"wr","clock"])
        with self.assertRaisesRegex(ValueError,"state delta"):
            ec.prove(tx)

    def test_optional_domain(self):
        q = dict(t="choose",meta="search",pc=0,amt=1,opt=True,uids=[4,5],answer=[])
        self.assertEqual(ec.pick([4,5],0,[q],0,"search"),[])
        self.assertEqual(ec.pick([],0,[],0,"search"),[])
        with self.assertRaisesRegex(ValueError,"no mandatory target"):
            ec.pick([],1,[],0,"search")
        with self.assertRaisesRegex(ValueError,"target domain"):
            ec.pick([4,6],0,[q],0,"search")

    def test_rebind(self):
        tx = self.payment()
        tx["proof"]=ec.prove(tx)
        rows=[]
        for q in tx["requests"]:
            raw={k:q[k] for k in ("meta","amt","opt","uids","source","seat","pc","t")}
            rows.append(dict(seq=q["seq"],episode="test",parent=tx["id"],source="effect_teacher",
                             receipt=True,seat=1,t=q["t"],answer=copy.deepcopy(q["answer"]),moves=[],
                             effect_input=dict(raw,parent=tx["id"],source_uid=tx["source"])))
        rows[-1]["moves"]=copy.deepcopy(tx["moves"])
        r=dict(training_eligible=False,reasons=[],rows=rows,programs=[tx],job=dict(episode="test"),rules={})
        ec.review_teachers(r)
        for reason,mutate in [
                ("teacher link",lambda b:b["rows"][0].update(parent=5)),
                ("orphan teacher",lambda b:b.update(programs=[])),
                ("parent identity",lambda b:b["programs"].append(b["programs"][0])),
                ("teacher ownership",lambda b:b["programs"][0]["requests"][1].update(seq=0)),
                ("orphan teacher",lambda b:b["programs"][0].pop("proof")),
                ("teacher evidence",lambda b:b["rows"][1].update(answer=[0])),
                ("teacher evidence",lambda b:b["rows"][1]["effect_input"].update(pc=9)),
                ("teacher evidence",lambda b:b["rows"][1]["effect_input"].update(uids=[7,6])),
                ("teacher evidence",lambda b:b["rows"][1]["effect_input"].update(source_uid=6)),
                ("teacher moves",lambda b:b["rows"][1]["moves"].clear()),
                ("incomplete parent",lambda b:b["programs"][0].update(returned=False)),
                ("deleted program rejection",lambda b:b["programs"].append(
                    dict(id=2,episode="test",obligation="unverified program: test")))]:
            bad=copy.deepcopy(r)
            mutate(bad)
            bad["seal"]=g.digest(bad)
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError,reason):
                g.review(bad,bad["job"],None,None,None)
