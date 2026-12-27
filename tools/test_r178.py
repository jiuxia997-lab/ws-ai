"""Public-input invariants and independent checks of the fixed-root experiment."""
from collections import Counter
import copy
import json
import unittest

import numpy as np
import torch
from r178_roots import r, old, OUT, PARTS, replay, BASE, a, winner
from action_relations import relations


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old.init()
        cls.frames = {}
        def save(z,frame,search):
            cls.frames.setdefault(z["kind"],(frame,search))
        replay(PARTS["train"][0],save)

    def test_hidden_and_identity(self):
        for frame,_ in self.frames.values():
            baseline = relations(frame,r._DB)
            f = copy.deepcopy(dict(frame))
            for view in ("me","op"):
                f[view].update(unknown_stock=["secret"],unknown_deck=["secret"],
                               stage_markers=[[None]]*5,face_down=["secret"])
                f[view]["known_stock"] = [None]*f[view]["stk"]
            f["op"]["hand"] = ["secret"]*f["op"]["hnd"]
            for item in f["actions"]:
                for k in ("target","instance"):
                    if item.get(k) is not None:
                        item[k] += 100000
            np.testing.assert_array_equal(relations(f,r._DB),baseline)

    @torch.inference_mode()
    def test_public_projection_and_real_rng(self):
        spec = PARTS["train"][0]
        gs = r.ls.TrackedState(r._DB,[r._DECKS[k] for k in spec[1:3]],seed=spec[0])
        gs.moves = []
        eng = r.g.StrictEngine(gs,spec[0],deck_reorder=True)
        eng.slot_enabled = eng.clock_audit = True
        eng.protected_seats = {1,2}
        eng.rule_audit,eng.rows,eng.episode = Counter(),[{"seq":0}],"r178-test"
        eng.attack_observer = lambda *_: None
        gen = eng.play_game(first_player=spec[3]-1)
        req = next(gen)
        while req["t"]!="clock":
            driver = a.ArenaDriver(eng,r._MODEL,torch.Generator().manual_seed(178),
                record=False,greedy=True,model_decisions=a.ZERO_TEACHER_SCOPE)
            ans,src = r.traced_answer(driver,req)
            self.assertIn(src,("model","forced"))
            eng.rows.append({"seq":len(eng.rows)-1})
            req = gen.send(ans)
        seat = req["p"]
        own,opp = r._DECK_IDS[spec[seat]],r._DECK_IDS[spec[3-seat]]
        search = r.make_search(r._MODEL,r._DB,own,opp,old.POL)
        def project():
            return r.project(eng,req,a.enumerate_actions(eng,req),1,search)[0]
        frame = project()
        snap = r.snapshot(gs)
        x = relations(frame,r._DB)
        self.assertEqual(r.snapshot(gs),snap)
        np.testing.assert_array_equal(x,relations(json.loads(json.dumps(frame)),r._DB))
        with r.perturb(eng,req,Counter(),include_faces=True):
            np.testing.assert_array_equal(x,relations(project(),r._DB))
        worlds = [r.ls.reconstruct_game_state(r._DB,frame,own,opp,k) for k in (1780000001,1780000011)]
        self.assertNotEqual(worlds[0][1].rng.getstate(),worlds[1][1].rng.getstate())
        self.assertNotEqual(*[tuple(c.id for c in state.players[idx].deck.cards)
                              for state,_,idx in worlds])

    def test_menu_and_unknown(self):
        for frame,_ in self.frames.values():
            f = copy.deepcopy(dict(frame))
            f["actions"].reverse()
            f["cards"].reverse()
            np.testing.assert_allclose(relations(frame,r._DB),relations(f,r._DB)[::-1],atol=1e-5)
            for c in f["cards"]:
                if c:
                    c["id"]="UNKNOWN-R178"
            self.assertTrue(np.isfinite(relations(f,r._DB)).all())

    def test_same_semantics(self):
        frame = copy.deepcopy(dict(next(iter(self.frames.values()))[0]))
        x,y = r.cards.Card("x",name="one"),r.cards.Card("y",name="two")
        f = dict(frame,t="clock",actions=[dict(kind="clock")]*2,cards=[dict(id="x"),dict(id="y")])
        v = relations(f,{"x":x,"y":y})
        np.testing.assert_array_equal(v[0],v[1])

    def test_frozen_parent_and_recount(self):
        self.assertEqual(r.digest(BASE),old.r.digest(old.BASE))
        self.assertTrue(r.wb.supports_v4(r._MODEL))
        stability = old.read(OUT/"stability.json")
        counts = Counter()
        for line in (OUT/"roots.jsonl").read_text().splitlines():
            z = json.loads(line)
            self.assertEqual(len(z["runs"]),8)
            if z["label"]!="high":
                continue
            ids,p = z["ids"],z["prob"]
            raw = z["raw"]
            for group in z["runs"][:4]:
                q = {k:sum(v)/6 for k,v in zip(ids,group)}
                best = max(ids,key=lambda i:q[i]+.001*p[i])
                if q[best]-q[raw]<.015:
                    best = raw
                counts[z["kind"]] += best==z["choice"]
        for k in old.POL["windows"]:
            self.assertAlmostEqual(counts[k]/160,stability[k]["label"]["high"]["reproduce"])


if __name__=="__main__":
    unittest.main()
