import unittest
import numpy as np
import torch
from r185_roots import OUT,read,root,legal,tiers
from r185_policy import shortlist,checked,prepare,create
from r185_metrics import winner


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare()
        cls.roots = [root("dev",i) for i in range(128)]

    def test_design(self):
        grid = read(OUT/"plan.json")["schedule"]
        held = set(sum(tiers().values(),[]))
        self.assertEqual(len({s[0] for part in grid.values() for s in part}),168)
        self.assertFalse(any(held.intersection(s[1:3]) for part in grid.values() for s in part))
        self.assertEqual(len({tuple(x[1:]) for x in grid["formal"]}),128)

    def test_anchor(self):
        ids = shortlist([0,1,2],[0,1,2,3,4],["move","pass","use_act","replace","play_char"],
                        [.5,.3,.1,.08,.02],{0:-10,1:0,2:0,3:1,4:1})
        self.assertEqual(ids[:2],[0,1])
        self.assertEqual(len(set(ids)),4)
        self.assertEqual(winner([0,1],[.8,.2],{0:.2,1:.211},0),0)

    def test_main_limits(self):
        for name in "ABCD":
            ev = read(OUT/f"dev-{name}.json")
            for z,a in zip(self.roots,ev["rows"],strict=True):
                ids = legal(z["frame"])
                self.assertTrue(set(a["ids"])<=set(ids))
                self.assertLessEqual(len(a["ids"]),a["width"]+1)
                i = int(np.argmax(z["prior"]["probabilities"]))
                if i in ids:
                    self.assertIn(i,a["ids"])
                self.assertIn(a["pick"],a["ids"])

    def test_non_main(self):
        base = read(OUT/"dev-A.json")["rows"]
        for name in "BCD":
            for z,a,b in zip(self.roots,base,read(OUT/f"dev-{name}.json")["rows"],strict=True):
                if z["frame"]["t"]!="main_action":
                    self.assertEqual(a["scores"],b["scores"])
                    self.assertEqual(a["pick"],b["pick"])

    def test_d_adapter(self):
        self.assertTrue(any(x["changed_prior"] for x in read(OUT/"dev-D.json")["rows"]))

    def test_independent_seeds(self):
        used = set()
        for z in self.roots:
            ref = torch.load(OUT/"dev"/f"ref-{z['id']}.pt",weights_only=False)
            for seed in ref["seeds"]:
                worlds = set(range(seed+1,seed+7))
                self.assertFalse(worlds & used)
                used.update(worlds)
                self.assertGreater(seed,z["frame"]["decision"]*1009+z["frame"]["turn"]*37+6)
