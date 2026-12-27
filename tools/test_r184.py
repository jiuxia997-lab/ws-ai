import unittest
import numpy as np
from holdout_tiers import grouped,tiers
from r184_search import propose,eligible
from r184_metrics import confirmed


class Checks(unittest.TestCase):
    def test_mechanism(self):
        p,d = propose([0,1],range(8),["pass","move","move","move","move","move","replace","use_act"],
                      [1,.9,.8,.7,.6,.5,.4,.3])
        self.assertEqual(p,[2,3,4,5])
        self.assertTrue({6,7}<=set(d))
        self.assertEqual(len(set(d)),len(p))
        self.assertFalse(set(d)&{0,1})

    def test_move_guard(self):
        sync = dict(moves=1,last={"from":0,"to":1})
        self.assertFalse(eligible(dict(kind="move",slot=1,destination=0),sync))
        self.assertTrue(eligible(dict(kind="move",slot=1,destination=2),sync))
        self.assertFalse(eligible(dict(kind="move",slot=1,destination=2),dict(sync,moves=2)))

    def test_fixed_challenger(self):
        z = dict(pool=[0,1,2,3],base=[0,1],values=np.repeat(np.array([
            [0,.01,.1,.08],[0,.01,.01,.09],[0,.01,.08,.09]])[:,:,None],6,2))
        self.assertFalse(confirmed(z,[2,3]))
        self.assertTrue(confirmed(z,[3]))
        z["values"][1,1]=.1
        self.assertFalse(confirmed(z,[3]))

    def test_separate(self):
        self.assertEqual(set(tiers()["core_zero_id_overlap"]),{"bd2","anima","doro","wangxuan"})
        rows = [dict(spec=[j,x,y,1],valid=True,seat=1,winner=0)
                for j,(x,y) in enumerate([("anima","hyj"),("airen","gay"),("bd2","8shutuizi")])]
        summary = grouped(rows)
        self.assertEqual(summary["core_zero_id_overlap"]["games"],1)
        self.assertEqual(summary["mixed_tiers"]["games"],1)
        self.assertEqual(summary["auxiliary_near_duplicate"]["candidate_wins"],1)

    def test_archived_roots(self):
        import torch
        from r184_search import OUT,read
        from r184_metrics import records
        summary = read(OUT/"summary.json")
        used = set()
        for tag in ("natural","target"):
            found = 0
            for item in records(tag):
                self.assertTrue(item["valid"])
                pool,base = item["pool"],item["base"]
                self.assertEqual(item["values"].shape,(3,len(pool),6))
                self.assertTrue(np.isfinite(item["values"]).all())
                self.assertEqual(len(pool),len(set(pool)))
                for seed in item["seeds"]:
                    for s in range(seed+1,seed+7):
                        self.assertNotIn(s,used)
                        used.add(s)
                q = item["values"].mean(2)
                if len(pool)>len(base):
                    k = len(base)+q[0,len(base):].argmax()
                    found+=int(all(v[k]>=max(v[:len(base)])+.015 for v in q))
            key = "full" if tag=="natural" else "diverse"
            self.assertEqual(found,summary["searches"][tag][key]["confirmed"])
        failures = [z for f in (OUT/"failed-audit-shape").glob("*.pt")
                    for z in torch.load(f,weights_only=False)]
        self.assertEqual(len(failures),128)
        self.assertTrue(all(not z["valid"] and "too many values to unpack" in z["error"] for z in failures))
