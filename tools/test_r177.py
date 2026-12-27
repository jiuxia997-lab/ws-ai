"""Fast checks on R177 inputs and the frozen operating point."""
import unittest
import numpy as np
from r177_gate import features, OUT, GROUPS, CONFIG, read, r
from r177_metrics import curve, grade, measure


class GateTests(unittest.TestCase):
    def test_permutation_and_tie(self):
        x = np.arange(24,dtype=np.float32).reshape(3,8)
        p = np.array([.45,.1,.45])
        cats = np.array([1,0,2])
        def example(ix):
            return features([.2,.5],x[ix],cats[ix],p[ix],"main_action")
        np.testing.assert_allclose(example([0,1,2]),example([2,0,1]),atol=1e-6)

    def test_tie_curve_ignores_uncertain(self):
        self.assertEqual(curve(np.array([1,0,-1]),np.array([.3,.99,.3])),(.5,.5))

    def test_precision_at_recall(self):
        meta = np.array([(1,1)]*6+[(2,0),(3,-1)],dtype=[("seed",int),("label",int)])
        stat = measure(meta,np.array([1,0,0,0,0,0,1,0]),.5)
        self.assertIsNone(stat["precision_at_recall20"])
        self.assertEqual(stat["all_precision"],.5)
        self.assertEqual(grade(stat),"D")

    def test_split(self):
        plan = read(OUT/"plan.json")
        self.assertEqual(plan["config"],CONFIG)
        seeds = [x[0] for split in plan["splits"].values() for x in split]
        self.assertEqual(len(seeds),len(set(seeds)))
        self.assertFalse(set(seeds).intersection(CONFIG["final_seeds"]))

    def test_independent_recount(self):
        report = read(OUT/("summary.json" if (OUT/"summary.json").exists() else "gate.json"))
        self.assertEqual(report["weights"],r.digest(OUT/"probes.pt"))
        with np.load(OUT/"diagnostic.npz") as data:
            m,s,c = data["meta"],data["scores"],data["cuts"]
        self.assertEqual(set(m["seed"]),{x[0] for x in report["plan"]["splits"]["diagnostic"]})
        for g,k in enumerate(GROUPS):
            ix = m["group"]==g
            cut = report["models"][k]["threshold"]
            self.assertTrue(np.all(c[ix]==cut))
            y = m["label"]
            pos,neg = s[ix & (y==1)],s[ix & (y==-1)]
            cmp = pos[:,None]-neg[None,:]
            expected = report["diagnostic"][k]
            self.assertAlmostEqual(float((cmp>0).mean()+.5*(cmp==0).mean()),expected["auc"])
            self.assertEqual(np.count_nonzero(pos>=cut),expected["tp"])
            self.assertEqual(np.count_nonzero(neg>=cut),expected["fp"])
            self.assertEqual(np.count_nonzero(s[ix]>=cut),expected["triggered"])
            self.assertEqual(sum(z["n"] for z in expected["by_deck"].values()),int(ix.sum()))


if __name__=="__main__":
    unittest.main()
