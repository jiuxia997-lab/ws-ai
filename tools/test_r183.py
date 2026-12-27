import unittest
import numpy as np
import torch
from r183_value import Advantage,grade,features,decide
from r183_screen import OUT,read,load,verify


class Tests(unittest.TestCase):
    def test_sign_and_permutation(self):
        torch.manual_seed(183)
        net = Advantage(8,4)
        x,s = torch.randn(2,5,8),torch.randn(2,5,5,4)
        q,e = net(x,s)
        torch.testing.assert_close(q,-q.mT)
        torch.testing.assert_close(e,e.mT)
        self.assertTrue((e>0).all())
        for orig,rev in zip((q,e),net(x.flip(1),s.flip(1))):
            torch.testing.assert_close(orig.flip((1,2)),rev)

    def test_grades(self):
        examples = dict(tie=[0]*6,weak=[.009]*6,uncertain=[1,-1,1,-1,1,0],stable=[.1]*6)
        for expected,values in examples.items():
            self.assertEqual(grade(np.array(values)),expected)
            self.assertEqual(grade(-np.array(values)),expected)

    def test_mask_and_risk(self):
        q = np.array([[0.,-.1,-.1],[.1,0,0],[.1,0,0]])
        decide0 = lambda ok,e:decide(0,ok,[.7,.2,.1],q,np.full_like(q,e))
        self.assertEqual(decide0([True]*3,0),0)
        self.assertEqual(decide0([True,False,True],0),2)
        self.assertEqual(decide0([True,False,True],.3),0)
        self.assertEqual(decide0([False,True,True],0),0)

    def test_no_label_path(self):
        row = load(read(OUT/"plan.json"),"dev")[0]
        changed = dict(row,values=None,deck=None,seed=None,choice=-1,keys=None,high=None)
        for x,y in zip(features(row),features(changed)):
            np.testing.assert_array_equal(x,y)

    def test_ledger(self):
        summary = read(OUT/"summary.json")
        for tag in ("g1","g2"):
            rows = load(summary["plan"],tag)
            seq = read(OUT/f"{tag}-main.json")["R183"]
            gain,lost,delta = 0,0,0.
            for z,a in zip(rows,seq,strict=True):
                i,j,k = a["indices"]
                self.assertTrue(z["allowed"][j])
                self.assertEqual(i,z["ids"][z["raw"]])
                self.assertEqual(k,z["ids"][z["choice"]])
                gain+=int(j==k!=i)
                lost+=int(i==k!=j)
                delta+=float((z["values"][z["ids"].index(j)]-z["values"][z["raw"]]).mean())
            m = summary["results"][tag]["models"]["R183"]
            self.assertEqual((gain,lost),(m["gain"],m["lost"]))
            self.assertAlmostEqual(delta/len(rows),m["value"]["mean_delta"])
        self.assertEqual(verify()["protected"],85)
