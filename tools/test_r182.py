import unittest
import numpy as np
from r182_position import groups,proposal,quality
from r182_screen import select,record,data
from r182_position import actions


class PositionTests(unittest.TestCase):
    def test_identity(self):
        acts = [dict(kind="play_char",instance=i,slot=j) for i,j in [(2,0),(3,1),(2,1),(2,2)]]
        ok = [True,True,True,False]
        self.assertEqual(list(groups(acts,ok)),[[0,2]])
        self.assertEqual(proposal([1,9,3,11],acts,ok,0)[:2],(2,2.))
        self.assertEqual(proposal([1,9,1,11],acts,ok,0)[0],0)
        self.assertEqual(proposal([1,9,3,11],acts,ok,-1)[0],-1)

    def test_quality(self):
        for x,grade in [(np.ones(6)*.1,"stable"),(np.zeros(6),"weak"),
                        (np.array([1.,1.,-1.,1.,-1.,0.]),"sensitive")]:
            self.assertEqual(quality(x),grade)
            self.assertEqual(quality(-x),grade)

    def test_permutation(self):
        acts = [dict(kind="play_char",instance=15,slot=i) for i in range(3)]
        for perm in ([2,0,1],[1,2,0],[0,1,2]):
            scores = np.array([0.,1.,2.])[perm]
            menu = [dict(acts[j],instance=9000) for j in perm]
            j,_,_ = proposal(scores,menu,[True]*3,perm.index(0))
            self.assertEqual(perm[j],2)

    def test_no_gain_abstains(self):
        z = next(z for z in data("dev") if z["raw"]==z["choice"] and
                 any(z["raw"] in ids for ids in groups(actions(z),z["valid"])))
        i = z["raw"]
        j = next(j for ids in groups(actions(z),z["valid"]) if i in ids for j in ids if j!=i)
        cut,_ = select([(record(z,i),record(z,j),.4,True,None)])
        self.assertGreaterEqual(cut,.4)
