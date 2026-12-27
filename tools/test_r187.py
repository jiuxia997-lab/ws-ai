import copy
import unittest
from unittest.mock import patch
import torch
from r186_data import root, legal, r
from r186_net import features, models
from r187_search import create, prepare, legacy, budget
from r187_eval import contrast


class IncrementalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare()
        cls.z = root("dev",4000)

    def execute(self, name, reverse=False):
        z = self.z
        s = create(z["spec"],z["p"],name)
        s.reverse = reverse
        f = copy.deepcopy(z["frame"])
        pick,info = legacy.checked(s,f,z["prior"],z["view"])
        self.assertEqual(f,z["frame"])
        self.assertEqual(f.stage_state,z["frame"].stage_state)
        return s,pick,info

    def test_frozen(self):
        self.assertFalse(models["D"].training)
        self.assertTrue(all(not p.requires_grad for p in models["D"].parameters()))

    def test_margins(self):
        for scores,n in [([1,1.9,1.8],0),([1,2,2],1),([1,3,2.5],2)]:
            self.assertEqual(budget([1,2],scores,[0]),n)
        self.assertEqual(budget([], [1], [0]),0)

    def test_zero(self):
        with patch("r187_search.budget",return_value=0):
            a,i,x = self.execute("A")
            b,j,y = self.execute("E")
        self.assertEqual((a.proposed,i,x["scores"],a.branches),(b.proposed,j,y["scores"],b.branches))

    def test_prefix_worlds(self):
        a,_,x = self.execute("A")
        b,_,y = self.execute("D")
        self.assertEqual(b.proposed[:-2],a.proposed)
        self.assertTrue(set(b.proposed)<=set(legal(self.z["frame"])))
        self.assertEqual(len(set(b.proposed)),len(b.proposed))
        self.assertEqual(x["scores"],{j:y["scores"][j] for j in a.proposed})
        self.assertEqual(a.branches,[v for v in b.branches if v["index"] in a.proposed])

    def test_reverse(self):
        a,i,x = self.execute("C")
        b,j,y = self.execute("C",True)
        self.assertEqual((i,x["scores"]),(j,y["scores"]))
        key = lambda v:(v["index"],v["seed"])
        self.assertEqual(sorted(a.branches,key=key),sorted(b.branches,key=key))

    def test_permutation_uid(self):
        v,p = copy.deepcopy((self.z["view"],self.z["prior"]))
        ids = legal(self.z["frame"])
        def rank(indices):
            x = features(v,p,indices,r._DB)
            return models["D"](x[None],torch.ones(1,len(ids),dtype=torch.bool))[0]
        q = rank(ids)
        for obj in (v,v["me"],v["op"]):
            for k in ("hand_uids","stage_uids"):
                if k in obj:
                    obj[k] = [9999-i if isinstance(i,int) else i for i in obj[k]]
        for a in v["actions"]:
            for k in ("target","instance"):
                if isinstance(a[k],int):
                    a[k] = 9999-a[k]
        for obj,keys in ((v,("actions","cards","legal_costs")),(p,("categories","probabilities","candidates","mask"))):
            for k in keys:
                obj[k] = obj[k][::-1]
        torch.testing.assert_close(q,rank([len(v["actions"])-1-i for i in reversed(ids)]).flip(0))

    def test_game_resampling(self):
        rows = [dict(id=i,seed=int(i==2),regret=float(i<2),width=1,branches=6,ms=1) for i in range(3)]
        c = contrast(rows,[dict(x,regret=0.) for x in rows])
        self.assertEqual(c["ci"],[0.,1.])
        self.assertEqual(c["reduction"],2/3)

    def test_execution_constraints(self):
        z = root("dev",4002)
        f = copy.deepcopy(z["frame"])
        move = next(a for a in f["actions"] if a["kind"]=="move")
        pair = (move["slot"],move["destination"])
        for moves in (1,2):
            s = create(z["spec"],z["p"],"F")
            s.prior = z["prior"]
            s._moves_this_turn = moves
            s._last_move_pair = pair[::-1]
            proposed = s._propose_candidates(f,s.prior["probabilities"])
            for j in proposed:
                a = f["actions"][j]
                if a["kind"]=="move":
                    self.assertLess(moves,2)
                    self.assertNotEqual(set(pair),{a["slot"],a["destination"]})

    def test_budget_pairs(self):
        for a,b in ("CF","EG"):
            x,_,_ = self.execute(a)
            y,_,_ = self.execute(b)
            self.assertEqual(len(x.proposed),len(y.proposed))
            self.assertEqual(len(x.branches),len(y.branches))
