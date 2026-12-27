import copy
import unittest
import torch
from r186_data import OUT, r, init, read, tiers, root, legal, load
from r186_net import features, Proposal, models, create, legacy, example, loss


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init()
        cls.z = root("train",0)
        cls.ids = legal(cls.z["frame"])
        cls.x = features(cls.z["view"],cls.z["prior"],cls.ids,r._DB)

    def test_split(self):
        grid = read(OUT/"plan.json")["schedule"]
        held = set(sum(tiers().values(),[]))
        self.assertEqual(len({s[0] for g in grid.values() for s in g}),272)
        self.assertFalse(any(held.intersection(s[1:3]) for g in grid.values() for s in g))
        self.assertEqual(len({tuple(s[1:]) for s in grid["formal"]}),128)

    def test_equivariance(self):
        v,p = copy.deepcopy((self.z["view"],self.z["prior"]))
        for k in ("actions","cards","legal_costs"):
            v[k] = v[k][::-1]
        for k in ("categories","probabilities","candidates","mask"):
            p[k] = p[k][::-1]
        y = features(v,p,[len(v["actions"])-1-i for i in reversed(self.ids)],r._DB)
        torch.testing.assert_close(y.flip(0),self.x,atol=2e-6,rtol=1e-5)
        for n in (self.x.size(1),self.x.size(1)-3):
            net = Proposal(n)
            mask = torch.ones(1,len(y),dtype=torch.bool)
            torch.testing.assert_close(net(y[None],mask).flip(1),net(self.x[None],mask))

    def test_uid(self):
        v = copy.deepcopy(self.z["view"])
        def renumber(x):
            return 9999-x if isinstance(x,int) else x
        for obj in (v,v["me"],v["op"]):
            for k in ("hand_uids","stage_uids"):
                if k in obj:
                    obj[k] = list(map(renumber,obj[k]))
        for a in v["actions"]:
            for k in ("target","instance"):
                a[k] = renumber(a[k])
        self.assertNotEqual(v["hand_uids"],self.z["view"]["hand_uids"])
        torch.testing.assert_close(features(v,self.z["prior"],self.ids,r._DB),self.x)

    def test_unknown(self):
        v = copy.deepcopy(self.z["view"])
        v["cards"] = [{"id":"__unknown__"} if c else c for c in v["cards"]]
        self.assertTrue(torch.isfinite(features(v,self.z["prior"],self.ids,r._DB)).all())

    def test_prior_ablation(self):
        p = dict(self.z["prior"],probabilities=list(reversed(self.z["prior"]["probabilities"])))
        y = features(self.z["view"],p,self.ids,r._DB)
        torch.testing.assert_close(y[:,:-3],self.x[:,:-3])
        self.assertFalse(torch.equal(y,self.x))

    def test_mask(self):
        f = self.z["frame"]
        blocked = dict(f,sync=dict(f["sync"],moves=2))
        self.assertTrue(any(a["kind"]=="move" for a in f["actions"]))
        self.assertFalse(any(f["actions"][i]["kind"]=="move" for i in legal(blocked)))
        net = Proposal(self.x.size(1))
        mask = torch.ones(1,len(self.x),dtype=torch.bool)
        mask[0,-1] = False
        s = net(self.x[None],mask)
        self.assertLess(s[0,-1],-100)
        torch.testing.assert_close(s[:,:-1],net(self.x[None,:-1],mask[:,:-1]))

    def test_learning(self):
        net = Proposal(self.x.size(1))
        obj = loss(net,[example(0),example(1)])
        obj.backward()
        self.assertGreater(net.encode[0].weight.grad.norm(),0)

    def test_v4_compatibility(self):
        z = self.z
        for name in "ACDE":
            models["C"] = Proposal(self.x.size(1)-3)
            models["D"] = Proposal(self.x.size(1))
            search = create(z["spec"],z["p"],name,"D" if name=="D" else "C")
            legacy.checked(search,z["frame"],z["prior"],z["view"])
            base = load(OUT/"train/ref-0.pt")["v4"]
            self.assertEqual(base[0],search.proposed[0])
            self.assertTrue(set(search.proposed)<=set(self.ids))
            self.assertEqual(len(search.proposed),min(len(self.ids),len(base)+(name=="E")))
