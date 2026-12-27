import unittest
from types import SimpleNamespace
import numpy as np
import torch
from r181_probe import StageNet, encode, OUT, read
from stage_relations import support,spatial


class StageTests(unittest.TestCase):
    def test_mask_gradient(self):
        torch.manual_seed(181)
        model = StageNet(4,2,1,"B")
        ids = encode(["","known","new"],{"known":2})
        self.assertEqual(ids.tolist(),[0,2,1])
        x = model.masked(torch.full((10000,),2))
        self.assertTrue(.28<(x==1).float().mean()<.32)
        self.assertEqual(model.masked(ids)[2],1)
        x = torch.full((64,3),2)
        out = model(torch.randn(64,3,4),torch.ones_like(x).bool(),
                    torch.eye(3).repeat(64,1,1),torch.randn(64,3,5,2),x)
        out[0].square().mean().backward()
        grad = model.card.weight.grad.abs().sum(1)
        self.assertTrue(grad[0]==0 and grad[1]>0 and grad[2]>0)
        model.eval()
        self.assertTrue(torch.equal(x,model.masked(x)))

    def test_no_dropout(self):
        net = StageNet(4,2,1,"A")
        ids = torch.tensor([0,1,2]*100)
        self.assertTrue(torch.equal(ids,net.masked(ids)))

    def test_assist_geometry(self):
        src = SimpleNamespace(blocks=[SimpleNamespace(label="Cont",arg="Assist",body=["GainPower 500"])])
        for s,dests in ((3,[0,1]),(4,[1,2]),(0,[])):
            for i in range(5):
                self.assertEqual(support(s,i,src,src,1)[1],.05 if i in dests else 0.)

    def test_mirror_and_swap(self):
        db = {"c":SimpleNamespace(blocks=[])}
        f = dict(me=dict(stage=["c"]+[""]*4,stage_pos=[0]+[None]*4),
            visible_stage=[dict(power=5500,level=1,soul=1)]+[None]*4,
            actions=[dict(kind="move",slot=0,destination=1)],cards=["c"],
            foes=[None,None,dict(power=6000),None,None])
        a,_ = spatial(f,[0],db)
        self.assertAlmostEqual(a[0,0,17],-.05)
        self.assertEqual(a[0,1,35+18],1)
        self.assertEqual(a[0,0,35+6],0)
        np.testing.assert_equal(a,spatial(dict(f,hidden=["x"],hand_uids=[99]),[0],db)[0])

    def test_candidate_permutation(self):
        net = StageNet(4,2,1,"B").eval()
        x,v,p = torch.randn(1,3,4),torch.ones(1,3).bool(),torch.eye(3)[None]
        s,i = torch.randn(1,3,5,2),torch.tensor([[2,0,1]])
        rev = net(x.flip(1),v,p,s.flip(1),i.flip(1))
        for a,b in zip(net(x,v,p,s,i),rev):
            torch.testing.assert_close(a,b.flip(1))

    def test_reserved(self):
        plan = read(OUT/"plan.json")
        self.assertEqual(plan["decks"]["reserved"],list(plan["decks"]["owner_supplied"]))
        for k in plan["decks"]["reserved"]:
            self.assertFalse(any(k in spec for part in plan["parts"].values() for spec in part))
