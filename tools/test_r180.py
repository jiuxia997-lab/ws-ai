import unittest
from unittest.mock import patch
import numpy as np
import torch
from r180_data import OUT,old,r,read,PREV
from r180_model import public,matrix,batch,Hierarchy,choose
from r180_screen import record,count

sync = r.wire.sync


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old.init()
        cls.args = torch.load(OUT/"before-input.pt",weights_only=False)
        seed = read(OUT/"plan.json")["parts"]["dev"][0][0]
        cls.z = torch.load(PREV/"features"/f"{seed}.pt",weights_only=False)[0]

    @torch.inference_mode()
    def test_failure_and_retry(self):
        before = read(OUT/"before.json")
        lp = torch.tensor([before["lp"]])
        self.assertFalse(sync._valid_mass(self.args[0],lp))
        model = r._MODEL
        with patch.object(model,"policy_distribution",wraps=model.policy_distribution) as f:
            result = sync.distribution(model,*self.args)
            self.assertEqual(f.call_count,2)
        self.assertAlmostEqual(sum(result["probabilities"]),1,places=6)
        self.assertEqual(result["value"],before["value"])
        self.assertEqual(np.argmax(result["probabilities"]),lp.argmax().item())
        self.assertFalse(r.a.precise_hierarchy.get())

    def test_rejections(self):
        for allowed,logits,value,reason in [
            ([True],[0],np.nan,"nonfinite value"),([True],[np.nan],0,"nonfinite legal"),
            ([False],[-np.inf],0,"all blocked"),([True,False],[0,-30],0,"forbidden"),
            ([True],[0,1],0,"width")]:
            with self.assertRaisesRegex(ValueError,reason):
                sync._check_outputs(torch.tensor([logits]),torch.tensor(value),allowed)
        with self.assertRaisesRegex(ValueError,"dense mask"):
            sync.distribution(r._MODEL,*self.args[:-1],torch.zeros_like(self.args[-1]))

    def test_normal_and_bad_mass(self):
        n = len(self.args[-1])
        lp = torch.zeros(1,n).log_softmax(1)
        with patch.object(r._MODEL,"policy_distribution",return_value=(lp,None,None,torch.tensor(0.))) as f:
            self.assertEqual(sync.distribution(r._MODEL,*self.args)["probabilities"],lp.exp()[0].tolist())
            self.assertEqual(f.call_count,1)
        with patch.object(r._MODEL,"policy_distribution",return_value=(lp+1,None,None,torch.tensor(0.))):
            with self.assertRaisesRegex(ValueError,"invalid mass"):
                sync.distribution(r._MODEL,*self.args)

    def test_invariance(self):
        z = public(self.z)
        x,v,p = batch([z])
        model = Hierarchy(x.shape[2],16)
        perm = torch.arange(x.shape[1]-1,-1,-1)
        for a,b in zip(model(x,v,p),model(x[:,perm],v[:,perm],p[:,perm][:,:,perm])):
            torch.testing.assert_close(a[:,perm],b)
        np.testing.assert_equal(matrix(z),matrix(dict(z,seed=99,deck="?",values=None,choice=-1)))
        self.assertEqual(choose([(1,True,.5,.4),(2,True,.5,.4)],0,[0,0],"D"),0)

    def test_identity(self):
        z = dict(prior=np.array([.6,.3,.1]),allowed=[True]*3,ids=[0,1,2],raw=0,
                 keys=['{"target":1}','{"target":2}','{"target":3}'],cats=[6]*3,
                 choice=1,kind="clock",deck="",seed=1,number=2,high=True,
                 values=np.zeros((3,6)),blocks={"resources":np.zeros((3,43))})
        rows = [record(z,j) for j in range(3)]+[record(dict(z,choice=0,high=False),j) for j in (0,1)]
        self.assertEqual([a["out"] for a in rows],["stay","gain","third","kept","lost"])
        self.assertEqual(count(rows)["net"],0)
        self.assertEqual(record(dict(z,keys=["X","X","Y"]),1)["out"],"kept")


    def test_frozen_candidate_public_contract(self):
        from r180_candidate import Candidate
        from r179_raw import decision_inputs
        from r178_roots import replay
        from action_afterstate import public_view
        policy = Candidate()
        spec = read(OUT/"plan.json")["parts"]["dev"][0]
        rows = torch.load(PREV/"features"/f"{spec[0]}.pt",weights_only=False)
        by_number = {z["number"]:z for z in rows}
        seen = []
        def visit(a,frame,search):
            z = by_number[a["decision"]]
            if z["kind"] not in policy.ck["selected"]:
                self.assertEqual(policy.decide(public(z)),(z["raw"],None))
                return
            x = decision_inputs(frame,a,z["allowed"],"D",r._DB)
            j,y = policy.decide(x)
            self.assertEqual(j,policy.decide(public(z))[0])
            self.assertEqual(x["ids"],z["ids"])
            if x["raw"]<0:
                return
            n = len(x["ids"])
            x.update(raw=n-1-x["raw"],valid=x["valid"][::-1],
                base=x["base"][::-1].copy(),extra=x["extra"][::-1].copy(),
                blocks={k:v[::-1].copy() for k,v in x["blocks"].items()})
            rev,ry = policy.decide(x)
            self.assertEqual(j,n-1-rev)
            np.testing.assert_allclose(y,ry[::-1],atol=1e-5)
            seen.append(j)
        replay(spec,visit,project_view=public_view)
        self.assertTrue(seen)
