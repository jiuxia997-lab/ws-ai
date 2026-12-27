"""Known-action and observer invariants on the R179 inference path."""
import copy
import json
import tracemalloc
import unittest
from time import perf_counter_ns

import numpy as np
import torch
from r179_plan import old,r,OUT,read,write,PARTS,BASE
from r179_raw import decision_inputs,Policy,decode
from r178_roots import replay
from action_afterstate import afterstates,public_view,payment


class AfterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old.init()
        cls.examples = []
        spec = PARTS["dev"][0]
        stored = torch.load(OUT/"features"/f"{spec[0]}.pt",weights_only=False)
        def visit(z,f,search):
            row = stored[len(cls.examples)]
            x = decision_inputs(f,z,row["allowed"],"D",r._DB)
            assert x["ids"]==row["ids"]
            for k in ("context","base","extra"):
                np.testing.assert_allclose(x[k],row[k])
            for k,v in x["blocks"].items():
                np.testing.assert_array_equal(v,row["blocks"][k])
            cls.examples.append((z,f))
        replay(spec,visit,project_view=public_view)

    def test_hidden_and_instance(self):
        for z,f in self.examples:
            before = copy.deepcopy(dict(f))
            baseline = afterstates(f,r._DB)
            self.assertEqual(before,dict(f))
            before["op"]["hand"] = ["hidden"]
            for p in ("me","op"):
                before[p].update(known_stock=["hidden"],known_deck=["unknown"],
                    stage_markers=[[None]],face_down=["secret"])
            before["hand_uids"] = [100000-i for i in before["hand_uids"]]
            for act in before["actions"]:
                for key in ("instance","target"):
                    if act.get(key) is not None:
                        act[key] = 100000-act[key]
            for k,v in afterstates(before,r._DB).items():
                np.testing.assert_array_equal(v,baseline[k])

    def test_order_and_wire(self):
        for _,f in self.examples:
            original = afterstates(f,r._DB)
            wire = json.loads(json.dumps(dict(f)))
            for k in ("actions","cards","legal_costs"):
                wire[k].reverse()
            for k,x in afterstates(wire,r._DB).items():
                np.testing.assert_array_equal(original[k],x[::-1])

    def test_unknown_and_cost(self):
        frame = copy.deepcopy(dict(self.examples[0][1]))
        frame["me"]["hand"] = ["UNK"]*frame["me"]["hnd"]
        for c in frame["cards"]:
            if c:
                c["id"] = "UNK"
        for x in afterstates(frame,r._DB).values():
            self.assertTrue(np.isfinite(x).all())
        self.assertEqual(payment({"kind":"play_char"},3,1,4)[:3],(1,1,1))
        act = {"kind":"use_act","ability":{"semantic":{"cost":"1 RestSelf"}}}
        self.assertEqual(payment(act,0,None,4)[:4],(1,1,1,1))
        act["ability"]["semantic"]["cost"] = "1 OR 2"
        self.assertEqual(payment(act,0,None,4)[:3],(0,4,0))

    def test_raw_only(self):
        policy = Policy(OUT/"candidate.pt")
        self.assertEqual(policy.ck["parent"],r.digest(BASE))
        for z,f in self.examples:
            if z["kind"] not in policy.ck["selected"]:
                self.assertEqual(policy.decide({"kind":z["kind"],"raw":0}),(0,None))
                continue
            clean = {k:z[k] for k in ("state","candidates","categories","probabilities","kind")}
            allow = [True]*len(f["actions"])
            x = decision_inputs(f,clean,allow,policy.ck["selected"][z["kind"]],r._DB)
            idx,_ = policy.decide(x)
            pick,prob = decode(clean["probabilities"],allow,x["ids"],idx)
            self.assertAlmostEqual(float(prob.sum()),1.)
            self.assertTrue(allow[pick])
            self.assertAlmostEqual(float(prob[pick]),float(prob.max()))

    def test_cost_profile(self):
        elapsed = []
        for _,frame in self.examples:
            start = perf_counter_ns()
            afterstates(frame,r._DB)
            elapsed.append((perf_counter_ns()-start)/1000)
        tracemalloc.start()
        for _,frame in self.examples:
            afterstates(frame,r._DB)
        _,peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print("feature us mean/median/p95",np.mean(elapsed),np.quantile(elapsed,[.5,.95]),"peak",peak)
        self.assertGreater(peak,0)


if __name__=="__main__":
    unittest.main()
