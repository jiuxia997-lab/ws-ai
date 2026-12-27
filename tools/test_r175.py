"""Regression on actual R175 menus, plus isolated masking/identity checks."""
import unittest
import dataclasses

import torch
from r175_generalist import a, BASE, OUT, r, read, route
from r175_fit import batch, dataset, load, loss, target


class TestR175(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load(BASE)
        cls.groups = dataset("smoke")

    def test_partial_mass(self):
        row = dict(probabilities=[.2,.5,.3],proposed=[0,1],choice=0,confidence=.8)
        y = target(row)
        self.assertEqual(float(y[2]),float(torch.tensor(.3)))
        self.assertAlmostEqual(float(y.sum()),1.,places=6)
        self.assertGreater(float(y[1]),0.)

    def test_routes_and_gradients(self):
        checks = read(OUT/"checks.json")
        self.assertEqual(len(self.groups),4)
        for g,rows in self.groups.items():
            self.assertGreater(checks[str(g)]["grad_norm"],0)
            for z in rows:
                self.assertEqual(route(self.model,z),g)
            args,y,w = batch(rows[:8])
            _,lp,v = loss(self.model,(args,y,w))
            rev = {k:x if k=="states" else x.flip(1) for k,x in args.items()}
            _,other,value = loss(self.model,(rev,y.flip(1),w))
            torch.testing.assert_close(lp,other.flip(1))
            torch.testing.assert_close(v,value)

    def test_mixed_route(self):
        z = dict(self.groups[min(self.groups)][0])
        z["categories"] = list(z["categories"])
        z["categories"][-1] = a.CATEGORY_INDEX["clock_skip"]
        called = []
        handles = [h.register_forward_hook(lambda *args,i=i: called.append(i))
                   for i,h in enumerate(self.model.group_adapters)]
        try:
            with torch.inference_mode():
                loss(self.model,batch([z]))
            self.assertEqual(called,[route(self.model,z)])
        finally:
            for h in handles:
                h.remove()

    def test_uid_and_unknown(self):
        from state import GameState
        from cards import Card
        from rules import Engine
        gs = GameState({},[[],[]])
        eng = Engine(gs,None)
        c = gs.spawn(Card("unknown-r175",power=3000),0)
        gs.move(c,gs.players[0].hand)
        req = dict(t="clock",p=1,opt=1,uids=[c.uid])
        acts = a.enumerate_actions(eng,req)
        def encode(xs):
            return a.observe(eng,req,xs,feature_schema_version=3)[1]
        before = encode(acts)
        after = encode([dataclasses.replace(x,instance=9999) for x in acts])
        self.assertTrue(torch.equal(before,after))
        self.assertEqual(self.model.card_lookup.get(c.card.id,0),0)
        self.assertFalse(torch.equal(before[0],before[1]))


if __name__=="__main__":
    unittest.main()
