"""Offline controls for replay, decoding, gradients and isolation."""
import unittest
import torch
from r176_protocol import Moves, OUT, read, BASE, load, old
from r176_rank import CFG, data, objective, pack


def move(i,j):
    return dict(kind="move",slot=i,destination=j)


class Tests(unittest.TestCase):
    def test_swaps_and_effects(self):
        m = Moves()
        act = dict(kind="use_act")
        m.commit(move(4,0))
        self.assertEqual(m.mask([move(0,4),move(4,0),act]),[False,False,True])
        m.commit(move(1,2))
        m.commit(move(0,4))
        self.assertFalse(m.mask([move(2,1)])[0])
        m.commit(act)
        self.assertEqual(m.mask([act,move(2,1)]),[True,True])

    def test_integration(self):
        smoke = read(OUT/"smoke.json")
        for g in [smoke["replay"],read(OUT/"branch-replay.json"),*smoke["games"]]:
            self.assertTrue(g["valid"])
            self.assertEqual(g["fb"],0)
            self.assertFalse(any("safety limit" in k for k in g["rules"]))
        self.assertGreater(smoke["audit"]["menus"],0)
        self.assertEqual(smoke["audit"]["top"],0)

    def test_whole_games(self):
        seeds = [x[0] for rows in CFG["splits"].values() for x in rows]
        self.assertEqual(len(set(seeds)),267)
        self.assertNotIn(1759210218,seeds)
        self.assertNotIn(1759240048,seeds)

    def test_real_routes_and_rank(self):
        model = load(BASE)
        rows = data("dev",model)
        for g in sorted({x["group"] for x in rows}):
            subset = [x for x in rows if x["group"]==g and x["high"]][:8]
            args,p,y,_,searched = pack(subset)
            self.assertTrue(torch.equal(y[~searched],p[~searched]))
            self.assertTrue(torch.allclose(model.policy_distribution(**args)[0].exp(),p,atol=2e-5))
            model.requires_grad_(False).zero_grad(set_to_none=True)
            head = model.group_adapters[g].requires_grad_(True)
            objective(model,subset,False).backward()
            self.assertTrue(any(v.grad.abs().sum()>0 for v in head.parameters()))
            self.assertTrue(all(v.grad is None for v in model.parameters() if not v.requires_grad))


if __name__=="__main__":
    unittest.main()
