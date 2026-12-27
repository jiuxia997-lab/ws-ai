import unittest
from step0_strength import schedule
from step0_stats import exact, holm, comparison


class StepZero(unittest.TestCase):
    def test_design(self):
        grid = schedule()
        self.assertEqual(len(set(tuple(s[1:]) for s in grid["formal"])),128)
        self.assertEqual(len({s[0] for v in grid.values() for s in v}),192)

    def test_sign(self):
        self.assertEqual(exact(0,0),1)
        self.assertEqual(exact(0,6),.03125)
        self.assertEqual(exact(4,3),1)

    def test_holm(self):
        self.assertEqual(holm(dict(a=.03,b=.04)),dict(a=.06,b=.06))
        self.assertEqual(holm(dict(a=.01,b=.04)),dict(a=.02,b=.04))

    def test_paired_contrast(self):
        def pair(winners):
            return [dict(spec=[0,"a","b",1],seat=i+1,winner=x) for i,x in enumerate(winners)]
        a = comparison(pair([0,1]),pair([1,0]))
        self.assertEqual(a["ci"],[1,1])
        self.assertEqual(a["pair_delta"],[2])
