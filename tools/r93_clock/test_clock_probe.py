import unittest
from clock_probe import exposure, selection_exposure


class ClockTests(unittest.TestCase):
    vector=(1,2,3,4,3,5,1,0,0,1,0,0,0,1,0,0)

    def test_public_boundary(self):
        self.assertEqual(exposure(self.vector,1),'conditional')
        self.assertEqual(exposure(self.vector,2),'unflagged')
        self.assertEqual(exposure(self.vector[:5]+(6,)+self.vector[6:],1),'direct')
        self.assertEqual(exposure(self.vector[:4]+(2,)+self.vector[5:],1),'unflagged')
        self.assertEqual(exposure((0,)*16,1),'other')
        with self.assertRaises(ValueError):
            exposure(self.vector,True)

    def test_search_after_payment(self):
        req=dict(t='choose',meta='SearchDeck',amt=1,opt=True,uids=[77])
        self.assertEqual(selection_exposure('conditional',None,1),'no_request')
        for uid in [1,77,100]:
            self.assertEqual(selection_exposure('conditional',dict(req,uids=[uid]),1),'take_or_skip')
        self.assertEqual(selection_exposure('conditional',dict(req,opt=False),1),'mandatory')
        for change in [dict(meta='Discard'),dict(uids=[]),dict(uids=[1,2]),dict(opt=1)]:
            with self.assertRaises(ValueError):
                selection_exposure('conditional',dict(req,**change),1)
