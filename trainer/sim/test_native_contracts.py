import json
import unittest
import native_mixed as mix
import native_transactions as nt


class TeacherContracts(unittest.TestCase):
    def test_explanations_are_consumed_once(self):
        key = dict(session="run",episode=1,seat=1)
        trace = [dict(key,event="reset"),dict(key,event="fallback",decision=0,kind="target",
                                              reason="teacher_unsupported"),dict(key,event="terminal")]
        proof = dict(key,offset=1,window=1,parent=2,kind="target")
        event = dict(key,offset=1,window=1,kind="target",cursor=1,phase="enter")
        log = "time WINDOW "+json.dumps(event)+"\ntime WINDOW "+json.dumps(dict(event,phase="return"))
        log += "\ntime MIXED_REJECT target_effect_unverified\ntime MIXED_END windows=1 pending=False"
        self.assertEqual(nt.unresolved(log,[proof]), [])
        self.assertEqual(mix.hand_offsets(trace,[proof]), [])
        self.assertEqual(mix.check_windows(trace,log,1,verified=[proof]), {"verified_target":1})
        for bad in ([proof,proof],[dict(proof,seat=2)],[dict(proof,window=2)]):
            with self.assertRaises(ValueError):
                nt.unresolved(log,bad)
        self.assertEqual(nt.unresolved(log+"\ntime MIXED_REJECT unknown",[proof]), ["unknown"])
        trace.insert(2,dict(trace[1]))
        self.assertEqual(mix.hand_offsets(trace,[proof]), [2])
        with self.assertRaises(ValueError):
            mix.check_moves([trace[2]],[],[2])

    def test_swap_requires_live_pair_and_legality(self):
        a = dict(kind="swap",seq=5,session="s",episode=1,seat=1,turn=2,phase="Main",
                 cards=[7,8],slots=["LC","MC"],legal=True,offset=6)
        b = dict(a,kind="swap_return",seq=6,request=5,cards=[8,7])
        self.assertEqual(nt.swap_contract(a,b),"occupied")
        for bad in [dict(a,legal=False),dict(a,cards=[7,9]),dict(a,offset=5)]:
            with self.assertRaises(ValueError):
                nt.swap_contract(bad,b)

    def test_queue_same_template_different_object(self):
        item = dict(ref=10,source=4,ability=8)
        order = dict(seq=1,options=[item,dict(item,ref=11)],selected=10,pool=[10,11])
        dispatch = dict(seq=2,item=item,chosen=10,pool=[10,11])
        entry = dict(seq=3,item=item,effect=3)
        done = dict(seq=4,item=item)
        drain = dict(seq=5,pool=[11])
        opened = {3:dict(kind="effect",id=3,source=4,ability=8,lines=["x"])}
        ends = {3:dict(unchanged=True,line=1)}
        self.assertEqual(nt.order_contract(order,dispatch,entry,done,drain,opened,ends),3)
        for wrong in [dict(entry,seq=1),dict(entry,item=dict(item,source=5)),dict(entry,item=dict(item,ref=11))]:
            with self.assertRaises(ValueError):
                nt.order_contract(order,dispatch,wrong,done,drain,opened,ends)
