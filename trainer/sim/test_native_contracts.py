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

    def test_attack_joint_receipt(self):
        a = dict(kind="attack_choice", instance=3, source="mid", slot=1)
        rows = [dict(event="decision", decision=3, t="attack_choice", p=1),
                dict(event="decision", decision=4, t="attack_mode", p=1),
                dict(event="execution", decision=3, action=a),
                dict(event="execution", decision=4, action=dict(a, kind="direct"))]
        mix.attack_pair(rows)
        for bad in (rows[:3], rows[:2]+rows[2:][::-1], rows[:3]+[dict(rows[3],action=dict(a,kind="direct",instance=4))],
                    [rows[0],dict(rows[1],p=2)]+rows[2:]):
            with self.assertRaises(ValueError):
                mix.attack_pair(bad)

    def test_nested_add_requires_actual_move(self):
        row = dict(call=23,line=3,offset=160,window=8,options=[11,17],selected=17)
        choices = {159:dict(kind="target",window=8,id=23,at=3,seq=54,offset=160,
                            options=[11,12,17],selected=[17])}
        moves = {27:dict(parent=23,kind="move",source=17,to="hand",seq=57,id=27)}
        ends = {23:dict(state=dict(hand=[17])),27:dict(located=True)}
        self.assertEqual(nt.nested_contract(row,choices,moves,ends),17)
        for bad in (dict(row,selected=11),dict(row,line=4),dict(row,call=25)):
            with self.assertRaises(ValueError):
                nt.nested_contract(bad,choices,moves,ends)
        with self.assertRaises(ValueError):
            nt.nested_contract(row,choices,{},ends)

    def test_passive_requires_exact_program_and_branch_witness(self):
        def check(key, checks):
            a = dict(zip(("template","ordinal","hash"),key),offset=5,source=1,state={})
            nt.passive_branch([], a, {}, checks, {})
        with self.assertRaisesRegex(ValueError, "unknown passive"):
            check(("OSK/S133-061",1,"0"*64),[])
        with self.assertRaisesRegex(ValueError, "check sequence"):
            check(next(k for k,v in nt.PASSIVE.items() if v == "search"),[])
        with self.assertRaisesRegex(ValueError, "missing parent proof"):
            check(next(k for k,v in nt.PASSIVE.items() if v == "standby"),[])
