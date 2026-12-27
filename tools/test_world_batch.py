"""PERF-02 tests, using only the PERF-01 pinned development roots."""
import copy
import json
import unittest

import torch
import benchmark_world_batch as b


class SixWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        b.init("AB", True)
        cls.roots = b.bench.roots()

    def test_default_v4_and_serial_reference(self):
        run = b.run
        policy = run.POLICIES["v4"]
        for i, (spec, event, (frame, prior, _)) in enumerate(self.roots):
            seat = spec[4]
            args = (run._MODEL, run._DB, run._DECK_IDS[spec[seat]], run._DECK_IDS[spec[3-seat]])
            default = run.make_search(*args, policy)
            self.assertIsInstance(default, run.WorldChecked)
            self.assertTrue(default.batch.batch_values)
            idx, info = default.select_action(frame, prior)
            self.assertEqual(idx, event["index"])
            self.assertEqual(default.proposed, event["proposed"])
            self.assertEqual(default.branches, event["branches"])
            info.pop("elapsed_ms")
            self.assertEqual(json.loads(json.dumps(info)), {
                k: v for k, v in event["info"].items() if k != "elapsed_ms"})
            if i == 51:
                for head in ("actor", "critic"):
                    self.assertTrue(any(h == head and size > 1 for h, size in default.batch.counts))
                serial = run.make_search(*args, policy, backend="serial")
                self.assertIs(type(serial), run.CheckedSearch)
                self.assertEqual(serial.select_action(frame, prior)[0], idx)
                self.assertEqual(serial.branches, default.branches)
        self.assertEqual(len(self.roots), 100)

    def test_legacy_configuration_stays_serial(self):
        run = b.run
        v4 = run.POLICIES["v4"]
        for model, policy in ((object(), v4), (run._MODEL, run.POLICIES["v3"]),
                              (run._MODEL, dict(v4, max_cands=4)),
                              (run._MODEL, dict(v4, windows=v4["windows"][:-1]))):
            obj = run.make_search(model, run._DB, [], [], policy)
            self.assertIs(type(obj), run.CheckedSearch)
            self.assertEqual((obj.k_det, obj.max_cands), (policy["k"], policy["max_cands"]))
        with self.assertRaises(ValueError):
            run.make_search(run._MODEL, run._DB, [], [], v4, backend="unknown")

    def test_all_windows_and_reverse_order(self):
        for spec,event,data in self.roots[60:65]:
            with self.subTest(kind=event["kind"]):
                b.one((spec,event,data), "AB")
                groups = [event["branches"][i:i+6] for i in range(0,len(event["branches"]),6)]
                backwards = dict(event, branches=[v for g in reversed(groups) for v in g])
                from unittest.mock import patch
                with patch.object(b.Search, "reverse", True):
                    b.one((spec,backwards,data), "AB")
        self.assertFalse(b.check.errors)

    def test_public_entry_and_no_mutation(self):
        spec,event,(frame,prior,_) = self.roots[82]
        original = copy.deepcopy(frame)
        p = spec[4]
        net = b.run._MODEL
        before = {k:t.clone() for k,t in net.state_dict().items()}
        obj = b.wb.SixWorldSearcher(net,b.run._DB,b.run._DECK_IDS[spec[p]],b.run._DECK_IDS[spec[3-p]])
        idx,info = obj.select_action(frame,prior)
        self.assertEqual(event["index"],idx)
        self.assertEqual(event["info"]["scores"],json.loads(json.dumps(info["scores"])))
        self.assertEqual(frame,original)
        self.assertEqual(frame.stage_state,original.stage_state)
        self.assertTrue(all(torch.equal(before[k],v) for k,v in net.state_dict().items()))

    def test_actor_only_batch(self):
        b.batch.batch_values = False
        before = sum(n for (kind,_),n in b.batch.counts.items() if kind=="critic")
        try:
            b.one(self.roots[56],"A")
            self.assertEqual(before,sum(n for (kind,_),n in b.batch.counts.items() if kind=="critic"))
        finally:
            b.batch.batch_values = True

    def test_immediate_terminal_and_error(self):
        def finished(value):
            yield from ()
            if isinstance(value,Exception):
                raise value
            return value
        inputs = [1., -1., None, b.run.ls.CandidateMismatch("test"), 0., -1.]
        before = b.batch.counts.copy()
        self.assertEqual(inputs,b.batch.run([finished(x) for x in inputs]))
        self.assertEqual(before,b.batch.counts)

    def test_training_rejected(self):
        with self.assertRaises(ValueError):
            b.wb.cpu_model(copy.deepcopy(b.run._MODEL).train())

    def test_wide_menus(self):
        net = b.run._MODEL
        requests = {}
        with torch.inference_mode():
            for i,width in enumerate((1, 57, 3, 57, 1, 3)):
                requests[i] = dict(states=torch.zeros(1,net.state_dim),
                    candidates=torch.zeros(1,width,net.action_dim),
                    card_ids=torch.zeros(1,width,dtype=torch.long),
                    categories=torch.zeros(1,width,dtype=torch.long),
                    mask=torch.ones(1,width,dtype=torch.bool),
                    yesno_v1=None, actor_only=True, category_mix_eps=0.)
            result = b.batch.policy(requests)
        self.assertEqual(set(result),set(requests))
        self.assertFalse(b.check.errors)

    def test_independent_rows(self):
        # The frame contains only observer data. Verify no dependence on other rows.
        with torch.inference_mode():
            net = b.run._MODEL
            g = torch.Generator().manual_seed(1749000000)
            def request(width):
                return dict(states=torch.rand(1,net.state_dim,generator=g),
                    candidates=torch.rand(1,width,net.action_dim,generator=g),
                    card_ids=torch.zeros(1,width,dtype=torch.long),
                    categories=torch.zeros(1,width,dtype=torch.long),
                    mask=torch.ones(1,width,dtype=torch.bool),
                    yesno_v1=None,actor_only=True,category_mix_eps=0.)
            fixed = request(7)
            alone = b.batch.policy({0:fixed})[0]
            mixed = b.batch.policy({0:request(7),1:fixed,2:request(4),3:request(7)})[1]
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(alone[:3],mixed[:3])))
            self.assertFalse(b.check.errors)


if __name__ == "__main__":
    unittest.main()
