import unittest
from copy import deepcopy

import torch
import native_mixed as mix
from test_native_arena import frame_for_clock


class MixedTests(unittest.TestCase):
    def setUp(self):
        self.model = mix.arena.ArenaNet(["public-choice"]).eval()
        _, _, f = frame_for_clock()
        key = dict(session=f["session"], episode=1)
        self.row = dict(mix.native.infer(self.model, f), policy_sha256="fixture", isolated_probe=True)
        fallback = dict(key, event="fallback", seat=1, kind="mulligan", decision=0, reason="teacher_unsupported")
        self.trace = [dict(key, event="reset", isolated_probe=True, controlled_seat=1),
                      fallback, f, dict(key, event="execution", decision=2, seat=1, source="model",
                                        index=self.row["index"], action=self.row["action"]),
                      dict(key, event="terminal", winner="p2")]
        common = dict(key, kind="mulligan", seat=1, request=1)
        self.events = [dict(common, stage="choice", hand=[1,2,3,4,5], options=[1,2,3,4,5],
                            selected=[2], amount=-1),
                       dict(common, stage="move", origin_uid=2, uid=19, from_hand=True,
                            located=True, waiting=True, hand=[1,3,4,5], after=[19])]
        self.end = dict(episode=[f["session"], 1], last=2, terminated=True, truncated=False,
                        rejected=False, reason=None, reward=-1, training_eligible=False)

    def preview(self):
        return mix.preview(self.model, self.trace, [self.row], self.events, self.end,
                           seat=1, policy_sha="fixture")

    def test_embedding_no_grad(self):
        before = deepcopy(self.model.state_dict())
        out = self.preview()
        self.assertEqual(out["card_ids"], [1, 2])
        self.assertEqual(out["model_decisions"], [2])
        self.assertFalse(out["training_eligible"])
        self.assertNotIn("transitions", out)
        for name, param in self.model.named_parameters():
            self.assertTrue(torch.equal(before[name], param))
            self.assertIsNone(param.grad)

    def test_delegation_is_not_execution(self):
        self.events.pop()
        with self.assertRaises(ValueError):
            self.preview()

    def test_mismatches(self):
        for row, field, value in [
                (self.events[0], "selected", [7]), (self.events[1], "origin_uid", 3),
                (self.events[1], "waiting", False), (self.events[1], "request", 2),
                (self.trace[1], "kind", "target"), (self.trace[3], "seat", 2),
                (self.row, "mask", [True, False]), (self.row, "policy_sha256", "other"),
                (self.end, "truncated", True), (self.end, "reward", 1)]:
            with self.subTest(field=field):
                original, row[field] = row[field], value
                with self.assertRaises(ValueError):
                    self.preview()
                row[field] = original

    def test_marker_inside_open_request(self):
        self.trace[1], self.trace[2] = self.trace[2], self.trace[1]
        with self.assertRaises(ValueError):
            self.preview()

    def test_batch_rejects_padding(self):
        d = mix.arena.Decision(torch.zeros(4), torch.zeros(1, 2), 1, torch.zeros(1).long())
        with self.assertRaises(ValueError):
            mix.arena.prepare_update_batch(self.model, [(1, [d])])
