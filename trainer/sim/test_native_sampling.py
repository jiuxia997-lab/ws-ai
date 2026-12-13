import unittest
from copy import deepcopy

import torch

import native_arena as wire
import native_mixed as mix
import native_sampling as sampling
import test_native_mixed as fixtures


class SamplingTests(unittest.TestCase):
    def setUp(self):
        example = fixtures.MixedTests()
        example.setUp()
        self.x = example
        self.row = sampling.Sampler(18).sample(example.trace[2], example.row)
        example.trace[3].update(index=self.row["index"], action=self.row["action"])
        for event in example.events:
            event.update(offset=1)
        example.events[0].update(deck=45, limit=-1, caller="FirstTurnDiscardStep")
        common = {k: example.events[0][k] for k in ("seat", "session", "episode", "request", "offset", "kind")}
        hand = [1, 3, 4, 5, 20]
        example.events.extend([dict(common, stage="draw", origin_uid=0, uid=20, deck=44, top=True,
                                    hand=hand, located=True),
                               dict(common, stage="return", deck=44, hand=hand, pending=0, end_offset=1)])

    def preview(self):
        x = self.x
        return mix.preview(x.model, x.trace, [self.row], x.events, x.end,
                           seat=1, policy_sha="fixture", sample_seed=18)

    def test_batch_and_loss_are_diagnostic(self):
        before = deepcopy(self.x.model.state_dict())
        result = self.preview()
        self.assertFalse(result["training_eligible"])
        self.assertIn("entropy", result["loss_preview"])
        self.assertEqual(result["model_decisions"], [2])
        for name, param in self.x.model.named_parameters():
            self.assertIsNone(param.grad)
            self.assertTrue(torch.equal(before[name], param))

    def test_candidate_version_rng_and_probability(self):
        for field, value in (("probability", -1), ("log_prob", 1), ("seed", 42), ("source", "forced"),
                             ("rng_before", ""), ("rng_after", ""), ("version", "greedy")):
            with self.subTest(field=field):
                old = self.row["behavior"][field]
                self.row["behavior"][field] = value
                with self.assertRaises(ValueError):
                    self.preview()
                self.row["behavior"][field] = old
        for key, value in (("candidate_order", []), ("index", -1), ("policy_sha256", "other"),
                           ("mask", [False, True])):
            old, self.row[key] = self.row[key], value
            with self.assertRaises(ValueError):
                self.preview()
            self.row[key] = old

    def test_modes_do_not_cross(self):
        x = self.x
        result = wire.audit(x.trace, [self.row], model=x.model, policy_sha="fixture")
        self.assertEqual(result["episodes"][0]["status"], "quarantined")
        self.row = x.row
        with self.assertRaises(ValueError):
            self.preview()

    def test_repeated_stale_and_unsettled(self):
        events = self.x.events
        for i, name, value in [(0, "selected", [2, 2]), (0, "caller", "unknown"), (1, "offset", 4),
                               (1, "episode", 2), (2, "deck", 45), (2, "top", False),
                               (3, "pending", 1), (3, "hand", []), (3, "end_offset", 4)]:
            with self.subTest(field=name):
                old, events[i][name] = events[i][name], value
                with self.assertRaises(ValueError):
                    self.preview()
                events[i][name] = old
        events.insert(1, events[0])
        with self.assertRaises(ValueError):
            self.preview()

    def test_limit_discard_only(self):
        x = self.x
        f = x.trace[1]
        common = dict(session=f["session"], episode=1, seat=1, kind="discard", offset=4, request=2)
        hand = list(range(1, 9))
        x.events.extend([dict(common, stage="choice", hand=hand, options=hand, selected=[1], amount=1,
                              caller="EndPhase", deck=20, limit=7),
                         dict(common, stage="move", origin_uid=1, uid=30, located=True, from_hand=True,
                              waiting=True, hand=hand[1:], after=[30]),
                         dict(common, stage="return", deck=20, hand=hand[1:], end_offset=4, pending=0)])
        fallbacks = [f, dict(f, kind="discard")]
        self.assertEqual(mix.check_moves(fallbacks, x.events, [1, 4])["discard"], 1)
        x.events[-3]["limit"] = 6
        with self.assertRaises(ValueError):
            mix.check_moves(fallbacks, x.events, [1, 4])

    def test_mask_and_forced_rng(self):
        rng = sampling.Sampler(5)
        state = rng.state()
        row = rng.sample(self.x.trace[2], dict(self.row, mask=[False, True], logits=[100, -100]))
        self.assertEqual(row["index"], 1)
        self.assertEqual(row["behavior"]["source"], "forced")
        self.assertEqual(state, rng.state())
