"""R112 public payment protection. Never update a policy."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import arena
import ppo_trainer as ppo
import training_gate as gate
import yesno_policy as yn
from conditional_yesno import Resources, describe


class DirectClockTests(unittest.TestCase):
    def setUp(self):
        model = arena.ArenaNet(action_encoding=arena.ACTION_ENCODING_VERSION,
                               feature_schema_version=arena.FEATURE_SCHEMA_V2,
                               policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
                               independent_critic_encoder=True)
        base = ppo.build_ppo_checkpoint_payload(model, deck_signature="fixture")
        base = yn.initialize(base, "learned_v1")
        base["placement_mode"] = 1
        base["model"]["placement_pin"] = torch.tensor([1])
        self.raw = arena.build_model_from_checkpoint(base)
        self.ck = yn.protect_direct_clock(base)
        self.model = arena.build_model_from_checkpoint(self.ck)
        self.a, self.d = [arena.CATEGORY_INDEX["yesno_" + s] for s in ("accept", "decline")]
        self.cats = torch.tensor([[self.a, self.d, 0], [self.d, self.a, 0]])
        self.mask = torch.tensor([[True, True, False]] * 2)
        self.states = torch.zeros(2, arena.STATE_DIM_V2)
        self.states[:, :2] = .75
        self.body = ["PayCost 1 SendFromWaitingRoomToBottom 1 Clock HasTrait X",
                     "{", "SearchDeck IsCharacter", "}"]
        self.v = yn.encode(describe(self.body, Resources(3, 4, 2, 3, 6)))

    def run_policy(self, model, values):
        return model.policy_distribution(
            self.states, torch.zeros(2, 3, arena.ACTION_DIM_V2), categories=self.cats,
            mask=self.mask, yesno_v1=yn.batch(values), category_mix_eps=.05)

    def test_reordered_and_padded_zero_gradient(self):
        before = self.mask.clone()
        lp, cat, within, value = self.run_policy(self.model, [self.v]*2)
        self.assertEqual(lp.exp().tolist(), [[0., 1., 0.], [1., 0., 0.]])
        self.assertTrue(torch.equal(before, self.mask))
        self.assertTrue(torch.equal(lp[self.mask], (cat.gather(1, self.cats)+within)[self.mask]))
        old = self.run_policy(self.raw, [self.v]*2)
        self.assertTrue(torch.equal(old[3], value))
        self.assertTrue((old[0][self.mask].exp() > 0).all())
        h, hc = ppo._policy_entropies(lp, cat, self.mask)
        self.assertTrue((h == 0).all() and (hc == 0).all())
        loss = lp[:, :2].max(1).values.sum() + h.sum() + hc.sum()
        grad, = torch.autograd.grad(loss, self.model.category_head.weight)
        self.assertTrue(torch.equal(grad, torch.zeros_like(grad)))

    def test_safe_unknown_and_mixed(self):
        for level, clock, cmd in [(2, 6, self.body[0]), (3, 5, self.body[0]),
                                  (3, 6, "PayCost Discard 1 Any"), (3, 6, "PayCost Unknown")]:
            v = yn.encode(describe([cmd]+self.body[1:], Resources(3, 4, 2, level, clock)))
            self.assertFalse(yn.direct_clock(v))
            self.states[1, :2] = torch.tensor([level/4, clock/8])
            new = self.run_policy(self.model, [self.v, v])
            old = self.run_policy(self.raw, [self.v, v])
            self.assertEqual(new[0][0].exp().tolist(), [0., 1., 0.])
            for x, y in zip(new, old):
                self.assertTrue(torch.equal(x[1], y[1]))

    def test_reject_bad_evidence(self):
        with self.assertRaises(ValueError):
            yn.direct_clock([*self.v[:9], True, *self.v[10:]])
        self.states[1, 1] = .625
        with self.assertRaisesRegex(ValueError, "level/clock"):
            self.run_policy(self.model, [self.v]*2)
        self.mask[0, 0] = False
        with self.assertRaisesRegex(ValueError, "mask"):
            self.run_policy(self.model, [self.v]*2)

    def test_support_does_not_excuse_other_nonfinite(self):
        lp = self.run_policy(self.model, [self.v]*2)[0].detach()
        rows = [{"direct_clock_v1": "decline_level3_clock6_cost1"}]*2
        gate._check_payment_support(lp, self.mask, self.cats, rows)
        with self.assertRaisesRegex(Exception, "payment policy support"):
            gate._check_payment_support(lp, self.mask, self.cats, [{}, {}])
        for value in [torch.nan, -torch.inf, torch.inf]:
            lp[1, 0] = value
            with self.assertRaisesRegex(Exception, "payment policy support"):
                gate._check_payment_support(lp, self.mask, self.cats, rows)

    def test_pin_and_checkpoint(self):
        self.assertNotEqual(gate.weights(self.raw), gate.weights(self.model))
        payload = ppo.build_ppo_checkpoint_payload(self.model, deck_signature="fixture")
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "fixture.pt"
            torch.save(payload, f)
            restored = arena.build_model_from_checkpoint(arena.load_checkpoint(f))
        self.assertEqual(gate.weights(restored), gate.weights(self.model))
        for key in [True, 2, -1]:
            with self.assertRaises(ValueError):
                arena.build_model_from_checkpoint(dict(payload, direct_clock_version=key))
        with self.assertRaises(ValueError):
            yn.protect_direct_clock(payload)
        payload["model"].pop("direct_clock_pin")
        with self.assertRaises(ValueError):
            arena.build_model_from_checkpoint(payload)
