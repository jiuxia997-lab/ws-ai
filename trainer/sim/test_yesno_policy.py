"""R68 binary actor contracts. No optimizer or parameter steps."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

import arena
import ppo_trainer as ppo
import yesno_policy as yn
from conditional_yesno import Resources, describe


class YesNoPolicyTests(unittest.TestCase):
    def setUp(self):
        self.r = Resources(3, 4, 2, 3, 6)
        self.body = ["PayCost 1 SendFromWaitingRoomToBottom 1 Clock HasTrait X",
                     "{", "SearchDeck IsCharacter", "}"]
        self.a, self.d = [arena.CATEGORY_INDEX["yesno_" + s] for s in ("accept", "decline")]
        self.cats = torch.tensor([[self.d, self.a]])
        self.mask = torch.ones_like(self.cats, dtype=torch.bool)
        self.v = yn.encode(describe(self.body, self.r))

    def test_checkpoint_modes_and_actor_partition(self):
        model = arena.ArenaNet(action_encoding=arena.ACTION_ENCODING_VERSION,
                               feature_schema_version=arena.FEATURE_SCHEMA_V2,
                               policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
                               independent_critic_encoder=True)
        base = ppo.build_ppo_checkpoint_payload(model, deck_signature="test")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.pt"
            for mode in yn.MODES[1:]:
                obj = yn.initialize(base, mode)
                self.assertNotIn("yesno_mode", base)
                with self.assertRaises(ValueError):
                    yn.initialize(obj, mode)
                variant = arena.build_model_from_checkpoint(obj)
                payload = ppo.build_ppo_checkpoint_payload(variant, deck_signature="test")
                torch.save(payload, path)
                restored = arena.build_model_from_checkpoint(arena.load_checkpoint(path))
                self.assertEqual(restored.yesno_mode, mode)
                actor, critic = ppo.partition_actor_critic_params(restored)
                self.assertEqual(sum(p.numel() for n, p in actor if "yesno_" in n),
                                 yn.PARAMS if mode == "learned_v1" else 0)
                self.assertFalse(any("yesno_" in n for n, _ in critic))
                torch.save(dict(payload, yesno_mode="off"), path)
                with self.assertRaises(ValueError):
                    arena.load_checkpoint(path)

    def test_missing_wrong_and_masked_features(self):
        for bad in (self.v[:-1], (True,) + self.v[1:], (1,) + yn.UNKNOWN[1:],
                    (float("nan"),) + self.v[1:]):
            with self.assertRaises(ValueError):
                yn.validate(bad)
        for features, mask in ((None, self.mask), (yn.batch([self.v]), ~self.mask)):
            with self.assertRaises(ValueError):
                yn.adjust(None, "learned_v1", torch.zeros(1, arena.NUM_ACTION_CATEGORIES),
                          self.cats, mask, features, self.a, self.d)

    def test_lethal_contrast_reorder_and_gradient_isolation(self):
        safe = yn.encode(describe(self.body, replace(self.r, clock=5)))
        v = yn.batch([self.v, safe, yn.UNKNOWN, None])
        logits = torch.arange(arena.NUM_ACTION_CATEGORIES, dtype=torch.float).repeat(4, 1)
        cats = torch.cat([self.cats.repeat(3, 1), torch.tensor([[0, 1]])])
        mask = torch.ones_like(cats, dtype=torch.bool)
        head = SimpleNamespace(bias=logits[0], yesno_learned_v1=torch.zeros(yn.PARAMS, requires_grad=True))

        def score(mode, categories=cats):
            return yn.adjust(head, mode, logits, categories, mask, v, self.a, self.d)

        y = score("learned_v1")
        self.assertTrue(torch.equal(y, score("center_v1")))
        self.assertTrue(torch.equal(y, score("learned_v1", cats.flip(1))))
        self.assertTrue(torch.equal(y[2:], logits[2:]))
        grad, = torch.autograd.grad(y[0, self.a] - y[1, self.a], head.yesno_learned_v1,
                                    retain_graph=True)
        self.assertEqual(grad[-1].item(), 1.)
        inactive, = torch.autograd.grad(y[2:].sum(), head.yesno_learned_v1)
        self.assertTrue(torch.equal(inactive, torch.zeros_like(inactive)))

    def test_reconstruction_ignores_future_and_hidden_cards(self):
        zones = {k: [] for k in ("stock", "hand", "clock", "level", "left", "mid",
                                  "right", "leftback", "rightback")}
        zones.update(stock=[1], deck=[2, 3])
        tx = dict(body=self.body, source=8, owner=1, requests=[dict(seq=7)], before=zones)
        row = dict(effect_input=dict(pc=0), parent=1, seat=1, seq=7,
                   yesno_request=dict(meta="Pay " + self.body[0][8:] + "?", opt=1, effect_source=8))
        expected = yn.reconstruct(row, {1: tx})
        zones["deck"].reverse()
        tx.update(moves=[[2, "deck", "hand"]], paid=[True], after={})
        self.assertEqual(yn.reconstruct(row, {1: tx}), expected)
        with self.assertRaises(ValueError):
            yn.reconstruct(row, {1: dict(tx, source=9)})
