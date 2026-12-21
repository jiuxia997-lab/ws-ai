"""R96: effect-entry menus and public risk priors, no optimizer."""
import unittest
import torch
import arena
import cards
import ppo_trainer as ppo
import training_gate as gate


class PlacementTests(unittest.TestCase):
    def setUp(self):
        db = {'C': cards.Card(id='C', name='C', cat='Character', level=0, power=1000,
                              traits=(), blocks=[])}
        gs = gate.ObservedState(db, [['C']*50]*2, seed=42)
        gs.moves = []
        eng = self.eng = gate.StrictEngine(gs, 42)
        eng.slot_enabled = True
        eng.stack.append({'id': 1})
        p = gs.players[0]
        gs.move(p.deck.top, p.hand)
        gs.move(p.deck.top, p.stage['left'])
        self.req = dict(t='slot_place', p=1, uid=p.hand.top.uid, card='C', opt=0,
                        slots=list(arena.STAGE_ORDER), empty_slots=list(arena.STAGE_ORDER[1:]))
        self.old = arena.ArenaNet(feature_schema_version=arena.FEATURE_SCHEMA_V2,
                                  policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1)
        self.ck = ppo.build_ppo_checkpoint_payload(self.old, deck_signature='test')
        self.ck.update(placement_mode=2)
        self.ck['model']['placement_pin'] = torch.tensor([2])
        self.model = arena.build_model_from_checkpoint(self.ck).eval()

    def test_placement(self):
        r = self.req
        self.assertIsNone(gate.placement_fallback(self.eng, r))
        actions = arena.enumerate_actions(self.eng, r)
        self.assertEqual([a.answer for a in actions], r['slots'])
        self.assertEqual(len(set(a.semantic_key for a in actions)), 5)
        def observe():
            return arena.observe(self.eng, r, actions, feature_schema_version=2)
        s, c = observe()
        self.assertEqual(c[:, arena.PRIOR_COLUMN].tolist(), [-3,-1,-3,-3,-3])
        self.eng.gs.players[1].deck.cards.reverse()
        self.assertTrue(all(torch.equal(a,b) for a,b in zip((s,c),observe())))
        cats = torch.tensor([arena.action_categories('slot_place', actions)])
        def probs(features):
            return self.model.policy_distribution(s[None], features[None], categories=cats)[0]
        lp = probs(c)
        self.assertTrue(torch.isfinite(lp).all())
        torch.testing.assert_close(lp.flip(1), probs(c.flip(0)))

    def test_eval_stream_isolation(self):
        streams = gate._eval_rngs(71)
        hashes = {key: gate.rng_hash(gen) for key, gen in streams.items()}
        self.assertEqual(len(set(hashes.values())), 3)
        for tag in ("placement", "learner", "placement", "opponent"):
            gen = streams[tag]
            before = gate.rng_hash(gen)
            torch.multinomial(torch.ones(5), 1, generator=gen)
            row = dict(seat=2 if tag == "opponent" else 1, rng_stream=tag,
                       t="slot_place" if tag == "placement" else "choose",
                       before_rng=before, after_rng=gate.rng_hash(gen))
            with self.assertRaises(ValueError):
                gate._check_eval_rng(dict(row, rng_stream="bad"), hashes, 1)
            gate._check_eval_rng(row, hashes, 1)
            with self.assertRaises(ValueError):
                gate._check_eval_rng(row, hashes, 1)
        ref = torch.Generator().manual_seed(71)
        torch.multinomial(torch.ones(5), 1, generator=ref)
        self.assertEqual(hashes["learner"], gate.rng_hash(ref))
        with self.assertRaisesRegex(ValueError, "evaluation-only"):
            gate._check_frozen_eval(dict(split_placement_rng=True, opponent_mode="selfplay"), None, None)

    def test_frozen_prior(self):
        actions = arena.enumerate_actions(self.eng, self.req)
        state, c = arena.observe(self.eng, self.req, actions, feature_schema_version=2)
        cats = torch.tensor([arena.action_categories("slot_place", actions)])
        def logits():
            return self.model.policy_distribution(state[None], c[None], categories=cats)[0][0]
        with torch.inference_mode():
            original = logits()
            self.model.eval_slot_prior = 1.5
            changed = logits()
            self.assertAlmostEqual(float((original[1]-original[0])-(changed[1]-changed[0])), 1.5, places=5)
            self.assertTrue(torch.isfinite(changed).all())
        with self.assertRaisesRegex(ValueError, "frozen inference"):
            logits()
        for job in ({"eval_slot_prior": 1.5}, {"split_placement_rng": True,
                    "opponent_mode": "frozen_eval", "eval_slot_prior": 3.0}):
            with self.assertRaisesRegex(ValueError, "slot prior mismatch"):
                gate._check_frozen_eval(job, self.model, None)

    def test_invalid(self):
        for bad in [dict(uid=True), dict(card='other'), dict(slots=['mid','mid']), dict(empty_slots=[])]:
            with self.assertRaises(ValueError):
                gate.placement_fallback(self.eng, dict(self.req, **bad))
        del self.req['uid']
        self.assertEqual(gate.placement_fallback(self.eng, self.req), 'open_move')
        self.ck['placement_mode'] = 1
        with self.assertRaises(ValueError):
            arena.build_model_from_checkpoint(self.ck)

    def test_risk_and_legacy(self):
        s = torch.zeros(1, arena.STATE_DIM_V2)
        c = torch.zeros(1,2,arena.ACTION_DIM_V2)
        cats = torch.tensor([[arena.CATEGORY_INDEX[k] for k in ('choose_select','choose_skip')]])
        def logits(m):
            return m.policy_distribution(s,c,categories=cats)[0][0]
        base = logits(self.old)
        self.assertTrue(torch.equal(logits(self.model), base))
        c[0,1,arena.PRIOR_COLUMN] = -2
        after = logits(self.model)
        self.assertTrue(torch.isfinite(after).all())
        self.assertAlmostEqual(float((after.diff()-base.diff()).detach()), 12., places=4)
        clone = arena.build_model_from_checkpoint(ppo.build_ppo_checkpoint_payload(
            self.model, deck_signature='test'))
        self.assertTrue(torch.equal(logits(clone), after))
