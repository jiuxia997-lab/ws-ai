"""R94: bounded chooser / frozen scoring tests, no parameter steps."""
from copy import deepcopy
import unittest

import torch
import arena
import cards
import ppo_trainer as ppo
import training_gate as gate
import yesno_policy as yn


class ClockTests(unittest.TestCase):
    def search(self, minimum, answer, clock=6):
        db = {'C': cards.Card(id='C', name='C', cat='Character', level=0, power=1000,
                              traits=(), blocks=[])}
        gs = gate.ObservedState(db, [['C']*50]*2, seed=42)
        gs.moves = []
        eng = gate.StrictEngine(gs, 42)
        eng.episode, eng.rows, eng.clock_audit = 'R94', [], True
        eng.protected_seats = {1}
        p = gs.players[0]
        gs.move(p.deck.top, p.hand)
        for _ in range(3):
            gs.move(p.deck.top, p.level_zone)
        p.level = 3
        for _ in range(clock):
            gs.move(p.deck.top, p.clock)
        while p.deck.size > 1:
            gs.move(p.deck.top, p.wr)
        gen = eng.fx.run([f'SearchDeck {minimum} 1 IsCharacter'], p.hand.top, p)
        if minimum:
            self.assertEqual(list(gen), [])
            self.assertFalse(eng.rows)
        else:
            req = next(gen)
            actions = arena.enumerate_actions(eng, req)
            self.assertEqual([a.kind for a in actions], ['choose','skip'])
            tags = arena.observe(eng, req, actions)[1][:, arena.PRIOR_COLUMN].tolist()
            self.assertEqual(tags, [0, -2 if clock == 6 else 0])
            i = 0 if answer else 1
            row = dict(seq=0, episode='R94', t='choose', seat=1, answer=answer,
                       index=i, choose_request=req, menu=[list(a.semantic_key) for a in actions],
                       mask=[True,True], categories=arena.action_categories('choose', actions),
                       state=arena.observe(eng, req, actions)[0].tolist())
            eng.rows.append(row)
            with self.assertRaises(StopIteration):
                gen.send(answer)
        tx = eng.programs[0]
        gate.verify_search_risk(tx,eng.rows)
        if clock==6:
            self.assertEqual(gs.game_over, bool(minimum or answer))
            self.assertEqual(p.level,4 if minimum or answer else 3)
            if not minimum and not answer:
                self.assertEqual(p.deck.size,1)
            return tx['search_risk_v1'][0]['result']
        self.assertFalse(gs.game_over)
        self.assertNotIn('search_risk_v1',tx)

    def test_last_take(self):
        self.assertEqual(self.search(0,[0]), 'take_last')

    def test_last_skip(self):
        self.assertEqual(self.search(0,[]), 'skip_last')

    def test_forced_without_actor(self):
        self.assertEqual(self.search(1,None), 'forced_last')

    def test_nonlethal_refresh(self):
        self.search(0,[0],5)

    def model(self):
        m=arena.ArenaNet(feature_schema_version=arena.FEATURE_SCHEMA_V2,
                         policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
                         independent_critic_encoder=True,yesno_mode='learned_v1')
        ck=ppo.build_ppo_checkpoint_payload(m,deck_signature='test')
        return arena.build_model_from_checkpoint(yn.anchor_checkpoint(ck))

    def test_roundtrip_and_malformed(self):
        m=self.model()
        ck=ppo.build_ppo_checkpoint_payload(m,deck_signature='test')
        self.assertEqual(gate.weights(m),gate.weights(arena.build_model_from_checkpoint(ck)))
        self.assertTrue(set(yn.ANCHOR).issubset(dict(m.named_buffers())))
        with self.assertRaises(ValueError):
            yn.anchor_checkpoint(ck)
        for version in (True,0,2):
            with self.assertRaises(ValueError):
                arena.build_model_from_checkpoint(dict(ck,clock_isolation_version=version))
        for key in yn.ANCHOR:
            bad=deepcopy(ck)
            del bad['model'][key]
            with self.assertRaises(ValueError):
                arena.build_model_from_checkpoint(bad)

    def test_gradient_scope_and_bad_counts(self):
        m=self.model()
        v=yn.batch([[1,1,0,0,3,5,1,0,0,1,0,0,0,1,0,0]])
        cats=torch.tensor([[arena.CATEGORY_INDEX['yesno_decline'],arena.CATEGORY_INDEX['yesno_accept']]])
        state=torch.zeros(1,m.state_dim)
        state[0,[0,1,4]]=torch.tensor([.75,.625,.04])
        def score():
            return m.policy_distribution(state,torch.zeros(1,2,m.action_dim),categories=cats,
                                         mask=cats>=0,yesno_v1=v)[0][0,1]
        def grad():
            return [g.norm().item() for g in torch.autograd.grad(score(),(
                m.state_encoder[0].weight,m.category_head.weight,m.category_head.yesno_learned_v1))]
        s,h,vgrad=grad()
        self.assertEqual((s,h),(0,0))
        self.assertGreater(vgrad,0)
        state[0,4]=.02
        self.assertTrue(all(x>0 for x in grad()))
        state[0,1]=.75
        with self.assertRaises(ValueError):
            score()
