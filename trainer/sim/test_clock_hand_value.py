from copy import deepcopy
import unittest

import torch

import arena
import cards
import clock_hand_value as cv
import training_gate as gate


class ClockHandTests(unittest.TestCase):
    def frame(self, hidden="B"):
        db = {i: cards.Card(id=i, name=i, cat="Character", level=level, power=2000,
                            traits=(i,), blocks=[]) for i, level in (("A", 1), ("B", 2))}
        gs = gate.ObservedState(db, [[hidden] * 48 + ["A", "A"], [hidden] * 50], seed=0)
        gs.moves = []
        eng = gate.StrictEngine(gs, 42)
        p, op = gs.players
        for _ in range(2):
            gs.move(next(c for c in p.deck.cards if c.id == "A"), p.hand)
        gs.move(op.deck.top, op.hand)
        req = dict(t="clock", p=1, amt=1, opt=1, uids=[c.uid for c in p.hand.cards])
        actions = arena.enumerate_actions(eng, req)
        state, candidates = arena.observe(eng, req, actions)
        return dict(state=state.tolist(), candidates=candidates.tolist(),
                    categories=arena.action_categories("clock", actions),
                    menu=[list(a.semantic_key) for a in actions], mask=[True] * len(actions))

    def test_hidden_cards_identity_and_order(self):
        a = self.frame()
        x = cv.hand_vector(**a)
        self.assertTrue(torch.equal(x, cv.hand_vector(**self.frame("A"))))
        self.assertAlmostEqual(x[0].item(), 2 * .25 / 6)
        a["menu"][0][6] = 1000
        a["candidates"][0][49:81] = [1] * 32
        a["candidates"][-1][0] = 1
        for field in ("menu", "mask", "categories", "candidates"):
            a[field].reverse()
        self.assertTrue(torch.equal(x, cv.hand_vector(**a)))

    def test_refuse_unverified_inputs(self):
        for key, i, value in (("mask", 0, False), ("categories", 0, -1),
                              ("state", 3, .25), ("state", arena.features.STATE_DIM, 0)):
            a = self.frame()
            a[key][i] = value
            with self.assertRaises(ValueError):
                cv.hand_vector(**a)
        a = self.frame()
        a["menu"][0] = deepcopy(a["menu"][1])
        with self.assertRaises(ValueError):
            cv.hand_vector(**a)

    def test_phase_selection_and_gradient_isolation(self):
        layer = cv.PhaseClockHandValue()
        hand = cv.hand_vector(**self.frame())
        hands = torch.stack([hand, hand, hand])
        values = torch.tensor([0.25, 0.0, -0.5])
        steps = torch.tensor([0, 1, 19])
        result = layer(values, hands, steps)
        self.assertTrue(torch.equal(values, result))
        grad = torch.autograd.grad(result.sum(), (layer.opening.weight, layer.later.weight))
        self.assertTrue(torch.equal(grad[0], hand))
        self.assertTrue(torch.equal(grad[1], 2 * hand))
        for bad in (steps.bool(), steps.float(), steps[:1], -steps):
            with self.assertRaises(ValueError):
                layer(values, hands, bad)

    def test_later_only_keeps_original_opening(self):
        branch = cv.LaterClockHandValue()
        hand = cv.hand_vector(**self.frame())
        hands = torch.stack([hand, hand, hand])
        values = torch.tensor([0.25, -0.5, 0.0])
        steps = torch.tensor([0, 0, 8])
        self.assertTrue(torch.equal(branch(values, hands, steps), values))
        weight = hand.clone().requires_grad_()
        result = torch.func.functional_call(branch, {"weight": weight}, (values, hands, steps))
        self.assertTrue(torch.equal(result[:2], values[:2]))
        self.assertGreater(result[2].item(), 0)
        self.assertTrue(torch.equal(torch.autograd.grad(result.sum(), weight)[0], hand))
        for bad in (steps.bool(), steps.float(), steps[:1], -steps):
            with self.assertRaises(ValueError):
                branch(values, hands, bad)

    def test_zero_residual_and_no_actor_gradient(self):
        branch = cv.ClockHandValue()
        a = self.frame()
        state = torch.tensor([a["state"]])
        model = arena.ArenaNet(independent_critic_encoder=True,
                               policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1)
        values = model.critic(model.encode_critic_state(state)).squeeze(-1)
        hands = cv.hand_vector(**a)[None]
        adjusted = branch(values, hands)
        self.assertTrue(torch.equal(values, adjusted))
        params = list(model.state_encoder.parameters()) + list(model.action_encoder.parameters())
        grad = torch.autograd.grad(adjusted.sum(), [branch.weight] + params, allow_unused=True)
        self.assertTrue(torch.equal(grad[0], hands[0]))
        self.assertTrue(all(g is None for g in grad[1:]))
        with self.assertRaises(ValueError):
            branch(values, hands.repeat(2, 1))
