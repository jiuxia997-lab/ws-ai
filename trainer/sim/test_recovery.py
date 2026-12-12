"""Regression checks for reviewed fixes on the authoritative engine."""
import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import unittest

import torch

import act_map
import arena
import python_acts
from cards import Block, Card, CardDB, _expand_body
from rules import Engine
from state import GameState, Pos

from selfplay import DEFAULT_GAME_ROOT

GAME_ROOT = DEFAULT_GAME_ROOT


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = CardDB(GAME_ROOT / "Weiss Schwarz_Data/StreamingAssets/Cards")

    def setUp(self):
        self.gs = GameState(self.db, [[], []], seed=7)
        self.eng = Engine(self.gs, None, seed=7)
        self.p, self.op = self.gs.players

    def put(self, zone, spec):
        card = self.gs.spawn(self.db.get(spec) if isinstance(spec, str) else spec, self.p.idx)
        self.gs.move(card, zone)
        return card

    def resolve(self, generator):
        requests = []
        try:
            request = next(generator)
            while True:
                requests.append(request)
                answer = True if request["t"] == "yesno" else list(range(request.get("amt", 1)))
                request = generator.send(answer)
        except StopIteration:
            return requests

    def test_reverse_move_macro_targets_other_trait_character_and_moves_it(self):
        source = self.put(self.p.stage["mid"], "RZ/SE35-E02")
        chosen = self.put(self.p.stage["left"], "RZ/SE35-E02")
        self.put(self.p.stage["right"], "RZ/S55-E062")
        routine = self.eng.fire("OnReverseOpponent", self.p, source=source)
        request = next(routine)
        self.assertEqual(request["t"], "choose")
        self.assertNotIn(source.uid, request["uids"])
        self.assertIn(chosen.uid, request["uids"])
        request = routine.send([request["uids"].index(chosen.uid)])
        self.assertEqual(request["t"], "slot_place")
        self.assertEqual(set(request["slots"]), {"leftback", "rightback"})
        with self.assertRaises(StopIteration):
            routine.send("rightback")
        self.assertIs(chosen.zone, self.p.stage["rightback"])
        self.assertEqual(chosen.pos, Pos.REST)

    def test_real_macro_limit_blocks_second_activation(self):
        source = self.put(self.p.stage["mid"], "AZL/S119-044")
        self.assertEqual(next(b.uses_per_turn for b in source.card.blocks if b.arg == "OnDamageCancel"), 1)
        for i in range(10):
            card = self.gs.spawn(Card(f"op-{i}"), self.op.idx)
            self.gs.move(card, self.op.deck)
        self.assertTrue(self.resolve(self.eng.fire("OnDamageCancel", self.p, source=source)))
        self.assertEqual(self.resolve(self.eng.fire("OnDamageCancel", self.p, source=source)), [])

    def test_macro_metadata_after_quick_and_text(self):
        _, blocks = _expand_body(["*Test"], {"Test": ([], [
            "Auto: OnAttack", "{", "Message test", "}", "Quick", "Text text", "TimesPerTurn 3"
        ])}, 0)
        self.assertEqual(blocks[0].uses_per_turn, 3)

    def bind_fixture_acts(self, source):
        bindings = {index: python_acts.fingerprint(source.card, block)
                    for index, block in enumerate(source.card.blocks)}
        self.enterContext(patch.dict(python_acts.FINGERPRINTS, {source.id: bindings}))

    def test_act_limit_counts_execution_and_removes_action(self):
        block = Block("Act", "1 RestSelf", [], uses_per_turn=2)
        source = self.put(self.p.stage["mid"], Card("test-limited-act", blocks=[block]))
        self.bind_fixture_acts(source)
        for i in range(4):
            self.put(self.p.stock, Card(f"stock-{i}"))
        for used in range(2):
            source.pos = Pos.STAND
            self.assertIs(self.eng.supported_main_act(self.p, source), block)
            gen = self.eng.main_phase(self.p)
            request = next(gen)
            action = next(a for a in request["acts"] if a["kind"] == "use_act")
            request = gen.send(action)
            self.assertEqual(source.auto_uses[source.effect_usage_key(block)][1], used + 1)
            gen.close()
        source.pos = Pos.STAND
        self.assertIsNone(self.eng.supported_main_act(self.p, source))
        self.gs.turn_no += 1
        self.assertIs(self.eng.supported_main_act(self.p, source), block)

    def test_second_act_block_is_executed_by_selected_index(self):
        first = Block("Act", "1 RestSelf", ["Message first"])
        second = Block("Act", "1 RestSelf", ["Message second"])
        source = self.put(self.p.stage["mid"], Card("test-two-acts", blocks=[first, second]))
        self.bind_fixture_acts(source)
        self.put(self.p.stock, Card("stock"))
        source.pos = Pos.STAND
        ran = []
        original = self.eng.fx.run

        def record(*args, **kwargs):
            ran.append(args[0])
            yield from original(*args, **kwargs)

        self.eng.fx.run = record
        gen = self.eng.main_phase(self.p)
        request = next(gen)
        acts = [action for action in request["acts"] if action["kind"] == "use_act"]
        self.assertEqual({action["ability"] for action in acts}, {0, 1})
        offered = arena.enumerate_actions(self.eng, request)
        state, vectors = arena.observe(self.eng, request, offered)
        legacy_state, legacy = arena.observe(self.eng, request, offered, action_encoding=1)
        torch.testing.assert_close(state, legacy_state, rtol=0, atol=0)
        torch.testing.assert_close(vectors[:, :arena.LEGACY_ACTION_DIM], legacy, rtol=0, atol=0)
        torch.testing.assert_close(legacy[0], legacy[1], rtol=0, atol=0)
        different = (vectors[0] != vectors[1]).nonzero().flatten().tolist()
        self.assertEqual(different, [arena.ACTION_DIM - 3])
        self.assertEqual(vectors[:2, arena.ACTION_DIM - 3].tolist(), [1, 2])
        gen.send(next(action for action in acts if action["ability"] == 1))
        gen.close()
        self.assertIn(second.body, ran)
        self.assertNotIn(first.body, ran)

    def test_formal_engine_excludes_legacy_cost_matches(self):
        source = self.put(self.p.stage["mid"], Card(
            "OSK/S133-P01", blocks=[Block("Act", "1 RestSelf", [])]))
        self.put(self.p.stock, Card("stock"))
        source.pos = Pos.STAND
        self.assertEqual(Engine(self.gs, None, seed=7).supported_main_acts(self.p, source), [])
        legacy = Engine(self.gs, None, seed=7, legacy_acts=True)
        self.assertTrue(legacy.supported_main_acts(self.p, source))

    def test_refund_parameter_does_not_erase_prior_success(self):
        source = self.put(self.p.stage["mid"], "RG/W26-081")
        match = self.put(self.p.hand, Card("match", traits=("超能力",)))
        miss = self.put(self.p.hand, Card("miss"))
        powers = []
        for other in (match, miss, match, match):
            self.resolve(self.eng.fire("OnOtherPlacedOnStageFromHand", self.p, source=source, other=other))
            powers.append(source.power())
        self.assertEqual(powers, [3500, 3500, 4500, 4500])

    def test_real_static_sources_are_independent_and_survive_clone(self):
        first = self.put(self.p.stage["leftback"], "OS09/R09-020")
        self.put(self.p.stage["rightback"], "OS09/R09-020")
        target = self.put(self.p.stage["mid"], Card("target", name="黄金の時間 ヤミィ"))
        for i in range(8):
            self.put(self.p.stock, Card(f"stock-{i}"))
            self.put(self.p.hand, Card(f"hand-{i}"))
            card = self.gs.spawn(Card(f"op-{i}"), self.op.idx)
            self.gs.move(card, self.op.deck)
        self.eng.recompute_static()
        self.assertEqual(len(target.static_grants), 2)
        self.assertIsNot(target.static_grants[0], target.static_grants[1])
        self.resolve(self.eng.fire("OnDamageCancel", self.p, source=target))
        self.assertEqual(sum(used for _, used in target.auto_uses.values()), 2)
        self.eng._static_stamp = None
        self.eng.recompute_static()
        self.assertEqual(self.resolve(self.eng.fire("OnDamageCancel", self.p, source=target)), [])
        clone = deepcopy(self.gs)
        clone_engine = Engine(clone, None, seed=7)
        clone_engine.recompute_static()
        clone_target = clone.players[0].stage["mid"].top
        self.assertEqual(self.resolve(clone_engine.fire("OnDamageCancel", clone.players[0], source=clone_target)), [])
        self.gs.move(first, self.p.wr)
        self.eng.recompute_static()
        self.assertEqual(len(target.static_grants), 1)
        self.gs.move(first, self.p.stage["leftback"])
        self.eng.recompute_static()
        self.resolve(self.eng.fire("OnDamageCancel", self.p, source=target))
        self.assertEqual(sum(used for _, used in target.auto_uses.values()), 3)

    def test_semantics_signature_tracks_nested_limit_and_legacy_is_unknown(self):
        nested = Block("Auto", "OnAttack", [], uses_per_turn=1)
        source = Card("signature", blocks=[Block("Cont", "GiveAll", [], grants={0: [nested]})])
        db = {source.id: source}
        legacy = arena.deck_fingerprint(db, [source.id])
        before = arena.effect_fingerprint(db, {"test": [source.id]})
        nested.uses_per_turn = 2
        after = arena.effect_fingerprint(db, {"test": [source.id]})
        self.assertEqual(arena.deck_fingerprint(db, [source.id]), legacy)
        self.assertNotEqual(before, after)
        self.assertIsNone(arena.effect_signature_matches({}, after))
        self.assertIsNone(arena.effect_signature_matches(
            {"effect_signature_version": 1, "effect_signature": after}, after))
        self.assertTrue(arena.effect_signature_matches(
            {"effect_signature_version": arena.EFFECT_SIGNATURE_VERSION, "effect_signature": after}, after))

    def test_fingerprint_covers_requirements_python_registry_and_native_bindings(self):
        block = Block("Act", "", [])
        card = Card("fingerprint", blocks=[block])
        db, decks = {card.id: card}, {"test": [card.id]}
        before = arena.effect_fingerprint(db, decks)
        old_deck_signature = arena.deck_fingerprint(db, [card.id])
        block.activation_requirement = "CardPosition Stand"
        changed = arena.effect_fingerprint(db, decks)
        self.assertNotEqual(before, changed)
        self.assertEqual(arena.deck_fingerprint(db, [card.id]), old_deck_signature)
        entry = next(iter(act_map.ENTRIES.values()))
        with patch.dict(entry, {"python_sha256": "0" * 64}):
            self.assertNotEqual(changed, arena.effect_fingerprint(db, decks))
        with patch.dict(python_acts.FINGERPRINTS, {card.id: {0: python_acts.fingerprint(card, block)}}):
            self.assertNotEqual(changed, arena.effect_fingerprint(db, decks))

    def test_rule_text_alone_invalidates_binding_and_effect_version(self):
        card = deepcopy(self.db.get("STS/W140-024"))
        block = dict(python_acts.bound_blocks(card))[0]
        db, decks = {card.id: card}, {"test": [card.id]}
        before = arena.effect_fingerprint(db, decks)
        self.assertTrue(block.rules_text)
        block.rules_text = ""
        self.assertFalse(python_acts.bound_blocks(card))
        after = arena.effect_fingerprint(db, decks)
        self.assertNotEqual(before, after)
        self.assertIsNone(arena.effect_signature_matches(
            {"effect_signature_version": 2, "effect_signature": after}, after))

    def test_move_preserves_position_but_hand_return_resets_it(self):
        card = self.put(self.p.stage["right"], "OSK/S107-070")
        for pos in (Pos.REST, Pos.REVERSE):
            card.pos = pos
            self.gs.move(card, self.p.stage["mid"])
            self.assertEqual(card.pos, pos)
            self.gs.move(card, self.p.hand)
            self.assertEqual(card.pos, Pos.STAND)
            self.gs.move(card, self.p.stage["right"])

    def test_peek_remainder_drains_from_top(self):
        source = self.put(self.p.stage["mid"], "STS/W140-071")
        cards = [self.put(self.p.deck, Card(str(i))) for i in range(4)]
        self.assertEqual(list(self.eng.fx.run(
            ["Peek Deck 3", "PutTheRestIntoTheWaitingRoom"], source, self.p)), [])
        self.assertEqual(self.p.wr.cards, cards[1:])
        self.assertEqual(self.p.deck.cards, cards[:1])

    def test_evaluation_fields_and_unresolved_denominator(self):
        with patch("arena.rollout_job", side_effect=[(1, []), (None, [])]):
            result = arena.evaluate(None, [], None, None, 7, 1)
        self.assertEqual((result["learner_wins"], result["learner_losses"], result["decisive_games"]), (1, 0, 1))
        self.assertEqual(result["learner_win_rate"], 1.0)
        with patch("arena.rollout_job", return_value=(None, [])):
            self.assertIsNone(arena.evaluate(None, [], None, None, 7, 1)["learner_win_rate"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--game-root", type=Path, default=GAME_ROOT)
    args, rest = parser.parse_known_args()
    GAME_ROOT = args.game_root
    unittest.main(argv=[__file__, *rest])
