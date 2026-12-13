"""Tests for the evidence-backed native ACT map."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import unittest

import act_map
import arena
from cards import Block, Card, CardDB
import python_acts
from selfplay import DEFAULT_GAME_ROOT
from rules import Engine
from state import GameState, Pos


GAME_ROOT = DEFAULT_GAME_ROOT


def ability_from_entry(card_id, key, instance=1):
    origin = None
    if key[6]:
        origin = {"id": key[7], "instance": 9, "effectNumber": key[8], "category": "Cont"}
    return {
        "schema": 1, "kind": "act", "id": f"nact:{card_id}:{instance}",
        "card": {"template": card_id, "instance": instance},
        "slot": "mid", "ordinal": 1, "category": key[0], "granted": key[6],
        "origin": origin, "map": act_map.ACT_MAP_VERSION,
        "semantic": {"cost": key[1], "text_sha256": key[2],
                     "lines_sha256": key[3], "requirement_sha256": key[4],
                     "activation_limit": key[5]},
    }


class ActMapTests(unittest.TestCase):
    def test_evidence_entries_resolve_to_declared_blocks(self):
        for (card_id, key), entry in act_map.ENTRIES.items():
            with self.subTest(card_id=card_id, block=entry["block_index"]):
                ability = ability_from_entry(card_id, key)
                self.assertEqual(act_map.resolve(card_id, ability, require_verified=False),
                                 entry["block_index"])
                if entry["status"] == "verified_executable":
                    self.assertEqual(act_map.resolve(card_id, ability), entry["block_index"])
                else:
                    with self.assertRaisesRegex(act_map.MappingError, "unverified_act"):
                        act_map.resolve(card_id, ability)

    @classmethod
    def setUpClass(cls):
        cls.db = CardDB(GAME_ROOT / "Weiss Schwarz_Data/StreamingAssets/Cards")

    def fixture(self, card_id, *, stock=0):
        self.gs = GameState(self.db, [[], []], seed=1)
        self.p, self.opp = self.gs.players
        self.eng = Engine(self.gs, None, seed=1)
        self.eng.rule_audit = Counter()
        for idx in range(10):
            self.put(self.p.deck, Card(f"own-deck-{idx}"))
            self.put(self.opp.deck, Card(f"opp-deck-{idx}"))
        for idx in range(stock):
            self.put(self.p.stock, Card(f"stock-{idx}"))
        self.source = self.put(self.p.stage["mid"], card_id)
        return self.source

    def put(self, zone, spec, *, player=None):
        card = self.db.get(spec) if isinstance(spec, str) else spec
        owner = zone.owner if zone.owner is not None else (player or self.p).idx
        inst = self.gs.spawn(card, owner)
        self.gs.move(inst, zone)
        return inst

    def begin(self, ability_id):
        main = self.eng.main_phase(self.p)
        self.addCleanup(main.close)
        request = next(main)
        action = next(act for act in request["acts"]
                      if act.get("uid") == self.source.uid and act["ability"] == ability_id)
        encoded = next(candidate for candidate in arena.enumerate_actions(self.eng, request)
                       if candidate.answer == action)
        self.assertEqual(encoded.ability_index, ability_id)
        return main, main.send(action)

    def choose(self, main, request, card, choices=None):
        self.assertEqual(request["t"], "choose")
        if choices is not None:
            self.assertCountEqual(request["uids"], [choice.uid for choice in choices])
        return main.send([request["uids"].index(card.uid)])

    def finish(self, main, request):
        self.assertEqual(request["t"], "main_action")
        self.assertEqual(self.eng.main_act_uses[self.p.idx, self.source.id], 1)
        self.assertFalse(self.gs.game_over)
        self.assertFalse([key for key in self.eng.rule_audit if "command:" in key])
        self.assertFalse(self.gs.effect_zone.size)
        with self.assertRaises(StopIteration):
            main.send({"kind": "pass"})

    def test_formal_main_costs_and_resolutions_keep_native_gate(self):
        self.fixture("OSK/S133-046", stock=2)
        discard = self.put(self.p.hand, Card("discard"))
        clock = self.put(self.p.clock, Card("clock"))
        main, req = self.begin(1)
        self.finish(main, req)
        self.assertEqual(self.source.pos, Pos.REST)
        self.assertEqual(self.p.stock.size, 0)
        self.assertIs(discard.zone, self.p.wr)
        self.assertIs(clock.zone, self.p.hand)

        self.fixture("OSK/S107-070", stock=1)
        top = self.put(self.p.deck, Card("idol", traits=("芸能界",)))
        main, req = self.begin(1)
        for _ in range(3):
            self.assertEqual(req["t"], "yesno")
            req = main.send(True)
        self.finish(main, self.choose(main, req, top, [top]))
        self.assertIs(self.source.zone, self.p.memory)
        self.assertEqual(self.p.stock.size, 0)
        self.assertIs(top.zone, self.p.hand)
        self.assertEqual(self.p.wr.size, 3)

        self.fixture("STS/W140-018")
        event = self.put(self.p.wr, Card("event", cat="Event"))
        self.assertFalse(self.eng.supported_main_acts(self.p, self.source))
        mate = self.put(self.p.stage["right"], Card("ally", name="黎明の刻 レイス"))
        main, req = self.begin(1)
        self.finish(main, self.choose(main, req, event, [event]))
        self.assertIs(mate.zone, self.p.wr)
        self.assertIs(self.source.zone, self.p.wr)
        self.assertIs(event.zone, self.p.hand)

        self.fixture("STS/W140-072")
        discard = self.put(self.p.hand, Card("discard"))
        target = self.put(self.p.deck, Card("target", traits=("巡遊者",)))
        main, req = self.begin(1)
        self.finish(main, self.choose(main, req, target, [target]))
        self.assertIs(discard.zone, self.p.wr)
        self.assertIs(self.source.zone, self.p.wr)
        self.assertIs(target.zone, self.p.hand)

    def test_osk_opponent_mill_pays_once_and_preserves_live_gate(self):
        self.fixture("OSK/S133-079", stock=2)
        for i in range(5):
            self.put(self.opp.deck, Card(f"more-{i}"))
        deck, stock = list(self.opp.deck.cards), list(self.p.stock.cards)
        main, req = self.begin(1)
        self.assertEqual(self.source.pos, Pos.REST)
        self.assertEqual(self.p.stock.size, 0)
        self.assertCountEqual(self.p.wr.cards, stock)
        self.assertEqual(self.opp.wr.cards, deck[:2:-1])
        self.assertEqual(self.opp.deck.cards, deck[:3])
        self.assertEqual(self.p.deck.size, 10)
        self.assertFalse(any(a["kind"] == "use_act" for a in req["acts"]))
        self.assertNotIn((self.source.id, 1), act_map.VERIFIED_BLOCKS)
        self.finish(main, req)

    def test_osk_rest_and_stock_are_both_required(self):
        for stock, pos in [(1, Pos.STAND), (2, Pos.REST)]:
            self.fixture("OSK/S133-079", stock=stock)
            self.source.pos = pos
            self.assertFalse(any(a["kind"] == "use_act" for a in self.eng.legal_main_actions(self.p)))
            self.assertEqual(self.p.stock.size, stock)
            self.assertEqual(self.opp.deck.size, 10)

    def test_offline_self_grant_requires_same_instance_and_registered_effect(self):
        from native_parity import replay_index

        cid = "STS/W140-001"
        card = self.db.get(cid)
        key = next(key for name, key in act_map.ENTRIES if name == cid)
        ability = dict(ability_from_entry(cid, key, instance=9), effect_number=0)
        self.assertEqual(replay_index(card, ability, card_instance=9), 2)
        with self.assertRaisesRegex(act_map.MappingError, "unverified_act"):
            act_map.resolve(cid, ability, card_instance=9)
        for field, value in [("instance", 10), ("category", "Auto"), ("effectNumber", 1)]:
            altered = deepcopy(ability)
            altered["origin"][field] = value
            with self.assertRaises(act_map.MappingError):
                replay_index(card, altered, card_instance=9)

    def test_hand_action_is_replay_only_and_rechecks_source(self):
        from types import SimpleNamespace
        from native_replay import NativeReplayEngine, Divergence
        self.fixture("OSK/S107-070")
        source = self.put(self.p.hand, "BRD/W139-088")
        def fail(kind, *args):
            raise Divergence({"kind": kind})
        engine = NativeReplayEngine(SimpleNamespace(gs=self.gs, fail=fail))
        self.assertFalse(any(a["kind"] == "hand_action" for a in engine.legal_main_actions(self.p)))
        self.put(self.p.hand, Card("second"))
        self.assertFalse(any(a["kind"] == "hand_action" for a in self.eng.legal_main_actions(self.p)))
        turn = engine.main_phase(self.p)
        req = next(turn)
        actions = arena.enumerate_actions(engine, req)
        hand = next(a for a in actions if a.kind == "hand_action")
        self.assertEqual((hand.source, hand.instance, hand.slot), ("hand", source.uid, None))
        with self.assertRaisesRegex(ValueError, "replay encoding"):
            arena.observe(engine, req, actions)
        _, vectors = arena.observe(engine, req, actions, action_encoding=arena.HAND_REPLAY_ENCODING)
        self.assertEqual(vectors.shape[1], arena.ACTION_DIM + 1)
        self.assertEqual(vectors[:, -1].sum().item(), 1)
        self.gs.move(source, self.p.wr)
        with self.assertRaises(Divergence):
            turn.send(hand.answer)
        self.assertEqual(self.p.hand.size, 1)

    def test_hand_action_duplicate_payment_stays_unresolved(self):
        from types import SimpleNamespace
        from native_replay import NativeReplayEngine, Divergence
        source = self.fixture("OSK/S107-070")
        for _ in range(2):
            self.put(self.p.hand, "BRD/W139-088")
        def fail(kind):
            raise Divergence({"kind": kind})
        engine = NativeReplayEngine(SimpleNamespace(gs=self.gs, fail=fail))
        menu = engine.legal_main_actions(self.p)
        hands = [a for a in menu if a["kind"] == "hand_action"]
        self.assertEqual(len({a["uid"] for a in hands}), 2)
        with self.assertRaises(Divergence) as error:
            next(engine.execute_hand_action(self.p, hands[0]))
        self.assertEqual(error.exception.detail["kind"], "ambiguous_hand_payment")
        self.assertEqual(self.p.hand.size, 2)

    def test_hand_grant_diagnostic_requires_instance_and_preserves_failure(self):
        from native_parity import hand_action_diagnostic
        self.fixture("OSK/S107-070")
        source = self.put(self.p.hand, "BRD/W139-088")
        keys = {source.uid: 42}
        def inspect(observed):
            self.eng.legal_main_actions(self.p)
            return hand_action_diagnostic(self.eng, self.p, keys, observed)
        self.assertEqual(inspect(None), [])
        self.put(self.p.hand, Card("discard"))
        observed = dict(source=42, in_hand=True, category="HandAction",
                        cost="Discard 1 NameEquals マスカレイド · バニー セリア",
                        lines="a1cfa39739e37bb4d14120e78ce0742e05dddb9870af1f9f0bcd367460ed43b5",
                        requirement=sha256(b"||").hexdigest())
        self.assertIsNone(inspect(None)[0]["identity_match"])
        self.assertTrue(inspect(observed)[0]["identity_match"])
        self.assertTrue(inspect(observed)[0]["payable"])
        for altered in (dict(observed, source=43), dict(observed, cost=""),
                        dict(observed, lines=""), dict(observed, in_hand=False)):
            self.assertFalse(inspect(altered)[0]["identity_match"])
        self.assertEqual(self.p.hand.size, 2)

    def test_replay_discard_then_self_cost_requires_both_resources(self):
        from types import SimpleNamespace
        from native_replay import NativeReplayEngine
        for cid, stock in (("OSK/S133-046", 2), ("STS/W140-072", 0)):
            source = self.fixture(cid, stock=stock)
            replay = NativeReplayEngine(SimpleNamespace(gs=self.gs))
            self.assertFalse(replay.supported_main_acts(self.p, source))
            self.put(self.p.hand, Card("discard"))
            self.assertEqual([i for i, _ in replay.supported_main_acts(self.p, source)], [1])
            self.assertEqual(self.eng.supported_main_acts(self.p, source),
                             replay.supported_main_acts(self.p, source))
            self.assertNotIn(1, act_map.supported_blocks().get(cid, ()))
            if stock:
                source.pos = Pos.REST
                self.assertFalse(replay.supported_main_acts(self.p, source))
                source.pos = Pos.STAND
                self.gs.move(self.p.stock.top, self.p.wr)
                self.assertFalse(replay.supported_main_acts(self.p, source))
            self.assertEqual(self.p.hand.size, 1)

    def test_memory_act_keeps_native_gate_and_requires_live_cost(self):
        from types import SimpleNamespace
        from native_replay import NativeReplayEngine, replay_blocks

        source = self.fixture("OSK/S107-070")
        replay = NativeReplayEngine(SimpleNamespace(gs=self.gs))
        self.assertEqual(replay.supported_main_acts(self.p, source), [])
        self.assertEqual(self.eng.supported_main_acts(self.p, source), [])
        self.put(self.p.stock, Card("payment"))
        self.assertEqual([i for i, _ in self.eng.supported_main_acts(self.p, source)], [1])
        self.assertNotIn(1, act_map.supported_blocks().get(source.id, ()))
        self.assertEqual([index for index, _ in replay.supported_main_acts(self.p, source)], [1])
        changed = deepcopy(source.card)
        changed.blocks[1].body.append("DrawCard 1")
        self.assertFalse(replay_blocks(changed))
        duplicate = deepcopy(source.card)
        duplicate.blocks.append(deepcopy(duplicate.blocks[1]))
        self.assertFalse(replay_blocks(duplicate))

    def test_replay_only_signatures_do_not_enable_live_projection(self):
        from native_parity import REPLAY_ACTS, replay_index

        for cid, (index, _, key) in REPLAY_ACTS.items():
            with self.subTest(cid=cid):
                card = self.db.get(cid)
                ability = dict(ability_from_entry(cid, key), effect_number=1)
                self.assertEqual(replay_index(card, ability, card_instance=1), index)
                with self.assertRaises(act_map.MappingError):
                    act_map.resolve(cid, ability, card_instance=1)
                with self.assertRaises(act_map.MappingError):
                    replay_index(card, ability, card_instance=2)
                ability["semantic"]["lines_sha256"] = "0" * 64
                with self.assertRaises(act_map.MappingError):
                    replay_index(card, ability, card_instance=1)

    def test_python_execution_is_independent_of_native_mapping_status(self):
        source = self.fixture("STS/W140-001")
        self.put(self.p.stage["right"], "STS/W140-024")
        self.assertEqual([index for index, _ in self.eng.supported_main_acts(self.p, source)], [2])
        self.assertNotIn(2, act_map.supported_blocks().get(source.id, ()))
        statuses = [entry["status"] for (card_id, _), entry in act_map.ENTRIES.items()
                    if card_id == source.id]
        self.assertEqual(statuses, ["mapped"])

    def test_native_and_python_fingerprints_bind_after_block_reordering(self):
        for (card_id, key), entry in act_map.ENTRIES.items():
            with self.subTest(card=card_id, ability=entry["block_index"]):
                card = deepcopy(self.db.get(card_id))
                before = dict(python_acts.bound_blocks(card))
                card.blocks.reverse()
                after = dict(python_acts.bound_blocks(card))
                ability = ability_from_entry(card_id, key)
                index = act_map.resolve(card_id, ability, require_verified=False)
                self.assertIs(after[index], before[index])
                self.assertEqual(python_acts.fingerprint(card, after[index]), entry["python_sha256"])
                requirement = after[index].activation_requirement + "||"
                self.assertEqual(sha256(requirement.encode("utf-8")).hexdigest(), key[4])
                # Equal expense and a matching list position cannot replace the effect.
                after[index].body.append("Message changed")
                self.assertNotIn(index, dict(python_acts.bound_blocks(card)))
        self.assertEqual(act_map.describe()["sha256"],
                         "a231a0ceed0e3d220c9df42bbc2ce11cd16854321508cf5f9e988ed98ba13bde")

    def test_recall_binding_rejects_changed_grant_source(self):
        card = deepcopy(self.db.get("STS/W140-001"))
        block = dict(python_acts.bound_blocks(card))[2]
        origin = next(parent for parent in card.blocks
                      if any(child is block for group in parent.grants.values() for child in group))
        origin.body.insert(0, "Message changed grant")
        self.assertNotIn(2, dict(python_acts.bound_blocks(card)))

    def test_duplicate_python_semantics_cannot_be_resolved(self):
        card = deepcopy(self.db.get("BRD/W139-001"))
        card.blocks.append(deepcopy(card.blocks[0]))
        self.assertEqual([index for index, _ in python_acts.bound_blocks(card)], [1])

    def test_reordered_brd_brainstorm_pays_then_selects_from_the_peek(self):
        source = self.fixture("BRD/W139-001", stock=1)
        source.card = deepcopy(source.card)
        source.card.blocks.reverse()
        picked = self.put(self.p.deck, Card("pick"))
        for spec in (Card("unused-a"), Card("unused-b"), Card("flip-a"), Card("flip-b"),
                     Card("flip-c"), Card("one-cx", cat="Climax")):
            self.put(self.p.deck, spec)
        paid = self.p.stock.top
        main, request = self.begin(0)
        self.assertEqual(source.pos, Pos.REST)
        self.assertIn(paid, self.p.wr.cards)
        self.assertEqual(len(request["uids"]), 3)
        self.finish(main, self.choose(main, request, picked))
        self.assertEqual(self.p.hand.cards, [picked])
        self.assertFalse(self.eng.supported_main_acts(self.p, source))

    def test_brd_second_act_pays_nested_cost_and_places_selected_character(self):
        source = self.fixture("BRD/W139-001", stock=1)
        source.card = deepcopy(source.card)
        source.card.blocks.reverse()
        self.put(self.p.level_zone, Card("level"))
        self.p.level = 1
        targets = [self.put(self.p.wr, Card(f"rpg-{idx}", traits=("RPG",))) for idx in range(2)]
        self.put(self.p.wr, Card("too-costly", cost=1, traits=("RPG",)))
        main, request = self.begin(1)
        self.assertEqual(request["t"], "yesno")
        self.assertTrue(source.on_stage)
        self.assertEqual(self.p.stock.size, 1)
        request = main.send(True)
        self.assertIn(source, self.p.wr.cards)
        self.assertFalse(self.p.stock.size)
        request = self.choose(main, request, targets[1], [*targets, source])
        self.assertEqual(request["t"], "slot_place")
        self.assertCountEqual(request["slots"], self.p.stage)
        self.finish(main, main.send("right"))
        self.assertIs(self.p.stage["right"].top, targets[1])
        self.assertIs(targets[0].zone, self.p.wr)

    def test_brd_optional_nested_cost_can_be_declined(self):
        source = self.fixture("BRD/W139-001", stock=1)
        stock = self.p.stock.top
        main, request = self.begin(1)
        self.assertEqual(request["t"], "yesno")
        self.finish(main, main.send(False))
        self.assertIs(self.p.stock.top, stock)
        self.assertIs(self.p.stage["mid"].top, source)

    def test_sts_brainstorm_recovers_selected_waiting_room_character(self):
        source = self.fixture("STS/W140-008", stock=1)
        targets = [self.put(self.p.wr, Card(f"recover-{idx}")) for idx in range(2)]
        self.put(self.p.deck, Card("one-cx", cat="Climax"))
        paid = self.p.stock.top
        main, request = self.begin(2)
        self.assertEqual(source.pos, Pos.REST)
        self.assertIn(paid, self.p.wr.cards)
        self.finish(main, self.choose(main, request, targets[1]))
        self.assertIn(targets[1], self.p.hand.cards)
        self.assertIn(targets[0], self.p.wr.cards)

    def test_sts_mill_sends_self_and_bounces_only_the_selected_opponent(self):
        source = self.fixture("STS/W140-013")
        eligible = [self.put(self.opp.stage[slot], Card(f"front-{slot}"), player=self.opp)
                    for slot in ("left", "mid")]
        too_high = self.put(self.opp.stage["right"], Card("too-high", level=4), player=self.opp)
        back = self.put(self.opp.stage["leftback"], Card("back"), player=self.opp)
        climax = self.put(self.opp.deck, Card("milled-cx", cat="Climax"))
        staged_counts = (self.p.deck.size, self.opp.deck.size)
        main, request = self.begin(1)
        self.assertIs(source.zone, self.p.wr)
        self.assertEqual((self.p.deck.size, self.opp.deck.size), tuple(n - 2 for n in staged_counts))
        self.assertIs(climax.zone, self.opp.wr)
        request = self.choose(main, request, eligible[1], eligible)
        self.assertTrue(request["opt"])
        self.finish(main, main.send([]))
        self.assertIs(eligible[1].zone, self.opp.hand)
        self.assertTrue(all(card.on_stage for card in (eligible[0], too_high, back)))

    def test_sts_change_places_selected_card_in_source_slot_and_refreshes_bonuses(self):
        source = self.fixture("STS/W140-019")
        self.put(self.p.stage["left"], Card("support", blocks=[Block("Cont", "GiveAll", ["GainPower 500"])]))
        for i in range(3):
            self.put(self.p.level_zone, Card(f"level-{i}"))
        self.p.level = 3
        targets = [self.put(self.p.hand, cid) for cid in ("STS/W140-004", "STS/W140-004PS")]
        miss = self.put(self.p.hand, Card("different-character"))
        main, request = self.begin(1)
        self.assertIs(source.zone, self.p.wr)
        request = self.choose(main, request, targets[1], targets)
        self.finish(main, request)
        self.assertIs(self.p.stage["mid"].top, targets[1])
        self.assertEqual(targets[1].pos, Pos.STAND)
        self.assertEqual(targets[1].power(), targets[1].card.power + 2500)
        self.assertCountEqual(self.p.hand.cards, [targets[0], miss])

    def test_sts_memory_cost_and_trait_filtered_recovery(self):
        source = self.fixture("STS/W140-024")
        target = self.put(self.p.wr, "STS/W140-055")
        other = self.put(self.p.wr, "STS/W140-055")
        miss = self.put(self.p.wr, Card("no-matching-trait"))
        main, request = self.begin(0)
        self.assertEqual(self.p.memory.cards, [source])
        self.assertFalse(request["opt"])
        self.finish(main, self.choose(main, request, target, [target, other]))
        self.assertEqual(self.p.hand.cards, [target])
        self.assertIs(other.zone, self.p.wr)
        self.assertIs(miss.zone, self.p.wr)

    def test_mandatory_recovery_still_activates_without_a_matching_card(self):
        source = self.fixture("STS/W140-024")
        miss = self.put(self.p.wr, Card("wrong-trait"))
        main, request = self.begin(0)
        self.finish(main, request)
        self.assertEqual(self.p.memory.cards, [source])
        self.assertEqual(self.p.wr.cards, [miss])
        self.assertFalse(self.p.hand.cards)

    def test_named_recovery_rechecks_after_payment_and_after_a_stale_reply(self):
        source = self.fixture("SFN/S108-017", stock=1)
        name = "“勇者”ヒンメル"
        paid = self.p.stock.top
        paid.card = Card("valid-stock", name=name)
        other = self.put(self.p.wr, Card("valid-wr", name="“故郷の花” フリーレン＆ヒンメル"))
        miss = self.put(self.p.wr, Card("wrong-name"))
        main, request = self.begin(2)
        self.assertEqual(self.p.memory.cards, [source])
        self.assertEqual(self.p.stock.size, 0)
        self.assertFalse(request["opt"])
        stale_index = request["uids"].index(other.uid)
        self.gs.move(other, self.p.memory)
        request = main.send([stale_index])
        self.assertEqual(request["uids"], [paid.uid])
        self.assertFalse(request["opt"])
        # An empty response cannot decline a mandatory pick with a legal target.
        self.finish(main, main.send([]))
        self.assertEqual(self.p.hand.cards, [paid])
        self.assertIn(miss, self.p.wr.cards)
        self.assertIn(other, self.p.memory.cards)

    def test_optional_recovery_preserves_the_empty_choice(self):
        source = self.fixture("STS/W140-008", stock=1)
        target = self.put(self.p.wr, Card("can-decline"))
        self.put(self.p.deck, Card("one-cx", cat="Climax"))
        main, request = self.begin(2)
        self.assertTrue(request["opt"])
        self.assertIn(target.uid, request["uids"])
        self.finish(main, main.send([]))
        self.assertEqual(source.pos, Pos.REST)
        self.assertEqual(self.p.stock.size, 0)
        self.assertIn(target, self.p.wr.cards)
        self.assertFalse(self.p.hand.cards)

    def test_sts_discard_then_sacrifice_and_resolves_both_searches(self):
        source = self.fixture("STS/W140-077")
        options = [self.put(self.p.hand, Card(f"discard-{idx}")) for idx in range(2)]
        recovered = self.put(self.p.wr, Card("level-one", level=1))
        main, request = self.begin(0)
        self.assertTrue(source.on_stage)
        request = self.choose(main, request, options[1], options)
        self.assertEqual(self.p.wr.cards, [recovered, options[1], source])
        request = self.choose(main, request, recovered, [recovered])
        self.finish(main, self.choose(main, request, source, [source]))
        self.assertCountEqual(self.p.hand.cards, [options[0], recovered])
        self.assertEqual(self.p.memory.cards, [source])
        self.assertIs(options[1].zone, self.p.wr)

    def test_illegal_acts_are_absent_and_stale_choices_cannot_pay(self):
        for card_id, ability, stock, change in (
            ("BRD/W139-001", 0, 1, "stock"), ("BRD/W139-001", 1, 0, "rest"),
            ("STS/W140-024", 0, 0, "rest"), ("STS/W140-077", 0, 0, "hand"),
            ("STS/W140-013", 1, 0, "source"),
        ):
            with self.subTest(card=card_id, ability=ability, change=change):
                source = self.fixture(card_id, stock=stock)
                if change == "hand":
                    self.put(self.p.hand, Card("payment"))
                main = self.eng.main_phase(self.p)
                request = next(main)
                stale = next(action for action in request["acts"] if action.get("ability") == ability)
                if change == "rest":
                    source.pos = Pos.REST
                elif change == "source":
                    self.gs.move(source, self.p.wr)
                    self.put(self.p.stage["mid"], card_id)  # Same template, different instance.
                else:
                    zone = self.p.stock if change == "stock" else self.p.hand
                    self.gs.move(zone.top, self.p.deck)
                self.assertNotIn(stale, self.eng.legal_main_actions(self.p))
                with self.assertRaises(StopIteration):
                    main.send(stale)
                self.assertFalse(self.eng.main_act_uses)

    def test_cost_alone_is_not_a_mapping(self):
        card_id, key = next(iter(act_map.ENTRIES))
        ability = ability_from_entry(card_id, key)
        ability["semantic"]["text_sha256"] = "0" * 64
        with self.assertRaisesRegex(act_map.MappingError, "unmapped_act"):
            act_map.resolve(card_id, ability)

    def test_invalid_card_or_instance_is_rejected(self):
        card_id, key = next(iter(act_map.ENTRIES))
        ability = ability_from_entry(card_id, key)
        with self.assertRaisesRegex(act_map.MappingError, "card_mismatch"):
            act_map.resolve("OTHER/CARD", ability)
        with self.assertRaisesRegex(act_map.MappingError, "instance_mismatch"):
            act_map.resolve(card_id, ability, card_instance=2)

    def test_injectivity_rejects_distinct_abilities_sharing_a_block(self):
        key_a = ("Act", "1", "a", "a", "a", 0, False, None, None)
        key_b = ("Act", "1", "b", "b", "b", 0, False, None, None)
        entries = {
            ("TEST/001", key_a): {"block_index": 0, "supported": True},
            ("TEST/001", key_b): {"block_index": 0, "supported": True},
        }
        with self.assertRaisesRegex(ValueError, "distinct native abilities"):
            act_map.assert_injective(entries)


if __name__ == "__main__":
    unittest.main()
