"""Tests for the evidence-backed native ACT map."""

from collections import Counter
from pathlib import Path
import unittest

import act_map
import cards
from cards import Card
from rules import Engine
from state import GameState, Pos


GAME_ROOT = Path(r"D:\CyberWS CH-0.7")


def _engine_with(card_id):
    db = cards.CardDB(GAME_ROOT / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    gs = GameState(db, [[], []], seed=1)
    p = gs.players[0]
    source = gs.spawn(db.get(card_id), 0)
    gs.move(source, p.stage["mid"])
    source.pos = Pos.STAND
    for i in range(5):
        gs.move(gs.spawn(Card(f"stock{i}"), 0), p.stock)
    for i in range(4):
        gs.move(gs.spawn(Card(f"hand{i}", cat="Character"), 0), p.hand)
    for i in range(40):
        gs.move(gs.spawn(Card(f"deck{i}", cat="Character"), 0), p.deck)
        gs.move(gs.spawn(Card(f"opdeck{i}", cat="Character"), 1), gs.players[1].deck)
    for i in range(4):
        gs.move(gs.spawn(Card(f"wr{i}", cat="Character"), 0), p.wr)
    engine = Engine(gs, None, seed=1)
    engine.rule_audit = Counter()
    return gs, engine, p, source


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

    def test_only_verified_blocks_are_formal_candidates(self):
        self.assertNotIn(2, act_map.supported_blocks().get("STS/W140-001", ()))
        statuses = [entry["status"] for (card_id, _), entry in act_map.ENTRIES.items()
                    if card_id == "STS/W140-001"]
        self.assertEqual(statuses, ["mapped"])

    def test_verified_blocks_enumerate_and_execute(self):
        for card_id, blocks in act_map.supported_blocks().items():
            for block_index in blocks:
                with self.subTest(card_id=card_id, block=block_index):
                    gs, engine, p, source = _engine_with(card_id)
                    acts = engine.supported_main_acts(p, source)
                    self.assertIn(block_index, [index for index, _ in acts])
                    block = source.card.blocks[block_index]
                    list(engine.fx.run(block.body, source, p, targets=[source]))
                    self.assertFalse(gs.game_over)
                    self.assertFalse([key for key in engine.rule_audit
                                      if "command:" in key])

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
