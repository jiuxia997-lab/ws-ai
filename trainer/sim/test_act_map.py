"""Tests for the evidence-backed native ACT map."""

import unittest

import act_map


def ability_from_entry(card_id, key, instance=1):
    origin = None
    if key[6]:
        origin = {"id": key[7], "instance": 9, "effectNumber": key[8], "category": "Cont"}
    return {
        "schema": 1, "kind": "act", "id": f"nact:{card_id}:{instance}",
        "card": {"template": card_id, "instance": instance},
        "category": key[0], "granted": key[6], "origin": origin,
        "semantic": {"cost": key[1], "text_sha256": key[2],
                     "lines_sha256": key[3], "requirement_sha256": key[4],
                     "activation_limit": key[5]},
    }


class ActMapTests(unittest.TestCase):
    def test_evidence_entries_resolve_to_declared_blocks(self):
        for (card_id, key), entry in act_map.ENTRIES.items():
            with self.subTest(card_id=card_id, block=entry["block_index"]):
                self.assertEqual(act_map.resolve(card_id, ability_from_entry(card_id, key)),
                                 entry["block_index"])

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
