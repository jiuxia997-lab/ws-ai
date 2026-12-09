import unittest

from audit_decks import turn_limit_commands
from cards import Block


class DeckAuditTests(unittest.TestCase):
    def test_finds_commands_in_nested_granted_effects(self):
        child = Block("Auto", "OnAttack", ["TimesPerTurn 1", "RefundTimesPerTurn"])
        root = Block("Auto", "OnPlay", ["GainEffect"], grants={0: [child]})
        self.assertEqual(turn_limit_commands(root), {"TimesPerTurn", "RefundTimesPerTurn"})

    def test_ignores_text_and_similar_command_names(self):
        root = Block("Auto", "OnPlay", ["Text TimesPerTurn 1", "TimesPerTurnElse 1"])
        self.assertEqual(turn_limit_commands(root), set())


if __name__ == "__main__":
    unittest.main()
