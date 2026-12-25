"""Unit tests proving 100% Zero-Teacher autonomous model control (ZERO heuristic fallbacks) across all 8 decks."""
import os
from pathlib import Path
import unittest
import torch

import arena
import cards
import players
import training_gate as g


class TestR159ZeroTeacher(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("WS_GAME_ROOT"), "requires WS_GAME_ROOT")
    def test_zero_teacher_full_games_across_all_8_decks(self):
        root = Path(os.environ["WS_GAME_ROOT"])
        db = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
        deck_names = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]
        decks = arena.load_decks(db, root, deck_names)
        vocab = sorted({c for dk in decks.values() for c in dk})
        model = arena.ArenaNetV3(
            card_vocab=vocab,
            action_encoding=2,
            feature_schema_version=2,
            policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
            independent_critic_encoder=True,
            yesno_mode="learned_v1",
        ).eval()

        total_model = 0
        total_forced = 0
        for idx, dk in enumerate(deck_names):
            seed = 159001 + idx
            gs = g.ObservedState(db, [decks[dk], decks[dk]], seed=seed)
            gs.moves = []
            eng = g.StrictEngine(gs, seed, deck_reorder=True)
            eng.slot_enabled = True
            eng.protected_seats = {1}
            eng.episode = f"zt-{dk}-{seed}"
            eng.rows = [{"seq": 0}]
            eng.attack_observer = lambda *row: None
            learner = arena.ArenaDriver(
                eng, model, torch.Generator().manual_seed(seed),
                greedy=True, model_decisions=arena.ZERO_TEACHER_SCOPE,
            )
            opp = players.HeuristicDriver(eng)
            game = eng.play_game(first_player=idx % 2)
            req = next(game)
            steps = 0
            try:
                while req is not None and steps < 1500:
                    ans = learner.answer(req) if req["p"] == 1 else opp.answer(req)
                    req = game.send(ans)
                    steps += 1
            except StopIteration:
                pass
            fallbacks = sum(v for (_, src), v in learner.decision_sources.items()
                            if src in ("fallback", "heuristic", "teacher", "unrepresented_teacher"))
            self.assertEqual(fallbacks, 0, f"Deck {dk} had non-zero teacher fallback: {learner.decision_sources}")
            total_model += sum(v for (_, src), v in learner.decision_sources.items() if src == "model")
            total_forced += sum(v for (_, src), v in learner.decision_sources.items() if src == "forced")
        self.assertGreater(total_model, 100)

    @unittest.skipUnless(os.environ.get("WS_GAME_ROOT"), "requires WS_GAME_ROOT")
    def test_r161_fix_default_none_scope_preserves_legacy_fallback(self):
        """R161-fix P1-03: model_decisions=None must NOT silently route opt-in zero-teacher heads to the model."""
        root = Path(os.environ["WS_GAME_ROOT"])
        db = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
        decks = arena.load_decks(db, root, ["tuizi"])
        vocab = sorted(set(decks["tuizi"]))
        model = arena.ArenaNetV3(
            card_vocab=vocab, action_encoding=2, feature_schema_version=2,
            policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
            independent_critic_encoder=True, yesno_mode="learned_v1",
        ).eval()
        gs = g.ObservedState(db, [decks["tuizi"], decks["tuizi"]], seed=161001)
        gs.moves = []
        eng = g.StrictEngine(gs, 161001, deck_reorder=True)
        drv = arena.ArenaDriver(eng, model, torch.Generator().manual_seed(161001), greedy=True, model_decisions=None)
        # Draw opening hand for mulligan test
        p0 = gs.players[0]
        for _ in range(5):
            gs.move(p0.deck.top, p0.hand)
        drv.answer({"t": "mulligan", "p": 1, "uids": [c.uid for c in p0.hand.cards]})
        drv.answer({"t": "encore", "p": 1, "uid": p0.hand.cards[0].uid})
        drv.answer({"t": "number", "p": 1, "minimum": 0, "maximum": 2})
        self.assertEqual(drv.decision_sources[("mulligan", "fallback")], 1)
        self.assertEqual(drv.decision_sources[("mulligan", "model")], 0)
        self.assertEqual(drv.decision_sources[("encore", "fallback")], 1)
        self.assertEqual(drv.decision_sources[("encore", "model")], 0)
        self.assertEqual(drv.decision_sources[("number", "fallback")], 1)
        self.assertEqual(drv.decision_sources[("number", "model")], 0)


if __name__ == "__main__":
    unittest.main()
