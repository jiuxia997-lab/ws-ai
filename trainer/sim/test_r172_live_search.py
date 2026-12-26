"""Unit & real-frame smoke tests for R172 Universal Online Within-Turn AlphaZero Search."""
import json
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("WS_GAME_ROOT", r"D:\CyberWS CH-0.7")

SIM = Path(__file__).resolve().parent
REPO = SIM.parents[1]
sys.path.insert(0, str(SIM))

import arena  # noqa: E402
import cards  # noqa: E402
import live_search as ls  # noqa: E402
import native_arena as wire  # noqa: E402

CKPT = Path(r"D:\temp\ws-d11-native-9bfda18\r171\decoupled_heads\r171c_v3_H_yn_all3.pt")
R171_EVAL_DIR = Path(r"D:\temp\ws-d11-native-9bfda18\r171\eval_ch07_yn_all3_128\H_yn_all3_8deck_128")


class TestR172LiveSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["WS_GAME_ROOT"])
        cls.db = cards.CardDB(cls.root / "Weiss Schwarz_Data/StreamingAssets/Cards")
        cls.tuizi_ids = ls.load_deck_ids(REPO / "decks" / "ch07" / "tuizi.txt")
        cls.mxd_ids = ls.load_deck_ids(REPO / "decks" / "ch07" / "mxd.txt")
        cls.model = wire.load_policy(
            CKPT, sync_a2=True,
            v2_sha256="c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86",
        )

    def game(self):
        gs = ls.TrackedState(self.db, [self.tuizi_ids, self.mxd_ids], seed=174)
        gs.moves = []
        return gs, gs.players[0], gs.trackers[0]

    def test_legal_stock_events(self):
        gs, p, tracker = self.game()
        cx = next(c for c in p.deck.cards if c.is_climax)
        gs.move(cx, gs.trigger_zone)
        gs.move(cx, p.stock)
        self.assertFalse(cx.face_up)
        gs.move(p.deck.top, p.stock)
        self.assertEqual(tracker.snapshot(2), [cx.id, None])
        gs.move(p.stock.top, p.wr)
        self.assertEqual(tracker.snapshot(1), [cx.id])
        target = p.wr.top
        gs.move(target, gs.effect_zone, face_up=True)
        gs.move(target, p.stock)
        self.assertEqual(tracker.snapshot(2), [cx.id, target.id])
        gs.top_to_bottom(p.stock)
        self.assertEqual(tracker.entries, [target.id, cx.id])
        gs.move(p.stock.top, p.wr)
        self.assertEqual(tracker.entries, [target.id])
        gs.move(p.deck.top, p.stock)
        gs.shuffle(p.stock, gs.rng)
        self.assertEqual(tracker.snapshot(2), [None, None])
        gs.move(p.stock.top, p.wr)
        gs.move(p.stock.top, p.wr)
        self.assertEqual(tracker.entries, [])

    def test_public_reconstruction_and_level_zero_color(self):
        gs, p, _ = self.game()
        cx = next(c for c in p.deck.cards if c.is_climax)
        color = next(c for c in p.deck.cards if not c.is_climax and c.card.color == cx.card.color)
        wr = next(c for c in p.deck.cards if c.is_character and c.id != color.id)
        frame = {"p": 1, "me": {"hand": [cx.id], "wr_cards": [wr.id], "lv": 0,
                                "clk_cards": [color.id], "stk": 2,
                                "known_stock": [None, cx.id]}, "op": {"wr_cards": []}}
        for seed in range(5):
            game, eng, _ = ls.reconstruct_game_state(self.db, frame, self.tuizi_ids, self.mxd_ids, seed)
            player = game.players[0]
            self.assertEqual([c.id for c in player.wr.cards], [wr.id])
            self.assertEqual(player.stock.top.id, cx.id)
            self.assertEqual(player.deck.size, 45)
            self.assertTrue(eng.can_play(player, player.hand.top))
            game.move(player.clock.top, player.wr)
            self.assertFalse(eng.can_play(player, player.hand.top))

    def test_reverse_move_filtered_even_on_failed_rollout(self):
        search = ls.LiveWithinTurnSearcher(self.model, self.db, self.tuizi_ids, self.mxd_ids)
        search._rollout_candidate = lambda *args: None
        frame = {"turn": 2, "t": "main_action", "me": {}, "actions": [
            {"kind": "move", "slot": 3, "destination": 0}, {"kind": "pass"}]}
        prior = {"probabilities": [1., 0.]}
        self.assertEqual(search.select_action(frame, prior)[0], 0)
        frame["actions"][0].update(slot=0, destination=3)
        self.assertEqual(search.select_action(frame, prior)[0], 1)

    def test_frontal_reversal_side_soul_and_direct(self):
        gs, p, _ = self.game()
        attacker = next(c.id for c in p.deck.cards if c.is_character)
        defender = next(c.id for c in gs.players[1].deck.cards if c.is_character)
        frame = {"p": 1, "turn": 2, "t": "attack_mode",
                 "me": {"stage": [attacker], "wr_cards": []},
                 "op": {"stage": ["", "", defender], "wr_cards": []},
                 "arena": {"facing": [[2, 100]]},
                 "actions": [{"kind": m, "slot": 0} for m in ("frontal", "side")]}
        search = ls.LiveWithinTurnSearcher(self.model, self.db, self.tuizi_ids, self.mxd_ids, k_det=2)
        _, info = search.select_action(frame, {"probabilities": [.5, .5]})
        self.assertTrue(info["searched"])
        for mode in ("frontal", "side", "direct"):
            game, eng, _ = ls.reconstruct_game_state(self.db, frame, self.tuizi_ids, self.mxd_ids, 44)
            player, opp = game.players
            a, d = player.stage["left"].top, opp.facing("left")
            eng.recompute_static()
            self.assertEqual((d.level(), d.power()), (2, 100))
            if mode == "direct":
                game.move(d, opp.wr)
            def empty(*args, **kw):
                yield from ()
                return 0
            eng.fire = eng.trigger_check = eng.counter_step = eng.take_damage = empty
            soul = a.soul()
            attack = eng.perform_attack(player, "left", a)
            with self.assertRaises(StopIteration):
                if mode != "direct":
                    self.assertEqual(next(attack)["t"], "attack_mode")
                    attack.send(mode)
                else:
                    next(attack)
            self.assertEqual(a.soul() - soul, {"direct": 1, "side": -2, "frontal": 0}[mode])
            self.assertEqual(d.pos == ls.Pos.REVERSE, mode == "frontal")

    def test_reconstruct_and_search_real_ch07_frames(self):
        """Run LiveWithinTurnSearcher on real CH-0.7 frames across clock, main_action, climax_play, attack_choice."""
        searcher = ls.LiveWithinTurnSearcher(self.model, self.db, self.tuizi_ids, self.tuizi_ids, k_det=3)
        checked = {}
        for jf in sorted(R171_EVAL_DIR.rglob("native_policy.jsonl")):
            for line in jf.read_text(encoding="utf-8", errors="replace").splitlines():
                frame = json.loads(line)
                t = frame.get("t")
                if t in ls.PHASE_FOR_DECISION and t not in checked and len(frame.get("actions", [])) >= 2:
                    if frame.get("arena", {}).get("ownTurn") != 1:
                        continue
                    # Only test frames matching tuizi deck
                    hand_ids = frame.get("me", {}).get("hand") or []
                    if not any(cid.startswith("OSK/") for cid in hand_ids):
                        continue
                    res = wire.infer(self.model, frame)
                    idx, info = searcher.select_action(frame, res)
                    self.assertTrue(0 <= idx < len(frame["actions"]))
                    self.assertTrue(info["searched"], f"Expected searched=True on {t}, got {info}")
                    self.assertLess(info["elapsed_ms"], 5000.0)
                    checked[t] = info
                if len(checked) >= 4:
                    break
            if len(checked) >= 4:
                break
        self.assertGreaterEqual(len(checked), 3, f"Only checked {list(checked.keys())}")
        print(f"[test_r172_live_search] Checked real CH-0.7 frames: {checked}", flush=True)


if __name__ == "__main__":
    unittest.main()
