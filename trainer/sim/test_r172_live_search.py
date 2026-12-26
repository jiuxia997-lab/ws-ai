"""Unit & real-frame smoke tests for R172 Universal Online Within-Turn AlphaZero Search."""
from collections import Counter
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
sys.path.insert(0, str(REPO / "tools"))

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

    def test_observer_hidden_permutation_and_zone_conservation(self):
        from r172_validate_live_search_ab import _synth_lossy_ch07_frame
        gs, _, _ = self.game()
        eng = ls.g.StrictEngine(gs, 174, deck_reorder=True)
        gs.turn_no = 4
        gs.phase = "Attack"
        for p in gs.players:
            host = next(c for c in p.deck.cards if c.is_character)
            gs.move(host, p.stage["mid"])
            gs.move(p.deck.top, p.hand)
            gs.move(p.deck.top, p.memory, face_up=False)
            gs.move(p.deck.top, p.memory, face_up=True)
            gs.attach_marker(p.deck.top, host, face_up=False)
            gs.attach_marker(p.deck.top, host, face_up=True)
            gs.move(p.deck.top, p.stock)
            gs.move(p.deck.top, gs.trigger_zone)
            gs.move(gs.trigger_zone.top, p.stock)
        eng.recompute_static()

        def project():
            p = gs.turn + 1
            req = dict(t="attack_mode", p=p, slot="mid", modes=["frontal", "side"],
                       cards=[{"id": gs.players[p-1].stage["mid"].top.id}] * 2)
            return _synth_lossy_ch07_frame(eng, req, arena.enumerate_actions(eng, req),
                                          71, include_public_zones=True)

        def search(frame, decks):
            searcher = ls.LiveWithinTurnSearcher(self.model, self.db, *decks, k_det=2)
            idx, info = searcher.select_action(frame, {"probabilities": [.55, .45]})
            self.assertTrue(info["searched"], info)
            return idx, info["scores"]

        for observer in (0, 1):
            gs.turn = observer
            eng.recompute_static()
            decks = [self.tuizi_ids, self.mxd_ids][::1 if observer == 0 else -1]
            frame = project()
            before = search(frame, decks)
            for p in gs.players:
                # Change identities in-place without changing public counts or tracker events.
                zones = [p.stock, p.memory, p.stage["mid"].top.markers]
                if p.idx != observer:
                    zones.append(p.hand)
                for i, z in enumerate(zones):
                    other = next(j for j, c in enumerate(p.deck.cards)
                                 if j >= i and c.id != z.bottom.id)
                    z.cards[0], p.deck.cards[other] = p.deck.cards[other], z.cards[0]
                    z.bottom.zone, p.deck.cards[other].zone = z, p.deck
                    z.bottom.face_up = False
                p.deck.cards.reverse()
            self.assertEqual(project(), frame)
            self.assertEqual(search(project(), [d[::-1] for d in decks]), before)
            world, _, _ = ls.reconstruct_game_state(self.db, frame, *decks, 719)
            for p, source in zip(world.players, gs.players):
                markers = p.stage["mid"].top.markers
                self.assertEqual((p.memory.size, markers.size, p.stock.size), (2, 2, 2))
                self.assertFalse(markers.bottom.face_up)
                self.assertEqual(markers.top.id, source.stage["mid"].top.markers.top.id)
                self.assertEqual(p.stock.top.id, gs.trackers[p.idx].entries[-1])
                self.assertEqual(sum(not c.face_up for c in p.memory.cards), 1)
                self.assertEqual(p.deck.size, source.deck.size)
                self.assertEqual(p.wr.size, 0)
                cards = [c for zone in (*p.zones.values(), *p.stage.values(), markers)
                         for c in zone.cards]
                self.assertEqual(len({c.uid for c in cards}), 50)
                self.assertEqual(Counter(c.id for c in cards),
                                 Counter(self.tuizi_ids if p.idx == 0 else self.mxd_ids))
            frame["op"]["dk"] += 1
            with self.assertRaises(ls.PublicFrameMismatch):
                ls.reconstruct_game_state(self.db, frame, *decks, 719)

    def test_crossed_holdout_rejects_overlap_and_confounding(self):
        import r174_protocol as protocol
        suites = {k: protocol.schedule(k) for k in protocol.SEEDS}
        protocol.validate(suites, range(197200001, 197200129))
        with self.assertRaisesRegex(ValueError, "overlap"):
            protocol.validate(suites, [suites["raw"][0][0]])
        suites["v3"][1] = suites["v3"][0]
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            protocol.validate(suites, [])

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
