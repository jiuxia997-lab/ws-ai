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

    def test_replay_world_ignores_real_unknown_assignments(self):
        def sample(shift):
            gs, p, _ = self.game()
            eng = ls.g.StrictEngine(gs, 174, deck_reorder=True)
            for player in gs.players:
                gs.move(player.deck.top, player.stage["mid"])
                if shift:
                    player.deck.cards.reverse()
                gs.move(player.deck.top, player.stock)
                gs.move(player.deck.top, player.memory, face_up=False)
                gs.attach_marker(player.deck.top, player.stage["mid"].top, face_up=False)
            opp = gs.players[1]
            gs.move(opp.deck.top, opp.hand)
            ls.sample_replay_world(eng, {"t": "yesno", "p": 1}, [self.tuizi_ids, self.mxd_ids], 90)
            return [[c.id for z in (x.deck, x.hand, x.stock, x.memory, x.stage["mid"].top.markers)
                     for c in z.cards] for x in gs.players]
        self.assertEqual(sample(False), sample(True))

    def test_strict_slot_ability_and_instance(self):
        action = arena.Action({"hand": 1}, {"id": "x"}, "mid", kind="play_char")
        frame = {"cards": [{"id": "x"}], "me": {"hand": ["x", "x"], "hand_uids": [4, 9]},
                 "actions": [{"kind": "play_char", "slot": 0, "instance": 9}]}
        match = lambda: ls.match_native_action_to_sim(frame, 0, [action])
        self.assertIsNone(match())
        frame["actions"][0]["slot"] = 1
        self.assertIs(match(), action)
        frame["actions"][0]["instance"] = 4
        self.assertIsNone(match())
        action.kind, action.ability_index = "use_act", 7
        frame["actions"][0].update(kind="use_act", ability_index=2)
        self.assertIsNone(match())

    def test_crn_rejects_incomplete_comparison(self):
        search = ls.LiveWithinTurnSearcher(self.model, self.db, self.tuizi_ids, self.mxd_ids, k_det=3)
        seen = []
        def rollout(frame, ci, seed):
            seen.append((ci, seed))
            return None if len(seen) == 5 else float(ci)
        search._rollout_candidate = rollout
        f = {"turn": 3, "t": "attack_choice", "actions": [{}]*3}
        idx, info = search.select_action(f, {"probabilities": [.6, .3, .1]})
        self.assertFalse(info["searched"])
        self.assertEqual((idx, info["candidate"], info["seed"]), (0, 1, seen[1][1]))

    def test_resume_attack_does_not_reenter_phase(self):
        gs, player, _ = self.game()
        eng = ls.g.StrictEngine(gs, 174, deck_reorder=True)
        gs.turn_no = 3
        for slot in ("left", "right"):
            gs.move(next(c for c in player.deck.cards if c.is_character), player.stage[slot])
        player.stage["left"].top.pos = ls.Pos.REST
        calls = []
        def fire(event, *args, **kwargs):
            calls.append(event)
            yield from ()
        eng.fire = fire
        req = next(eng.play_turn_from(player, "Attack", resume=True))
        self.assertEqual(req["slots"], ["right"])
        self.assertFalse(calls)

    def test_wire_semantics_and_simulator_columns(self):
        import quest_features as qf
        gs, player, _ = self.game()
        eng = ls.g.StrictEngine(gs, 174, deck_reorder=True)
        gs.phase = "Attack"
        for slot in ("left", "mid"):
            gs.move(player.deck.top, player.stage[slot])
        player.stage["mid"].top.pos = ls.Pos.REST
        targets = [player.stage[k].top for k in ("left", "mid")]
        req = dict(t="choose", p=1, amt=1, opt=1, uids=[x.uid for x in targets],
                   meta="RestAndMoveToBackstage")
        acts = arena.enumerate_actions(eng, req)
        frame = {"t": "choose", "phase": "Attack", "me": {"stage": [c.id for c in targets],
                 "stage_pos": [0, 1], "lv_cards": []}, "sync": {"stage": req["uids"],
                 "effect": {"lines": ["ChooseCharacter", "RestAndMoveToBackstage"], "pc": 0}}}
        actual = qf.extract_semantic_features_from_frame(frame, acts, self.db, own_deck_ids=self.tuizi_ids)
        self.assertEqual(actual, qf.extract_semantic_features(eng, req, acts))
        self.assertEqual(actual[1][1][4], 1.)

    def test_memory_names_traits_and_db_cache(self):
        import quest_features as qf
        from types import SimpleNamespace as NS
        def database(body):
            card = NS(blocks=[NS(body=body)])
            return NS(get=lambda _: card)
        db = database(["If LocationContains Memory 4 NameEquals full",
                       "If Not LocationContains Memory 8 NameEquals other",
                       "If LocationContains Level 2 HasTrait A|B"])
        idx = qf.analyze_deck_quests(db, ["same"])
        self.assertEqual(idx.memory_req, 4)
        self.assertTrue(idx.needs_memory(4, [NS(name="full extra")]*4))
        self.assertFalse(idx.needs_memory(4, [NS(name="full")]*4))
        self.assertTrue(idx.card_matches_req(NS(traits=["B"]), idx.level_reqs[0]))
        self.assertEqual(qf.analyze_deck_quests(database([]), ["same"]).memory_req, 0)
        ids = ls.load_deck_ids(REPO / "decks/ch07/airen_v2.txt")
        self.assertEqual(qf.analyze_deck_quests(self.db, ids).memory_req, 4)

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
                    if not info["searched"] and info.get("reason") == "non_unique_or_missing_action":
                        ci = info["candidate"]
                        self.assertGreater(hand_ids.count(frame["cards"][ci]["id"]), 1)
                        self.assertEqual(idx, max(range(len(res["probabilities"])), key=res["probabilities"].__getitem__))
                        continue
                    self.assertTrue(info["searched"], f"Expected searched=True on {t}, got {info}")
                    self.assertLess(info["elapsed_ms"], 5000.0)
                    checked[t] = info
                if len(checked) >= 5:
                    break
            if len(checked) >= 5:
                break
        self.assertEqual(len(checked), 5, f"Only checked {list(checked.keys())}")
        print(f"[test_r172_live_search] Checked real CH-0.7 frames: {checked}", flush=True)


if __name__ == "__main__":
    unittest.main()
