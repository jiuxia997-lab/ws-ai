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
        frame.update(cards=[{"id": "x"}, None], stage_uids=[None, None, None, 7, None])
        frame["me"]["stage"] = ["", "", "", "x", ""]
        frame["actions"][0]["instance"] = 7
        prior = {"probabilities": [1., 0.]}
        self.assertEqual(search.select_action(frame, prior)[0], 0)
        frame["stage_uids"] = [7, None, None, None, None]
        frame["me"]["stage"] = ["x", "", "", "", ""]
        frame["actions"][0].update(slot=0, destination=3)
        self.assertEqual(search.select_action(frame, prior)[0], 1)

    def test_frontal_reversal_side_soul_and_direct(self):
        gs, p, _ = self.game()
        attacker = next(c.id for c in p.deck.cards if c.is_character)
        defender = next(c.id for c in gs.players[1].deck.cards if c.is_character)
        frame = {"p": 1, "turn": 2, "t": "attack_mode",
                 "me": {"stage": [attacker, "", "", "", ""], "wr_cards": [], "hnd": 0, "hand_uids": [],
                        "stage_uids": [33,None,None,None,None], "stage_pos": [0,None,None,None,None]},
                 "op": {"stage": ["", "", defender, "", ""], "wr_cards": [],
                        "stage_uids": [None, None, 22, None, None]},
                 "stage_uids": [33, None, None, None, None],
                 "arena": {"facing": [[2, 100]]},
                 "cards": [{"id": attacker, "arenaStand": 1}] * 2,
                 "actions": [{"kind": m, "slot": 0, "instance": 33, "target": 22, "source": "left"} for m in ("frontal", "side")]}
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
        for ids in ([], [4], [4, 4], [4, 999], [4, 9.0], None):
            frame["hand_uids"] = ids
            self.assertIsNone(match())
        frame["hand_uids"] = []
        frame["actions"][0]["instance"] = 999
        self.assertIsNone(match())
        search = ls.LiveWithinTurnSearcher(self.model, self.db, self.tuizi_ids, self.mxd_ids)
        with self.assertRaisesRegex(ValueError, "identity"):
            search.select_action(frame, {"probabilities": [1.]})
        del frame["hand_uids"]
        frame["actions"][0]["instance"] = 4
        self.assertIsNone(match())
        action.kind, action.ability_index = "use_act", 7
        frame["actions"][0].update(kind="use_act", ability_index=7, instance=12)
        frame["me"]["stage"] = ["", "x", "", "", ""]
        frame["stage_uids"] = [None, 12, None, None, None]
        self.assertIs(match(), action)
        frame["sync"] = {"stage": []}
        self.assertIsNone(match())
        del frame["sync"]
        frame["actions"][0]["ability_index"] = 2
        self.assertIsNone(match())

    def test_candidate_field_types(self):
        action = arena.Action({"hand": 0}, {"id": "x"}, "mid", kind="play_char")
        item = dict(kind="play_char", instance=1, slot=1, destination=1, target=1, amount=1, skip=False)
        frame = dict(cards=[{"id": "x"}], me=dict(hand=["x"], hand_uids=[1]), actions=[item])
        search = ls.LiveWithinTurnSearcher(self.model, self.db, self.tuizi_ids, self.mxd_ids)
        self.assertIs(ls.match_native_action_to_sim(frame, 0, [action]), action)
        with self.subTest(slot=True):
            self.assertIsNone(ls._slot_from_index(True))
        for field in ("instance", "target", "slot", "destination", "amount", "ability_index"):
            for value in (1.0, True, "1"):
                with self.subTest(field=field, value=value):
                    frame["actions"] = [dict(item, **{field: value})]
                    self.assertIsNone(ls.match_native_action_to_sim(frame, 0, [action]))
                    with self.assertRaises(ValueError):
                        search.select_action(frame, {"probabilities": [1.]})

    def test_search_parameter_types(self):
        for k, n in ((True, 2), (1., 2), (1, 2.), (1, True), (0, 2), (1, 1), ("1", 2)):
            with self.assertRaises(ValueError):
                ls.LiveWithinTurnSearcher(self.model, self.db, [], [], k_det=k, max_cands=n)
        ls.LiveWithinTurnSearcher(self.model, self.db, [], [], k_det=1, max_cands=2)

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
        for view in (frame, frame["me"]):
            view["stage_uids"] = frame["sync"].pop("stage")
            _, rows = qf.extract_semantic_features_from_frame(frame, acts, self.db, own_deck_ids=self.tuizi_ids)
            self.assertEqual([row[3:5] for row in rows], [[1.,0.], [0.,1.], [0.,0.]])
            frame["sync"]["stage"] = view.pop("stage_uids")
        frame["stage_uids"] = list(reversed(req["uids"]))
        with self.assertRaisesRegex(ValueError, "inconsistent stage"):
            qf.extract_semantic_features_from_frame(frame, acts, self.db, own_deck_ids=self.tuizi_ids)
        del frame["stage_uids"]
        frame["sync"]["effect"]["identity"] = "tx_token_v1"
        _, extra = qf.extract_semantic_features_from_frame(frame, acts, self.db, own_deck_ids=self.tuizi_ids)
        self.assertTrue(all(row[3:5] == [0., 0.] for row in extra))

    def strict_effect(self, cid):
        from collections import Counter
        gs, p, _ = self.game()
        eng = ls.g.StrictEngine(gs, 174, deck_reorder=True)
        eng.episode = "review3"
        eng.rows = [{"seq": 0}]
        eng.rule_audit = Counter()
        eng.attack_observer = lambda *args: None
        src = next(c for c in p.deck.cards if c.id == cid)
        gs.move(src, p.stage["mid"])
        gs.move(next(c for c in p.deck.cards if c.uid != 1), p.stock)
        for _ in range(2):
            gs.move(next(c for c in p.deck.cards if c.is_character and c.uid != 1), p.wr)
        for _ in range(1 if cid == "OSK/S121-065" else 2):
            gs.move(next(c for c in p.deck.cards if c.uid != 1 and c.card.level >= 2), p.hand)
        block = next(x for x in src.card.blocks if x.arg == "OnPlay" and x.body[0].startswith("PayCost"))
        return gs, eng, p, src, eng.fx.run(block.body, src, p)

    def test_pre_menu_rotation_and_trigger(self):
        def branch(shift, seed):
            gs, eng, p, src, gen = self.strict_effect("OSK/S121-065")
            deck = p.deck.cards
            deck[:] = deck[shift:] + deck[:shift]
            self.assertEqual(next(gen)["t"], "yesno")
            gen.send(True)
            req = gen.send([0])
            self.assertEqual(req["meta"], "SearchDeck")
            acts = arena.enumerate_actions(eng, req)
            state, matrix = arena.observe(eng, req, acts, action_encoding=2, feature_schema_version=3)
            torch = ls.torch
            with torch.inference_mode():
                ids = torch.tensor([[self.model.card_lookup.get((a.card or {}).get("id"), 0) for a in acts]])
                logp, *_ = self.model.policy_distribution(
                    state[None], matrix[None], ids, categories=torch.tensor([arena.action_categories("choose", acts)]),
                    mask=torch.ones((1,len(acts)), dtype=torch.bool), yesno_v1=arena.yn.batch([None]))
                ranking = torch.topk(logp[0].exp(), 3).indices.tolist()
            uid = 1
            self.assertIn(uid, req["uids"])
            ls.sample_replay_world(eng, req, [self.tuizi_ids, self.mxd_ids], seed)
            order = [(c.uid,c.id) for c in deck]
            with self.assertRaises(StopIteration):
                gen.send([req["uids"].index(uid)])
            self.assertEqual(p.hand.top.uid, uid)
            post = [c.id for c in deck]
            trigger = eng.trigger_check(p, src, gs.players[1])
            try:
                outcome = ("menu", next(trigger))
            except StopIteration as stop:
                outcome = ("soul", stop.value)
            return (req, state.numpy().tobytes(), matrix.numpy().tobytes(), ranking,
                    logp.numpy().tobytes(), order, post, outcome)
        for seed in (20181, 20182):
            reference = branch(0, seed)
            for shift in range(1, 45):
                self.assertEqual(branch(shift, seed), reference, (seed, shift))

    def test_full_deck_menu_pre_generation_rotation(self):
        first = None
        for shift in range(49):
            gs, player, _ = self.game()
            eng = ls.rules.Engine(gs, None, seed=174)
            src = next(c for c in player.deck.cards if c.id == "OSK/S121-065")
            gs.move(src, player.stage["mid"])
            deck = player.deck.cards
            deck[:] = deck[shift:] + deck[:shift]
            gen = eng.fx.run(["SearchDeck IsCharacter && Compare ThatCardsLevel 1 OrLess"], src, player)
            req = next(gen)
            ls.sample_replay_world(eng, req, [self.tuizi_ids, self.mxd_ids], 20181)
            state = req["uids"], req["ids"], [(c.uid, c.id) for c in deck]
            with self.assertRaises(StopIteration):
                gen.send([0])
            actual = state, [(c.uid, c.id) for c in deck]
            if first is None:
                first = actual
            self.assertEqual(actual, first)

    def review4_game(self, deck, source):
        ids = ls.load_deck_ids(REPO / "decks/ch07" / (deck + ".txt"))
        decks = [ids, self.tuizi_ids]
        gs = ls.TrackedState(self.db, decks, seed=174)
        gs.moves = []
        gs.phase = "Main"
        gs.turn_no = 3
        eng = ls.g.StrictEngine(gs, 174, deck_reorder=True)
        eng.episode = "review4"
        eng.rows = [{"seq":0}]
        eng.rule_audit = Counter()
        eng.attack_observer = lambda *args: None
        p = gs.players[0]
        gs.move(next(c for c in p.deck.cards if c.id == source), p.hand)
        return gs, eng, p, decks

    def play_review4_card(self, eng, p):
        gen = eng.main_phase(p)
        menu = next(gen)
        self.assertEqual(menu["t"], "main_action")
        action = next(a for a in menu["acts"] if a["kind"] == "play_char" and a["hand"] == 0 and a["slot"] == "mid")
        return gen, gen.send(action)

    def test_free_search_position_invariant_through_attack(self):
        from collections import Counter
        from r172_validate_live_search_ab import _synth_lossy_ch07_frame
        import r174_wire

        def run(offset):
            gs, p, _ = self.game()
            eng = ls.g.StrictEngine(gs, 174, deck_reorder=True)
            eng.episode, eng.rows, eng.rule_audit = "review5", [{"seq": 0}], Counter()
            eng.attack_observer = lambda *args: None
            gs.turn_no, gs.phase = 4, "Attack"
            for player in gs.players:
                host = next(c for c in player.deck.cards if c.is_character)
                gs.move(host, player.stage["mid"])
                gs.move(player.deck.top, player.hand)
                gs.move(player.deck.top, player.memory, face_up=False)
                gs.attach_marker(player.deck.top, host, face_up=False)
                for _ in range(2):
                    gs.move(player.deck.top, player.stock)
            eng.recompute_static()
            deck = p.deck.cards
            for index, cid in ((0, "OSK/S121-027"), (-1, "OSK/S133-063")):
                j = next(i for i,c in enumerate(deck) if c.id == cid)
                deck[index], deck[j] = deck[j], deck[index]
            target = deck[-1]
            deck[-1], deck[offset] = deck[offset], deck[-1]
            gs.remember_position(deck[0], 0, 0)
            src = p.stage["mid"].top
            effect = eng.fx.run(["SearchLocationForTargets Deck 1 1 IsCharacter",
                                 "RevealTargets", "MoveCard Hand"], src, p)
            menu = next(effect)["uids"]
            self.assertEqual(menu.index(target.uid), 29)
            with self.assertRaises(StopIteration):
                effect.send([menu.index(target.uid)])
            self.assertEqual(gs.known_decks[0][0][0][1], "OSK/S121-027")
            self.assertIsNone(gs.known_decks[1][0][0])
            self.assertFalse(gs.free_targets)
            req = next(eng.perform_attack(p, "mid", src))
            self.assertEqual(req["t"], "attack_mode")
            acts = arena.enumerate_actions(eng, req)
            frame = _synth_lossy_ch07_frame(eng, req, acts, 14, include_public_zones=True)
            r174_wire.project(frame, eng, acts)
            prior = wire.infer(self.model, frame, own_deck_ids=self.tuizi_ids)
            search = ls.LiveWithinTurnSearcher(self.model, self.db, self.tuizi_ids, self.mxd_ids,
                                               k_det=6, max_cands=5)
            idx, info = search.select_action(frame, prior)
            self.assertTrue(info["searched"], info)
            self.assertEqual(acts[idx].answer, "frontal")
            print("review5", offset, menu.index(target.uid), prior["probabilities"], info["scores"], idx)
            return menu, [c.uid for c in deck], frame, prior["probabilities"], info["scores"], idx

        self.assertEqual(run(-1), run(-2))

    def test_free_search_private_multi_and_scope(self):
        for move in (False, True):
            gs, owner, _ = self.game()
            eng = ls.rules.Engine(gs, None, seed=174)
            bottom = owner.deck.bottom
            gs.remember_position(bottom, 0, None)
            body = ["SearchLocationForTargets Deck 2 2 IsCharacter"]
            if move:
                body.append("MoveCard Hand")
            effect = eng.fx.run(body, None, owner)
            menu = next(effect)["uids"]
            targets = [c.uid for c in owner.deck.cards if c.is_character and c.id != bottom.id][:2]
            second = effect.send([menu.index(targets[0])])["uids"]
            self.assertNotIn(targets[0], second)
            with self.assertRaises(StopIteration):
                effect.send([second.index(targets[1])])
            self.assertFalse(gs.free_targets)
            self.assertEqual(gs.known_decks[0][0][0], (bottom.uid, bottom.id))
            self.assertEqual(gs.known_decks[1][0][0], None if move else (bottom.uid, bottom.id))
            self.assertEqual(len(gs.known_decks[0][0]), owner.deck.size)

    def test_public_and_private_deck_knowledge(self):
        for command, viewers in (("View", (0,)), ("Reveal", (0,1)), ("RevealTargets", (0,1))):
            for viewer in (0,1):
                gs, owner, _ = self.game()
                eng = ls.rules.Engine(gs, None, seed=174)
                other = gs.players[1]
                top = other.deck.top
                self.assertEqual(list(eng.fx.run(["TargetTop OpponentDeck 1", command], None, owner)), [])
                for seat in (0,1):
                    self.assertEqual(gs.known_decks[seat][1][-1],
                                     (top.uid, top.id) if seat in viewers else None)
                before = (top.uid,top.id)
                ls.sample_replay_world(eng, {"p":viewer+1, "t":"yesno"}, [self.tuizi_ids,self.mxd_ids], 2002)
                if viewer in viewers:
                    self.assertEqual((other.deck.top.uid, other.deck.top.id), before)
                gs.shuffle(other.deck,gs.rng)
                self.assertFalse(any(gs.known_decks[viewer][1]))

    def test_reveal_top_from_main(self):
        for seed in range(2000, 2032):
            gs, eng, p, decks = self.review4_game("8yfc", "PRS/S138-070")
            for _ in range(2):
                gs.move(next(c for c in p.deck.cards if c.is_character and c.id != "PRS/S138-060"), p.hand)
            top = next(c for c in p.deck.cards if c.id == "PRS/S138-060")
            p.deck.cards.remove(top)
            p.deck.cards.append(top)
            gen, pay = self.play_review4_card(eng, p)
            self.assertEqual(pay["t"], "yesno")
            gen.send(True)
            req = gen.send([0])
            self.assertEqual(req["meta"], "SearchWaitingRoom")
            for viewer in (0,1):
                self.assertEqual(gs.known_decks[viewer][0][-1], (top.uid, "PRS/S138-060"))
            ls.sample_replay_world(eng, req, decks, seed)
            self.assertIs(p.deck.top, top)
            self.assertEqual((top.id,top.level()), ("PRS/S138-060",3))
            self.assertTrue(all(gs.cards_by_uid[u].level() <= top.level() for u in req["uids"]))
            gen.close()

    def test_revealed_opponent_choice_from_main(self):
        for sample in (False, True):
            for pick in (0, 1):
                gs, eng, p, decks = self.review4_game("mxd", "BDY/W135-001")
                gs.move(p.deck.top, p.stock)
                gen, peek = self.play_review4_card(eng, p)
                self.assertEqual(peek["meta"], "ChooseCardsFromTargets")
                self.assertEqual(gen.send([])["t"], "yesno")
                req = gen.send(True)
                self.assertEqual(req["meta"], "SearchLocationForTargets")
                gen.send([0])
                req = gen.send([0])
                self.assertEqual(req["p"], 2)
                self.assertEqual(req["meta"], "OpponentChooseCardsFromTargets")
                refs = [gs.cards_by_uid[u] for u in req["uids"]]
                self.assertEqual(len(refs), 2)
                before = [c.id for c in refs]
                if sample:
                    ls.sample_replay_world(eng, req, decks, 2002)
                self.assertEqual(gen.send([pick])["t"], "main_action")
                self.assertEqual(before, [c.id for c in refs])
                self.assertIs(refs[pick].zone, p.wr)
                self.assertIs(refs[1-pick].zone, p.hand)
                self.assertEqual(gs.effect_zone.size, 0)
                self.assertFalse(any(gs.known_decks[0][0]))
                gen.close()

    def test_optional_revealed_zero_or_one(self):
        for count in (0,1):
            gs, eng, p, decks = self.review4_game("mxd", "BDY/W135-001")
            gs.move(p.deck.top, p.stock)
            gen, peek = self.play_review4_card(eng,p)
            gen.send([])
            req = gen.send(True)
            selected = gs.cards_by_uid[req["uids"][0]]
            if count:
                req = gen.send([0])
            self.assertEqual(gen.send([])["t"], "main_action")
            self.assertIs(selected.zone, p.wr if count else p.deck)
            self.assertEqual((gs.effect_zone.size, p.hand.size), (0,0))
            gen.close()

    def test_stage_usage_and_known_deck_projection(self):
        from r172_validate_live_search_ab import _synth_lossy_ch07_frame
        gs, p, _ = self.game()
        gs.turn_no = 4
        gs.phase = "Main"
        eng = ls.rules.Engine(gs, None, seed=174)
        c = next(c for c in p.deck.cards if c.is_character and c.card.blocks)
        gs.move(c,p.stage["mid"])
        other = gs.players[1]
        gs.remember_position(other.deck.top, -1, 0)
        gs.remember_position(p.deck.bottom, 0, None)
        gs.remember_position(p.deck.top, -1, 1)
        printed = c.card.blocks[0]
        c.auto_uses[c.effect_usage_key(printed)] = (4,1)
        granted = cards.Block("Auto","ProbeTiming",["TempLabel Fired"],granted=True,uses_per_turn=1)
        granted.grants[1] = [cards.Block("Auto", "Nested", ["Draw 1"])]
        c.timed_grants.append((granted,5))
        c.auto_uses[c.effect_usage_key(granted)] = (4,1)
        c.timed_bonuses.extend([("power",1000,4),("soul",1,5)])
        c.temp_labels["Turn1"] = 4
        c.played_from_hand_turn = 4
        c.dont_stand = True
        eng.recompute_static()
        frame = _synth_lossy_ch07_frame(eng,dict(t="main_action",p=1),[],7,include_public_zones=True)
        self.assertIsNone(frame["me"]["known_deck"][-1])
        self.assertNotIn("ProbeTiming",json.dumps(frame))
        for seed in (100,101):
            world, branch, _ = ls.reconstruct_game_state(self.db, frame,self.tuizi_ids,self.mxd_ids,seed)
            me, op = world.players
            self.assertEqual((me.deck.bottom.id,op.deck.top.id),(p.deck.bottom.id,other.deck.top.id))
            host = me.stage["mid"].top
            self.assertEqual(host.auto_uses[host.effect_usage_key(host.card.blocks[0])],(4,1))
            self.assertEqual(host.played_from_hand_turn,4)
            self.assertTrue(host.dont_stand)
            self.assertEqual(host.timed_bonuses,c.timed_bonuses)
            self.assertEqual(host.temp_labels, {"Turn1":4})
            dynamic = host.timed_grants[0][0]
            self.assertEqual(dynamic.body, ["TempLabel Fired"])
            self.assertEqual(dynamic.grants[1][0].body, ["Draw 1"])
            dynamic.body.append("Draw 2")
            dynamic.grants[1][0].body.clear()
            self.assertEqual(granted.body, ["TempLabel Fired"])
            self.assertEqual(granted.grants[1][0].body, ["Draw 1"])
            list(branch.fire("ProbeTiming",me,source=host))
            self.assertNotIn("Fired",host.temp_labels)
            list(branch.end_phase(me))
            self.assertEqual(host.timed_bonuses,[("soul",1,5)])
            world.turn_no = 5
            list(branch.fire("ProbeTiming",me,source=host))
            self.assertEqual(host.temp_labels["Fired"],5)
            self.assertNotIn("Fired",c.temp_labels)
            list(branch.end_phase(me))
            self.assertEqual((host.timed_bonuses,host.timed_grants),([],[]))
        with self.assertRaises(ls.PublicFrameMismatch):
            ls.reconstruct_game_state(self.db,dict(frame),self.tuizi_ids,self.mxd_ids,100)

    def test_native_trait_menus(self):
        import effects
        gs, eng, p, _ = self.review4_game("mxd", "BDY/W135-001")
        ctx = effects.Ctx(None,p)
        windows = {}
        for file in R171_EVAL_DIR.glob("g*/native_policy.jsonl"):
            for line in file.read_text("utf-8-sig").splitlines():
                if "CPK/WE53-16" not in line:
                    continue
                f = json.loads(line)
                effect = (f.get("sync") or {}).get("effect") or {}
                if f.get("t") != "choose" or effect.get("source") != "CPK/WE53-16":
                    continue
                cmd = effect["lines"][effect["pc"]]
                if "HasTrait" not in cmd:
                    continue
                condition = cmd[cmd.index("HasTrait"):]
                pool = [ls.CardInst(i,self.db.get(c["id"]),0) for i,c in enumerate(f["cards"]) if c]
                self.assertTrue(all(eng.fx.cond(condition,ctx,c) for c in pool))
                windows[file.parent.name, f["decision"]] = len(pool)
        self.assertEqual((len(windows), sum(windows.values())), (9,47))
        self.assertEqual(len(list(R171_EVAL_DIR.glob("g*/native_policy.jsonl"))),128)
        self.assertEqual((windows["g049",50],windows["g049",52]), (4,20))
        self.assertTrue(eng.fx.cond("NameContains nonexistent | " + p.hand.top.card.name, ctx, p.hand.top))

    def test_known_top_reorder_and_shuffle(self):
        for swap in (False, True):
            for seed in range(2000, 2032):
                gs, eng, p, src, gen = self.strict_effect("OSK/S133-003")
                next(gen)
                gen.send(True)
                reorder = gen.send([0])
                self.assertEqual(reorder["t"], "deck_reorder")
                req = gen.send(reorder["pairs"] if swap else [])
                self.assertEqual(req["meta"], "SearchLocationForTargets")
                before = [(c.uid, c.id) for c in p.deck.cards[-2:]]
                self.assertFalse(any(gs.known_decks[1][0]))
                ls.sample_replay_world(eng, req, [self.tuizi_ids, self.mxd_ids], seed)
                self.assertEqual(before, [(c.uid, c.id) for c in p.deck.cards[-2:]])
                gs.top_to_bottom(p.deck)
                self.assertEqual(gs.known_decks[0][0][0], before[-1])
                gs.move(p.deck.top, p.hand)
                self.assertEqual(gs.known_decks[0][0][0], before[-1])
                gs.shuffle(p.deck, gs.rng)
                self.assertFalse(any(gs.known_decks[0][0]))
                gen.close()

    def test_search_order_and_peek_continuation(self):
        def search(reverse, multi=False):
            gs, p, _ = self.game()
            eng = ls.rules.Engine(gs, None, seed=174)
            source = next(c for c in p.deck.cards if c.id == "OSK/S121-065")
            gs.move(source, p.stage["mid"])
            cmd = "SearchLocationForTargets Deck 0 2" if multi else "SearchDeck"
            gen = eng.fx.run([cmd + " IsCharacter && Compare ThatCardsLevel 1 OrLess"], source, p)
            if reverse:
                p.deck.cards.reverse()
            req = next(gen)
            if multi:
                first = req["uids"][0]
                req = gen.send([0])
                self.assertNotIn(first, req["uids"])
            ls.sample_replay_world(eng, req, [self.tuizi_ids, self.mxd_ids], 2020)
            order = [(c.uid, c.id) for c in p.deck.cards]
            with self.assertRaises(StopIteration):
                gen.send([0])
            model = ls.LiveWithinTurnSearcher(self.model, self.db, self.tuizi_ids, self.mxd_ids)
            score = model._eval_end_of_turn_value(eng, 0)
            return req["uids"], order, score, [c.id for c in p.deck.cards]
        for multi in (False, True):
            self.assertEqual(search(True, multi), search(False, multi))
        for seed in (2019, 2020, 2021, 2056):
            gs, p, _ = self.game()
            eng = ls.rules.Engine(gs, None, seed=174)
            source = next(c for c in p.deck.cards if c.id == "OSK/S121-027")
            gs.move(source, p.stage["mid"])
            cards = [c for c in p.deck.cards if c.card.level >= 1][:2]
            cards += [c for c in p.deck.cards if c.card.level == 0][:2]
            for c in cards:
                gs.move(c, p.deck)
            gen = eng.fx.run(["Peek Deck 4", "ChooseCardsFromTargets 0 1 Compare ThatCardsLevel 1 OrMore",
                              "RevealTargets", "MoveCard Hand", "PutTheRestIntoTheWaitingRoom"], source, p)
            req = next(gen)
            self.assertEqual(len(req["ids"]), 2)
            before = [(c.uid, c.id) for c in gs.effect_zone.cards]
            ls.sample_replay_world(eng, req, [self.tuizi_ids, self.mxd_ids], seed)
            self.assertEqual(before, [(c.uid, c.id) for c in gs.effect_zone.cards])
            with self.assertRaises(StopIteration):
                gen.send([0])
            self.assertEqual(p.hand.top.id, req["ids"][0])
            self.assertEqual(p.wr.size, 3)

    def test_observer_shard_resume_and_binomial(self):
        import r174_shards as shards
        from r172_validate_live_search_ab import exact_two_sided
        import tempfile
        self.assertEqual(exact_two_sided(128, 128), 1.)
        self.assertEqual(exact_two_sided(0, 0), 1.)
        self.assertGreater(exact_two_sided(94, 34), 0.)
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            path = directory / "AZS1_search_shard.pt"
            import numpy as np
            from copy import deepcopy
            record = dict(gen=1, tag="AZS1", observer_protocol=3, producer=shards.producer(),
                          inputs=shards.inputs(CKPT), search_games=1, search_decisions=1,
                          search_config=shards.search_config(3,1,256,False))
            features = np.zeros((2, arena.ACTION_DIM_V3), dtype=np.float16)
            digest = shards.hashlib.sha256(features[0].tobytes()).hexdigest()
            label = dict(observer_protocol=3, game_id=197110001, seat=1, t="yesno", z_term=1.,
                         actions=[("decline", True, "", digest), ("accept", False, "", digest)],
                         state=np.zeros(arena.STATE_DIM_V3, dtype=np.float16), candidates=features,
                         categories=np.array([18,17], dtype=np.int16), card_ids=np.zeros(2, dtype=np.int32),
                         yn_feat=arena.yn.UNKNOWN, p_search=np.full(2, .5, dtype=np.float32),
                         p_ref=np.full(2, .5, dtype=np.float32), v_root=0., q_gap=0., q_values={0:0., 1:0.})
            def publish(row):
                ls.torch.save([row], path)
                record["shard_sha256"] = shards.hashlib.sha256(path.read_bytes()).hexdigest()
            state = dict(search_config=record["search_config"], gen_logs=[record], shard_paths=[str(path)])
            with self.assertRaisesRegex(ValueError, "incompatible resume"):
                list(shards.verified(state, directory, expected=shards.search_config(4,1,256,False)))
            stale = deepcopy(record["search_config"])
            stale["config"]["k_det"] = 4
            with self.assertRaises(ValueError):
                shards.verify_config(stale)
            for pair in (("decline","decline"),("accept","decline"),("unknown","accept"),
                         ("decline",), ("decline","accept","accept")):
                bad = deepcopy(label)
                bad["actions"] = [(k, k=="decline", "", digest) for k in pair]
                bad["categories"] = np.array([18 if k=="decline" else 17 for k in pair],dtype=np.int16)
                with self.assertRaises(ValueError):
                    shards.validate_label(bad, {})
            publish(label)
            self.assertEqual(len(shards.load(path, directory, 1, record)), 1)
            shards.archive_uncommitted(path, directory)
            self.assertFalse(path.exists())
            self.assertEqual(len(list(directory.glob("*.orphan-*"))), 1)
            publish(dict(observer_protocol=3, game_id=197110001))
            with self.assertRaises(ValueError):
                shards.load(path, directory, 1, record)
            for field, value in (("observer_protocol", 2), ("seat", 3), ("t", "unrecognized"),
                                 ("q_gap", 1.), ("yn_feat", None)):
                with self.assertRaises(ValueError):
                    shards.validate_label(dict(label, **{field:value}), {})
            for field in ("candidates", "categories", "p_search", "p_ref", "state", "card_ids"):
                bad = deepcopy(label)
                bad[field].flat[0] = 9
                if field == "state":
                    bad[field].flat[0] = np.nan
                with self.assertRaises(ValueError):
                    shards.validate_label(bad, {})
            publish(label)
            for candidate, meta in ((directory.parent / path.name, record),
                                    (path, dict(record, shard_sha256="bad")),
                                    (path, dict(record, inputs=dict(record["inputs"], model_sha256="bad"))),
                                    (path, dict(record, producer="stale"))):
                with self.assertRaises(ValueError):
                    shards.load(candidate, directory, 1, meta)

    def test_payment_object_and_filter_binding(self):
        from unittest.mock import patch
        import r174_ledger as ledger
        import r174_native_audit as audit
        read = ledger.read
        root = CKPT.parents[2] / "human_play" / "review2c_probe_1798252429678541100"
        rows = read(root, "native_policy.jsonl")
        self.assertEqual(ledger.reconcile(root, rows)["source_receipts"], 94)

        def damaged(folder, name, prefix=None):
            records = read(folder, name, prefix)
            for row in records:
                if prefix == " TX " and row["kind"] == "move":
                    if row["id"] == 52 and mutation == "discard_template":
                        row["template"] = "OSK/S133-005"
                    if row["parent"] == 10:
                        row["uid"] = uid
                        row["template"] = template
                if prefix == " REL " and row["kind"] == "send" and row["call"] == 10:
                    row["uids"] = [uid]
                if prefix == " TX " and row["kind"] == "effect" and row.get("source") == 41:
                    if mutation == "missing_anchor":
                        row["source"] = 999
            return records

        for mutation, uid, template in (("discard_template", 84, "OSK/S107-070"),
                                        ("stage_uid", 35, "OSK/S107-070"),
                                        ("self", 32, "OSK/S133-061"),
                                        ("other_token", 35, "OSK/S121-027"),
                                        ("missing_anchor", 84, "OSK/S107-070")):
            with patch.object(ledger, "read", damaged):
                with self.subTest(case=mutation, entry="ledger"), self.assertRaises(ValueError):
                    ledger.reconcile(root, rows)
                with self.subTest(case=mutation, entry="audit"), self.assertRaises(ValueError):
                    audit.compare_probe(root)

    def test_native_dispatch_contract(self):
        from r174_native_windows import verify_window_sources
        key = dict(session="fixture", episode=1, seat=2)
        rows = [dict(event="reset", controlled_seat=2, **key)]
        journal = [dict(event="open", seq=0, **key)]
        service = []
        kinds = ("mulligan", "sacrifice", "effect_order", "slot_place", "discard", "scry", "target")
        for i, kind in enumerate(kinds, 1):
            identity = dict(decision=i, **key)
            menu = [{"option": k} for k in range(1 + i % 2)]
            outcome = dict(index=0, action=menu[0], source="forced" if len(menu) == 1 else "model")
            rows.extend([dict(event="decision", t=kind, p=2, actions=menu, **identity),
                         dict(event="execution", **identity, **outcome)])
            service.append(dict(idx=0, t=kind, **identity))
            journal.extend([dict(event="enter", seq=2*i-1, kind=kind, actions=menu, **identity),
                            dict(event="return", seq=2*i, kind=kind, **identity, **outcome)])
        rows.append(dict(event="terminal", winner="p2", **key))
        journal.append(dict(event="close", seq=len(journal), windows=len(kinds),
                            teacher_calls=0, unhandled=0, **key))
        self.assertIs(verify_window_sources(rows, journal, service), True)
        self.assertIsNone(verify_window_sources(rows, [], service))
        for i in range(1, len(journal)-1):
            with self.assertRaises(ValueError):
                verify_window_sources(rows, journal[:i]+journal[i+1:], service)
        for field in ("teacher_calls", "unhandled"):
            damaged = journal[:-1]+[dict(journal[-1], **{field: 1})]
            self.assertFalse(verify_window_sources(rows, damaged, service))
        with self.assertRaises(ValueError):
            verify_window_sources(rows, journal, [dict(service[0], idx=1)]+service[1:])

    def test_native_cursor_replay(self):
        import r174_native_windows as w
        from copy import deepcopy
        for folder in ("p1_probe_1798250214188961000", "review2c_probe_1798252429678541100"):
            root = CKPT.parents[2] / "human_play" / folder
            report = w.inspect_probe(root)
            self.assertEqual(report["recorded_routes"], {"payment": 7, "target": 4, "question": 1})
            self.assertFalse(report["dispatch_contract"])
            self.assertFalse(report["counterfactual_recovery"])
            self.assertEqual(report["sources"]["teacher_lower_bound"], 12)
        self.assertEqual(report["trigger"], [46])
        self.assertEqual(report["scry"], [51])
        rows = w.read(root, "native_policy.jsonl")
        tx = w.read(root, "ws_train.log", " TX ")
        for i in (51, 62, 67):
            bad = deepcopy(tx)
            bad[i]["state"]["hand"] = []
            with self.assertRaises(ValueError):
                w.replay_cursors(rows, bad)
        for field, value in (("pc", 99), ("pool", [1, 2])):
            bad = deepcopy(rows)
            bad[113]["sync"]["effect"][field] = value
            with self.assertRaises(ValueError):
                w.replay_cursors(bad, tx)
        searcher = ls.LiveWithinTurnSearcher(self.model, self.db, self.tuizi_ids, self.mxd_ids)
        for f in rows:
            if f["event"] == "decision" and f["sync"]["effect"]:
                prior = wire.infer(self.model, f, own_deck_ids=self.tuizi_ids)
                chosen, info = searcher.select_action(f, prior)
                self.assertEqual(chosen, prior["probabilities"].index(max(prior["probabilities"])))
                self.assertFalse(info["searched"])
                self.assertEqual(info["reason"], "suspended_native_effect")
                with self.assertRaisesRegex(ls.PublicFrameMismatch, "suspended"):
                    ls.reconstruct_game_state(self.db, f, self.tuizi_ids, self.mxd_ids, 11)

    def test_observer_permutation_undo(self):
        import r174_observer_pairs as pairs
        gs, p, _ = self.game()
        eng = ls.rules.Engine(gs, None, seed=174)
        gs.remember_position(p.deck.bottom, 0, 0)
        other = gs.players[1]
        gs.move(other.deck.top, other.hand)
        gs.move(other.deck.top, other.stock)
        def state():
            return [[(c.uid, c.id) for c in z.cards] for player in gs.players
                    for z in (player.deck, player.hand, player.stock)]
        before, counts = state(), Counter()
        with pairs.perturb(eng, {"p": 1}, counts):
            self.assertEqual(state()[0][0], before[0][0])
            self.assertNotEqual(before, state())
        self.assertEqual(counts, {"deck": 2, "hand": 1, "stock": 1})
        self.assertEqual(before, state())

    def test_payment_bridge_and_queue_tokens(self):
        from unittest.mock import patch
        import r174_ledger as ledger
        import r174_native_audit as audit
        root = CKPT.parents[2] / "human_play" / "review2c_probe_1798252429678541100"
        read = ledger.read
        rows = read(root, "native_policy.jsonl")
        self.assertEqual(audit.compare_probe(root)["source_receipts"], 94)

        def damaged(folder, name, prefix=None):
            records = read(folder, name, prefix)
            if prefix == " TX ":
                if case in (24, 25, 93):
                    records[case-1]["state"]["waiting"].remove(7 if case == 93 else 41)
                if case in ("replace", "swap"):
                    for row in records[23:29]:
                        state = row["state"]
                        state["waiting"][-1] = 5 if case == "swap" else 999
                        if case == "swap":
                            state["hand"][0] = 41
                if case == "other_zone":
                    records[25]["state"]["hand"].reverse()
                if case == "move_uid":
                    records[24]["final_uid"] = 999
                if case == "move_source":
                    records[23]["source"] = records[24]["source"] = 41
                if case == "ability":
                    records[30]["ability"] = 0
            if prefix == " REL ":
                resolve = records[169]
                pools = {"empty": [], "missing": [70], "str": ["73"], "float": [73.0],
                         "duplicate": [73, 73], "extra": [73, 999], "bool": [True]}
                if case in pools:
                    resolve["pool"] = pools[case]
                if case in ("zero", "card", "ability", "other_card", "cost", "reused"):
                    key = "ability" if case == "ability" else "ref"
                    value = {"zero": 0, "card": 41, "ability": 0, "other_card": 5,
                             "cost": 74, "reused": 70}[case]
                    for i in (169, 170, 172):
                        records[i]["item"][key] = value
                    if key == "ref":
                        resolve["pool"] = [value]
                if case == "non_witness":
                    records[163]["pool"] = []
            return records

        for case in (24, 25, "replace", "swap", 93, "empty", "missing", "str", "float", "zero",
                     "card", "ability", "other_zone", "move_uid", "move_source", "duplicate",
                     "extra", "bool", "other_card", "cost", "reused", "non_witness"):
            with patch.object(ledger, "read", damaged):
                with self.subTest(case=case, entry="ledger"), self.assertRaises(ValueError):
                    ledger.reconcile(root, rows)
                with self.subTest(case=case, entry="audit"), self.assertRaises(ValueError):
                    audit.compare_probe(root)

    def test_stage_payment_witness_lifecycle(self):
        from unittest.mock import patch
        import r174_ledger as ledger
        import r174_native_audit as audit
        read = ledger.read
        root = CKPT.parents[2] / "human_play" / "review2c_probe_1798252429678541100"
        self.assertEqual(audit.compare_probe(root)["source_receipts"], 94)

        def damaged(folder, name, prefix=None):
            records = read(folder, name, prefix)
            if prefix == " TX ":
                begin, end = [r for r in records if r["id"] == 15]
                if case == "phase":
                    end["phase"] = "Stand"
                elif case == "turn":
                    end["turn"] = 5
                elif case == "waiting":
                    end["state"]["waiting"].remove(41)
                elif case == "category":
                    begin["category"] = "Act"
                elif case == "program":
                    begin["lines"] = []
                elif case == "hash":
                    begin["hash"] = "0" * 64
                elif case == "unchanged":
                    end["unchanged"] = False
                elif case == "line":
                    end["line"] = 9
                elif case == "final_uid":
                    next(r for r in records if r["id"] == 11 and r["event"] == "return")["final_uid"] = 35
                elif case in ("swap", "swap_all"):
                    for r in records:
                        if r["id"] in (11, 15):
                            r.update(uid=35, template="OSK/S121-027")
                            if case == "swap_all" and "final_uid" in r:
                                r["final_uid"] = 35
            if prefix == " REL ":
                check = next(r for r in records if r["kind"] == "check" and r["call"] == 15)
                if case in ("swap", "swap_all"):
                    next(r for r in records if r["kind"] == "send" and r["call"] == 10)["uids"] = [35]
                    if case == "swap_all":
                        check.update(uid=35, template="OSK/S121-027")
                elif case == "rel_uid":
                    check["uid"] = 35
                elif case == "rel_line":
                    check["line"] = 3
                elif case == "rel_cost":
                    check["nodes"][0]["amount"] = 4
                elif case == "entry":
                    next(r for r in records if r.get("effect") == 15)["item"]["source"] = 9
            if name == "native_policy.jsonl":
                if case == "stage":
                    records[68]["sync"]["stage"][0] = 84
                elif case == "public_waiting":
                    records[68]["me"]["wr_cards"][-1] = "OSK/S121-027"
            return records

        for case in ("phase", "turn", "waiting", "category", "program", "rel_uid", "swap",
                     "swap_all", "final_uid", "hash", "unchanged", "line", "rel_line", "rel_cost",
                     "entry", "stage", "public_waiting"):
            with patch.object(ledger, "read", damaged), patch.object(audit, "read", damaged):
                with self.subTest(case=case, entry="ledger"), self.assertRaises(ValueError):
                    ledger.reconcile(root, damaged(root, "native_policy.jsonl"))
                with self.subTest(case=case, entry="audit"), self.assertRaises(ValueError):
                    audit.compare_probe(root)

    def test_payment_filter_eligibility(self):
        from copy import deepcopy
        import r174_ledger as ledger
        root = CKPT.parents[2] / "human_play" / "review2c_probe_1798252429678541100"
        frame = ledger.read(root, "native_policy.jsonl")[64]
        start = ledger.read(root, "ws_train.log", " TX ")[18]
        rel = next(r for r in ledger.read(root, "ws_train.log", " REL ")
                   if r["kind"] == "send" and r["call"] == 10)
        parts = frame["sync"]["effect"]["lines"][1].split()[1:]
        eligible = ledger._payment_candidates(frame, start, parts, rel)
        self.assertEqual(eligible, {84: "OSK/S107-070", 35: "OSK/S121-027", 85: "OSK/S121-027"})
        for bad in (parts[:-1], parts + ["Unknown"], parts[:3] + ["Any"], ["Discard", "1", "Character"]):
            with self.subTest(parts=bad), self.assertRaises(ValueError):
                ledger._payment_candidates(frame, start, bad, rel)
        wrong = deepcopy(frame)
        other = next(cid for cid in self.mxd_ids if self.db.get(cid).cat == "Character"
                     and "芸能界" not in self.db.get(cid).traits)
        wrong["me"]["stage"][0] = other
        with self.assertRaises(ValueError):
            ledger._payment_candidates(wrong, start, parts, rel)
        with self.assertRaises(ValueError):
            ledger._payment_candidates(frame, start, parts, dict(rel, options=[2, 41, 9]))

    def test_native_payment_frame_binding(self):
        from unittest.mock import patch
        import r174_ledger as ledger
        import r174_native_audit as audit
        read = ledger.read
        root = CKPT.parents[2] / "human_play" / "review2c_probe_1798252429678541100"
        rows = read(root, "native_policy.jsonl")
        self.assertEqual(rows[181]["decision"], 81)
        self.assertEqual(ledger.reconcile(root, rows)["source_receipts"], 94)

        def damaged(folder, name, prefix=None):
            records = read(folder, name, prefix)
            if prefix == " TX ":
                for row in records:
                    call = row["id"]
                    if mutation == "mirror_only" and name == "unity-player.log" and row["seq"] == 109:
                        row["selected"] = [6.0]
                    if mutation == "late_parent" and call == 49 and row["event"] == "begin":
                        row["offset"] = 184
                    if mutation == "early_parent_end" and call == 49 and row["event"] == "return":
                        row["offset"] = 182
                    if mutation == "uid" and call in (49, 50):
                        row["uid"] = 98765
                    if mutation == "pc" and call == 50 and row["kind"] == "pay":
                        row["at"] = 99
                    if mutation == "offset" and row["seq"] in (106, 107, 108):
                        row["offset"] = 179
                    if mutation in ("phase", "turn", "template") and 49 <= call <= 52:
                        if mutation != "template" or call in (49, 50):
                            row[mutation] = {"phase": "Stand", "turn": 9, "template": "wrong"}[mutation]
                    if mutation == "lines" and call == 49 and row["event"] == "begin":
                        row["lines"][7] = "Draw 1"
                    if mutation in ("options", "selected", "paid") and call == 50 and mutation in row:
                        row[mutation][0] = float(row[mutation][0])
                    if mutation == "state" and call == 51:
                        row["state"]["stage"][0] = float(row["state"]["stage"][0])
            if prefix == " REL ":
                for row in records:
                    if 50 not in (row.get("payment"), row.get("call")):
                        continue
                    if mutation in ("phase", "turn"):
                        row[mutation] = "Stand" if mutation == "phase" else 9
                    if mutation == "offset" and row["kind"] in ("payment", "stock", "stock_return"):
                        row["offset"] = 179
                    if row["kind"] == "payment":
                        if mutation in ("uid", "pc", "template"):
                            key, value = {"uid": ("uid", 98765), "pc": ("line", 99),
                                          "template": ("template", "wrong")}[mutation]
                            row[key] = value
                    if mutation == "rel_stock" and row["kind"] == "stock":
                        row["stock"][0] = float(row["stock"][0])
                    if mutation == "rel_selected" and row["kind"] == "discard":
                        row["selected"] = [6.0]
            return records

        reported = ("late_parent", "uid", "pc", "offset", "phase", "selected")
        for mutation in reported + ("turn", "early_parent_end", "template", "lines", "options",
                                    "paid", "state", "rel_stock", "rel_selected", "mirror_only"):
            with patch.object(ledger, "read", damaged):
                with self.subTest(mutation=mutation, entry="ledger"), self.assertRaises(ValueError):
                    ledger.reconcile(root, rows)
                if mutation in reported:
                    with self.subTest(mutation=mutation, entry="audit"), self.assertRaises(ValueError):
                        audit.compare_probe(root)

        from copy import deepcopy
        for field, value in (("uid", 98765), ("pc", 99), ("source", "wrong"),
                             ("pc", 7.0), ("uid", 226.0), ("command", "Draw")):
            tampered = deepcopy(rows)
            tampered[181]["sync"]["effect"][field] = value
            with self.subTest(native=field, value=value), self.assertRaises(ValueError):
                ledger.reconcile(root, tampered)

    def test_payment_timeline_and_identity(self):
        from unittest.mock import patch
        import r174_ledger as ledger
        read = ledger.read
        root = CKPT.parents[2] / "human_play" / "review2c_probe_1798252429678541100"
        rows = read(root, "native_policy.jsonl")
        self.assertEqual(ledger.reconcile(root, rows)["source_receipts"], 94)

        def damaged(folder, name, prefix=None):
            records = read(folder, name, prefix)
            if prefix == " TX ":
                if mutation == "parent_phase":
                    records[104]["phase"] = "Stand"
                elif mutation in ("early", "inside", "late"):
                    choice = records.pop(108)
                    self.assertEqual((choice["id"], choice["kind"]), (50, "discard"))
                    records.insert({"early": 106, "inside": 109, "late": 110}[mutation], choice)
                    for i, row in enumerate(records, 1):
                        row["seq"] = i
                elif mutation == "move_uid":
                    for index in (106, 107):
                        records[index]["uid"] = value
                elif mutation in ("final_uid", "choice_uid", "pay_phase", "choice_phase", "move_offset"):
                    index, key = {"final_uid": (107, "final_uid"), "choice_uid": (108, "uid"),
                                  "pay_phase": (111, "phase"), "choice_phase": (108, "phase"),
                                  "move_offset": (109, "offset")}[mutation]
                    records[index][key] = value
            if prefix == " REL " and mutation in ("payment", "stock", "stock_return", "discard"):
                next(r for r in records if r["kind"] == mutation
                     and 50 in (r.get("payment"), r.get("call")))["phase"] = "Stand"
            return records

        cases = [(key, "Stand") for key in ("early", "inside", "late", "pay_phase", "choice_phase", "parent_phase",
                                             "payment", "stock", "stock_return", "discard")]
        cases += [(key, v) for key in ("move_uid", "final_uid") for v in (-17, True, 241.0, None)]
        cases += [("choice_uid", 999), ("move_offset", 182)]
        for mutation, value in cases:
            with self.subTest(mutation=mutation, value=value), patch.object(ledger, "read", damaged):
                with self.assertRaises(ValueError):
                    ledger.reconcile(root, rows)

    def test_probe_ledger_and_defender_rejections(self):
        from r174_ledger import read, reconcile
        from copy import deepcopy
        root = CKPT.parents[2] / "human_play" / "review2c_probe_1798252429678541100"
        rows = read(root, "native_policy.jsonl")
        valid = reconcile(root, rows)
        self.assertEqual(valid["teacher_lower_bound"], 12)
        self.assertFalse(valid["zero_teacher"])
        self.assertEqual(valid["source_receipts"], 94)
        self.assertFalse(valid["unregistered"])
        old = root.parent / "p1_probe_1798250214188961000"
        legacy = read(old, "native_policy.jsonl")
        self.assertEqual(reconcile(old, legacy)["unregistered"]["sacrifice"], 2)
        with self.assertRaises(ValueError):
            reconcile(old, [r for r in legacy if r["event"] != "fallback"])
        from unittest.mock import patch
        import r174_ledger
        for mutation in ("invalid", "omit", "remove", "amount", "optional",
                         "paid", "done", "state", "absent", "rel_uid", "plan", "stock_node", "return_node",
                         "chain", "before", "after"):
            def damaged(folder, name, prefix=None):
                tx = read(folder, name, prefix)
                if prefix == " REL " and mutation == "rel_uid":
                    next(x for x in tx if x["kind"] == "send")["uids"] = [999999]
                if prefix == " REL " and mutation in ("plan", "chain"):
                    node = next(x for x in tx if x.get("payment") == 50 and x["kind"] == "payment")["nodes"][0]
                    node["amount" if mutation == "plan" else "and"] = 99
                if prefix == " REL " and mutation in ("stock_node", "return_node"):
                    kind = "stock" if mutation == "stock_node" else "stock_return"
                    next(x for x in tx if x["kind"] == kind)["node"] = 999999
                if prefix == " TX " and mutation in ("before", "after"):
                    event = "begin" if mutation == "before" else "return"
                    next(x for x in tx if x["id"] == 51 and x["event"] == event)["state"]["stage"] = []
                if prefix != " TX " or mutation in ("rel_uid", "plan", "stock_node", "return_node", "chain", "before", "after"):
                    return tx
                if mutation in ("paid", "done", "state", "absent"):
                    begin, end = [x for x in tx if x["id"] == 10 and x["kind"] == "pay"]
                    if mutation == "absent":
                        del end["paid"]
                    else:
                        end[mutation] = {"paid":[999999], "done":False, "state":begin["state"]}[mutation]
                elif mutation == "remove":
                    tx = [x for x in tx if x["id"] not in (10, 42)]
                elif mutation == "omit":
                    tx = [x for x in tx if x["kind"] != "send"]
                else:
                    item = next(x for x in tx if x["kind"] == "send")
                    item.update({"invalid": dict(selected=[999999]), "amount": dict(amount=2),
                                 "optional": dict(optional=True)}[mutation])
                for i, item in enumerate(tx, 1):
                    item["seq"] = i
                return tx
            with patch.object(r174_ledger, "read", damaged), self.subTest(mutation=mutation), self.assertRaises(ValueError):
                reconcile(root, rows)
        for event in ("fallback", "execution", "decision", "sync_return", "terminal"):
            with self.subTest(event=event), self.assertRaises(ValueError):
                reconcile(root, [x for x in rows if x["event"] != event])
        for event, patch in (("execution", {"source": "forced"}), ("decision", {"p": 1}),
                             ("terminal", {"episode": 2}), ("execution", {"session": "bad"}),
                             ("sync_return", {"parent": -1}), ("decision", {"decision": 3})):
            bad = deepcopy(rows)
            next(x for x in bad if x["event"] == event).update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                reconcile(root, bad)
        receipt = next(x for x in rows if x["event"] == "execution")
        for bad in (rows[:-1]+[receipt, rows[-1]], [rows[0], next(x for x in rows
                    if x["event"] == "decision"), receipt, rows[-1]]):
            with self.assertRaises(ValueError):
                reconcile(root, bad)
        frame = next(x for x in rows if x["event"] == "decision" and x["decision"] == 13)
        wire.infer(self.model, frame, own_deck_ids=self.tuizi_ids)
        decks = [ls.load_deck_ids(root.parent / f"client/BepInEx/offline-decks/WsTrainP{i}.txt")
                 for i in (2, 1)]
        search = ls.LiveWithinTurnSearcher(self.model, self.db, *decks, k_det=1)
        self.assertIsNotNone(search._rollout_candidate(frame, 0, 2020))
        for n, key, expected in ((46, "trigger_cards", ["OSK/S133-059"]), (51, "scry_count", 4)):
            suspended = next(x for x in rows if x["event"] == "decision" and x["decision"] == n)
            self.assertEqual(suspended["me"][key], expected)
            with self.assertRaisesRegex(ls.PublicFrameMismatch, "suspended"):
                ls.reconstruct_game_state(self.db, suspended, *decks, 1)
        for mutation in ("card", "origin", "source", "duplicate", "me", "sync", "swap", "hand", "rest"):
            bad = deepcopy(frame)
            a = bad["actions"][1]
            if mutation == "me":
                bad["me"]["stage_uids"][1] = 999999
            elif mutation in ("sync", "swap", "hand"):
                stage = bad["sync"]["stage"]
                if mutation == "swap":
                    stage[0], stage[1] = stage[1], stage[0]
                elif mutation == "hand":
                    stage[1] = bad["me"]["stage_uids"][1] = bad["me"]["hand_uids"][0]
                else:
                    stage[1] = 999999
                for action in bad["actions"]:
                    action["instance"] = stage[1]
            elif mutation == "rest":
                bad["me"]["stage_pos"][1] = 1
            elif mutation == "card":
                bad["cards"][1]["id"] = "wrong"
            elif mutation == "source":
                a["source"] = "right"
            elif mutation == "duplicate":
                a["kind"] = bad["actions"][0]["kind"]
            else:
                a.update(slot=0, source="left", instance=bad["sync"]["stage"][0], kind="direct", target=None)
                bad["cards"][1]["id"] = bad["me"]["stage"][0]
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                wire.infer(self.model, bad)
            with self.assertRaises(ValueError):
                search.select_action(bad, {"probabilities": [.01, .99]})
        frame["actions"][0]["target"] = 999999
        with self.assertRaisesRegex(ValueError, "defender"):
            wire.infer(self.model, frame)
        with self.assertRaisesRegex(ls.CandidateMismatch, "defender"):
            search._rollout_candidate(frame, 0, 2020)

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
                    if t == "attack_mode" and "stage_uids" not in frame["op"]:
                        with self.assertRaisesRegex(ValueError, "missing defender"):
                            wire.infer(self.model, frame)
                        checked[t] = "legacy rejected"
                        continue
                    res = wire.infer(self.model, frame)
                    if (t in ("clock", "main_action", "climax_play") and "hand_uids" not in frame
                            and "hand_uids" not in frame["me"]
                            and any(a["kind"] in ls.HAND_ACTIONS and not a.get("skip") for a in frame["actions"])):
                        with self.assertRaisesRegex(ValueError, "invalid action identity"):
                            searcher.select_action(frame, res)
                        checked[t] = "legacy missing hand identities rejected"
                        continue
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
