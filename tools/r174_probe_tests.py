"""Negative controls on a real isolated build2 trace. Pass its directory as argv[1]."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import live_search as ls
from r174_effect_search import restore
from r174_strict_probe import check, reconcile


class NativeProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from r174_probe_objects import evidence
        cls.facts = evidence((ROOT/"ws_train.log").read_text("utf8"))
        cls.result = check(ROOT)
        cls.logs = [[json.loads(line) for line in (ROOT/name).read_text("utf8").splitlines()]
                    for name in ("native_policy.jsonl", "dispatch.jsonl", "decisions.jsonl")]
        cls.logs.append([line.split(" CHOICE_CHECK ")[1] for line in
                         (ROOT/"ws_train.log").read_text("utf8").splitlines() if " CHOICE_CHECK " in line])

    def setUp(self):
        self.rows, self.journal, self.service, self.calls = deepcopy(self.logs)
        self.effects = [x for x in self.rows if x["event"] == "decision" and x["sync"]["effect"]]

    def reject(self):
        with self.assertRaises(ValueError):
            reconcile(self.rows, self.journal, self.service, self.calls)

    def test_real_positive(self):
        self.assertGreater(self.result["searched"], 0)
        self.assertTrue(self.result["changed"])
        # Every discrepancy requires an independent post-reveal replay below.
        for i in self.result["count_mismatches"]:
            self.verify_revealed_result(i)

    def test_counts_outside_reveal(self):
        # Diagnose stochastic differences separately, without waiving the exact comparison.
        for i in self.result["count_mismatches"]:
            f = next(x for x in self.effects if x["decision"] == i)
            self.assertEqual(f["sync"]["effect"]["source"], "OSK/S133-063")
            ret = next(x for x in self.rows if x["event"] == "sync_return" and x["decision"] == i)
            self.assertIs(ret["paid"], True)
            self.assertEqual(self.service[i+1]["t"], "multi")
            self.assertEqual(self.service[i+1]["idx"], 1)
            for state in self.service[i-1]["info"]["states"][1]:
                delta = [a-b for a,b in zip(state, ret["state"], strict=True)]
                self.assertIn(delta, [[0]*6, [0,0,1,0,-1,0], [0,0,-1,0,1,0]])

    def test_unobserved_base_method(self):
        self.journal[0]["guarded"].pop()
        self.reject()

    def test_base_call(self):
        self.journal[-1]["teacher_calls"] = 1
        self.reject()

    def test_lost_callback(self):
        self.calls.pop(0)
        self.reject()

    def test_duplicate_receipt(self):
        self.rows.insert(-1, next(x for x in self.rows if x["event"] == "execution"))
        self.reject()

    def test_cross_episode(self):
        self.rows[-1]["session"] = "foreign"
        self.reject()

    def test_changed_service(self):
        self.service[0]["idx"] += 1
        self.reject()

    def test_missing_return(self):
        self.rows.remove(next(x for x in self.rows if x["event"] == "sync_return"))
        self.reject()

    def test_false_payment(self):
        ret = next(x for x in self.rows if x["event"] == "sync_return" and x["paid"] is False)
        ret["paid"] = True
        self.reject()

    def test_false_search(self):
        info = next(x["info"] for x in self.service if x["info"].get("horizon") == "effect")
        info["states"].pop()
        self.reject()

    def test_cursor_mutation(self):
        f = self.effects[0]
        restore(f)
        f["sync"]["effect"]["lines"].append("DrawCard 1")
        with self.assertRaises(ValueError):
            restore(f)

    def test_incomplete_peek(self):
        f = next(f for f in self.effects if f["me"]["scry_count"])
        restore(f)
        f["sync"]["effect"]["peek_ids"].pop()
        with self.assertRaises(ValueError):
            restore(f)

    def verify_revealed_result(self, i):
        """Post-game only. Never condition policy input or scores on a later native event."""
        from unittest.mock import patch
        from types import SimpleNamespace
        import native_arena as wire
        import torch
        from r174_effect_search import branch, restore
        from r174_ledger import require
        f = next(x for x in self.effects if x["decision"] == i)
        cursor, pending = restore(f)
        self.assertEqual(cursor.source[1], "OSK/S133-063")
        self.assertEqual(self.service[i-1]["idx"], 1)
        self.assertEqual(self.service[i+1]["t"], "multi")
        self.assertEqual(self.service[i+1]["idx"], 1)
        tx = self.facts[1]
        moves = [x for x in tx if x.get("parent") == cursor.parent and x["kind"] == "move"
                 and x["event"] == "begin"]
        self.assertEqual([(x["at"], x["from"], x["to"]) for x in moves[:2]],
                         [(14, "deck", "scry"), (14, "scry", "deck")])
        reveal = moves[0]
        self.assertEqual(reveal["source"], reveal["state"]["deck"][-1])
        self.assertTrue(all((x["source"], x["template"]) == (reveal["source"], reveal["template"])
                            for x in moves))
        if len(moves) > 2:
            self.assertEqual([(x["at"], x["from"], x["to"]) for x in moves[2:]], [(17, "deck", "hand")])
        original = ls._restore_world
        def observed(*args):
            gs, eng, seat = original(*args)
            deck = gs.players[seat].deck.cards
            j = next((j for j, c in enumerate(deck) if c.id == reveal["template"]), None)
            require(j is not None, "observed reveal cannot be placed")
            deck[-1], deck[j] = deck[j], deck[-1]
            return gs, eng, seat

        torch.set_num_threads(1)
        base = ROOT.parent.parent
        model = wire.load_policy(base.parent/"r171/decoupled_heads/r171c_v3_H_yn_all3.pt", sync_a2=True,
                    v2_sha256="c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86")
        folder = base/"r174_gates12/client/BepInEx/offline-decks"
        search = SimpleNamespace(db=wire._get_native_card_db(), model=model,
                                 me_deck_ids=ls.load_deck_ids(folder/"WsTrainP2.txt"),
                                 op_deck_ids=ls.load_deck_ids(folder/"WsTrainP1.txt"))
        ret = next(x for x in self.rows if x["event"] == "sync_return" and x["decision"] == i)
        with patch.object(ls, "_restore_world", observed), torch.inference_mode():
            for seed in self.service[i-1]["info"]["seeds"]:
                _, state, _ = branch(search, f, cursor, pending, 1, seed)
                self.assertEqual(state, ret["state"])

    def test_native_power_after_payment(self):
        # Offline-only. Compare at the next question before any hidden draw.
        from types import SimpleNamespace
        from unittest.mock import patch
        import arena
        import native_arena as wire
        from r174_effect_search import branch
        f = next(f for f in self.effects if f["sync"]["effect"]["source"] == "OSK/S133-063")
        cursor, pending = restore(f)
        i = f["decision"]
        sacrifice, multi = [x for x in self.rows if x["event"] == "decision" and i < x["decision"] <= i+2]
        self.assertEqual((sacrifice["t"], multi["t"]), ("sacrifice", "multi"))
        paid = sacrifice["actions"][self.service[i]["idx"]]["target"]
        slot = f["me"]["stage_uids"].index(paid)
        src = f["me"]["stage_uids"].index(cursor.source[0])
        self.assertEqual(multi["me"]["stage_uids"][src], cursor.source[0])
        self.assertIsNone(multi["me"]["stage_uids"][slot])
        deck = ROOT.parent.parent / "r174_gates12/client/BepInEx/offline-decks"
        search = SimpleNamespace(db=wire._get_native_card_db(), model=None,
                                 me_deck_ids=ls.load_deck_ids(deck/"WsTrainP2.txt"),
                                 op_deck_ids=ls.load_deck_ids(deck/"WsTrainP1.txt"))

        class ReachedMulti(Exception):
            pass

        def recorded(driver, req):
            player = driver.eng.gs.players[1]
            if req["t"] == "choose":
                uid = player.stage[ls.STAGE_ORDER[slot]].top.uid
                return [req["uids"].index(uid)]
            self.assertEqual(req["t"], "multi")
            source = player.stage[ls.STAGE_ORDER[src]].top
            self.assertEqual(source.power(), multi["me"]["stage_stats"][src][1])
            raise ReachedMulti

        def at_multi(eng, model, req, cursor):
            return recorded(SimpleNamespace(eng=eng), req)

        with patch.object(arena.ArenaDriver, "answer", recorded), patch(
                "r174_effect_search.multi_answer", at_multi), self.assertRaises(ReachedMulti):
            branch(search, f, cursor, pending, 1, 42)

    def test_production_still_rejects(self):
        for f in self.effects:
            with self.assertRaises(ls.PublicFrameMismatch):
                ls.reconstruct_game_state(None, f, [], [], 1)


if __name__ == "__main__":
    ROOT = Path(sys.argv.pop(1))
    unittest.main()
