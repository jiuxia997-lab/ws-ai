"""Negative controls on a real isolated build6 trace. Pass its directory as argv[1]."""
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
        self.assertEqual(self.result["count_mismatches"], [])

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
        deck = ROOT.parent / "client/BepInEx/offline-decks"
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

        with patch.object(arena.ArenaDriver, "answer", recorded), self.assertRaises(ReachedMulti):
            branch(search, f, cursor, pending, 1, 42)

    def test_production_still_rejects(self):
        for f in self.effects:
            with self.assertRaises(ls.PublicFrameMismatch):
                ls.reconstruct_game_state(None, f, [], [], 1)


if __name__ == "__main__":
    ROOT = Path(sys.argv.pop(1))
    unittest.main()
