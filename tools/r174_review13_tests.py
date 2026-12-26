"""R174 review 13. Run against a build2 native trace in the local probe archive."""
import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path

import torch
import live_search as ls
import native_arena as wire
from r174_effect_search import select
from r174_probe_bridge import auxiliary, score
from r174_probe_objects import evidence, verify_objects
from r174_strict_probe import check


class Review13(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows = list(map(json.loads, (ROOT/"native_policy.jsonl").read_text("utf8").splitlines()))
        cls.facts = evidence((ROOT/"ws_train.log").read_text("utf8"))
        base = ROOT.parent.parent
        cls.model = wire.load_policy(base.parent/"r171/decoupled_heads/r171c_v3_H_yn_all3.pt", sync_a2=True,
                v2_sha256="c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86")
        deck = base/"r174_gates12/client/BepInEx/offline-decks"
        ids = [ls.load_deck_ids(deck/f"WsTrainP{i}.txt") for i in (1,2)]
        cls.search = ls.LiveWithinTurnSearcher(cls.model, wire._get_native_card_db(), ids[1], ids[0])
        cls.frames = {f["decision"]:f for f in cls.rows if f["event"] == "decision"}

    def test_execution(self):
        check(ROOT)
        verify_objects(self.rows, self.facts)

    def test_historical_teacher_rejected(self):
        for old in ("1798279704926842100", "1798279759025630400"):
            with self.assertRaisesRegex(ValueError, "probe DLL"):
                check(ROOT.parent.parent/"r174_gates12"/("strict_"+old))

    def test_false_order_and_discard(self):
        for change_order, change_discard in ((True, False), (False, True), (True, True)):
            facts = deepcopy(self.facts)
            rel, tx = facts[:2]
            if change_order:
                r = next(x for x in rel if x["kind"] == "order")
                r["selected"] = next(x for x in r["pool"] if x != r["selected"])
            if change_discard:
                r = next(x for x in rel if x["kind"] == "discard" and len(x["options"]) >= 2)
                f = self.rows[r["offset"]-1]
                j = next(i for i, token in enumerate(r["options"]) if token not in r["selected"])
                r["uids"] = [f["actions"][j]["target"]]
                old = r["selected"][0]
                r["selected"] = [r["options"][j]]
                for x in tx:
                    if x.get("window") == r["node"]:
                        x["selected"] = r["selected"]
                    if x.get("parent") == r["call"] and x.get("source") == old:
                        x.update(source=r["selected"][0], uid=r["uids"][0], template=f["cards"][j]["id"])
            with self.assertRaises(ValueError):
                verify_objects(self.rows, facts)

    def test_native_bindings(self):
        if self.facts[3]:
            facts = deepcopy(self.facts)
            facts[3].pop()
            with self.assertRaises(ValueError):
                verify_objects(self.rows, facts)

    def test_reorder(self):
        facts = deepcopy(self.facts)
        facts[4].append(self.rows[0]["session"])
        with self.assertRaises(ValueError):
            verify_objects(self.rows, facts)
        if self.facts[4]:
            for phase in ("enter", "return"):
                facts = deepcopy(self.facts)
                row = next(x for x in facts[2] if x["kind"] == "reorder" and x["phase"] == phase)
                row["uids"].reverse()
                with self.assertRaises(ValueError):
                    verify_objects(self.rows, facts)
            facts = deepcopy(self.facts)
            effect = next(x for x in facts[1] if x["kind"] == "effect" and x["event"] == "return"
                          and x["id"] == 57)
            effect["state"]["deck"].reverse()
            with self.assertRaises(ValueError):
                verify_objects(self.rows, facts)
            facts = deepcopy(self.facts)
            facts[2][:] = [x for x in facts[2] if x["kind"] != "reorder"]
            with self.assertRaises(ValueError):
                verify_objects(self.rows, facts)

    def test_reject_peek_substitution(self):
        base = ROOT.parent.parent/"r174_gates12/strict_1798279704926842100"
        f = next(x for x in map(json.loads, (base/"native_policy.jsonl").read_text("utf8").splitlines())
                 if x.get("decision") == 45 and x["event"] == "decision")
        def evaluate(frame):
            res = wire.infer(self.model, frame, own_deck_ids=self.search.me_deck_ids)
            prior, _ = self.search.select_action(frame, res)
            return select(self.search, frame, prior)
        self.assertEqual(f["actions"][evaluate(f)[0]]["target"], 115)
        for replace, delete in ((True, False), (False, True), (True, True)):
            g = deepcopy(f)
            e = g["sync"]["effect"]
            if replace:
                g["actions"][0]["target"] = e["pool"][0] = 114
                g["cards"][0].update(id=e["peek_ids"][0], lv=0)
                e["ids"][0] = e["peek_ids"][0]
            if delete:
                for seq in (g["actions"], g["cards"], e["ids"], e["pool"]):
                    seq.pop(1)
            with self.assertRaisesRegex(ValueError, "illegal or incomplete target set"):
                evaluate(g)

    def test_permutation(self):
        tested = 0
        for f in self.frames.values():
            if f["t"] not in ("multi", "effect_order", "deck_reorder"):
                continue
            tested += 1
            g = deepcopy(f)
            for key in ("cards", "actions"):
                g[key].reverse()
            for i, card in enumerate(g["cards"]):
                card["i"] = i
            if f["t"] == "effect_order":
                g["option_data"].reverse()
            c = auxiliary(f)[1]
            self.assertEqual(len(c.unique(dim=0)), len(c))
            torch.testing.assert_close(c, auxiliary(g)[1].flip(0))
            i, info = score(self.model, f, self.search.me_deck_ids)
            j, rev = score(self.model, g, self.search.me_deck_ids)
            self.assertEqual(i+j, len(c)-1)
            torch.testing.assert_close(torch.tensor(info["probabilities"]),
                                       torch.tensor(rev["probabilities"][::-1]))
        self.assertGreater(tested, 0)


if __name__ == "__main__":
    ROOT = Path(sys.argv.pop(1))
    unittest.main()
