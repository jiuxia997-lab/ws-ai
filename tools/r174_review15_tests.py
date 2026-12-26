"""Round 15 real-trace mutations and observer invariance, all in memory."""
import hashlib
import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
import live_search as ls
import native_arena as wire
from r174_effect_search import select
from r174_probe_objects import evidence, verify_objects
from r174_probe_recompute import replay
from r174_strict_probe import check
from r174_program_audit import verify_programs


def rows(root):
    return list(map(json.loads, (root/"native_policy.jsonl").read_text("utf8").splitlines()))


def facts(root):
    return evidence((root/"ws_train.log").read_text("utf8"))


def change(event, cases):
    if event.get("t") == "effect_order" and event["decision"] == 116 and "program" in cases:
        for item in event["option_data"]:
            replace(item)
    if event.get("event") == "return":
        if event.get("id") == 34:
            if "zone" in cases:
                event["final_zone"] = "deck"
            if "uid" in cases:
                event["final_uid"] = 999999
        if event.get("id") == 33 and "lost" in cases:
            event["state"]["waiting"].remove(16)
        if event.get("id") == 64 and "owner" in cases:
            event["uid"] = 302
    if event.get("event") == "begin" and event.get("id") in (64, 65) and "program" in cases:
        replace(event)
        if "digest" in cases:
            buf = json.dumps(event["lines"], ensure_ascii=False, separators=(",", ":")).encode()
            event["hash"] = hashlib.sha256(buf).hexdigest()
    return event


def replace(obj):
    obj["lines"][obj["lines"].index("TargetLocation OpponentCenterStage")] = "TargetLocation OwnCenterStage"


class Controls(unittest.TestCase):
    def test_original_mutations(self):
        original = Path.read_text
        for cases in ({"zone"}, {"uid"}, {"lost"}, {"owner"}, {"program"}, {"program", "digest"},
                      {"zone", "uid", "lost", "owner", "program"}):
            touched = set()
            def mutated(path, *args, **kwargs):
                text = original(path, *args, **kwargs)
                if path.name == "native_policy.jsonl":
                    return "\n".join(json.dumps(change(json.loads(l), cases)) for l in text.splitlines())
                if path.name not in ("ws_train.log", "unity-player.log"):
                    return text
                touched.add(path.name)
                lines = []
                for line in text.splitlines():
                    prefix, sep, payload = line.partition(" TX ")
                    lines.append(prefix+sep+json.dumps(change(json.loads(payload), cases)) if sep else line)
                return "\n".join(lines)
            with self.subTest(cases=cases), patch.object(Path, "read_text", mutated):
                with self.assertRaises(ValueError) as exc:
                    replay(OLD_B)
                self.assertEqual(touched, {"ws_train.log", "unity-player.log"})
                if "digest" in cases:
                    self.assertIn("unknown or changed program", str(exc.exception))
                if cases == {"program"}:
                    self.assertIn("native program digest", str(exc.exception))

    def test_child_move_chain(self):
        for key, value in (("parent", 99), ("source", 7), ("from", "hand"), ("to", "deck"),
                           ("at", 1), ("located", False), ("final_uid", 999999)):
            ev = facts(OLD_B)
            row = next(x for x in ev[1] if x["id"] == 34 and key in x)
            row[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_objects(rows(OLD_B), ev, current=True)

    def test_queued_return_location(self):
        ev = facts(OLD_B)
        end = next(x for x in ev[1] if x["id"] == 64 and x["event"] == "return")
        end["state"]["stage"].remove(31)
        with self.assertRaisesRegex(ValueError, "queued return location"):
            verify_objects(rows(OLD_B), ev, current=True)

    def test_catalog_and_grants(self):
        for key, value in (("category", "Act"), ("ordinal", 2), ("hash", "f"*64)):
            tx = facts(OLD_B)[1]
            next(x for x in tx if x["id"] == 64 and x["event"] == "begin")[key] = value
            with self.assertRaises(ValueError):
                verify_programs(tx)
        tx = facts(OLD_B)[1]
        for x in tx:
            if x["id"] == 24:
                x["source"] = 987
        with self.assertRaises(ValueError):
            verify_programs(tx)

    def test_new_observations(self):
        for root, i, key, value in ((A, 106, "revealed", "OSK/S133-095"),
                                    (A, 106, "reveal_token", 999999), (E, 89, "defender", 226)):
            events = rows(root)
            f = next(x for x in events if x.get("t") and x["decision"] == i)
            f["sync"]["effect"][key] = value
            with self.assertRaises(ValueError):
                verify_objects(events, facts(root), current=True)

    def test_live_search_permutation(self):
        torch.set_num_threads(1)
        model = wire.load_policy(HOME.parent/"r171/decoupled_heads/r171c_v3_H_yn_all3.pt", sync_a2=True,
                    v2_sha256="c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86")
        folder = HOME/"r174_gates12/client/BepInEx/offline-decks"
        decks = [ls.load_deck_ids(folder/f"WsTrainP{i}.txt") for i in (1,2)]
        search = ls.LiveWithinTurnSearcher(model, wire._get_native_card_db(), decks[1][::-1], decks[0][::-1])
        tested = 0
        for root in (A, B, E):
            service = list(map(json.loads, (root/"decisions.jsonl").read_text("utf8").splitlines()))
            for f in rows(root):
                if f["event"] != "decision" or not f["sync"]["effect"]:
                    continue
                e = f["sync"]["effect"]
                if root == E and "defender" not in e:
                    continue
                entry = service[f["decision"]-1]
                if not entry["info"]["searched"]:
                    continue
                def rename(uid):
                    return 100000-uid if uid is not None else None
                for key, values in f["me"].items():
                    if key.endswith("_uids"):
                        f["me"][key] = list(map(rename, values))
                f["sync"]["stage"] = list(map(rename, f["sync"]["stage"]))
                e["uid"] = rename(e["uid"])
                if "defender" in e:
                    e["defender"] = rename(e["defender"])
                if "reveal_token" in e:
                    e["reveal_token"] += 900
                if "peek_uids" in e:
                    e["peek_uids"] = list(map(rename, e["peek_uids"]))
                if "pool" in e:
                    e["pool"] = list(map(rename, e["pool"]))
                    for a in f["actions"]:
                        a["target"] = rename(a["target"])
                prior, _ = search.select_action(f, wire.infer(model, f, own_deck_ids=decks[1][::-1]))
                idx, info = select(search, f, prior)
                self.assertEqual((idx, info), (entry["idx"], entry["info"]))
                tested += 1
        self.assertEqual(tested, 31)

    def test_native_scope(self):
        for root in (OLD_B, A, B, E, D):
            self.assertEqual(check(root)["formal_gate"], "HOLD")


if __name__ == "__main__":
    HOME = Path(sys.argv.pop(1))
    OLD_B = HOME/"r174_gates14/strict_1798295471763602200"
    A, B, E, D = [HOME/"r174_gates15"/p for p in ["strict_1798296771906796300","strict_1798296450747702900","battle_1798296879961588100","counter_1798296935362109800"]]
    unittest.main()
