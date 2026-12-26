"""Round 14 negative controls. Use both generations of the isolated evidence."""
import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
import native_arena as wire
import live_search as ls
from r174_probe_bridge import auxiliary, score
from r174_probe_objects import check_counter_menu, check_counter_result, evidence, verify_objects
from r174_probe_recompute import replay
from r174_strict_probe import check


def trace(root):
    return [json.loads(line) for line in (root/"native_policy.jsonl").read_text("utf8").splitlines()]


def decision(rows, i):
    return next(x for x in rows if x.get("decision") == i and x["event"] == "decision")


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = wire.load_policy(HOME.parent/"r171/decoupled_heads/r171c_v3_H_yn_all3.pt", sync_a2=True,
                v2_sha256="c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86")
        cls.ids = ls.load_deck_ids(HOME/"r174_gates12/client/BepInEx/offline-decks/WsTrainP2.txt")

    def test_combined_and_single_log_changes(self):
        original = Path.read_text
        for root in (OLD, NEW):
            for change_call, change_uid, change_program in (
                    (True, False, False), (False, True, False), (False, False, True), (True, True, True)):
                def changed(path, *args, **kwargs):
                    data = original(path, *args, **kwargs)
                    if path.name in ("ws_train.log", "unity-player.log") and change_call:
                        marker = "BOUND counter 69 178 OSK/S133-035 UseBackup"
                        self.assertEqual(data.count(marker), 1)
                        return data.replace(marker, marker.replace("UseBackup", "PlayEvent"))
                    if path.name == "native_policy.jsonl":
                        rows = list(map(json.loads, data.splitlines()))
                        q = decision(rows, 116)["option_data"][0]
                        if change_uid:
                            q["uid"] = 999999
                        if change_program:
                            j = q["lines"].index("TargetLocation OpponentCenterStage")
                            q["lines"][j] = "TargetLocation OwnCenterStage"
                        return "\n".join(map(json.dumps, rows))
                    return data
                with self.subTest(root=root.name, call=change_call, uid=change_uid, lines=change_program):
                    with patch.object(Path, "read_text", changed), self.assertRaises(ValueError):
                        replay(root)

    def test_both_counter_categories(self):
        # Positive event is a synthetic contract example. Native probes exercised backup.
        for cat, action, category, other in (("H", "UseBackup", "Act_Backup", "PlayEvent"),
                                             ("E", "PlayEvent", "Event", "UseBackup")):
            f = dict(me=dict(hand_uids=[1], hand=["X"]), cards=[dict(id="X", cat=cat), None],
                     actions=[dict(target=1, skip=False), dict(skip=True)],
                     option_data=[dict(uid=1, template="X", action=action, source=8)])
            expected, = check_counter_menu(f, True)
            shared = dict(kind="effect", id=5, template="X", source=8, state=dict(hand=[], scry=[8]))
            tx = [dict(shared, event="begin", seq=1, category=category, offset=9),
                  dict(shared, event="return", seq=2, unchanged=True)]
            # Neither category is certified from a begin/return pair alone.
            with self.assertRaises(ValueError):
                check_counter_result(1, "X", expected, action, 9, tx, {1: ("8", "X", action)})
            with self.assertRaisesRegex(ValueError, "wrong counter invocation"):
                check_counter_result(1, "X", expected, other, 9, tx, {1: ("8", "X", other)})
            f["option_data"][0]["action"] = other
            with self.assertRaisesRegex(ValueError, "counter legal action"):
                check_counter_menu(f, True)

    def test_missing_counter_completion_and_token(self):
        rows = trace(NEW)
        facts = evidence((NEW/"ws_train.log").read_text("utf8"))
        with self.assertRaises(ValueError):
            verify_objects(rows, (*facts[:5], [], facts[6]), current=True)
        for field in ("uid", "source", "template", "action"):
            changed = deepcopy(rows)
            decision(changed, 69)["option_data"][0][field] = 999999
            with self.assertRaises(ValueError):
                verify_objects(changed, facts, current=True)

    def test_queue_ownership_selected_and_unselected(self):
        rows = trace(NEW)
        facts = evidence((NEW/"ws_train.log").read_text("utf8"))
        for i in (0, 1):
            for field in ("uid", "source", "ability", "template", "zone", "lines"):
                changed = deepcopy(rows)
                opts = decision(changed, 116)["option_data"]
                opts[i][field] = opts[1-i][field] if field in ("uid", "ability", "source") else "invalid"
                with self.subTest(index=i, field=field), self.assertRaises(ValueError):
                    verify_objects(changed, facts, current=True)
            modified = deepcopy(facts)
            q = decision(rows, 116)["option_data"][i]
            tx = next(x for x in modified[1] if x.get("ability") == q["ability"]
                      and x["source"] == q["source"] and x.get("category") == "Auto")
            tx["lines"][0] = "DrawCard 1"
            with self.assertRaises(ValueError):
                verify_objects(rows, modified, current=True)

    def test_moved_queue_instance(self):
        rows = trace(NEW)
        facts = evidence((NEW/"ws_train.log").read_text("utf8"))
        frame = decision(rows, 116)
        for slots in (frame["sync"]["stage"], frame["me"]["stage_uids"]):
            slots[0], slots[1] = slots[1], slots[0]
        with self.assertRaisesRegex(ValueError, "queue source position"):
            verify_objects(rows, facts, current=True)

    def test_policy_invariance(self):
        for root in (OLD, NEW, OLD_D, NEW_D):
            for f in trace(root):
                if f.get("t") not in ("multi", "effect_order", "deck_reorder"):
                    continue
                g = deepcopy(f)
                if f["t"] == "deck_reorder":
                    for x, other in zip(g["actions"], reversed(f["actions"])):
                        x["target"] = other["target"]
                elif f["t"] == "multi":
                    g["option_data"]["uid"] += 10000
                else:
                    swap = {305: 302, 302: 305}
                    def rename(x):
                        return None if x is None else swap.get(x, 10000-x)
                    for q in g["option_data"]:
                        for field in ("uid", "ref", "source", "ability"):
                            q[field] = rename(q[field])
                    for key in ("stage_uids", "wr_uids"):
                        g["me"][key] = list(map(rename, g["me"][key]))
                    g["sync"]["stage"] = list(map(rename, g["sync"]["stage"]))
                with self.subTest(root=root.name, decision=f["decision"]):
                    for x, y in zip(auxiliary(f)[:2], auxiliary(g)[:2]):
                        self.assertTrue(torch.equal(x, y))
                    self.assertEqual(score(self.model, f, self.ids), score(self.model, g, self.ids))

    def test_native_evidence(self):
        for root in (OLD, NEW, OLD_D, NEW_D):
            self.assertEqual(check(root)["formal_gate"], "HOLD")


if __name__ == "__main__":
    HOME = Path(sys.argv.pop(1))
    OLD = HOME/"r174_gates13/strict_1798294319857864200"
    NEW = HOME/"r174_gates14/strict_1798295471763602200"
    OLD_D = HOME/"r174_gates13/directed_1798294382526436200"
    NEW_D = HOME/"r174_gates14/directed_1798295615448956000"
    unittest.main()
