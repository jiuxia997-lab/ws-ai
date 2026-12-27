"""Real R174 B evidence, with mutations confined to in-memory copies."""
import json
from copy import deepcopy
import unittest

from r174_native_v4 import HOME, digest, DLL, check, bind
from r174_probe_objects import evidence
from r174_transition_audit import audit
from r174_battle_context import verify_journal

OLD = HOME.parent/"r174_gates15"
B = OLD/"strict_1798296450747702900"
E = OLD/"battle_1798296879961588100"
A = OLD/"strict_1798296771906796300"
NEW = HOME/"smoke_1798336141513990600"
NEW_A = HOME/"smoke_1798336204137691700"


def load(root):
    rows = list(map(json.loads,(root/"native_policy.jsonl").read_text("utf8").splitlines()))
    log = (root/"ws_train.log").read_text("utf8")
    rel, tx, *_ = evidence(log)
    return rows, tx, rel, log


class NativeV4(unittest.TestCase):
    def test_full_games(self):
        for root, count in ((NEW,2),(NEW_A,0)):
            runner = "aef9f2ade9d77207110b302ede0e08f72fc6945ecc1cd02e59aff1354ce767cf"
            result = check(root, deployment=(digest(DLL),runner))
            self.assertEqual(result["battle_bindings"],count)
            stats = json.loads((root/"summary.json").read_text("utf8"))
            self.assertEqual(stats["standard"], stats["standard_multi"])
            for group in ("actor_6","critic_6"):
                self.assertGreater(stats["batches"][group],0)

    def test_attack(self):
        rows, _, _, log = load(NEW)
        f = next(x for x in rows if x.get("t") and x["decision"] == 57)
        e = f["sync"]["effect"]
        self.assertEqual(bind(f),0)
        self.assertEqual(e["defender"],89)
        e["defender"] = 65
        with self.assertRaises(ValueError):
            bind(f)
        e["defender"] = 89
        e["battle"]["attack_id"] += 1
        with self.assertRaises(ValueError):
            verify_journal(rows, log)
        del e["battle"]
        with self.assertRaises(ValueError):
            bind(f)

    def test_payment(self):
        for root, txid, field, value in (
            (B,34,"template","OSK/S133-079"), (B,33,"final_zone","waiting"),
            (B,34,"final_uid",89), (B,32,"source",23), (B,31,"done",False),
            (B,31,"paid",[]), (B,34,"at",3), (B,34,"parent",31),
            (E,57,"template","OSK/S133-063"), (E,57,"located",False),
            (E,57,"final_zone","waiting"), (E,57,"final_uid",226),
            (A,69,"template","OSK/S133-063"), (A,70,"uid",239)):
            with self.subTest(root=root.name, tx=txid, field=field):
                rows, tx, rel, _ = load(root)
                for x in tx:
                    if x["id"] == txid and field in x:
                        x[field] = value
                with self.assertRaises(ValueError):
                    audit(rows,tx,rel)

    def test_missing_hand(self):
        for root, token, ids in ((B,8,[34]),(E,12,[57]),(E,12,[53,57])):
            rows, tx, rel, _ = load(root)
            for x in tx:
                if x["id"] in ids and x["event"] == "return":
                    x["state"]["hand"].remove(token)
            with self.assertRaises(ValueError):
                audit(rows,tx,rel)

    def test_reveal(self):
        for txid, zone in ((67,"deck"),(68,"scry"),(69,"clock")):
            rows, tx, rel, _ = load(A)
            x = next(x for x in tx if x["id"] == txid and x["event"] == "return")
            x["state"][zone].append(12)
            with self.assertRaises(ValueError):
                audit(rows,tx,rel)

    def test_stock_and_choice(self):
        rows, tx, rel, _ = load(A)
        pick = next(x for x in tx if x.get("window")==106)
        original = deepcopy(pick)
        pick["selected"] = [37]
        with self.assertRaises(ValueError):
            audit(rows,tx,rel)
        pick.update(original)
        next(x for x in rows if x.get("t") and x["decision"] == 107)["me"]["known_stock"][-1] = None
        with self.assertRaises(ValueError):
            audit(rows,tx,rel)

    def test_legacy(self):
        for root in (A,B,E,OLD/"counter_1798296935362109800"):
            self.assertEqual(check(root)["teacher_calls"],0)
