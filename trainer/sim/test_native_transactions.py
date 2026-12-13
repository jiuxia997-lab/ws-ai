import json
import unittest
from copy import deepcopy
from hashlib import sha256

import native_transactions as tx


class TransactionTests(unittest.TestCase):
    def setUp(self):
        key = dict(session="test", episode=2, seat=1, phase="Main", turn=1)
        self.trace = [dict(key, event="reset"), dict(key, event="terminal")]
        parent = dict(key, id=1, parent=0, at=-1, kind="effect", source=4,
                      template="fixture", uid=7, event="begin", seq=1, offset=0,
                      ability=5, ordinal=1, category="Auto", lines=[], hash=sha256(b"[]").hexdigest())
        child = dict(key, id=2, parent=1, at=0, kind="pay", source=4,
                     template="fixture", uid=7, event="begin", seq=2, offset=0)
        self.events = [parent, child, dict(child, event="return", seq=3, paid=[9], done=True),
                       dict(parent, event="return", seq=4)]

    def test_nested_identity(self):
        tx.ledger(self.trace, self.events, {}, 1)
        for index, name, value in [(0, "lines", ["changed"]), (1, "parent", 7), (2, "seat", 2),
                                   (3, "episode", 3), (2, "session", "other"), (3, "source", 6),
                                   (2, "uid", 3), (3, "id", 2), (3, "event", "interrupted")]:
            events = deepcopy(self.events)
            events[index][name] = value
            with self.subTest(index=index, name=name), self.assertRaises(ValueError):
                tx.ledger(self.trace, events, {}, 1)

    def test_paid_is_not_parent_return(self):
        for events in [self.events[:-1], self.events[1:], self.events + self.events,
                       [self.events[0], self.events[1], dict(self.events[3], seq=3)]]:
            with self.assertRaises(ValueError):
                tx.ledger(self.trace, events, {}, 1)

    def test_seal(self):
        log = "".join("time TX " + json.dumps(row) + "\n" for row in self.events)
        for tail in ["", "TX_END events=4 pending=1", "TX_END events=3 pending=0"]:
            with self.assertRaises(ValueError):
                tx.read_log(log + tail)
        tx.read_log(log + "TX_END events=4 pending=0")

    def test_no_implicit_main(self):
        with self.assertRaises(ValueError):
            tx.check_main(self.trace, {}, {1: {"kind": "dispatch"}}, {}, 1)
