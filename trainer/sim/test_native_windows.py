import json
import unittest

import native_mixed as mixed
from native_active import requires_teacher


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.trace = [dict(session="test", episode=1), dict(event="terminal")]
        self.key = dict(session="test", episode=1, window=1, kind="counter",
                        seat=1, offset=0, cursor=0)
        self.start = dict(self.key, phase="enter", board="A", attacker=1, defender=2,
                          options=[], turn=1)
        self.calls = dict(self.key, phase="dispatch", calls=[])

    def check(self, *events, pending=False):
        log = "".join("WINDOW " + json.dumps(x) + "\n" for x in events)
        return mixed.check_windows(self.trace, log + f"MIXED_END windows=1 pending={pending}", 1)

    def test_empty_and_pass_are_distinct(self):
        for opts, label in (([], "forced_counter"), (["4:UseBackup"], "teacher_counter_pass")):
            first = dict(self.start, options=opts)
            self.assertEqual(self.check(first, self.calls, dict(first, phase="return")), {label: 1})

    def test_no_pass_from_missing_dispatch_or_changed_board(self):
        first = dict(self.start, options=["4:UseBackup"])
        last = dict(first, phase="return")
        for events in [(first, last), (first, dict(self.calls, calls=first["options"]), last),
                       (first, self.calls, dict(last, board="changed")),
                       (first, self.calls, dict(last, cursor=1)), (first, self.calls)]:
            with self.assertRaises(ValueError):
                self.check(*events)

    def test_dispatch_protocol_is_not_selected_by_log(self):
        first = dict(self.start, version="legacy")
        last = dict(first, phase="return")
        for middle in [[], [self.calls, self.calls], [dict(self.calls, calls=["4:UseBackup"])],
                       [dict(self.calls, phase="return")]]:
            with self.assertRaises(ValueError):
                self.check(first, *middle, last)
        log = "".join("WINDOW " + json.dumps(x) + "\n" for x in (first, last))
        plugin = next(iter(mixed.HISTORICAL_COUNTER_PLUGINS))
        self.assertEqual(mixed.check_windows(self.trace, log, 1, require_seal=False,
                                             historical_plugin=plugin), {"historical_counter": 1})
        with self.assertRaises(ValueError):
            mixed.check_windows(self.trace, log, 1, require_seal=False, historical_plugin="unknown")

    def test_unsealed_and_stale(self):
        last = dict(self.start, phase="return")
        with self.assertRaises(ValueError):
            self.check(self.start, last, pending=True)
        with self.assertRaises(ValueError):
            self.check(self.start, dict(last, episode=2))

    def test_sole_physical_return(self):
        first = dict(self.key, kind="sole_return", phase="enter", deck=0, scry=1, instance=44)
        last = dict(first, phase="return", deck=1, scry=0, instance=0)
        self.assertEqual(self.check(first, last), {"sole_return": 1})
        with self.assertRaises(ValueError):
            self.check(dict(first, scry=2), last)

    def test_reorder_domain(self):
        first = dict(self.key, kind="reorder", phase="enter", size=8, count=2)
        swap = dict(self.key, kind="reorder", phase="swap", a=6, b=7)
        end = dict(self.key, kind="reorder", phase="return", matched=True)
        self.assertEqual(self.check(first, swap, end), {"reorder": 1})
        for events in [(first, dict(swap, a=5), end), (first, swap, dict(end, matched=False))]:
            with self.assertRaises(ValueError):
                self.check(*events)

    def test_teacher_main_requires_no_dispatch_and_unchanged_successor(self):
        base = dict(session="test", episode=1)
        frame = dict(base, event="decision", decision=7, p=1, turn=5, t="main_action",
                     actions=[dict(kind="use_act"), dict(kind="skip")], me={"stk": 1}, op={})
        row = dict(identity=["test", 1, 7], error="teacher_before_sampling", policy_sha256="model",
                   candidate_order=frame["actions"], rng_unchanged="state")
        enter = dict(base, event="teacher_main", seat=1, turn=5, phase="enter")
        trace = [frame, dict(base, event="fallback", decision=7, seat=1, kind="main_action",
                             reason="policy_rejected"), enter, dict(enter, phase="return"),
                 dict(frame, decision=8, t="climax_play")]
        start = dict(self.key, kind="teacher_main", phase="enter", turn=5, offset=2, cursor=2,
                     board="same", calls=[])
        end = dict(start, phase="return")

        def verify():
            return mixed.verify_main_return(trace, row, [start, end], policy_sha="model", rng_before="state")

        self.assertEqual(verify(), row["identity"])
        for part, key, wrong in [(end, "calls", ["swap_from:12"]), (end, "calls", ["act:7"]),
                                 (end, "board", "other"), (trace[-1], "me", {"stk": 0}),
                                 (row, "candidate_order", []), (row, "rng_unchanged", "advanced")]:
            old, part[key] = part[key], wrong
            with self.assertRaises(ValueError):
                verify()
            part[key] = old
        row["index"] = 0
        with self.assertRaises(ValueError):
            verify()

    def test_transfer_is_menu_wide(self):
        frame = dict(t="main_action", actions=[dict(kind="skip"), dict(kind="move")])
        self.assertFalse(requires_teacher(frame))
        frame["actions"].append(dict(kind="use_act"))
        original = json.dumps(frame)
        self.assertTrue(requires_teacher(frame))
        self.assertEqual(json.dumps(frame), original)
