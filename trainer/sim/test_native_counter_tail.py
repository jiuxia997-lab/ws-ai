import json
import tempfile
import unittest
from pathlib import Path

from native_active import NativeEpisode


class CounterTailTests(unittest.TestCase):
    def test_opponent_only(self):
        for seat in (1, 2):
            row = dict(session="probe", episode=1, seat=3-seat, event="fallback",
                       reason="invalid_counter_participants", decision=0, kind="counter")
            for change in ({}, dict(seat=seat), dict(kind="target"), dict(reason="other"),
                           dict(decision=1), dict(episode=2), dict(sync=False), dict(decision=False),
                           dict(session="foreign"), dict(event="execution")):
                with tempfile.TemporaryDirectory() as tmp, self.subTest(change=change):
                    trace = Path(tmp)/"trace"
                    env = NativeEpisode(None, trace, seat)
                    env.sync_a2 = change.get("sync", True)
                    env.game = ("probe", 1)
                    trace.write_text(json.dumps(dict(row, **change))+"\n")
                    if not change:
                        from native_arena import TeacherLedger
                        env.teacher = TeacherLedger(seat)
                    if change.get("decision") is False or change.get("event") == "execution":
                        with self.assertRaisesRegex(ValueError, "invalid log identity"):
                            env._receipts()
                        continue
                    env._receipts()
                    self.assertEqual(env.truncated, bool(change))

    def test_duplicate_search_uid_stays_closed(self):
        from test_native_sync import fixture
        import native_arena as wire
        _, _, frame = fixture("choose", count=2)
        frame["sync"]["effect"]["pool"] = [0, 0]
        for a in frame["actions"]:
            if not a["skip"]:
                a["target"] = 0
        with self.assertRaises(ValueError):
            wire._checked_projection(frame)

    def test_terminal_does_not_clear_runtime_failure(self):
        from native_probe_guard import runtime_faults
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertTrue(runtime_faults(folder))
            for name in ("unity-player.log", "ws_train.log", "LogOutput.log"):
                (folder/name).write_text("GAME_END n=1")
            self.assertFalse(runtime_faults(folder))
            (folder/"unity-player.log").write_text("NullReferenceException: object\nGAME_END n=1")
            self.assertTrue(runtime_faults(folder))
            (folder/"ws_train.log").write_text("COUNTER_NULL attacker=False defender=True")
            self.assertEqual(len(runtime_faults(folder)), 2)
