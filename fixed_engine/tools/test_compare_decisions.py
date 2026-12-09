import json
import tempfile
import unittest
from pathlib import Path

from compare_decisions import compare_requests, compare_traces, read_trace


def request():
    side = {"lv": 0, "clk": 0, "stk": 0, "hnd": 1, "dk": 40,
            "wr": 0, "mem": 0, "clx": 0, "stage": ["", "", "", "", ""]}
    return {"t": "level", "p": 1, "amt": 1, "opt": 0,
            "me": dict(side), "op": dict(side), "cards": [{"id": "A"}, {"id": "A"}]}


class CompareDecisionsTests(unittest.TestCase):
    def test_matches_reordered_duplicate_candidates(self):
        a = request()
        b = request()
        a["cards"].append({"id": "B"})
        b["cards"].insert(0, {"id": "B"})
        self.assertEqual(compare_requests(a, b), ([], []))

    def test_reports_missing_candidate_and_zone(self):
        a, b = request(), request()
        b["cards"].pop()
        b["op"]["dk"] = 39
        differences, missing = compare_requests(a, b)
        self.assertEqual(missing, [])
        self.assertEqual(differences[0]["field"], "op.dk")
        self.assertEqual(differences[1]["game_only"], {'["A", null, null]': 1})

    def test_missing_fields_are_incomplete(self):
        a, b = request(), request()
        del b["op"]["dk"]
        result = compare_traces([(1, a)], [(3, b)])
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("op.dk", result["missing"])

    def test_first_difference_and_lengths(self):
        a, b = request(), request()
        b["p"] = 2
        result = compare_traces([(2, a), (3, a)], [(4, a), (8, b)])
        self.assertEqual((result["status"], result["decision"], result["engine_line"]), ("different", 2, 8))
        self.assertEqual(compare_traces([(2, a)], [])["status"], "length_mismatch")
        self.assertEqual(compare_traces([], [])["status"], "empty")

    def test_jsonl_wrappers_and_game_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            a, b = request(), request()
            a["g"], b["g"] = 1, 2
            path.write_text(json.dumps(a) + "\n" + json.dumps({"req": b}) + "\n", encoding="utf8")
            records = list(read_trace(path, "2"))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0][0], 2)
            del b["g"]
            path.write_text(json.dumps(a) + "\n" + json.dumps({"req": b}) + "\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "game id is missing"):
                list(read_trace(path, "1"))
            path.write_text("{broken", encoding="utf8")
            with self.assertRaises(ValueError):
                list(read_trace(path, None))


if __name__ == "__main__":
    unittest.main()
