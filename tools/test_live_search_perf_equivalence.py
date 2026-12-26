"""PERF-01 acceptance checks against the independent development evidence."""
import json
import pickle
import unittest
from collections import Counter

import benchmark_live_search_v4 as bench

OUT = bench.OUT


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


class FixedRoots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = read(OUT/"auditA.json")
        cls.b = read(OUT/"auditB.json")

    def test_inputs_and_branches(self):
        self.assertEqual(len(self.a), 100)
        self.assertEqual(len(self.b), 100)
        for a, b in zip(self.a, self.b):
            for key in ("spec", "decision", "root", "legal", "worlds", "answers"):
                self.assertEqual(a[key], b[key], key)

    def test_actor_probabilities_and_critic_inputs(self):
        for a, b in zip(self.a, self.b):
            self.assertEqual(a["policies"], b["policies"])
            self.assertEqual(a["critic"], b["critic"])
        self.assertEqual(self.b[-1]["cumulative_calls"], sum(len(x["critic"]) for x in self.b))
        self.assertEqual(self.a[-1]["cumulative_calls"]-self.b[-1]["cumulative_calls"],
                         sum(len(x["policies"]) for x in self.b))

    def test_sample(self):
        roots = bench.roots()
        self.assertEqual(Counter(e["kind"] for _,e,_ in roots), dict.fromkeys(bench.gate.WINDOWS,20))
        self.assertGreaterEqual(max(e["legal"] for _,e,_ in roots), 32)
        self.assertTrue(any(len(set(e["info"]["scores"].values())) < len(e["proposed"])
                            for _,e,_ in roots))

    def test_digest_cache(self):
        fx = object.__new__(bench.run.g.StrictEffects)
        body = ["If InLocation Stage", "{", "}"]
        for fx.program_digests in (None, {}, {}):
            self.assertEqual(fx.program_digest(body), bench.run.g.digest(body))
            body.append("Draw 1")
            self.assertEqual(fx.program_digest(body), bench.run.g.digest(body))
            if fx.program_digests is not None:
                fx.program_digests.clear()
                self.assertEqual(fx.program_digest(body), bench.run.g.digest(body))


class LiveChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bench.init()

    def test_empty_and_wide(self):
        torch = bench.run.torch
        net = bench.run._MODEL
        with torch.inference_mode():
            for width in (0, 1, 57):
                candidates = torch.zeros(1, width, net.action_dim)
                ids = torch.zeros(1, width, dtype=torch.long)
                mask = torch.ones(1, width, dtype=torch.bool)
                if not width:
                    with self.assertRaises(ValueError):
                        net.canonical_menu(candidates, ids, mask)
                    continue
                kwargs = dict(categories=ids, mask=mask)
                state = torch.zeros(1, net.state_dim)
                full = net.policy_distribution(state, candidates, ids, **kwargs)
                actor = net.policy_distribution(state, candidates, ids, actor_only=True, **kwargs)
                self.assertIsNone(actor[-1])
                for x,y in zip(full[:3], actor[:3]):
                    self.assertTrue(torch.equal(x,y))

    def test_independent_nested_worlds(self):
        run = bench.run
        spec, e, (frame, _, _) = next(x for x in bench.roots() if any(x[2][0]["me"]["stage"]))
        seat = spec[4]
        args = (run._DB, frame, run._DECK_IDS[spec[seat]], run._DECK_IDS[spec[3-seat]],
                e["branches"][0]["seed"])
        left, le, _ = run.ls.reconstruct_game_state(*args)
        right, re, _ = run.ls.reconstruct_game_state(*args)
        before = run.snapshot(right)
        card = next(iter(left.players[seat-1].all_stage_cards()))
        other = right.cards_by_uid[card.uid]
        self.assertIsNot(card.timed_grants, other.timed_grants)
        self.assertIsNot(card.static_grants, other.static_grants)
        self.assertIsNot(le.fx.program_digests, re.fx.program_digests)
        card.timed_grants.append((object(), 99))
        card.temp_labels["test"] = 1
        self.assertEqual(before, run.snapshot(right))

    def test_reverse_and_cache_disabled(self):
        run = bench.run
        from unittest.mock import patch
        with patch.object(run.CheckedSearch, "reverse", True), patch.object(
                run.g.StrictEffects, "program_digest", lambda self, body: run.g.digest(body)):
            for spec, event, data in bench.roots()[50:55]:
                # Only enumeration order changes. Compare per-candidate records in that order.
                groups = [event["branches"][i:i+6] for i in range(0,len(event["branches"]),6)]
                expected = dict(event, branches=[b for group in reversed(groups) for b in group])
                bench.search((spec, expected, data))


class Games(unittest.TestCase):
    def test_all_answers_and_reverse_probes(self):
        def load(tag):
            folder = OUT/tag
            rows = []
            for row in read(folder/"summary.json")["rows"]:
                key = row["key"]
                data = read(folder/(key+".json"))
                self.assertTrue(data["ended"])
                self.assertFalse(data["errors"] or data["truncated"])
                data.pop("seconds")
                data.pop("cpu")
                for e in data["events"]:
                    if "info" in e:
                        e["info"].pop("elapsed_ms")
                with (folder/(key+".pkl")).open("rb") as stream:
                    _, answers = pickle.load(stream)
                rows.append((data, answers))
            self.assertEqual(len(rows), 16)
            stats = bench.run.summarize([x[0] for x in rows])
            self.assertIsNotNone(stats["win_rate"])
            self.assertEqual(sum("isolation" in e for x,_ in rows for e in x["events"]), 80)
            return rows

        for a,b in zip(load("baseline"), load("optimized")):
            self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()

