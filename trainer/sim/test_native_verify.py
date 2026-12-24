"""Adversarial tests for R134 P0-1 / P0-2 native_verify.py fail-closed verifier."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import native_verify as nv
import native_arena as wire


def _make_minimal_trace_and_preds():
    sess = "sess1"
    ep = 1
    seat = 1
    act_action = {
        "kind": "use_act",
        "instance": 32,
        "source": "left",
        "slot": 0,
        "destination": -1,
        "ability": {
            "schema": 1,
            "kind": "act",
            "id": "nact:sess1:1:1:32:1",
            "card": {"template": "STS/W140-008", "instance": 32},
            "slot": "left",
            "ordinal": 1,
            "effect_number": 1,
            "category": "Act",
            "granted": False,
            "origin": None,
            "semantic": {"cost": "1 RestSelf"},
            "map": "act_map_v1",
        },
        "target": None,
        "amount": 1,
        "skip": False,
    }
    pass_action = {"kind": "end_main", "instance": -1, "source": None, "slot": -1, "destination": -1}
    frame = {
        "event": "decision",
        "session": sess,
        "episode": ep,
        "decision": 1,
        "p": seat,
        "t": "main_action",
        "me": {"lv": 0, "clk": 0, "hnd": 4, "stk": 3, "dk": 25, "wr": 10},
        "actions": [pass_action, act_action],
    }
    ex = {
        "event": "execution",
        "session": sess,
        "episode": ep,
        "seat": seat,
        "decision": 1,
        "index": 1,
        "source": "model",
        "action": copy.deepcopy(act_action),
    }
    sr = {
        "event": "sync_return",
        "session": sess,
        "episode": ep,
        "seat": seat,
        "decision": 1,
        "index": 1,
        "parent": 1,
        "paid": True,
        "act": {
            "identity": "nact:sess1:1:1:32:1",
            "dispatch": 16,
            "payment": 17,
            "effect": 19,
            "before": 3,
            "after": 2,
            "rest": True,
            "zone": "stage",
            "discard": 0,
            "send": 0,
            "done": True,
            "queue": True,
        },
        "state": [0, 0, 4, 2, 25, 11],
    }
    trace = [
        {"event": "reset", "session": sess, "episode": ep, "isolated_probe": True,
         "controlled_seat": seat, "sync": wire.sync.VERSION},
        frame,
        ex,
        sr,
        {"event": "terminal", "session": sess, "episode": ep, "winner": "p2"},
    ]
    preds = [{"identity": [sess, ep, 1], "index": 1, "action": copy.deepcopy(act_action)}]
    end_lines = ["13:57:13.372 GAME_END n=1 winner=p2 turns=14 elapsed=33.1s avg=33.1s decisions=0"]
    return trace, preds, end_lines


class NativeVerifyTests(unittest.TestCase):
    def test_trace_integrity_valid_and_p0_1_adversarial_rejections(self):
        trace, preds, end_lines = _make_minimal_trace_and_preds()
        frames = [r for r in trace if r["event"] == "decision"]
        execs = [r for r in trace if r["event"] == "execution"]
        srs = [r for r in trace if r["event"] == "sync_return"]
        self.assertEqual(
            nv.verify_trace_integrity(trace, frames, preds, execs, srs, seat=1, end_lines=end_lines),
            "p2",
        )

        # P0-1a: Deleting ACT sync_return must fail closed
        t1 = [r for r in copy.deepcopy(trace) if r["event"] != "sync_return"]
        with self.assertRaisesRegex(ValueError, "missing sync_return"):
            nv.verify_trace_integrity(
                t1, [r for r in t1 if r["event"] == "decision"], preds,
                [r for r in t1 if r["event"] == "execution"], [], seat=1, end_lines=end_lines,
            )

        # P0-1b: Flipping winner from p2 to p1 in trace must fail closed against GAME_END
        t2 = copy.deepcopy(trace)
        t2[-1]["winner"] = "p1"
        with self.assertRaisesRegex(ValueError, "GAME_END winner mismatch"):
            nv.verify_trace_integrity(
                t2, [r for r in t2 if r["event"] == "decision"], preds,
                [r for r in t2 if r["event"] == "execution"],
                [r for r in t2 if r["event"] == "sync_return"], seat=1, end_lines=end_lines,
            )

        # P0-1c: Forging execution index to 998 must fail closed
        t3 = copy.deepcopy(trace)
        t3[2]["index"] = 998
        with self.assertRaisesRegex(ValueError, "execution index out of range"):
            nv.verify_trace_integrity(
                t3, [r for r in t3 if r["event"] == "decision"], preds,
                [r for r in t3 if r["event"] == "execution"],
                [r for r in t3 if r["event"] == "sync_return"], seat=1, end_lines=end_lines,
            )

        # P0-1d: Swapping execution index to another legal index (0 instead of 1) must fail closed
        t4 = copy.deepcopy(trace)
        t4[2]["index"] = 0
        with self.assertRaisesRegex(ValueError, "execution index mismatch"):
            nv.verify_trace_integrity(
                t4, [r for r in t4 if r["event"] == "decision"], preds,
                [r for r in t4 if r["event"] == "execution"],
                [r for r in t4 if r["event"] == "sync_return"], seat=1, end_lines=end_lines,
            )

    def test_real_r131_g18_full_adversarial_matrix_if_present(self):
        g18 = Path(r"D:\temp\ws-d11-native-9bfda18\r131\ch07_R131_S1\g18")
        ckpt = Path(r"D:\temp\ws-d11-native-9bfda18\r131\r131_v2_S1.pt")
        if not (g18.is_dir() and ckpt.is_file()):
            self.skipTest("R131 g18 fixture not on disk")

        # Original g18 must pass cleanly with exact real seeds & deck
        orig = nv.verify_native_game(g18, ckpt, seat=1, deck="xingta", game_seed=1831124018, sample_seed=1831125018)
        self.assertTrue(orig["ok"], f"original g18 failed: {orig}")
        self.assertEqual(orig["winner"], "p2")
        self.assertEqual(orig["audited_act_closures"], [16, 21])

        # R134-Fix P1-1: Wrong deck, wrong game_seed, or wrong sample_seed must fail closed
        self.assertFalse(nv.verify_native_game(g18, ckpt, seat=1, deck="tuizi", game_seed=1831124018, sample_seed=1831125018)["ok"])
        self.assertFalse(nv.verify_native_game(g18, ckpt, seat=1, deck="xingta", game_seed=999999, sample_seed=1831125018)["ok"])
        self.assertFalse(nv.verify_native_game(g18, ckpt, seat=1, deck="xingta", game_seed=1831124018, sample_seed=999999)["ok"])

        def copy_and_mutate(mutate_trace=None, mutate_log=None):
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                for fn in ("summary.json", "fingerprints.json", "native_policy.jsonl", "predictions.jsonl",
                           "ws_train.log", "unity-player.log", "LogOutput.log"):
                    src = g18 / fn
                    if src.is_file():
                        (td_p / fn).write_bytes(src.read_bytes())
                if mutate_trace:
                    rows = [json.loads(ln) for ln in (td_p / "native_policy.jsonl").read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
                    rows = mutate_trace(rows)
                    (td_p / "native_policy.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
                if mutate_log:
                    lines = (td_p / "ws_train.log").read_text(encoding="utf-8-sig").splitlines()
                    lines = mutate_log(lines)
                    (td_p / "ws_train.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
                return nv.verify_native_game(td_p, ckpt, seat=1, deck="xingta", game_seed=1831124018, sample_seed=1831125018)

        # 1. Delete two ACT sync_returns
        r = copy_and_mutate(mutate_trace=lambda rows: [x for x in rows if not (x.get("event") == "sync_return" and "act" in x)])
        self.assertFalse(r["ok"])

        # 2. Flip winner p2 -> p1
        def flip_w(rows):
            for x in rows:
                if x.get("event") == "terminal":
                    x["winner"] = "p1"
            return rows
        r = copy_and_mutate(mutate_trace=flip_w)
        self.assertFalse(r["ok"])

        # 3. Forge ACT execution index to 998
        def forge_idx(rows):
            for x in rows:
                if x.get("event") == "execution" and isinstance(x.get("action"), dict) and x["action"].get("kind") == "use_act":
                    x["index"] = 998
                    break
            return rows
        r = copy_and_mutate(mutate_trace=forge_idx)
        self.assertFalse(r["ok"])

        # 4. Delete first 1 RestSelf ACT child effect begin/return (id=19)
        def del_rest_eff(lines):
            out = []
            for ln in lines:
                if " TX " in ln:
                    d = json.loads(ln.split(" TX ", 1)[1])
                    if d.get("id") == 19:
                        continue
                out.append(ln)
            return out
        r = copy_and_mutate(mutate_log=del_rest_eff)
        self.assertFalse(r["ok"])

        # 5. slot_ok=False + empty matches on dispatch 21
        def bad_slot(lines):
            out = []
            for ln in lines:
                if " TX " in ln:
                    prefix, payload = ln.split(" TX ", 1)
                    d = json.loads(payload)
                    if d.get("id") == 21 and d.get("event") == "begin":
                        d["slot_ok"] = False
                        d["matches"] = []
                        ln = prefix + " TX " + json.dumps(d, ensure_ascii=False)
                out.append(ln)
            return out
        r = copy_and_mutate(mutate_log=bad_slot)
        self.assertFalse(r["ok"])

        # 6. Delete ability from both dispatch 21 and effect 25
        def del_ability(lines):
            out = []
            for ln in lines:
                if " TX " in ln:
                    prefix, payload = ln.split(" TX ", 1)
                    d = json.loads(payload)
                    if d.get("id") in (21, 25):
                        d.pop("ability", None)
                        ln = prefix + " TX " + json.dumps(d, ensure_ascii=False)
                out.append(ln)
            return out
        r = copy_and_mutate(mutate_log=del_ability)
        self.assertFalse(r["ok"])

        # 7. Forge ability=99999 on both dispatch 21 and effect 25
        def forge_ability(lines):
            out = []
            for ln in lines:
                if " TX " in ln:
                    prefix, payload = ln.split(" TX ", 1)
                    d = json.loads(payload)
                    if d.get("id") in (21, 25) and "ability" in d:
                        d["ability"] = 99999
                        ln = prefix + " TX " + json.dumps(d, ensure_ascii=False)
                out.append(ln)
            return out
        r = copy_and_mutate(mutate_log=forge_ability)
        self.assertFalse(r["ok"])

        # 8. Mutate effect 25 turn=999
        def bad_turn(lines):
            out = []
            for ln in lines:
                if " TX " in ln:
                    prefix, payload = ln.split(" TX ", 1)
                    d = json.loads(payload)
                    if d.get("id") == 25:
                        d["turn"] = 999
                        ln = prefix + " TX " + json.dumps(d, ensure_ascii=False)
                out.append(ln)
            return out
        r = copy_and_mutate(mutate_log=bad_turn)
        self.assertFalse(r["ok"])

        # 9. R134-Fix P1-1: Move reset to end of trace must fail closed
        r = copy_and_mutate(mutate_trace=lambda rows: [x for x in rows if x.get("event") != "reset"] + [x for x in rows if x.get("event") == "reset"])
        self.assertFalse(r["ok"])

        # 10. R134-Fix P1-2: Append illegal 99999 to dispatch 21 matches must fail closed
        def bad_matches(lines):
            out = []
            for ln in lines:
                if " TX " in ln:
                    prefix, payload = ln.split(" TX ", 1)
                    d = json.loads(payload)
                    if d.get("id") == 21 and d.get("event") == "begin":
                        d["matches"] = [0, 99999]
                        ln = prefix + " TX " + json.dumps(d, ensure_ascii=False)
                out.append(ln)
            return out
        r = copy_and_mutate(mutate_log=bad_matches)
        self.assertFalse(r["ok"])

        # 11. R134-Fix P1-2: Delete ordinal from effect 25 must fail closed
        def del_ord(lines):
            out = []
            for ln in lines:
                if " TX " in ln:
                    prefix, payload = ln.split(" TX ", 1)
                    d = json.loads(payload)
                    if d.get("id") == 25 and d.get("event") == "begin":
                        d.pop("ordinal", None)
                        ln = prefix + " TX " + json.dumps(d, ensure_ascii=False)
                out.append(ln)
            return out
        r = copy_and_mutate(mutate_log=del_ord)
        self.assertFalse(r["ok"])

        # 12. R134-Fix P1-2: Mutate effect 25 lines (breaking lines_sha256 binding) must fail closed
        def bad_lines(lines):
            out = []
            for ln in lines:
                if " TX " in ln:
                    prefix, payload = ln.split(" TX ", 1)
                    d = json.loads(payload)
                    if d.get("id") == 25 and d.get("event") == "begin":
                        d["lines"] = ["{", "GainPower 9999", "}"]
                        ln = prefix + " TX " + json.dumps(d, ensure_ascii=False)
                out.append(ln)
            return out
        r = copy_and_mutate(mutate_log=bad_lines)
        self.assertFalse(r["ok"])

        # 13. R134-Fix2: Mutate SYNC_SEED in ws_train.log must fail closed
        def bad_sync_seed(lines):
            return [ln.replace("SYNC_SEED 1831124018", "SYNC_SEED 9999999999") for ln in lines]
        r = copy_and_mutate(mutate_log=bad_sync_seed)
        self.assertFalse(r["ok"])

        # 14. R134-Fix2: Missing fingerprints.json must fail closed
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for fn in ("summary.json", "native_policy.jsonl", "predictions.jsonl",
                       "ws_train.log", "unity-player.log", "LogOutput.log"):
                src = g18 / fn
                if src.is_file():
                    (td_p / fn).write_bytes(src.read_bytes())
            r = nv.verify_native_game(td_p, ckpt, seat=1, deck="xingta", game_seed=1831124018, sample_seed=1831125018)
            self.assertFalse(r["ok"])

    def test_r138_multi_act_ordinal_and_signature(self):
        import hashlib, os, arena, native_sync as ns
        if not Path(os.environ.get("WS_GAME_ROOT", "")).is_dir():
            self.skipTest("WS_GAME_ROOT not set")
        blocks = ns._act_blocks(os.environ["WS_GAME_ROOT"], "BRD/W139-001")
        self.assertEqual(len(blocks), 2)
        idx0, b0 = blocks[0]
        cost0 = " ".join(b0.arg.split())
        lines0 = ["{"] + [" ".join(l.split()) for l in b0.body if l.strip()] + ["}"]
        sha0 = hashlib.sha256("\n".join(lines0).encode()).hexdigest()
        ref = {
            "kind": "act", "map": arena.ACT_MAP_VERSION, "schema": 1,
            "granted": False, "origin": None,
            "card": {"template": "BRD/W139-001", "instance": 28},
            "ordinal": 2,
            "semantic": {"cost": cost0, "lines_sha256": sha0},
        }
        self.assertEqual(ns.resolve_act("BRD/W139-001", ref, card_instance=28), idx0)
        # Out-of-range ordinal rejected
        with self.assertRaisesRegex(ValueError, "ACT ordinal"):
            ns.resolve_act("BRD/W139-001", dict(ref, ordinal=3), card_instance=28)
        # Tampered signature rejected
        with self.assertRaisesRegex(ValueError, "ACT signature"):
            ns.resolve_act("BRD/W139-001", dict(ref, semantic={"cost": cost0, "lines_sha256": "0" * 64}), card_instance=28)
        # Unaudited empty-cost ACT block rejected
        _, b1 = blocks[1]
        lines1 = ["{"] + [" ".join(l.split()) for l in b1.body if l.strip()] + ["}"]
        sha1 = hashlib.sha256("\n".join(lines1).encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, "ACT payment unsupported"):
            ns.resolve_act("BRD/W139-001", dict(ref, ordinal=1, semantic={"cost": "", "lines_sha256": sha1}), card_instance=28)

    def test_r138_search_location_deck_tokens(self):
        import native_sync as ns, native_probe_guard as npg
        frame = {
            "event": "decision", "protocol": 1, "amt": 1, "session": "s1", "episode": 1, "decision": 7, "p": 1,
            "t": "choose", "opt": 1, "turn": 3,
            "me": {"lv": 1, "clk": 2, "dk": 20, "stk": 1, "hnd": 4, "wr": 5, "stage": [None] * 5},
            "actions": [
                {"kind": "choose", "target": 15, "skip": False},
                {"kind": "skip", "target": None, "skip": True},
            ],
            "cards": [{"id": "SFN/S108-003"}, None],
            "sync": {
                "version": ns.VERSION, "turn": 3, "main": 0, "moves": 0, "stage": [None] * 5, "last": None,
                "effect": {
                    "parent": 30, "uid": 107, "source": "SFN/S108-T13r", "route": "target",
                    "pc": 1, "command": "SearchLocationForTargets",
                    "lines": ["{", "SearchLocationForTargets Deck 0 1 IsCharacter", "}"],
                    "identity": "tx_token_v1", "uids": [0], "tokens": [15],
                    "min": 0, "max": 1, "zone": "deck", "pool": [15], "ids": ["SFN/S108-003"],
                },
            },
        }
        yn_vec, last_flag = ns.effect(frame)
        self.assertIsNone(yn_vec)
        self.assertIs(last_flag, False)
        trace = [
            frame,
            {"event": "execution", "session": "s1", "episode": 1, "decision": 7, "seat": 1,
             "index": 0, "action": frame["actions"][0]},
        ]
        tx = [
            {"event": "choice", "kind": "target", "session": "s1", "episode": 1, "window": 7,
             "id": 30, "at": 1, "seat": 1, "template": "SFN/S108-T13r", "uid": 107,
             "amount": 1, "optional": True, "options": [15], "selected": [15]},
        ]
        self.assertEqual(npg.audit_search_tokens(trace, tx), 1)
        # Missing ALL three (identity, tokens, uids) must fail closed BOTH online and offline (P1-02)
        bad_frame = json.loads(json.dumps(frame))
        bad_frame["sync"]["effect"].pop("identity")
        bad_frame["sync"]["effect"].pop("tokens")
        bad_frame["sync"]["effect"].pop("uids")
        with self.assertRaisesRegex(ValueError, "search tokens"):
            ns.effect(bad_frame)
        with self.assertRaisesRegex(ValueError, r"sync: search tokens|missing search object identity"):
            npg.audit_search_tokens([bad_frame, trace[1]], tx)

    def test_r138_handclock_fallback_requires_paid_settlement(self):
        from native_active import NativeEpisode
        import native_sync as ns
        def run_trace(rows, settlements):
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "t.jsonl"
                p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                ep = NativeEpisode(None, p, seat=1, timeout=1)
                ep.sync_a2 = True
                ep.require_isolation = True
                ep.settlements = dict(settlements)
                ep._receipts()
                return ep.reason
        reset = {"event": "reset", "session": "s1", "episode": 1, "controlled_seat": 1,
                 "isolated_probe": True, "sync": ns.VERSION}
        fb_clock = {"event": "fallback", "session": "s1", "episode": 1, "seat": 1,
                    "decision": 0, "kind": "clock", "reason": "teacher_unsupported"}
        # Outside paid settlement -> rejected
        self.assertEqual(run_trace([reset, fb_clock], {}), "unexpected_model_delegation")
        # Inside unpaid (paid=False) settlement -> rejected
        self.assertEqual(run_trace([reset, fb_clock], {("s1", 1, 5): (0, 10, False, False)}), "unexpected_model_delegation")
        # Inside unrelated ACT paid=True 5-tuple -> rejected (P1-03)
        self.assertEqual(run_trace([reset, fb_clock], {("s1", 1, 5): (0, 5, True, {"kind": "use_act"}, 1)}), "unexpected_model_delegation")
        # Inside non-HandClock paid=True 4-tuple -> rejected (P1-03)
        self.assertEqual(run_trace([reset, fb_clock], {("s1", 1, 5): (1, 10, True, False)}), "unexpected_model_delegation")
        # Outer HandClock + inner non-HandClock paid settlement -> innermost is non-HandClock -> rejected (P1-03)
        self.assertEqual(
            run_trace([reset, fb_clock], {("s1", 1, 5): (1, 10, True, True), ("s1", 1, 6): (1, 11, True, False)}),
            "unexpected_model_delegation",
        )
        # Outer HandClock + inner ACT 5-tuple -> innermost is ACT -> rejected (P1-03)
        self.assertEqual(
            run_trace([reset, fb_clock], {("s1", 1, 5): (1, 10, True, True), ("s1", 1, 6): (0, 6, True, {"kind": "use_act"}, 1)}),
            "unexpected_model_delegation",
        )
        # Inside active HandClock paid=True settlement (top of stack) -> allowed
        self.assertIsNone(run_trace([reset, fb_clock], {("s1", 1, 5): (1, 10, True, True)}))
        # Wrong reason even inside HandClock paid settlement -> rejected
        fb_bad = dict(fb_clock, reason="policy_rejected")
        self.assertEqual(run_trace([reset, fb_bad], {("s1", 1, 5): (1, 10, True, True)}), "unexpected_model_delegation")

    def test_r138_fix_offline_clock_fallback_and_attack_silent_clock_rejected(self):
        # P1-03 offline: injecting an unbacked clock fallback into a valid trace must fail verify_trace_integrity
        import native_sync as ns, training_gate as tg
        reset = {"event": "reset", "session": "s1", "episode": 1, "controlled_seat": 1,
                 "isolated_probe": True, "sync": ns.VERSION}
        act = {"kind": "skip", "target": None, "skip": True}
        dec = {"event": "decision", "session": "s1", "episode": 1, "decision": 1, "p": 1,
               "t": "clock", "actions": [act]}
        pred = {"identity": ["s1", 1, 1], "index": 0, "action": act}
        ex = {"event": "execution", "session": "s1", "episode": 1, "decision": 1, "seat": 1,
              "index": 0, "action": act, "source": "forced"}
        fb_clock = {"event": "fallback", "session": "s1", "episode": 1, "seat": 1,
                    "decision": 0, "kind": "clock", "reason": "teacher_unsupported"}
        term = {"event": "terminal", "session": "s1", "episode": 1, "winner": "p1"}
        end = ["GAME_END n=1 winner=p1"]
        # Clean trace passes
        self.assertEqual(nv.verify_trace_integrity([reset, dec, ex, term], [dec], [pred], [ex], [], seat=1, end_lines=end), "p1")
        # Injected clock fallback outside HandClock window fails closed
        with self.assertRaisesRegex(ValueError, "unexpected model delegation fallback"):
            nv.verify_trace_integrity([reset, dec, ex, fb_clock, term], [dec], [pred], [ex], [], seat=1, end_lines=end)

        # P1-03 offline nested payment: outer HandClock + inner PayCost 1 + clock fallback inside inner -> MUST reject
        a_dec = {"kind": "decline", "target": None, "skip": True}
        a_acc = {"kind": "accept", "target": None, "skip": False}
        dec1 = {"event": "decision", "session": "s1", "episode": 1, "decision": 1, "p": 1,
                "t": "yesno", "actions": [a_dec, a_acc],
                "sync": {"effect": {"parent": 10, "route": "payment", "pc": 1,
                                    "lines": ["{", "PayCost HandClock Any", "}"]}}}
        dec2 = {"event": "decision", "session": "s1", "episode": 1, "decision": 2, "p": 1,
                "t": "yesno", "actions": [a_dec, a_acc],
                "sync": {"effect": {"parent": 11, "route": "payment", "pc": 1,
                                    "lines": ["{", "PayCost 1", "}"]}}}
        p1 = {"identity": ["s1", 1, 1], "index": 1, "action": a_acc}
        p2 = {"identity": ["s1", 1, 2], "index": 1, "action": a_acc}
        ex1 = {"event": "execution", "session": "s1", "episode": 1, "decision": 1, "seat": 1,
               "index": 1, "action": a_acc, "source": "model"}
        ex2 = {"event": "execution", "session": "s1", "episode": 1, "decision": 2, "seat": 1,
               "index": 1, "action": a_acc, "source": "model"}
        sr2 = {"event": "sync_return", "session": "s1", "episode": 1, "decision": 2, "seat": 1,
               "index": 1, "parent": 11, "paid": True, "state": [0, 0, 5, 0, 40, 0]}
        sr1 = {"event": "sync_return", "session": "s1", "episode": 1, "decision": 1, "seat": 1,
               "index": 1, "parent": 10, "paid": True, "state": [0, 1, 4, 0, 40, 0]}
        # Clean nested trace (no clock fallback inside inner PayCost 1) passes
        self.assertEqual(
            nv.verify_trace_integrity([reset, dec1, ex1, dec2, ex2, sr2, sr1, term],
                                      [dec1, dec2], [p1, p2], [ex1, ex2], [sr2, sr1], seat=1, end_lines=end),
            "p1",
        )
        # Clock fallback inside inner PayCost 1 (even though outer HandClock is open) MUST fail closed
        with self.assertRaisesRegex(ValueError, "unexpected model delegation fallback"):
            nv.verify_trace_integrity([reset, dec1, ex1, dec2, ex2, fb_clock, sr2, sr1, term],
                                      [dec1, dec2], [p1, p2], [ex1, ex2], [sr2, sr1], seat=1, end_lines=end)

        # P1-04: _attack_cross_turn_draw must reject silent_clock
        tx = {"id": 29, "owner": 2, "source_owner": 2, "kind": "Auto", "from_auto": True,
              "parent": None, "returned": True, "children": [], "moves": [], "episode": "ep1",
              "requests": [{"seq": 0, "answer": True, "seat": 2}]}
        row = {"seq": 0, "phase": "Attack", "seat": 2, "turn": 9, "episode": "ep1", "parent": 29,
               "answer": True, "receipt": True, "effect_input": {"meta": tg._REVEAL_PROMPT},
               "moves": [[1, "deck", "hand"]], "after": "h_after",
               "turn_draw": {"seat": 1, "turn": 10, "start": 0, "top": 1, "prior_deck": [2, 1],
                             "before": [], "after": [1], "moves": [[1, "deck", "hand"]],
                             "clock": "h_clk", "draw_layout": [], "silent_clock": [[], 0, 10, "Clock", None]}}
        nxt = {"seq": 1, "turn": 10, "seat": 1, "episode": "ep1", "receipt": True,
               "before": "h_after", "phase": "Main", "t": "main_action", "menu": [], "mask": []}
        with self.assertRaisesRegex(ValueError, "attack cross draw clock"):
            tg._attack_cross_turn_draw(tx, [row, nxt], 0)


if __name__ == "__main__":
    unittest.main()
