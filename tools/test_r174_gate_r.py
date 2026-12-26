"""Bounded Gate R checks. No full games, no formal launches."""
import contextlib
import copy
import io
import unittest
from unittest.mock import patch

import r174_audit_livesearch_v4 as r
import r174_gate_recount as rc
import r174_gate_r as gate
from r174_protocol import schedule


class Gate(unittest.TestCase):
    def test_cli_closed(self):
        with patch.object(r, "run") as run, patch.object(r, "plan") as plan, contextlib.redirect_stderr(io.StringIO()):
            for argv in ([], ["--group","raw"], ["--group","raw","--execute"],
                         ["--group","v3","--execute"], ["--group","smoke","--execute","--out",str(gate.BASE/"r174")],
                         ["--group","raw","--dry-run","--execute"]):
                with self.assertRaises(SystemExit):
                    r.main(argv)
            run.assert_not_called()
            plan.assert_not_called()

    def test_raw_limited_release(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory(dir=gate.BASE / "r174") as temp:
            out = Path(temp) / "raw"
            with patch.object(r, "RAW_OUT", out), patch.object(r, "plan", return_value={}), patch.object(
                    r, "run") as run, contextlib.redirect_stderr(io.StringIO()):
                r.main(["--group", "raw", "--execute", "--out", str(out)])
                run.assert_called_once_with({}, out)
                for group, path in (("v3", out), ("raw", out.parent / "other")):
                    with self.assertRaises(SystemExit):
                        r.main(["--group", group, "--execute", "--out", str(path)])
            with patch.object(gate, "RAW_OUT", out):
                for group in ("raw", "v3", "smoke"):
                    with self.assertRaises(ValueError):
                        gate.check_execution(dict(group=group, games=[None]*16), out)

    def test_cli_plan(self):
        with patch.object(r,"run") as run, patch.object(r,"plan",return_value={}), contextlib.redirect_stdout(io.StringIO()):
            for group in ("smoke","v3","raw"):
                r.main(["--group",group,"--dry-run"])
            run.assert_not_called()

    def test_groups(self):
        for group in ("raw","v3"):
            self.assertEqual(list(rc.expected(group)), [list(x) for x in schedule(group)])
        self.assertEqual(len(list(rc.expected("smoke"))),16)
        self.assertEqual(rc.sign(2,6),74/256)
        self.assertEqual(rc.sign(0,0),1.)

    def setUp(self):
        self.rows = []
        for spec in rc.expected("smoke"):
            seat = spec[4]
            branches = [dict(index=i, seed=1046+k, applied=True, prefix=False,
                             steps=1, answers=[[seat,"clock","model"]], value=float(i))
                        for i in range(2) for k in range(1,7)]
            e = dict(kind="clock", seat=seat, active=seat, source="searched", turn=1, legal=2,
                     proposed=[0,1], index=1, probabilities=[.8,.2], decision=1, branches=branches,
                     info=dict(searched=True, changed=True, n_cands=2, elapsed_ms=1,
                               scores={"0":0., "1":1.}, q_prior=0., q_best=1.))
            other = dict(seat=3-seat, active=spec[3], kind="mulligan", source="model")
            self.rows.append(dict(spec=spec, winner=0, ended=True, truncated=False, errors=[], rules={},
                                  events=[other,e], seconds=1, steps=2))
        self.summary = r.summarize(self.rows)

    def test_each_formal_group_without_opponent_files(self):
        for group in ("raw","v3"):
            rows = []
            for spec in rc.expected(group):
                row = copy.deepcopy(self.rows[spec[4]-1])
                row["spec"] = spec
                row["events"][0]["active"] = spec[3]
                rows.append(row)
            result = rc.validate(group, rows, r.summarize(rows))
            self.assertEqual(result["complete_pairs"], 128)

    def test_accounting(self):
        self.assertEqual(rc.validate("smoke", self.rows, self.summary)["stats"]["pairs"], [0,8,0])

    def reject(self, rows):
        with self.assertRaises((ValueError,KeyError)):
            rc.validate("smoke", rows, r.summarize(rows))

    def test_bad_schedule(self):
        for rows in (self.rows[:-1], self.rows+self.rows[:1], [self.rows[1]]+self.rows[1:]):
            self.reject(rows)
        for i, v in enumerate([0,"bad","bad",3,2,"v3"]):
            rows = copy.deepcopy(self.rows)
            rows[0]["spec"][i] = v
            self.reject(rows)

    def test_forbidden(self):
        for src in ("fallback","heuristic","teacher","unrepresented_teacher","unknown","search_failure"):
            for branch in (False,True):
                rows = copy.deepcopy(self.rows)
                events = rows[0]["events"]
                if branch:
                    events[1]["branches"][0]["answers"][0][2] = src
                else:
                    events[0]["source"] = src
                self.reject(rows)

    def test_search_diagnostics(self):
        for change in (dict(source="prior"),dict(index=2),dict(proposed=[1,1]),dict(error="unmatched"),
                       dict(branches=[]),dict(decision=0)):
            rows = copy.deepcopy(self.rows)
            rows[0]["events"][1].update(change)
            self.reject(rows)
        for change in (dict(error="safety_limit"),dict(seed=0),dict(value=.5),dict(answers=[]),dict(applied=False)):
            rows = copy.deepcopy(self.rows)
            rows[0]["events"][1]["branches"][0].update(change)
            self.reject(rows)
        rows = copy.deepcopy(self.rows)
        rows[0]["events"][1]["info"]["reason"] = "candidate_error"
        self.reject(rows)

    def test_invalid_game(self):
        for change in (dict(winner=True),dict(winner=None),dict(truncated=True),dict(errors=["illegal_action"]),
                       dict(rules={"safety limit":1}),dict(ended=False)):
            rows = copy.deepcopy(self.rows)
            rows[0].update(change)
            self.reject(rows)

    def test_summary(self):
        for key in ("wins","p","pairs","sources","totals","win_rate"):
            with self.assertRaises(ValueError):
                rc.validate("smoke", self.rows, dict(self.summary, **{key:None}))

    def test_rejected_no_statistics(self):
        self.rows[0].update(ended=False, truncated=True, winner=None, errors=["isolation_failure"],
                            trace="isolation_failure")
        summary = r.summarize(self.rows)
        self.assertTrue(all(summary[k] is None for k in ("pairs","p","wins","win_rate")))
        self.reject(self.rows)
        diag = rc.validate("smoke", self.rows, summary, diagnose=True)
        self.assertFalse(diag["accepted"])
        self.assertEqual((diag["complete_pairs"], diag["valid_games"]), (7,15))

    def test_mass_scope(self):
        from native_sync import _valid_mass
        local = r.ls.SimulationFrame(prior_protocol="simulator_projection_native_infer")
        near = r.torch.tensor([[-1.04e-6]], dtype=r.torch.float32)
        self.assertFalse(_valid_mass(dict(local), near))
        self.assertTrue(_valid_mass(local, near))
        self.assertFalse(_valid_mass(local, near*2))
        self.assertFalse(_valid_mass(local, near.double()))
        self.assertFalse(_valid_mass(local, near*float("nan")))

    def test_prior_only_guard(self):
        e = dict(self.rows[0]["events"][1], proposed=[1], branches=[], kind="main_action", source="prior",
                 info=dict(searched=False, changed=False, elapsed_ms=0))
        rc.verify_search(e,1,6,None)
        with self.assertRaises(ValueError):
            rc.verify_search(dict(e,kind="clock"),1,6,None)


class Branch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r._init_worker(str(r.CHAMP_CKPT))

    def setUp(self):
        gs=r.ls.TrackedState(r._DB,[r._DECKS["tuizi"],r._DECKS["mxd"]],seed=174)
        gs.moves=[]
        eng=r.g.StrictEngine(gs,174,deck_reorder=True)
        gs.turn_no=4
        gs.phase="Attack"
        for p in gs.players:
            host=next(c for c in p.deck.cards if c.is_character)
            gs.move(host,p.stage["mid"])
            gs.move(p.deck.top,p.hand)
            gs.move(p.deck.top,p.memory,face_up=False)
            gs.attach_marker(p.deck.top,host,face_up=False)
            gs.move(p.deck.top,p.stock)
            gs.remember_position(p.deck.top,-1,None)
        eng.recompute_static()
        req=dict(t="attack_mode",p=1,slot="mid",modes=["frontal","side"],cards=[eng._act_card(gs.players[0].stage["mid"].top,i,mode=m) for i,m in enumerate(["frontal","side"])])
        acts=r.a.enumerate_actions(eng,req)
        search=r.CheckedSearch(r._MODEL,r._DB,r._DECK_IDS["tuizi"],r._DECK_IDS["mxd"],k_det=6,max_cands=5)
        self.args = eng, req, acts, 71, search

    @r.torch.inference_mode()
    def test_hidden(self):
        e = {}
        r.search_step(*self.args, e, True)
        self.assertEqual(e["source"], "searched")
        self.assertEqual(len(e["branches"]), 12)
        for zone in ("hand","memory","marker","stock","known_deck","own_deck","op_deck"):
            self.assertGreater(e["isolation"][zone],0)
        print("controlled", e["isolation"], e["info"]["n_cands"])

    @r.torch.inference_mode()
    def test_failure_isolation(self):
        eng, req, acts, number, search = self.args
        frame, _ = r.project(*self.args)
        root = r.snapshot(eng.gs)
        search.branches = []
        score = search._rollout_candidate(frame,0,178)
        before = search.branches[-1]
        with patch.object(search,"_eval_end_of_turn_value",side_effect=RuntimeError("injected")):
            with self.assertRaises(RuntimeError):
                search._rollout_candidate(frame,1,178)
        self.assertEqual(search.branches[-1]["error"],"branch_exception")
        self.assertEqual(score,search._rollout_candidate(frame,0,178))
        self.assertEqual(before,search.branches[-1])
        self.assertEqual(root,r.snapshot(eng.gs))

    @r.torch.inference_mode()
    def test_unmatched_is_failure(self):
        e = {}
        with patch.object(r.ls.LiveWithinTurnSearcher,"_rollout_candidate",return_value=None):
            r.search_step(*self.args, e, False)
        self.assertEqual(e["source"], "search_failure")
        self.assertEqual(e["error"], "unmatched")
        self.assertFalse(e["info"]["searched"])

    @r.torch.inference_mode()
    def test_v3_sample_count(self):
        e = {}
        eng, req, acts, number, search = self.args
        self.assertNotIn("attack_mode", gate.POLICIES["v3"]["windows"])
        search.k_det = 4
        host = eng.gs.players[0].stage["mid"].top
        req = dict(t="attack_choice", p=1, slots=["mid"], ids=[host.id], uids=[host.uid])
        acts = r.a.enumerate_actions(eng,req)
        r.search_step(eng,req,acts,number,search,e,True)
        self.assertEqual(len(e["branches"]),8)

    def test_equal_scores_keep_proposal_order(self):
        search = self.args[-1]
        frame = dict(t="attack_choice", turn=1, actions=[{}]*3)
        with patch.object(search, "_rollout_candidate", side_effect=lambda f,i,s: float(i != 0)):
            for search.reverse in (False, True):
                idx, info = search.select_action(frame, dict(probabilities=[.6,.2,.2]))
                self.assertEqual(idx, 1)
                self.assertTrue(info["changed"])
