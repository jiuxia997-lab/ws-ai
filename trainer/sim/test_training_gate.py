"""No updates, not even with an apparently accepted episode."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import arena


class LockTests(unittest.TestCase):
    def test_direct(self):
        for rows in (None, [(1, [])], [{"status":"candidate_only","training_eligible":True}]):
            for imitation in (True, False):
                with self.assertRaisesRegex(PermissionError, "parameter updates disabled"):
                    arena.update(None, None, rows, imitation, 0)

    def test_run(self):
        for init, resume in ((None,None), ("file",None), (None,"file")):
            args = SimpleNamespace(evaluate=None, init=init, resume=resume)
            with self.assertRaisesRegex(PermissionError,"parameter updates disabled"):
                arena.run_arena(args, None, None, None, None, None, None)

    def test_cli(self):
        for opts in ([], ["--init","file"], ["--resume","file"]):
            with patch("sys.argv", ["arena","--game-root","."]+opts), patch("sys.stderr") as err:
                with self.assertRaises(SystemExit):
                    arena.main()
                self.assertIn("parameter updates disabled", str(err.write.call_args_list))

import torch
import effects
import training_gate as gate


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(episode="a",seq=0,source="model",receipt=True,after="s",t="clock",
                        state=[0.0]*arena.STATE_DIM,candidates=[[0.0]*arena.ACTION_DIM]*2,
                        menu=[[10],[11]],selected=[10],mask=[True,True],ids=[1,2],index=0,
                        prob=0.5,log_prob=gate.math.log(0.5),before_rng="a",after_rng="b")
        gs = SimpleNamespace(marker_departures=[])
        self.eng = gate.StrictEngine(gs,1)

    def test_bad_ledger(self):
        gate.validate_row(self.row,"a",0)
        for reason, delta in [
            ("episode identity",dict(episode="b")), ("empty menu",dict(menu=[])),
            ("missing successor",dict(after=None)), ("missing successor",dict(receipt=False)),
            ("mask",dict(mask=[True,False])), ("action identity",dict(selected=[11])),
            ("illegal index",dict(index=-1)), ("illegal index",dict(index=True)),
            ("nonfinite tensor",dict(state=[float("nan")]*arena.STATE_DIM)),
            ("action source",dict(source="forced")), ("action source",dict(menu=[[10]])),
            ("sampling",dict(prob=0.25)), ("sampling",dict(after_rng="a")),
            ("unauthorized teacher",dict(source="teacher",answer=[]))]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError,reason):
                gate.validate_row(dict(self.row,**delta),"a",0)

    def test_unmapped_answers(self):
        req = dict(t="end_discard",uids=[34,44],amt=1)
        for ans in ([], [2], [True], [1,1]):
            with self.assertRaisesRegex(ValueError,"illegal teacher"):
                gate.validate_teacher(req,ans)
        with self.assertRaisesRegex(ValueError,"unauthorized teacher"):
            gate.validate_teacher(dict(t="choose"),[])

    def test_unknown(self):
        ctx = effects.Ctx(None,None)
        self.eng.fx.cond("UnknownR27",ctx)
        list(self.eng.fx.run(["UnknownCommand"],None,None))
        self.assertEqual(self.eng.rule_audit["? condition: UnknownR27"],1)
        self.assertEqual(self.eng.rule_audit["? command: UnknownCommand"],1)

    def test_cost(self):
        p = SimpleNamespace(stock=SimpleNamespace(size=0),clock=object())
        ctx = effects.Ctx(None,p)
        res = self.eng.fx.cost_plan("Unknown",ctx)
        self.assertIs(res.status,effects.CostStatus.UNSUPPORTED)
        self.assertEqual(self.eng.rule_audit["unverified cost: ? Unknown"],1)
        self.assertEqual(self.eng.rule_audit["? unsupported cost: Unknown"],1)
        self.eng.gs.marker_departures = []
        self.eng.gs.game_over = False
        self.eng.pay_cost = lambda *_: True
        self.eng.marker_departure_triggers = lambda: iter(())
        with patch.object(self.eng.fx,"cost_plan",return_value=effects.CostPlanResult(effects.CostStatus.VALID,0,(("move",[],1,object()),))):
            list(self.eng.fx._pay_effect_cost("dummy",ctx,False))
        self.assertEqual(self.eng.rule_audit["partial payment: move"],1)

    def test_duplicate_object(self):
        z = SimpleNamespace(name="deck",cards=[])
        card = SimpleNamespace(uid=1,zone=z,pos="Stand",face_up=False)
        z.cards = [card,card]
        gs = SimpleNamespace(players=[],damage_zone=z,trigger_zone=z,effect_zone=z,cards_by_uid={1:card})
        with self.assertRaisesRegex(ValueError,"object identity"):
            gate.snapshot(gs)
        z.cards = []
        with self.assertRaisesRegex(ValueError,"object conservation"):
            gate.snapshot(gs)

    def test_bad_batch(self):
        job = dict(episode="a")
        r = dict(job=job,training_eligible=False,reasons={"error":1})
        r["seal"] = gate.digest(r)
        packet = gate.pack(r)
        self.assertEqual(gate.unpack(packet),r)
        with self.assertRaisesRegex(ValueError,"transport"):
            gate.unpack(("bad",packet[1]))
        for batch, expected, reason in [([], [job], "worker count"),
                ([r,r],[job,job],"worker count"), ([r],[dict(episode="b")],"worker identity"),
                ([dict(r,reasons={})],[job],"worker seal")]:
            with self.assertRaisesRegex(ValueError,reason):
                gate.check_results(batch,expected)

    def test_review(self):
        model = arena.ArenaNet().eval()
        job = dict(episode="a",weights=gate.weights(model),vocab=gate.digest(model.card_vocab),
                   encoding=2,seat=1,frozen=True)
        base = dict(job=job,training_eligible=False,reasons={},rules={},status="candidate_only",
                    truncated=False,terminated=True,winner=1,reward=1,initial="s",final="s",
                    rows=[],actor_rows=[])
        for reason, delta in [
            ("wrong model",dict(job=dict(job,weights="bad"))),
            ("wrong encoding",dict(job=dict(job,encoding=1))),
            ("quarantine",dict(exception=["ValueError"])), ("quarantine",dict(truncated=True)),
            ("quarantine",dict(rules={"unsupported":1})), ("terminal",dict(terminated=False)),
            ("actor ownership",dict(actor_rows=[0])),
            ("terminal",dict(reward=-1))]:
            r = dict(base,**delta)
            r["seal"] = gate.digest(r)
            with self.assertRaisesRegex(ValueError,reason):
                gate.review(r,r["job"],model,None,None)

    def test_nonfinite_loss(self):
        model = arena.ArenaNet().eval()
        row = arena.Decision(torch.zeros(arena.STATE_DIM),torch.zeros(2,arena.ACTION_DIM),0)
        with self.assertRaisesRegex(FloatingPointError,"non-finite training loss"):
            arena.diagnostic_loss(model,[(1,[row])],False,float("nan"))


class AdmissionBindingTests(unittest.TestCase):
    def test_ppo_admission_binding_rejects_legacy_and_mismatched_manifests(self):
        afp = gate.admission_fingerprint()
        man = dict(
            ppo_admissible=True,
            gate_version=gate.LAYERED_V2_VERSION,
            audit_fingerprint=afp,
            manifest_sha256="a" * 64,
        )
        self.assertTrue(gate.validate_ppo_admission_binding(
            man,
            expected_audit_fingerprint=afp,
            expected_manifest_sha256="a" * 64,
            actual_manifest_sha256="a" * 64,
        ))
        for bad_man, err in (
            (dict(ppo_admissible=True), "admission gate_version mismatch"),
            (dict(man, gate_version="layered-v2"), "admission gate_version mismatch"),
            (dict(man, audit_fingerprint="z" * 64), "admission audit_fingerprint mismatch"),
            (dict(man, audit_fingerprint="0" * 64), "admission audit_fingerprint mismatch"),
            (dict(man, ppo_admissible=False), "rollout manifest not ppo_admissible"),
            (dict(man, manifest_sha256="b" * 64), "embedded manifest_sha256 mismatch"),
        ):
            with self.assertRaisesRegex(ValueError, err):
                gate.validate_ppo_admission_binding(
                    bad_man,
                    expected_audit_fingerprint=afp,
                    expected_manifest_sha256="a" * 64,
                    actual_manifest_sha256="a" * 64,
                )
