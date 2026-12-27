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
        gs = SimpleNamespace(marker_departures=[],game_over=False)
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
    def test_ppo_admission_binding_requires_independent_audit_file_and_rejects_bypasses(self):
        import hashlib
        import json
        from pathlib import Path
        import tempfile

        afp = gate.admission_fingerprint()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            man = dict(
                ppo_admissible=True,
                gate_version=gate.LAYERED_V2_VERSION,
                audit_fingerprint=afp,
                total_episodes=4,
                total_transitions=16,
                policy_version="hierarchical_v1:eps=0.0000:abcd",
                model_sha256="c" * 64,
            )
            man_p = td_p / "manifest.json"
            man_raw = json.dumps(man).encode("utf-8")
            man_p.write_bytes(man_raw)
            man_sha = hashlib.sha256(man_raw).hexdigest()

            aud = dict(
                admitted=True,
                replay_verified=True,
                gate_version=gate.LAYERED_V2_VERSION,
                audit_fingerprint=afp,
                manifest_sha256=man_sha,
                trajectories_digest="d" * 64,
                episodes=4,
                transitions=16,
                policy_version="hierarchical_v1:eps=0.0000:abcd",
                checkpoint_sha256="c" * 64,
            )
            aud_p = td_p / "independent_audit_manifest.json"
            aud_raw = json.dumps(aud).encode("utf-8")
            aud_p.write_bytes(aud_raw)
            aud_sha = hashlib.sha256(aud_raw).hexdigest()

            res = gate.validate_ppo_admission_binding(
                manifest_path=man_p,
                audit_manifest_path=aud_p,
                expected_audit_sha256=aud_sha,
                expected_audit_fingerprint=afp,
                expected_episodes=4,
                expected_transitions=16,
                expected_policy_version="hierarchical_v1:eps=0.0000:abcd",
                expected_checkpoint_sha256="c" * 64,
                expected_trajectories_digest="d" * 64,
            )
            self.assertEqual(res["manifest_sha256"], man_sha)
            self.assertEqual(res["audit_sha256"], aud_sha)

            # In-memory dict or self-certification bypass must be impossible
            with self.assertRaises(TypeError):
                gate.validate_ppo_admission_binding(man, expected_audit_fingerprint=afp)
            with self.assertRaisesRegex(ValueError, "independent audit_manifest_path required"):
                gate.validate_ppo_admission_binding(
                    manifest_path=man_p, audit_manifest_path=None, expected_audit_sha256=aud_sha,
                )
            with self.assertRaisesRegex(ValueError, "independent audit sha256 mismatch"):
                gate.validate_ppo_admission_binding(
                    manifest_path=man_p, audit_manifest_path=aud_p, expected_audit_sha256="0" * 64,
                )
            with self.assertRaisesRegex(ValueError, "trajectories_digest mismatch"):
                gate.validate_ppo_admission_binding(
                    manifest_path=man_p,
                    audit_manifest_path=aud_p,
                    expected_audit_sha256=aud_sha,
                    expected_audit_fingerprint=afp,
                    expected_trajectories_digest="e" * 64,
                )

            # Relabeled / mutated rollout manifest (even with valid version + fingerprint) must fail
            for idx, (delta, err) in enumerate((
                (dict(gate_version="layered-v2"), "rollout manifest sha256 mismatch"),
                (dict(audit_fingerprint="0" * 64), "rollout manifest sha256 mismatch"),
                (dict(ppo_admissible=False), "rollout manifest sha256 mismatch"),
            )):
                bad_p = td_p / f"bad_man_{idx}.json"
                bad_p.write_bytes(json.dumps(dict(man, **delta)).encode("utf-8"))
                with self.assertRaisesRegex(ValueError, err):
                    gate.validate_ppo_admission_binding(
                        manifest_path=bad_p,
                        audit_manifest_path=aud_p,
                        expected_audit_sha256=aud_sha,
                        expected_audit_fingerprint=afp,
                    )

            # Tampered audit manifest (e.g. admitted=False, replay_verified=False, missing digest, bad count) must fail
            for idx, (aud_delta, err) in enumerate((
                (dict(admitted=False), "audit manifest not admitted"),
                (dict(replay_verified=False), "audit manifest replay_verified must be True"),
                (dict(replay_verified=None), "audit manifest replay_verified must be True"),
                (dict(trajectories_digest=""), "audit manifest missing trajectories_digest"),
                (dict(gate_version="layered-v2"), "audit manifest gate_version mismatch"),
                (dict(audit_fingerprint="0" * 64), "audit manifest fingerprint mismatch"),
                (dict(episodes=99), "audit episode count mismatch"),
                (dict(transitions=999), "audit transition count mismatch"),
            )):
                bad_aud_p = td_p / f"bad_aud_{idx}.json"
                bad_aud_raw = json.dumps(dict(aud, **aud_delta)).encode("utf-8")
                bad_aud_p.write_bytes(bad_aud_raw)
                bad_aud_sha = hashlib.sha256(bad_aud_raw).hexdigest()
                with self.assertRaisesRegex(ValueError, err):
                    gate.validate_ppo_admission_binding(
                        manifest_path=man_p,
                        audit_manifest_path=bad_aud_p,
                        expected_audit_sha256=bad_aud_sha,
                        expected_audit_fingerprint=afp,
                    )

            # R134 P0-3: Missing/wrong checkpoint_sha256, model_sha256, policy_version, or self_certified must fail closed
            # Case 1: audit_manifest omits checkpoint_sha256 (only parent_checkpoint_sha256)
            aud_no_sha = {k: v for k, v in aud.items() if k != "checkpoint_sha256"}
            aud_no_sha["parent_checkpoint_sha256"] = "c" * 64
            p1 = td_p / "aud_no_sha.json"
            b1 = json.dumps(aud_no_sha).encode("utf-8")
            p1.write_bytes(b1)
            with self.assertRaisesRegex(ValueError, "audit checkpoint_sha256 mismatch"):
                gate.validate_ppo_admission_binding(
                    manifest_path=man_p,
                    audit_manifest_path=p1,
                    expected_audit_sha256=hashlib.sha256(b1).hexdigest(),
                    expected_audit_fingerprint=afp,
                    expected_checkpoint_sha256="a" * 64,
                )

            # Case 2: audit_manifest omits policy_version while expected_policy_version is supplied
            aud_no_pv = {k: v for k, v in aud.items() if k != "policy_version"}
            p2 = td_p / "aud_no_pv.json"
            b2 = json.dumps(aud_no_pv).encode("utf-8")
            p2.write_bytes(b2)
            with self.assertRaisesRegex(ValueError, "audit policy_version mismatch"):
                gate.validate_ppo_admission_binding(
                    manifest_path=man_p,
                    audit_manifest_path=p2,
                    expected_audit_sha256=hashlib.sha256(b2).hexdigest(),
                    expected_audit_fingerprint=afp,
                    expected_policy_version="wrong_pv",
                )

            # Case 3: rollout manifest omits model_sha256 while expected_checkpoint_sha256 is supplied
            man_no_sha = {k: v for k, v in man.items() if k != "model_sha256"}
            m3 = td_p / "man_no_sha.json"
            mb3 = json.dumps(man_no_sha).encode("utf-8")
            m3.write_bytes(mb3)
            a3 = td_p / "aud_for_m3.json"
            ab3 = json.dumps(dict(aud, manifest_sha256=hashlib.sha256(mb3).hexdigest())).encode("utf-8")
            a3.write_bytes(ab3)
            with self.assertRaisesRegex(ValueError, "manifest model_sha256 mismatch"):
                gate.validate_ppo_admission_binding(
                    manifest_path=m3,
                    audit_manifest_path=a3,
                    expected_audit_sha256=hashlib.sha256(ab3).hexdigest(),
                    expected_audit_fingerprint=afp,
                    expected_checkpoint_sha256="c" * 64,
                )

            # Case 4: self_certified=True or non-bool must be rejected
            for bad_sc in (True, "no", 1, None):
                p4 = td_p / f"aud_self_{type(bad_sc).__name__}.json"
                b4 = json.dumps(dict(aud, self_certified=bad_sc)).encode("utf-8")
                p4.write_bytes(b4)
                with self.assertRaisesRegex(ValueError, "self-certified audit manifest rejected"):
                    gate.validate_ppo_admission_binding(
                        manifest_path=man_p,
                        audit_manifest_path=p4,
                        expected_audit_sha256=hashlib.sha256(b4).hexdigest(),
                        expected_audit_fingerprint=afp,
                    )

            # Case 5: require_identity_fields=True rejects None checkpoint_sha256 or missing explicit self_certified=False
            with self.assertRaisesRegex(ValueError, "expected_checkpoint_sha256 required"):
                gate.validate_ppo_admission_binding(
                    manifest_path=man_p,
                    audit_manifest_path=aud_p,
                    expected_audit_sha256=aud_sha,
                    expected_audit_fingerprint=afp,
                    expected_policy_version="hierarchical_v1:eps=0.0000:abcd",
                    expected_checkpoint_sha256=None,
                    require_identity_fields=True,
                )
            with self.assertRaisesRegex(ValueError, "explicit self_certified=False required"):
                gate.validate_ppo_admission_binding(
                    manifest_path=man_p,
                    audit_manifest_path=aud_p,
                    expected_audit_sha256=aud_sha,
                    expected_audit_fingerprint=afp,
                    expected_policy_version="hierarchical_v1:eps=0.0000:abcd",
                    expected_checkpoint_sha256="c" * 64,
                    require_identity_fields=True,
                )
