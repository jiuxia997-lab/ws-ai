import unittest
import native_shadow as shadow


class ShadowIsolation(unittest.TestCase):
    def test_unobserved_dynamic_state_never_qualifies(self):
        for risk in ("stale_grant","power_change","temporary_restriction","unknown"):
            result = shadow.compare([dict(event="decision",op={},dynamic=risk)], "", 1)
            self.assertEqual(result["status"],"insufficient_evidence")
            self.assertFalse(result["training_eligible"])

    def test_teacher_authority_and_hidden_information(self):
        for frame, risk in [
            (dict(event="fallback",kind="target",reason="unauthorized"),"unknown delegation"),
            (dict(event="decision",op={"hand":["hidden"]}),"hidden field"),
            (dict(event="decision",me={"deck_order":[7]}),"hidden field")]:
            result = shadow.compare([frame],"",1)
            self.assertEqual((result["status"],result["risk"]),("rejected",risk))
            self.assertFalse(result["training_eligible"])

    def test_illegal_direct_call_precedes_missing_evidence(self):
        result=shadow.compare([dict(event="fallback",kind="main_action",
                                    reason="v6_illegal_attacker_swap")],"",1)
        self.assertEqual(result["unsafe_swap"],[0])
        self.assertEqual(result["status"],"rejected")

    def test_ordinary_reference_and_order(self):
        state=dict(deck=[2,1],scry=[],waiting=[])
        self.assertEqual(shadow.delta(state,1,"deck","scry")["scry"],[1])
        for token in (2,3):
            with self.assertRaisesRegex(ValueError,"shadow: (object|deck order)"):
                shadow.delta(state,token,"deck","scry")
