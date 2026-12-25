import unittest
from native_sync_cost import (
    audit_discard_payments,
    audit_empty_targets,
    audit_opponent_single_targets,
    audit_teacher_multi_targets,
    audit_use_act_closures,
)


def fixture(amount):
    context = dict(session="s", episode=1, seat=1, turn=2, phase="Encore")
    source = dict(source=7, uid=37, template="source")
    lines = [f"PayCost {amount} Discard 1 Any"]
    root = dict(context, **source, id=6, kind="effect", seq=1, event="begin",
                parent=0, at=-1, lines=lines)
    pay = dict(context, **source, id=7, kind="pay", seq=2, event="begin", parent=6,
               at=0, amount=amount, cost="Stock", state=dict(hand=[4], stock=[9], waiting=[]))
    nodes = [{"ref": 67, "type": "Stock", "amount": amount, "and": 66, "or": []},
             {"ref": 66, "type": "Discard", "amount": 1, "and": 0, "or": []}]
    rel = [dict(context, **source, kind="payment", seq=1, call=6, payment=7, nodes=nodes, line=0)]
    tx = [root, pay]
    waiting = []
    if amount:
        rel.extend([dict(context, kind="stock", call=7, seq=2, node=67, amount=1, stock=[9]),
                    dict(context, kind="stock_return", payment=7, seq=3, node=67, stock=[])])
        m = dict(context, id=8, parent=7, kind="move", event="begin", source=9, uid=10,
                 template="stock", seq=3, to="waiting", **{"from": "stock"})
        waiting.append(9)
        tx.extend([m, dict(m, event="return", seq=4, located=True, final_zone="waiting",
                           state=dict(waiting=[9]))])
    rel.append(dict(context, kind="discard", seq=4, call=7, node=66, options=[4], selected=[4], uids=[22]))
    choice = dict(context, id=7, event="choice", kind="discard", seq=5, amount=1, window=66,
                  optional=False, options=[4], selected=[4])
    m = dict(context, id=9, parent=7, kind="move", event="begin", source=4, uid=22,
             template="card", seq=6, to="waiting", **{"from": "hand"})
    state = dict(hand=[], stock=[] if amount else [9], waiting=waiting+[4])
    tx.extend([choice, m, dict(m, event="return", seq=7, located=True, final_zone="waiting",
                               final_uid=52, state=state),
               dict(pay, event="return", seq=8, done=True, paid=[4], state=state),
               dict(root, event="return", seq=9, unchanged=True)])
    effect = dict(parent=6, source="source", uid=37, lines=lines, pc=0, route="payment")
    key = dict(context, decision=18)
    trace = [dict(key, event="decision", t="yesno", p=1, sync=dict(effect=effect)),
             dict(key, event="execution", index=1),
             dict(key, event="sync_return", index=1, parent=6, paid=True)]
    return tx, rel, trace


class PaymentTests(unittest.TestCase):
    def test_zero_and_positive(self):
        for amount in (0, 1):
            self.assertEqual(audit_discard_payments(*fixture(amount)), [7])

    def test_fail_closed(self):
        for mutate in (lambda t,r,f: t[1].update(parent=8),
                       lambda t,r,f: r[-1].update(uids=[23]),
                       lambda t,r,f: r[-1].update(selected=[5]),
                       lambda t,r,f: r[-1].update(node=67),
                       lambda t,r,f: r[-2].update(stock=[9]),
                       lambda t,r,f: t[-3].update(located=False),
                       lambda t,r,f: t.pop(-4),
                       lambda t,r,f: t[-2].update(done=False),
                       lambda t,r,f: t[-2].update(paid=[]),
                       lambda t,r,f: t.pop(),
                       lambda t,r,f: f.pop(),
                       lambda t,r,f: f[-1].update(parent=7),
                       lambda t,r,f: r[-1].update(episode=2)):
            data = fixture(1)
            mutate(*data)
            with self.subTest(line=mutate.__code__.co_firstlineno), self.assertRaises(ValueError):
                audit_discard_payments(*data)

    def test_multinode_discard_and_send(self):
        def multi_fixture(with_send_rel=True):
            context = dict(session="s", episode=1, seat=2, turn=2, phase="Main")
            source = dict(source=2, uid=35, template="STS/W140-025")
            lines = ["{", "PayCost Discard 1 IsClimax &&& Send 1 WaitingRoom Other", "{", "SearchWaitingRoom IsClimax", "}", "}"]
            root = dict(context, **source, id=1, kind="effect", seq=1, event="begin", parent=0, at=-1, lines=lines)
            pay = dict(context, **source, id=2, kind="pay", seq=2, event="begin", parent=1, at=1, amount=0, cost="Stock",
                       state=dict(hand=[4, 6], stock=[], waiting=[9], stage=[2, 52]))
            nodes = [
                {"ref": 54, "type": "Stock", "amount": 0, "and": 55, "or": []},
                {"ref": 55, "type": "Stock", "amount": 0, "and": 56, "or": []},
                {"ref": 56, "type": "Discard", "amount": 1, "and": 57, "or": []},
                {"ref": 57, "type": "Stock", "amount": 0, "and": 53, "or": []},
                {"ref": 53, "type": "Send", "amount": 1, "and": 0, "or": []},
            ]
            rel = [dict(context, **source, kind="payment", seq=1, call=1, payment=2, nodes=nodes, line=1),
                   dict(context, kind="discard", seq=2, call=2, node=56, options=[6], selected=[6], uids=[30])]
            choice_d = dict(context, id=2, event="choice", kind="discard", seq=3, amount=1, window=56,
                            optional=False, options=[6], selected=[6])
            m1 = dict(context, id=3, parent=2, kind="move", event="begin", source=6, uid=30,
                      template="STS/W140-032", seq=4, to="waiting", **{"from": "hand"})
            m1_ret = dict(m1, event="return", seq=5, located=True, final_zone="waiting",
                          state=dict(hand=[4], stock=[], waiting=[9, 6], stage=[2, 52]))
            tx = [root, pay, choice_d, m1, m1_ret]
            seq_tx = 6
            if with_send_rel:
                rel.append(dict(context, kind="send", seq=3, call=2, node=53, options=[52], selected=[52], uids=[34]))
                tx.append(dict(context, id=2, event="choice", kind="send", seq=seq_tx, amount=1, window=53,
                               optional=False, options=[52], selected=[52]))
                seq_tx += 1
            m2 = dict(context, id=4, parent=2, kind="move", event="begin", source=52, uid=34,
                      template="STS/W140-008", seq=seq_tx, to="waiting", **{"from": "other"})
            final_state = dict(hand=[4], stock=[], waiting=[9, 6, 52], stage=[2])
            m2_ret = dict(m2, event="return", seq=seq_tx + 1, located=True, final_zone="waiting", state=final_state)
            tx.extend([m2, m2_ret,
                       dict(pay, event="return", seq=seq_tx + 2, done=True, paid=[6, 52], state=final_state),
                       dict(root, event="return", seq=seq_tx + 3, unchanged=True, state=final_state)])
            effect = dict(parent=1, source="STS/W140-025", uid=35, lines=lines, pc=1, route="payment")
            key = dict(context, decision=5)
            trace = [dict(key, event="decision", t="yesno", p=2, sync=dict(effect=effect)),
                     dict(key, event="execution", index=1),
                     dict(key, event="sync_return", index=1, parent=1, paid=True)]
            return tx, rel, trace

        self.assertEqual(audit_discard_payments(*multi_fixture(True), require_send_choice=True), [2])
        self.assertEqual(audit_discard_payments(*multi_fixture(False), require_send_choice=False), [2])
        with self.assertRaises(ValueError):
            audit_discard_payments(*multi_fixture(False), require_send_choice=True)
        for mutate in (
            lambda t, r, f: r[0]["nodes"].append({"ref": 99, "type": "UnknownCost", "amount": 1, "and": 0, "or": []}),
            lambda t, r, f: r[-1].update(uids=[999]),
            lambda t, r, f: t[-3].update(located=False),
            lambda t, r, f: t[-2].update(paid=[6]),
            lambda t, r, f: t[-2]["state"].update(stage=[2, 52]),
        ):
            data = multi_fixture(True)
            if mutate == 0:
                pass
            mutate(*data)
            with self.assertRaises(ValueError):
                audit_discard_payments(*data, require_send_choice=True)

    def test_empty_target_contract(self):
        def empty_fixture():
            context = dict(session="s", episode=1, seat=2, turn=6, phase="Main")
            source = dict(source=9, uid=130, template="STS/W140-002")
            lines = ["{", "PayCost Discard 1 Any", "{", "SearchLocationForTargets WaitingRoom 1 1 NameEquals X", "PlaceOnStage False True True False", "GainLevel 1", "}", "}"]
            st = dict(hand=[5], waiting=[10, 36], deck=[15], stock=[50], scry=[], clock=[7], stage=[2, 34, 9])
            root = dict(context, **source, id=35, kind="effect", seq=77, event="begin", parent=0, at=-1, lines=lines, state=st)
            choice = dict(context, **source, id=35, event="choice", kind="target", seq=83, at=3, window=3,
                          options=[], selected=[], amount=0, optional=True)
            end = dict(root, event="return", seq=84, unchanged=True, state=dict(st))
            tx = [root, choice, end]
            rel = [dict(context, **source, kind="empty_target", seq=217, call=35, window=3, command="SearchLocationForTargets", optional=True, level=0, state=st),
                   dict(context, **source, kind="empty_target_return", seq=218, call=35, window=3, command="SearchLocationForTargets", clean=True, level=0, state=st)]
            windows = [
                dict(session="s", episode=1, seat=2, window=3, kind="target", phase="enter", options=[], amount=0, optional=True, source=130),
                dict(session="s", episode=1, seat=2, window=3, kind="target", phase="return", selected=[], indices=[], valid=True),
            ]
            return tx, rel, windows, []

        self.assertEqual(audit_empty_targets(*empty_fixture()), [3])
        tx, rel, windows, trace = empty_fixture()
        sync = [dict(x, id=5, seq=i, source=33, uid=8) for i, x in enumerate(tx)]
        sync[1].update(amount=1, options=[12], selected=[12])
        self.assertEqual(audit_empty_targets(sync + tx, rel, windows, trace), [3])
        for change in (dict(call=5), dict(source=33), dict(seq=219)):
            with self.assertRaises(ValueError):
                audit_empty_targets(sync + tx, [dict(rel[0], **change), rel[1]], windows, trace)
        for mutate in (
            lambda t, r, w, tr: t.insert(2, dict(t[0], id=99, parent=35, kind="move", seq=83.5, event="begin")),
            lambda t, r, w, tr: t[-1]["state"].update(stage=[2, 34, 9, 36]),
            lambda t, r, w, tr: w[-1].update(selected=[36]),
            lambda t, r, w, tr: r[-1].update(level=1),
            lambda t, r, w, tr: t.pop(),
            lambda t, r, w, tr: t[0]["lines"].__setitem__(3, "GainPower 1000"),
        ):
            data = empty_fixture()
            mutate(*data)
            with self.assertRaises(ValueError):
                audit_empty_targets(*data)

    def test_teacher_multi_target_contract(self):
        context = dict(session="s", episode=1, seat=2, turn=4, phase="Main")
        source = dict(source=41, uid=99, template="STS/W140-035")
        lines = ["{", "Peek Deck 2", "Message x", "ChooseCardsFromTargets 0 2 Any", "MoveCard Deck", "Reorder", "PutTheRestIntoTheWaitingRoom", "}"]
        root = dict(context, **source, id=15, kind="effect", seq=29, event="begin", parent=0, at=-1, lines=lines)
        choice = dict(context, **source, id=15, event="choice", kind="target", seq=34, at=3, window=2,
                      options=[40, 39], selected=[40, 39], amount=2, optional=True)
        end = dict(root, event="return", seq=39, unchanged=True)
        rel = [dict(context, **source, kind="teacher_multi_target", seq=137, call=15, window=2, command="ChooseCardsFromTargets", amount=2, optional=True, options=[40, 39], selected=[40, 39]),
               dict(context, **source, kind="teacher_multi_target_return", seq=138, call=15, window=2, clean=True)]
        windows = [
            dict(session="s", episode=1, seat=2, window=2, kind="target", phase="enter", options=[100, 101], amount=2, optional=True, source=99),
            dict(session="s", episode=1, seat=2, window=2, kind="target", phase="return", selected=[100, 101], indices=[0, 1], valid=True),
        ]
        self.assertEqual(audit_teacher_multi_targets([root, choice, end], rel, windows), [2])
        other = [dict(x, id=2, seq=i, uid=42) for i, x in enumerate([root, choice, end])]
        other[1].update(amount=1, selected=[40])
        joined = other + [root, choice, end]
        self.assertEqual(audit_teacher_multi_targets(joined, rel, windows), [2])
        for bad in (dict(id=2), dict(uid=42), dict(source=40), dict(seq=40), dict(at=4)):
            with self.assertRaises(ValueError):
                audit_teacher_multi_targets(other + [root, dict(choice, **bad), end], rel, windows)
        with self.assertRaises(ValueError):
            audit_teacher_multi_targets(joined, rel[::-1], windows)
        with self.assertRaises(ValueError):
            audit_teacher_multi_targets(joined, [], windows)
        bad_win = [windows[0], dict(windows[1], valid=False)]
        with self.assertRaises(ValueError):
            audit_teacher_multi_targets([root, choice, end], rel, bad_win)

    def test_mandatory_effect_body_discard(self):
        tx, rel, _ = fixture(0)
        tx[0]["lines"] = ["Discard 1 Any"]
        rel[0]["nodes"] = [{"ref": 66, "type": "Discard", "amount": 1, "and": 0, "or": []}]
        tx[1].update(cost="Discard", amount=1)
        self.assertEqual(audit_discard_payments(tx, rel, []), [7])
        tx[0]["lines"] = ["GainPower 1000"]
        with self.assertRaises(ValueError):
            audit_discard_payments(tx, rel, [])

    def test_use_act_dispatch_payment_closure_and_tamper_rejection(self):
        tx, rel, _ = fixture(0)
        # Convert root TX (id=6) into a UseAct dispatch parent with payment (id=7) and child Act effect (id=19)
        base_ctx = {k: tx[0][k] for k in ("session", "episode", "seat", "turn", "phase", "source", "template", "uid")}
        root_b = dict(base_ctx, id=6, parent=0, at=-1, kind="dispatch", action="UseAct", ability=68,
                      options=["UseAct:68", "MoveCard:0"], slot=0, slot_ok=True, matches=[0],
                      event="begin", seq=10, offset=10)
        pay_b = dict(tx[1], parent=6, at=-1, seq=11)
        choice = dict(tx[2], seq=12)
        mv_b = dict(tx[3], seq=13)
        mv_r = dict(tx[4], seq=14)
        pay_r = dict(tx[5], parent=6, at=-1, seq=15)
        act_b = dict(base_ctx, id=19, parent=6, at=-1, kind="effect", category="Act", ability=68, ordinal=1, event="begin", seq=16, offset=10)
        act_r = dict(base_ctx, id=19, parent=6, at=-1, kind="effect", category="Act", ability=68, ordinal=1, event="return", seq=17, offset=10, unchanged=True)
        root_r = dict(base_ctx, id=6, parent=0, at=-1, kind="dispatch", event="return", seq=18, offset=10, placed=False)
        valid_tx = [root_b, pay_b, choice, mv_b, mv_r, pay_r, act_b, act_r, root_r]
        valid_rel = [dict(rel[0], call=6, line=-1), rel[1]]

        self.assertEqual(audit_discard_payments(valid_tx, valid_rel, []), [7])
        self.assertEqual(audit_use_act_closures(valid_tx, valid_rel, []), [6])

        # 1. Missing child Act effect must fail closed
        with self.assertRaises(ValueError):
            audit_discard_payments([root_b, pay_b, choice, mv_b, mv_r, pay_r, root_r], valid_rel, [])

        # 2. Wrong ability on child Act effect must fail closed
        with self.assertRaises(ValueError):
            audit_discard_payments([root_b, pay_b, choice, mv_b, mv_r, pay_r, dict(act_b, ability=99), act_r, root_r], valid_rel, [])

        # 3. Non-UseAct dispatch action must fail closed
        with self.assertRaises(ValueError):
            audit_discard_payments([dict(root_b, action="PlayChar"), pay_b, choice, mv_b, mv_r, pay_r, act_b, act_r, root_r], valid_rel, [])

        # 4. Child Act effect unchanged=False must fail closed
        with self.assertRaises(ValueError):
            audit_discard_payments([root_b, pay_b, choice, mv_b, mv_r, pay_r, act_b, dict(act_r, unchanged=False), root_r], valid_rel, [])

        # 5. R134 P0-2 Codex adversarial counterexamples:
        # 5a. slot_ok=False + empty matches
        with self.assertRaises(ValueError):
            audit_discard_payments([dict(root_b, slot_ok=False, matches=[]), pay_b, choice, mv_b, mv_r, pay_r, act_b, act_r, root_r], valid_rel, [])
        # 5b. Both dispatch and effect missing ability
        r_no_ab = {k: v for k, v in root_b.items() if k != "ability"}
        a_no_ab = {k: v for k, v in act_b.items() if k != "ability"}
        with self.assertRaises(ValueError):
            audit_discard_payments([r_no_ab, pay_b, choice, mv_b, mv_r, pay_r, a_no_ab, act_r, root_r], valid_rel, [])
        # 5c. Both dispatch and effect forged to ability=99999 (does not match options)
        with self.assertRaises(ValueError):
            audit_discard_payments([dict(root_b, ability=99999), pay_b, choice, mv_b, mv_r, pay_r, dict(act_b, ability=99999), act_r, root_r], valid_rel, [])
        # 5d. Bool-int confusion on ability
        with self.assertRaises(ValueError):
            audit_discard_payments([dict(root_b, ability=True, options=["UseAct:True"]), pay_b, choice, mv_b, mv_r, pay_r, dict(act_b, ability=True), act_r, root_r], valid_rel, [])
        # 5e. Effect turn mutated to 999 (context mismatch)
        with self.assertRaises(ValueError):
            audit_discard_payments([root_b, pay_b, choice, mv_b, mv_r, pay_r, dict(act_b, turn=999), dict(act_r, turn=999), root_r], valid_rel, [])
        # 5f. R134-Fix P1-2: Appending illegal index 99999 to matches must fail closed
        with self.assertRaises(ValueError):
            audit_discard_payments([dict(root_b, matches=[0, 99999]), pay_b, choice, mv_b, mv_r, pay_r, act_b, act_r, root_r], valid_rel, [])
        # 5g. R134-Fix P1-2: Deleting ordinal from act_eff must fail closed
        a_no_ord = {k: v for k, v in act_b.items() if k != "ordinal"}
        with self.assertRaises(ValueError):
            audit_discard_payments([root_b, pay_b, choice, mv_b, mv_r, pay_r, a_no_ord, act_r, root_r], valid_rel, [])

    def test_rest_self_use_act_closure_unified_audit(self):
        # Pure 1 RestSelf ACT (no Discard/Send) must STILL be audited by audit_use_act_closures
        base_ctx = dict(session="s", episode=1, seat=1, turn=3, phase="Main", source=50, template="STS/W140-008", uid=32)
        root_b = dict(base_ctx, id=16, parent=0, at=-1, kind="dispatch", action="UseAct", ability=65,
                      options=["UseAct:65", "MoveCard:0"], slot=0, slot_ok=True, matches=[0], event="begin", seq=32)
        pay_b = dict(base_ctx, id=17, parent=16, at=-1, kind="pay", cost="Stock", amount=1, event="begin", seq=33)
        pay_r = dict(base_ctx, id=17, parent=16, at=-1, kind="pay", cost="Stock", amount=1, event="return", seq=36, done=True, paid=[])
        act_b = dict(base_ctx, id=19, parent=16, at=-1, kind="effect", category="Act", ability=65, ordinal=1, event="begin", seq=37)
        act_r = dict(base_ctx, id=19, parent=16, at=-1, kind="effect", category="Act", ability=65, ordinal=1, event="return", seq=40, unchanged=True)
        root_r = dict(base_ctx, id=16, parent=0, at=-1, kind="dispatch", event="return", seq=41, placed=False)
        tx = [root_b, pay_b, pay_r, act_b, act_r, root_r]
        self.assertEqual(audit_use_act_closures(tx, [], []), [16])

        # Deleting child Act effect begin/return on a pure 1 RestSelf ACT must fail closed
        with self.assertRaises(ValueError):
            audit_use_act_closures([root_b, pay_b, pay_r, root_r], [], [])
        # Mutating turn on child Act effect must fail closed
        with self.assertRaises(ValueError):
            audit_use_act_closures([root_b, pay_b, pay_r, dict(act_b, turn=999), dict(act_r, turn=999), root_r], [], [])

    def test_r154_batched_multistock_payment_contract(self):
        # CH-0.7 batches 2nd+ stock card moves when Stock amount >= 2; audit must accept valid batched delta
        # and reject missing move for amount == 1 or inconsistent stock/waiting delta.
        context = dict(session="s", episode=1, seat=1, turn=3, phase="Main")
        source = dict(source=7, uid=37, template="source")
        lines = ["PayCost 2 Discard 1 Any"]
        root = dict(context, **source, id=6, kind="effect", seq=1, event="begin",
                    parent=0, at=-1, lines=lines)
        pay = dict(context, **source, id=7, kind="pay", seq=2, event="begin", parent=6,
                   at=0, amount=2, cost="Stock", state=dict(hand=[4], stock=[8, 9], waiting=[]))
        nodes = [{"ref": 67, "type": "Stock", "amount": 2, "and": 66, "or": []},
                 {"ref": 66, "type": "Discard", "amount": 1, "and": 0, "or": []}]
        rel = [
            dict(context, **source, kind="payment", seq=1, call=6, payment=7, nodes=nodes, line=0),
            dict(context, kind="stock", call=7, seq=2, node=67, amount=2, stock=[8, 9]),
            dict(context, kind="stock_return", payment=7, seq=3, node=67, stock=[]),
            dict(context, kind="discard", seq=4, call=7, node=66, options=[4], selected=[4], uids=[22]),
        ]
        # Only 1st stock card (9) has explicit move; 2nd stock card (8) is batched in done["state"]
        m_stk = dict(context, id=8, parent=7, kind="move", event="begin", source=9, uid=10,
                     template="stock", seq=3, to="waiting", **{"from": "stock"})
        m_stk_r = dict(m_stk, event="return", seq=4, located=True, final_zone="waiting",
                       state=dict(waiting=[9]))
        choice = dict(context, id=7, event="choice", kind="discard", seq=5, amount=1, window=66,
                      optional=False, options=[4], selected=[4])
        m_dis = dict(context, id=9, parent=7, kind="move", event="begin", source=4, uid=22,
                     template="card", seq=6, to="waiting", **{"from": "hand"})
        final_state = dict(hand=[], stock=[], waiting=[9, 8, 4])
        m_dis_r = dict(m_dis, event="return", seq=7, located=True, final_zone="waiting",
                       final_uid=52, state=final_state)
        tx = [root, pay, m_stk, m_stk_r, choice, m_dis, m_dis_r,
              dict(pay, event="return", seq=8, done=True, paid=[4], state=final_state),
              dict(root, event="return", seq=9, unchanged=True)]
        effect = dict(parent=6, source="source", uid=37, lines=lines, pc=0, route="payment")
        key = dict(context, decision=18)
        trace = [dict(key, event="decision", t="yesno", p=1, sync=dict(effect=effect)),
                 dict(key, event="execution", index=1),
                 dict(key, event="sync_return", index=1, parent=6, paid=True)]

        self.assertEqual(audit_discard_payments(tx, rel, trace), [7])

        # Negative 1: batched token 8 still in done["state"]["stock"] must fail closed
        bad_tx = [dict(x) for x in tx]
        bad_tx[-2] = dict(bad_tx[-2], state=dict(hand=[], stock=[8], waiting=[9, 4]))
        with self.assertRaises(ValueError):
            audit_discard_payments(bad_tx, rel, trace)

        # Negative 2: amount == 1 missing its single stock move must still fail closed
        tx1, rel1, tr1 = fixture(1)
        tx1_no_stk_move = [x for x in tx1 if x.get("id") != 8]
        with self.assertRaises(ValueError):
            audit_discard_payments(tx1_no_stk_move, rel1, tr1)

    def test_r154_teacher_choice_cursor_advance_and_empty_multi_target(self):
        # Case A: _teacher_choice allows cursor advance between ent["offset"] and ret["cursor"]
        # (e.g., add_hand inside teacher window) when link["offset"] == choice["offset"].
        context = dict(session="s", episode=1, seat=2, turn=4, phase="Main")
        source = dict(source=41, uid=99, template="STS/W140-035")
        lines = ["{", "Peek Deck 2", "ChooseCardsFromTargets 0 2 Any", "}"]
        st = dict(hand=[5], waiting=[10], deck=[15], stock=[50], scry=[], clock=[7], stage=[41])
        root = dict(context, **source, id=15, kind="effect", seq=29, event="begin", parent=0, at=-1, lines=lines, state=st)
        choice = dict(context, **source, id=15, event="choice", kind="target", seq=34, at=2, window=2,
                      options=[40, 39], selected=[40, 39], amount=2, optional=True, offset=12)
        end = dict(root, event="return", seq=39, unchanged=True, state=dict(st))
        rel = [dict(context, **source, kind="teacher_multi_target", seq=137, call=15, window=2,
                    command="ChooseCardsFromTargets", amount=2, optional=True, options=[40, 39], selected=[40, 39], offset=12),
               dict(context, **source, kind="teacher_multi_target_return", seq=138, call=15, window=2, clean=True)]
        windows = [
            dict(session="s", episode=1, seat=2, window=2, kind="target", phase="enter",
                 options=[100, 101], amount=2, optional=True, source=99, offset=10),
            dict(session="s", episode=1, seat=2, window=2, kind="target", phase="return",
                 selected=[100, 101], indices=[0, 1], valid=True, cursor=13),
        ]
        self.assertEqual(audit_teacher_multi_targets([root, choice, end], rel, windows), [2])

        # Negative: choice offset > ret["cursor"] must fail closed
        with self.assertRaises(ValueError):
            audit_teacher_multi_targets([root, dict(choice, offset=14), end],
                                        [dict(rel[0], offset=14), rel[1]], windows)
        # Negative: link offset != choice offset must fail closed
        with self.assertRaises(ValueError):
            audit_teacher_multi_targets([root, choice, end],
                                        [dict(rel[0], offset=11), rel[1]], windows)
        # Negative: bool offset must fail closed
        with self.assertRaises(ValueError):
            audit_teacher_multi_targets([root, dict(choice, offset=True), end],
                                        [dict(rel[0], offset=True), rel[1]],
                                        [dict(windows[0], offset=True), windows[1]])

        # Case B: ChooseCardsFromTargets 0 2 with options=[] (amount=2, empty pool) is audited by
        # audit_empty_targets and skipped by audit_teacher_multi_targets (no double-audit).
        e_choice = dict(context, **source, id=15, event="choice", kind="target", seq=34, at=2, window=3,
                        options=[], selected=[], amount=2, optional=True, offset=10)
        e_rel = [dict(context, **source, kind="empty_target", seq=137, call=15, window=3,
                      command="ChooseCardsFromTargets", optional=True, level=0, state=st, offset=10),
                 dict(context, **source, kind="empty_target_return", seq=138, call=15, window=3,
                      clean=True, level=0, state=st)]
        e_win = [
            dict(session="s", episode=1, seat=2, window=3, kind="target", phase="enter",
                 options=[], amount=2, optional=True, source=99, offset=10),
            dict(session="s", episode=1, seat=2, window=3, kind="target", phase="return",
                 selected=[], indices=[], valid=True, cursor=10),
        ]
        self.assertEqual(audit_empty_targets([root, e_choice, end], e_rel, e_win, []), [3])
        self.assertEqual(audit_teacher_multi_targets([root, e_choice, end], e_rel, e_win), [])
        # Negative: empty target with non-empty return selected must fail closed
        with self.assertRaises(ValueError):
            audit_empty_targets([root, e_choice, end], e_rel,
                                [e_win[0], dict(e_win[1], selected=[100])], [])

        # Case C: Mandatory multi-target with fewer options than amount (options=[100], amount=2, optional=False)
        s_choice = dict(context, **source, id=15, event="choice", kind="target", seq=34, at=2, window=4,
                        options=[40], selected=[40], amount=2, optional=False, offset=10)
        s_rel = [dict(context, **source, kind="teacher_multi_target", seq=137, call=15, window=4,
                      command="ChooseCardsFromTargets", amount=2, optional=False, options=[40], selected=[40], offset=10),
                 dict(context, **source, kind="teacher_multi_target_return", seq=138, call=15, window=4, clean=True)]
        s_win = [
            dict(session="s", episode=1, seat=2, window=4, kind="target", phase="enter",
                 options=[100], amount=2, optional=False, source=99, offset=10),
            dict(session="s", episode=1, seat=2, window=4, kind="target", phase="return",
                 selected=[100], indices=[0], valid=True, cursor=10),
        ]
        self.assertEqual(audit_teacher_multi_targets([root, s_choice, end], s_rel, s_win), [4])
        # Negative: mandatory short pool selecting 0 cards must fail closed
        with self.assertRaises(ValueError):
            audit_teacher_multi_targets([root, dict(s_choice, selected=[]), end],
                                        [dict(s_rel[0], selected=[]), s_rel[1]],
                                        [s_win[0], dict(s_win[1], selected=[], indices=[])])

    def test_r156_p2_opponent_single_target_and_send_to_bottom_entry(self):
        # P2-01: Opponent-initiated single-target window (id=0, at=-1, amount=1) offline audit
        ctx = dict(session="s", episode=1, seat=1, turn=3, phase="Main")
        tx = [dict(ctx, event="choice", kind="target", id=0, at=-1, source=86, template="BDY/W135-001",
                   uid=70, window=3, options=[87, 88], selected=[87], amount=1, optional=False)]
        wins = [
            dict(session="s", episode=1, seat=1, window=3, kind="target", phase="enter",
                 options=[77, 78], amount=1, optional=False, source=70),
            dict(session="s", episode=1, seat=1, window=3, kind="target", phase="return",
                 selected=[77], indices=[0], valid=True),
        ]
        self.assertEqual(audit_opponent_single_targets(tx, wins), [3])
        # Negative: valid=False must fail closed
        with self.assertRaises(ValueError):
            audit_opponent_single_targets(tx, [wins[0], dict(wins[1], valid=False)])
        # Negative: mandatory selecting empty must fail closed
        with self.assertRaises(ValueError):
            audit_opponent_single_targets([dict(tx[0], selected=[])],
                                          [wins[0], dict(wins[1], selected=[], indices=[])])
        # R161-fix P1-02: id!=0 not in audited_payments must fail closed (even with valid=True or valid=False)
        with self.assertRaises(ValueError):
            audit_opponent_single_targets([dict(tx[0], id=5, at=0)], wins, audited_payments=set())
        with self.assertRaises(ValueError):
            audit_opponent_single_targets([dict(tx[0], id=5, at=0)],
                                          [wins[0], dict(wins[1], valid=False)], audited_payments=set())
        # Paid id in audited_payments is cleanly skipped
        self.assertEqual(audit_opponent_single_targets([dict(tx[0], id=5, at=0)], wins, audited_payments={5}), [])
