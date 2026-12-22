import unittest
from native_sync_cost import audit_discard_payments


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
