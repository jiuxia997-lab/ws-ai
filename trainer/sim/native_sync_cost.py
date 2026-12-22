"""Independent R123 payment receipts. No effect semantics or training admission."""
from native_transactions import require


def audit_discard_payments(tx, rel, trace):
    def one(items, why):
        rows = list(items)
        require(len(rows) == 1, why)
        return rows[0]

    def event(i, stage):
        return one((x for x in tx if x['id'] == i and x['event'] == stage), stage)

    verified = []
    seen = set()
    for r in rel:
        if r['kind'] != 'payment' or not any(n['type'] == 'Discard' for n in r['nodes']):
            continue
        pid, cid = r['call'], r['payment']
        root, pay = event(pid, 'begin'), event(cid, 'begin')
        end, done = event(pid, 'return'), event(cid, 'return')
        require(root['kind'] == 'effect' and pay['kind'] == 'pay' and pay['parent'] == pid
                and root['seq'] < pay['seq'] < done['seq'] < end['seq']
                and done['done'] is True and end['unchanged'] is True, 'parent closure')
        require(all(x[k] == root[k] for x in (r, pay, end, done)
                    for k in ('source', 'template', 'uid')), 'payment source')
        require(pay['at'] == r['line'] and 0 <= pay['at'] < len(root['lines'])
                and root['lines'][pay['at']].split()[0] == 'PayCost', 'payment pc')
        for a, b in ((root, end), (pay, done)):
            require(all(a[k] == b[k] for k in ('kind', 'parent', 'at')), 'return identity')
        decision = one((x for x in trace if x['event'] == 'decision' and x['t'] == 'yesno'
                        and x['sync']['effect']['parent'] == pid
                        and x['sync']['effect']['route'] == 'payment'), 'offer')
        ctx = decision['sync']['effect']
        require(ctx['pc'] == r['line'] and ctx['source'] == root['template']
                and ctx['uid'] == root['uid'] and ctx['lines'] == root['lines'], 'offer context')
        receipt = one((x for x in trace if x['event'] == 'sync_return'
                       and x['decision'] == decision['decision']), 'sync_return')
        executed = one((x for x in trace if x['event'] == 'execution'
                        and x['decision'] == decision['decision']), 'execution')
        require(receipt['parent'] == pid and receipt['paid'] is True
                and receipt['index'] == executed['index'] == 1
                and trace.index(decision) < trace.index(executed) < trace.index(receipt)
                and decision['p'] == root['seat'] and decision['turn'] == root['turn']
                and decision['session'] == root['session'] and decision['episode'] == root['episode']
                and all(x[k] == root[k] for x in (receipt, executed)
                        for k in ('session', 'episode', 'seat')), 'sync identity')
        nodes = r['nodes']
        require(len({n['ref'] for n in nodes}) == len(nodes)
                and all(n['ref'] > 0 and not n['or'] and n['and'] == nxt
                        for n, nxt in zip(nodes, [x['ref'] for x in nodes[1:]] + [0]))
                and nodes[0]['type'] == pay['cost'] and nodes[0]['amount'] == pay['amount'],
                'cost chain')
        # Only certify the observed stock/discard contract. Never infer other costs.
        require([n['type'] for n in nodes] in (['Stock', 'Discard'], ['Discard']), 'other costs')
        n = nodes[-1]
        pick = one((x for x in rel if x['kind'] == 'discard' and x['call'] == cid), 'discard')
        choice = one((x for x in tx if x['event'] == 'choice' and x['id'] == cid), 'choice')
        selected = pick['selected']
        require(choice['kind'] == 'discard' and choice['window'] == pick['node'] == n['ref']
                and pick['seq'] > r['seq'] and choice['optional'] is False
                and choice['options'] == pick['options'] and selected == choice['selected']
                and set(selected) <= set(pick['options']) <= set(pay['state']['hand'])
                and len(set(selected)) == len(selected) == len(set(pick['uids'])) == len(pick['uids'])
                == choice['amount'] == n['amount'] > 0 and done['paid'] == selected, 'selection')
        stock = pay['state']['stock']
        count = nodes[0]['amount'] if len(nodes) == 2 else 0
        require(0 <= count <= len(stock), 'stock amount')
        remaining = stock[:len(stock)-count]
        related = [r, root, end, pay, done, choice, pick]
        if count:
            debit = one((x for x in rel if x['kind'] == 'stock' and x['call'] == cid), 'debit')
            ret = one((x for x in rel if x['kind'] == 'stock_return' and x['payment'] == cid), 'stock return')
            require(debit['node'] == ret['node'] == nodes[0]['ref'] and debit['amount'] == count
                    and debit['stock'] == stock and ret['stock'] == remaining
                    and r['seq'] < debit['seq'] < ret['seq'] < pick['seq'], 'stock linkage')
            related.extend([debit, ret])
        moves = [x for x in tx if x['event'] == 'begin' and x['parent'] == cid]
        tokens = stock[len(remaining):][::-1] + selected
        require([x['source'] for x in moves] == tokens and done['state']['stock'] == remaining
                and done['state']['waiting'] == pay['state']['waiting'] + tokens
                and done['state']['hand'] == [x for x in pay['state']['hand'] if x not in selected],
                'payment delta')
        last = pay['seq']
        for i, m in enumerate(moves):
            back = event(m['id'], 'return')
            if i == count:
                require(last < choice['seq'] < m['seq'], 'discard order')
            require(last < m['seq'] < back['seq'] < done['seq'] and m['kind'] == 'move'
                    and m['from'] == ('stock' if i < count else 'hand') and m['to'] == 'waiting'
                    and (i < count or m['uid'] == pick['uids'][i-count])
                    and all(m[k] == back[k] for k in ('source', 'uid', 'template', 'parent', 'kind'))
                    and back['located'] is True and back['final_zone'] == 'waiting'
                    and m['source'] in back['state']['waiting'], 'move')
            last = back['seq']
            related.extend([m, back])
        require(all(x[k] == root[k] for x in related
                    for k in ('session', 'episode', 'seat', 'turn', 'phase')), 'context')
        require(pid not in seen, 'duplicate payment')
        seen.add(pid)
        verified.append(cid)
    require(sorted(verified) == sorted(x['call'] for x in rel if x['kind'] == 'discard')
            == sorted(x['id'] for x in tx if x['event'] == 'choice' and x['kind'] == 'discard'),
            'orphan discard')
    return verified
