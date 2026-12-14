"""Read-only exposure inventory. No admission decisions."""
import collections, json, sys
from pathlib import Path


def inventory(root):
    rows = []
    for rd, games in [(19, range(4)), (20, (2,3)), (21, (3,)), (22, (1,2))]:
        for game in games:
            run = f'r{rd}run{game}'
            path = root/run
            trace = list(map(json.loads, (path/'native_policy.jsonl').read_bytes().splitlines()))
            log = (path/'ws_train.log').read_text(encoding="utf8").splitlines()
            def stream(tag):
                return [json.loads(l.split(tag,1)[1]) for l in log if tag in l]
            tx, rel = stream(' TX '), stream(' REL ')
            calls = {x['id']:x for x in tx if x['event']=='begin'}
            def add(offset, kind, reason, group, gate, evidence=None, call=None):
                obj = calls.get(call,{})
                parent = calls.get(obj.get('parent'),{})
                source = parent if obj.get('kind') != 'effect' else obj
                rows.append(dict(run=run, offset=offset, kind=kind, reason=reason, mechanism=group,
                    gate=gate, evidence=evidence, call=call, parent=obj.get('parent'),
                    template=obj.get('template'), ability=source.get('ability'), program=source.get('hash'),
                    priority='P0' if group in ('illegal','movement','payment') else 'P1',
                    identity='linked' if obj else 'unresolved', complete=None))
            for i,x in enumerate(trace):
                if x['event']!='fallback':
                    continue
                k,r = x['kind'],x['reason']
                links = [e['id'] for e in tx if e['event']=='choice' and e['offset']==i and e['kind']==k]
                links += [e['call'] for e in rel if e['offset']==i and e['kind']==k and e['call']]
                group = {'v6_illegal_attacker_swap':'illegal','bridge_or_reply':'downstream',
                         'policy_rejected':'mapping-review'}.get(r,'teacher')
                add(i,k,r,group,'_preview',f'native_policy.jsonl:{i+1}',links[0] if len(set(links))==1 else None)
            for n,l in enumerate(log,1):
                if 'MIXED_REJECT ' in l:
                    add(None,'marker',l.split('MIXED_REJECT ')[1],'teacher','unresolved',f'ws_train.log:{n}')
            for e in tx:
                if e.get('located') is False:
                    add(e['offset'],'move','located=false','movement','coverage','TX '+str(e['seq']),e['id'])
            for e in rel:
                if e['kind']=='payment':
                    add(e['offset'],'payment',str([(n['type'],n['amount']) for n in e['nodes']]),
                        'payment','relations','REL '+str(e['seq']),e['payment'])
    counts = collections.Counter((x['kind'],x['reason']) for x in rows)
    for x in rows:
        x['repeat_signature'] = counts[x['kind'],x['reason']] > 1
    return rows


if __name__ == '__main__':
    print(json.dumps(inventory(Path(sys.argv[1])),ensure_ascii=False,indent=2))
