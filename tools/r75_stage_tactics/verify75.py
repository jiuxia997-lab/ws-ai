"""Validate observed reversals and actual return paths against R74."""
from observer import *
from ablate75 import features
from copy import deepcopy


def verify(x):
    check(x)
    a=x.parent/'r74'
    summary=[]
    for q in read(a/'outcomes.json'):
        seed=q['seed']
        if seed!=6440390:continue
        uid=q['uid']
        log=read(x/'validated'/f'{seed}-{uid}.json')
        assert not any(log['errors'])
        if q['original']:
            j=next(j for j in read(a/'plan.json')['jobs'] if j['seed']==seed)
            data=checked(x.parent/f'r64/raw/R64A{seed}.json.gz',j['sha'])
        else:
            j=next(j for j in map(json.loads,(a/'historical.jsonl').read_bytes().splitlines())
                   if j['seed']==seed and j['uid']==uid)
            data=checked(a/f'historical/{seed}-{uid}.json.gz',j['raw_sha'])
        r=json.loads(gzip.decompress(data))
        assert log['final']==r['final']
        events=log['events']
        front={c['uid'] for c in events[0]['stage'] if c['slot'] in ('left','mid','right')}
        assert not any(features(events[0],c['uid'])['targets'] for c in events[0]['stage'] if c['uid'] not in front)
        for c in events[0]['stage']:
            before=features(events[0],c['uid'])
            altered=deepcopy(events[0])
            altered.pop('blocks')
            assert features(altered,c['uid'])==before
        turn=r['rows'][j['seq']]['turn']
        seg=[w for w in r['rows'][j['seq']:] if w['turn']==turn]
        movements=[m for w in seg for m in w['moves']]
        reversals=[]
        denied=[]
        for event in events[1:]:
            w=r['rows'][event['seq']]
            u=event['unit']['uid']
            if event['kind']=='mode':
                assert w['answer']==event['mode'] and w['source']=='model'
            if event['kind']=='battle':
                for card in [event['unit'],event['defender']]:
                    assert card['power']==sum(card[k] for k in ['base','static','timed','counter'])
                if event['reversed']:
                    assert event['unit']['power']<=event['defender']['power']
                    reversals.append(u)
            if event['kind']=='answer':
                assert event['stock']>=3 and w['source']=='aux_teacher' and w['t']=='encore'
                assert w['answer'] is event['accepted'] is False and w['receipt']
                denied.append(u)
                assert [u,event['unit']['slot'],'wr'] in movements or any(m[0]==u and m[2]=='wr' for m in movements)
        assert reversals==denied
        stage={c['uid'] for c in events[0]['stage']}
        paid_back=uid in q['survivor_uids']
        if paid_back:
            tx,=[t for t in r['programs'] if t['kind']=='Trigger' and
                 any(m[0]==uid and m[1]=='wr' and m[2] in ('leftback','rightback') for m in t['moves'])]
            assert tx['returned'] and any(w['t']=='slot_place' and w['source']=='aux_teacher' and w['receipt'] for w in seg)
        assert set(q['survivor_uids'])==stage-set(denied)-(set() if paid_back else {uid})
        assert q['encore_cost']==0
        summary.append(dict(paid=uid,trigger_return=paid_back,reversed=denied,remaining=q['survivor_uids']))
    assert len(summary)==4
    print(summary)


if __name__=='__main__':
    verify(Path(sys.argv[1]))
