"""Offline R66 paired outcomes. Never feed future labels into the actor."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

STAGE = {'left','mid','right','leftback','rightback'}
# Primary hand gain: selector, movement opcode, source zone.
SPECS = {'discard': ('ChooseCardsFromTargets','MoveCard Hand','effect'),
         'stage': ('TargetTop','MoveCard Hand','deck'),
         'clock': ('SearchDeck','SearchDeck','deck'),
         'reorder': ('SearchLocationForTargets','MoveCard Hand','wr')}


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f):
    return json.loads(f.read_bytes())


def checked(f, digest):
    assert sha(f)==digest
    return json.loads(gzip.decompress(f.read_bytes()))


def primary(t, kind, pay):
    selector, command, zone = SPECS[kind]
    body = t['body']
    pc, = [i for i,s in enumerate(body) if s.split()[0]==selector]
    dest, = [i for i,s in enumerate(body) if s==command or s.startswith(command+' ')]
    windows = t['cmd_windows']
    assert [w['pc'] for w in windows]==t['path'] and pc in t['path']
    start = 0
    for w in windows:
        assert w['start']==start and start<=w['end']<=len(t['moves'])
        start = w['end']
    assert start==len(t['moves']) and t['moves'][:len(pay)]==pay
    gain = [m for w in windows if w['pc']==dest
            for m in t['moves'][w['start']:w['end']] if m[1:]==[zone,'hand']]
    options = None
    if kind=='stage':
        assert body[pc]=='TargetTop Deck 1' and body[dest-2].startswith('IfTarget ')
        uid = t['before']['deck'][-1] if dest in t['path'] else None
        reason = 'condition_miss'
    else:
        asks = [q for q in t['requests'] if q['pc']==pc and q['t']=='choose']
        assert len(asks)<=1
        uid = None
        reason = 'no_prompt'
        if asks:
            q, = asks
            options = len(q['uids'])
            assert q['opt'] and q['amt']==1 and options>0
            if q['answer']:
                i, = q['answer']
                assert type(i) is int and 0<=i<options
                uid = q['uids'][i]
            else:
                reason = 'declined_target'
        elif kind=='discard':
            assert body[pc].startswith('ChooseCardsFromTargets 0 1 ')
            reason = 'empty_filtered_pool'
    assert gain==([] if uid is None else [[uid,zone,'hand']])
    if uid is not None:
        reason = 'same_discard' if [uid,'hand','wr'] in pay else 'acquired'
    return uid,reason,options


def first_use(rec, i, uid):
    if uid is None:
        return None
    rows = rec['rows']
    acquired = False
    for r in rows[i:]:
        if r['turn']!=rows[i]['turn']:
            break
        for u,src,dst in r['moves']:
            if u!=uid:
                continue
            if acquired and src=='hand':
                return dst
            if dst=='hand':
                acquired = True
    assert acquired
    return 'held'


def collect(root):
    p = root.parent
    for f,h in read(root/'plan.json')['pins'].items():
        assert sha(p/f)==h
    for n,files in [(66,['pairs.json','branches.jsonl','terminal.json','plan.json']),
                    (70,['scores.json','points.json','delta.json'])]:
        refs = {e['path']:e['sha256'] for e in read(p/f'WS-AI-R{n}.manifest.json')['files']}
        for name in files:
            assert sha(p/f'r{n}'/name)==refs[name]
    a = p/'r66'
    old = {z['cond']['seed']:z['arms']['A']['sha'] for z in
           map(json.loads,(p/'r64/pairs.jsonl').read_bytes().splitlines())}
    scores = {(r['seed'],r['seq']):r for r in read(p/'r70/scores.json') if r['group']=='fixed'}
    fatal = {(s,i) for _,s,i,*_ in read(a/'terminal.json')}
    branches = list(map(json.loads,(a/'branches.jsonl').read_bytes().splitlines()))
    assert [z['pick'] for z in branches]==read(a/'plan.json')['picks']
    data = []
    for q,b in zip(read(a/'pairs.json'),branches,strict=True):
        s,i,k = q['seed'],q['seq'],q['kind']
        assert b['ok'] and all(b['pick'][key]==q[key] for key in ('seed','seq','kind'))
        score = scores[s,i]
        assert score['lethal']==((s,i) in fatal)==(not q['Y']['returned'])
        if score['lethal']:
            continue
        y = checked(p/f'r64/raw/R64A{s}.json.gz',old[s])
        n = checked(a/f'raw/{s}-{i}.json.gz',b['sha'])
        assert y['job']==n['job']
        yes,no = y['rows'][i],n['rows'][i]
        assert all(yes[z]==no[z] for z in ('before','before_rng','after_rng','yesno_request','effect_input','menu','mask'))
        assert yes['answer'] is True and no['answer'] is False
        for rec,arm in [(y,'Y'),(n,'N')]:
            w = rec['rows'][i]
            t = rec['programs'][w['parent']-1]
            assert rec['terminated'] and not rec['truncated'] and w['receipt']
            assert t['id']==b['pick']['parent'] and t['returned'] and t['paid']==[w['answer']]
            assert t['body']==q[arm]['body'] and q[arm]['win']==int(rec['winner']==w['seat'])
            assert q[arm]['parent_delta']=={z:len(t['after'][z])-len(t['before'][z]) for z in ('hand','stock','clock')}
            if arm=='N':
                assert not t['moves']
        t = y['programs'][yes['parent']-1]
        pay = q['Y']['pay']
        uid,reason,options = primary(t,k,pay)
        short = None
        if all('short' in q[m] for m in 'YN'):
            short = {z:v-q['N']['short'][z] for z,v in q['Y']['short'].items()}
        first = first_use(y,i,uid)
        data.append(dict(seed=s,seq=i,kind=k,tx=t['id'],pay=pay,uid=uid,options=options,
            reason=reason,children=t['children'],first_exit=first,
            deployed=None if short is None else int(first in STAGE),
            stock_before=len(t['before']['stock']),hand_before=len(t['before']['hand']),
            stage_before=sum(len(t['before'][z]) for z in STAGE),
            parent=q['Y']['parent_delta'],short=short,win=q['Y']['win']-q['N']['win'],
            base=score['base'],risk=score['risk']))
    assert len(data)==len({(q['seed'],q['seq']) for q in data})==93
    with (root/'labels.json').open('x') as f:
        json.dump(data,f,indent=1)


if __name__=='__main__':
    collect(Path(sys.argv[1]))
