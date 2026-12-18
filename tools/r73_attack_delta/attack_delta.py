"""Trace attack receipts from archived paired interventions only."""
import gzip
import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

import arena
import cards
import training_gate as gate

FRONT = ('left','mid','right')
STAGE = FRONT + ('leftback','rightback')


def read(f):
    return json.loads(f.read_bytes())


def checked(f, expected):
    raw = f.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError(f.name)
    return raw


def contrast(yes,no):
    a,b = Counter(yes),Counter(no)
    y,n = a-b,b-a
    return dict(shared=sorted((a&b).elements()),only_y=sorted(y.elements()),only_n=sorted(n.elements()),
                replacements=min(y.total(),n.total()),added=max(0,y.total()-n.total()),
                lost=max(0,n.total()-y.total()),net=a.total()-b.total())


def opportunity(rec,i,t):
    row=rec['rows'][i]
    turn=row['turn']
    own=(rec['job']['first']==row['seat'])==(turn%2==1)
    prior=sum(len(w['modes']) for w in rec['rows'][:i] if w['turn']==turn and w['seat']==row['seat'])
    pos={u:s for u,s,*_ in t['stats']}
    slots={s:t['before'][s] for s in STAGE}
    assert all(len(v)<=1 for v in slots.values())
    front=sum(bool(slots[s]) for s in FRONT)
    ready=sum(bool(slots[s]) and pos[slots[s][0]]=='Stand' for s in FRONT)
    reserve=sum(bool(slots[s]) and pos[slots[s][0]]=='Stand' for s in STAGE[3:])
    # Not a legality mask: cannot_attack and future state changes are not encoded.
    active=own and row['phase'] in ('Main','Climax','Attack')
    capacity=max(0,1-prior) if turn==1 else 3
    usable=min(capacity,ready) if active else 0
    spare=min(max(0,capacity-usable),3-front) if own and row['phase']=='Main' else 0
    return dict(phase=row['phase'],front=front,ready=ready,prior=prior,own=own,
                vector=[ready/3,reserve/2,min(3,prior)/3,usable/3,spare/3,int(active),int(active and not usable)])


def trace(rec,i,owners):
    rows=rec['rows']
    w=rows[i]
    seat=w['seat']
    end=next(k['seq'] for k in rows[i+1:] if k['turn']==w['turn']+1)
    def ours(u):
        return owners[u]==seat
    choices=[]
    modes=[]
    moves=[]
    for r in rows[i:end]:
        choices.extend(a for a in r['attacks'] if ours(a[0]))
        for uid,slot,mode,pos in r['modes']:
            if ours(uid):
                assert slot in FRONT and pos=='Rest' and mode in ('side','direct','frontal')
                modes.append([uid,slot,mode,r['seq']])
        moves.extend(m for m in r['moves'] if ours(m[0]))
    assert choices==[m[:2] for m in modes]
    def delta(z):
        return sum((dst==z)-(src==z) for u,src,dst in moves)
    changes=dict(hand=delta('hand'),stock=delta('stock'),stage=sum(delta(z) for z in STAGE),
                 damage=delta('clock')+7*delta('level'),attacks=len(modes))
    return dict(modes=modes,short=changes,stock_in=sum(dst=='stock' for _,_,dst in moves),
                stock_out=sum(src=='stock' for _,src,_ in moves))


def extract(out,game):
    p=out.parent
    for name,h in read(out/'plan.json')['pins'].items():
        checked(p/name,h)
    def asset(n,f):
        manifest=read(p/f'WS-AI-R{n}.manifest.json')
        entry,=[e for e in manifest['files'] if e['path']==f]
        return json.loads(checked(p/f'r{n}'/f,entry['sha256']))
    labels=asset(71,'labels.json')
    windows=asset(72,'windows.json')
    db=cards.CardDB(game/'Weiss Schwarz_Data/StreamingAssets/Cards')
    decks=arena.load_decks(db,game,['tuizi','xingta'])
    idx={z['cond']['seed']:z['arms']['A']['sha'] for z in map(json.loads,(p/'r64/pairs.jsonl').read_bytes().splitlines())}
    alt={(z['pick']['seed'],z['pick']['seq']):z['sha'] for z in map(json.loads,(p/'r66/branches.jsonl').read_bytes().splitlines()) if z['ok']}
    data=[]
    for q,z in zip(labels,windows,strict=True):
        s,i=q['seed'],q['seq']
        assert (s,i)==(z['seed'],z['seq'])
        if q['short'] is None:
            continue
        y=json.loads(gzip.decompress(checked(p/f'r64/raw/R64A{s}.json.gz',idx[s])))
        n=json.loads(gzip.decompress(checked(p/f'r66/raw/{s}-{i}.json.gz',alt[s,i])))
        j=y['job']
        assert j==n['job'] and gate.digest(decks)==j['decks_sha'] and j['seed']==s
        assert y['initial']==n['initial'] and y['setup']==n['setup']
        gs=gate.ObservedState(db,[decks[d] for d in j['decks']],seed=s)
        owners={u:c.owner+1 for u,c in gs.cards_by_uid.items()}
        assert len(owners)==100
        wy,wn=y['rows'][i],n['rows'][i]
        assert wy['answer'] is True and wn['answer'] is False
        assert all(wy[k]==wn[k] for k in ('before','state','menu','mask','before_rng','after_rng','effect_input'))
        t=y['programs'][q['tx']-1]
        other=n['programs'][q['tx']-1]
        assert t['before']==other['before'] and t['stats']==other['stats']
        assert t['moves'][:len(q['pay'])]==q['pay'] and other['moves']==[]
        pre=opportunity(y,i,t)
        assert pre==opportunity(n,i,other)
        Y,N=trace(y,i,owners),trace(n,i,owners)
        assert {k:v-N['short'][k] for k,v in Y['short'].items()}==q['short']
        dy,dn=([m[0] for m in arm['modes']] for arm in (Y,N))
        diff=contrast(dy,dn)
        assert diff['net']==z['outcomes']['attack']
        front=[u for slot in FRONT for u in t['before'][slot]]
        paid=[u for u,src,dst in q['pay'] if src in STAGE]
        data.append(dict(seed=s,seq=i,kind=q['kind'],pre=pre,Y=Y,N=N,diff=diff,front=front,
                         paid_stage=paid,incoming=q['uid'],converted=z['outcomes']['converted'],
                         net_resources=q['short'],stock_paid=sum(src=='stock' for _,src,_ in q['pay']),
                         win=q['win'],stock_before=q['stock_before']))
    assert len(data)==92
    with (out/'traces.json').open('x') as f:
        json.dump(data,f)


if __name__=='__main__':
    extract(Path(sys.argv[1]),Path(sys.argv[2]))
