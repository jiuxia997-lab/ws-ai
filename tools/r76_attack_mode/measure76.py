"""Paired receipts, combat metrics and public-only fixed-probability probe."""
from plan76 import *
from collections import Counter
from math import exp,isclose
from statistics import mean
import os
import arena,cards,training_gate as gate

STAGE={'left','mid','right','leftback','rightback'}


def outcome(r,j,e,owners):
    i=j['seq']
    row=r['rows'][i]
    end=next(w['seq'] for w in r['rows'][i:] if w['turn']==row['turn']+1)
    seg=r['rows'][i:end]
    who=row['seat']
    stage=set()
    for w in r['rows'][:end]:
        for u,src,dst in w['moves']:
            if src in STAGE:stage.discard(u)
            if dst in STAGE:stage.add(u)
    assert row['answer']==e['mode'] and row['receipt']
    assert e['uid']==j['attacker'] and e['amount']>=0
    assert e['dealt']==(0 if e['canceled'] else e['amount'])
    assert e['dealt']==sum(src=='damage' and dst=='clock' for u,src,dst in e['packet'] if owners[u]!=who)
    assert ('battle' in e)==(e['mode']=='frontal')
    if 'battle' in e:
        assert e['reversed']==(e['battle'][0]<=e['battle'][1])
    totals=dict(damage=e['dealt'],attacker=int(e['uid'] in stage),defender=int(e['defender'] in stage),
                reversed=int(e.get('reversed',False)),win=int(r['winner']==who))
    for seat,prefix in [(who,''),(3-who,'enemy_')]:
        moves=[m for w in seg for m in w['moves'] if owners[m[0]]==seat]
        def net(zone):
            return sum((dst==zone)-(src==zone) for _,src,dst in moves)
        paid=0
        for w in seg:
            if w['seat']==seat and w['t']=='encore' and w['answer']:
                assert w['receipt'] and [m[1:] for m in w['moves'][:3]]==[['stock','wr']]*3
                assert any(src=='wr' and dst in STAGE for _,src,dst in w['moves'])
                paid+=3
        group=dict(stock=net('stock'),hand=net('hand'),stage=sum(map(net,STAGE)),
                   injury=net('clock')+7*net('level'),encore=paid,
                   survivors=sum(owners[u]==seat for u in stage))
        totals.update({prefix+k:v for k,v in group.items()})
    return totals


def probe(e,p):
    # Only pre-mode facts, without any observed outcome fields.
    return p*exp(1)/(1-p+p*exp(1)) if e['power']<=e['def_power'] and e['def_level']==0 else p


def measure(x):
    game=Path(os.environ['WS_GAME_ROOT'])
    db=cards.CardDB(game/'Weiss Schwarz_Data/StreamingAssets/Cards')
    decks=arena.load_decks(db,game,['tuizi','xingta'])
    jobs=read(x/'plan.json')['jobs']
    idx=list(map(json.loads,(x/'index.jsonl').read_bytes().splitlines()))
    assert len(idx)==2*len(jobs)
    out=[]
    for j,c,t in zip(jobs,idx[::2],idx[1::2],strict=True):
        assert not c['toggle'] and t['toggle']
        rec=record(x.parent,j)
        i=j['seq']
        w=rec['rows'][i]
        p=w['prob'] if w['answer']=='side' else 1-w['prob']
        job=rec['job']
        assert gate.digest(decks)==job['decks_sha']
        gs=gate.ObservedState(db,[decks[d] for d in job['decks']],seed=job['seed'])
        owners={uid:card.owner+1 for uid,card in gs.cards_by_uid.items()}
        arms={}
        for data in [c,t]:
            assert data['valid'] and data['job']==j
            path=x/'raw'/(data['tag']+'.json.gz')
            assert sha(path)==data['sha']
            r=json.loads(gzip.decompress(path.read_bytes()))
            assert r['terminated'] and not r['truncated'] and not any(r['errors'])
            assert not r['training_eligible'] and not r['actor_rows']
            assert r['rows'][j['pay']]['picked_uids']==[j['uid']]
            for a,b in zip(r['rows'][:i],rec['rows'][:i],strict=True):
                assert all(a[k]==b[k] for k in ('answer','before','after','moves','modes'))
            assert all(r['rows'][i][k]==w[k] for k in ('before','before_rng','after_rng','state','menu','candidates','ids','mask'))
            e=data['events']
            arms[e['mode']]=outcome(r,j,e,owners)
        fields=('uid','defender','power','def_power','soul','def_level','pos')
        pre={k:c['events'][k] for k in fields}
        assert pre=={k:t['events'][k] for k in fields}
        delta={k:v-arms['frontal'][k] for k,v in arms['side'].items()}
        out.append(dict(job=j,pre=pre,side=p,probe=probe(pre,p),arms=arms,delta=delta))
    with (x/'paired.json').open('x') as f:json.dump(out,f,indent=1)
    groups={}
    for s in sorted({r['job']['seed'] for r in out}):
        group=[r for r in out if r['job']['seed']==s]
        groups[s]={k:mean((r['probe']-r['side'])*r['delta'][k] for r in group) for k in out[0]['delta']}
    ok=sum(z['attacker']>0 for z in groups.values())>=2 and all(
        z['attacker']>=0 and z['defender']<=0 and z['stock']>=0 and z['damage']>=0 and z['encore']<=0
        for z in groups.values())
    with (x/'probe.json').open('x') as f:json.dump(dict(advance=ok,by_seed=groups),f,indent=2)
    print('advance',ok)
    for key in ('damage','attacker','defender','stock','hand','encore','enemy_encore','stage','enemy_stage','enemy_injury','win'):
        print(key,*[sum(r['arms'][a][key] for r in out) for a in ['frontal','side']])


if __name__=='__main__':
    measure(Path(sys.argv[1]))
