"""Compare each distinct legal target with the original accepted transaction."""
from branches74 import *
import os
sys.path.insert(0,str(Path('tools/r73_attack_delta').resolve()))
from attack_delta import trace, STAGE, FRONT
import arena,cards,training_gate as gate


def measure(rec,job,uid,owners):
    i=job['seq']
    w=rec['rows'][i]
    t=rec['programs'][w['parent']-1]
    assert rec['terminated'] and not rec['truncated'] and rec['rows'][i-1]['answer'] is True
    assert t['paid']==[True] and t['returned'] and t['id']==w['parent']==rec['rows'][i-1]['parent']
    assert w['receipt'] and w['choose_return']['answer']==w['answer'] and w['picked_uids']==[uid]
    assert w['choose_request']['uids'][w['answer'][0]]==uid
    start={u:s for s in STAGE for u in t['before'][s]}
    assert t['moves'][0]==w['moves'][0]==[uid,start[uid],'wr']
    assert t['cmd_windows'][0]['end']==1
    pos=dict((u,state) for u,state,*_ in t['stats'])
    seat=w['seat']
    end=next(z['seq'] for z in rec['rows'][i:] if z['turn']==w['turn']+1)
    seg=rec['rows'][i:end]
    stage=start.copy()
    left=set()
    offers=[]
    for row in seg:
        if row['t']=='encore' and row['seat']==seat:
            accepted=row['answer']
            if accepted:
                assert [m[1:] for m in row['moves'][:3]]==[['stock','wr']]*3
                assert any(src=='wr' and dst in STAGE for u,src,dst in row['moves'])
            offers.append(accepted)
        for u,src,dst in row['moves']:
            if owners[u]!=seat:continue
            if src in STAGE:
                assert stage.pop(u)==src
                if dst not in STAGE:left.add(u)
            if dst in STAGE:stage[u]=dst
    totals=trace(rec,i,owners)
    assert len(stage)-len(start)==totals['short']['stage']
    attackers=[m[0] for m in totals['modes']]
    return dict(seed=job['seed'],uid=uid,slot=start[uid],pos=pos[uid],
                outside=not(start[uid] in FRONT and pos[uid]=='Stand'),
                original=uid==job['original'],modes=totals['modes'],attacks=len(attackers),
                original_attacked=job['original'] in attackers,original_alive=job['original'] in stage,
                survivor_uids=sorted(stage),standing_start=[u for u in start if pos[u]=='Stand' and start[u] in FRONT],
                original_roster_retained=len(set(stage)&set(start)),never_left=len(set(start)-left),
                attackers_retained=len(set(attackers)&set(stage)),stage=len(stage),offers=offers,
                encore_cost=3*sum(offers),stock_in=totals['stock_in'],stock_out=totals['stock_out'],
                win=int(rec['winner']==seat),**{k:v for k,v in totals['short'].items() if k not in ('attacks','stage')})


def run(x):
    game=Path(os.environ['WS_GAME_ROOT'])
    db=cards.CardDB(game/'Weiss Schwarz_Data/StreamingAssets/Cards')
    decks=arena.load_decks(db,game,['tuizi','xingta'])
    result=[]
    seen=set()
    jobs=read(x/'plan.json')['jobs']
    for j,item in zip(jobs,map(json.loads,(x/'historical.jsonl').read_bytes().splitlines()),strict=True):
        assert all(item[k]==v for k,v in j.items()) and item['valid']
        s,i=j['seed'],j['seq']
        ref=load(x.parent/f'r64/raw/R64A{s}.json.gz',j['sha'])
        alt=load(x/f"historical/{s}-{j['uid']}.json.gz",item['raw_sha'])
        job=ref['job']
        assert job==alt['job'] and ref['initial']==alt['initial'] and job['decks_sha']==gate.digest(decks)
        assert not alt['training_eligible'] and not alt['actor_rows']
        for a,b in zip(ref['rows'][:i],alt['rows'][:i],strict=True):
            assert all(a[k]==b[k] for k in ('answer','before','after','moves','modes'))
        a,b=ref['rows'][i],alt['rows'][i]
        assert all(a[k]==b[k] for k in ('state','candidates','mask','ids','categories','menu','before','before_rng','after_rng','choose_request'))
        assert b['natural']['index']==a['index'] and b['selected']==a['menu'][j['alt']]
        gs=gate.ObservedState(db,[decks[k] for k in job['decks']],seed=s)
        owners={u:c.owner+1 for u,c in gs.cards_by_uid.items()}
        if s not in seen:
            result.append(measure(ref,j,j['original'],owners))
            seen.add(s)
        result.append(measure(alt,j,j['uid'],owners))
    assert len(result)==12
    with (x/'outcomes.json').open('x') as f:json.dump(result,f,indent=1)
    for t in result:
        print(*(t[k] for k in ('seed','uid','pos','slot','attacks','original_alive','stage','stock','hand','damage','encore_cost','win')))


if __name__=='__main__':
    run(Path(sys.argv[1]))
