"""Describe paired outcomes. Restrict resource accounting to pairs reaching next turn."""
from pair import read, record, sha, Path, sys, json, gzip, Counter
from measure76 import STAGE, gate, arena, cards, os


def resources(r,w,e,owners):
    end=next(row['seq'] for row in r['rows'] if row['turn']==w['turn']+1)
    stage=set()
    for row in r['rows'][:end]:
        for u,src,dst in row['moves']:
            if src in STAGE: stage.discard(u)
            if dst in STAGE: stage.add(u)
    z=dict(attacker=int(e['uid'] in stage),defender=int(e['defender'] in stage),
           hand=0,stock=0,encore=0,enemy_encore=0)
    for row in r['rows'][w['seq']:end]:
        for u,src,dst in row['moves']:
            if owners[u]==w['seat']:
                for zone in ('hand','stock'):
                    z[zone]+=(dst==zone)-(src==zone)
        if row['t']=='encore' and row['answer']:
            assert row['receipt'] and [m[1:] for m in row['moves'][:3]]==[['stock','wr']]*3
            assert any(src=='wr' and dst in STAGE for _,src,dst in row['moves'])
            z['encore' if w['seat']==row['seat'] else 'enemy_encore']+=3
    return z


def measure(x):
    game=Path(os.environ['WS_GAME_ROOT'])
    db=cards.CardDB(game/'Weiss Schwarz_Data/StreamingAssets/Cards')
    decks=arena.load_decks(db,game,['tuizi','xingta'])
    idx=list(map(json.loads,(x/'index.jsonl').read_bytes().splitlines()))
    pairs=[]
    for j,f,s in zip(read(x/'plan.json')['jobs'],idx[::2],idx[1::2],strict=True):
        ref=record(x.parent,j)
        job=ref['job']
        assert gate.digest(decks)==job['decks_sha']
        gs=gate.ObservedState(db,[decks[d] for d in job['decks']],seed=job['seed'])
        owners={u:c.owner+1 for u,c in gs.cards_by_uid.items()}
        assert f['job']==s['job']==j and f['valid'] and s['valid']
        a,b=f['events'],s['events']
        for k in ('uid','defender','power','def_power','soul','def_level','pos'):
            assert a[k]==b[k]
        assert a['mode']=='frontal' and b['mode']=='side'
        stats=[]
        for item in (f,s):
            e=item['events']
            r=record(x,dict(path='raw/'+item['tag']+'.json.gz',sha=item['sha']))
            w=r['rows'][j['seq']]
            assert w['receipt'] and e['dealt']==sum(src=='damage' and dst=='clock' and
                owners[u]!=w['seat'] for u,src,dst in e['packet'])
            z=None
            if any(row['turn']==w['turn']+1 for row in r['rows'][j['seq']:]):
                z=resources(r,w,e,owners)
            stats.append(z)
        pairs.append(dict(job=j,front=a,side=b,resources=stats))
    result={}
    for name in ('tuizi','xingta','all','weak','tie','strong','level1','level2+'):
        c=Counter()
        for q in pairs:
            a,b=q['front'],q['side']
            gap=a['power']-a['def_power']
            if name not in ('all',q['job']['deck'],'weak' if gap<0 else 'tie' if gap==0 else 'strong',
                            'level1' if a['def_level']==1 else 'level2+'):
                continue
            c.update(n=1,loss=a['def_level'],front=a['dealt'],side=b['dealt'],
                     front_more=int(a['dealt']>b['dealt']),side_more=int(a['dealt']<b['dealt']),
                     packet_loss=max(0,a['amount'])-max(0,b['amount']),
                     cancelf=int(a['canceled']),cancels=int(b['canceled']))
            if 'battle' in a:
                c.update(battles=1,reverse=int(a['reversed']),def_rev=int(a['defender_reversed']),
                         extra_rev=int(not a['defender_reversed'] and a['post_reverse'][1]=='Reverse'))
            if all(q['resources']):
                c.update(follow=1)
                for k in ('attacker','defender','encore','hand','stock','enemy_encore'):
                    c[k+'_diff']=c.get(k+'_diff',0)+q['resources'][0][k]-q['resources'][1][k]
        result[name]=dict(c)
    for file,data in [('pairs',pairs),('summary',result)]:
        with (x/(file+'.json')).open('x') as f:
            json.dump(data,f,indent=2)
    print(result['all'])


if __name__=='__main__':
    measure(Path(sys.argv[1]))
