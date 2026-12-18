"""Require specific intervention receipts, independent of the generic ACT flag."""
from common80 import *
import traceback

STAGE={'left','mid','right','leftback','rightback'}

def inspect_use(r,j):
    rows=r['rows']
    i=j['seq']
    w=rows[i];a=w['anchor'];u=j['uid'];s=j['seat']
    t=r['programs'][a['programs']]
    assert t['source']==u and t['owner']==t['source_owner']==s and t['card']==j['card']
    assert t['returned'] and t['parent'] is None and t['path'] and t['episode']==w['episode']
    assert not any(t[k] for k in ('unsupported','unknown_conditions','unknown_control_flows'))
    cost=str(a['cost']).split()
    stock=int(cost[0])
    pre=a['zones']
    assert len(pre['stock'])>=stock
    paid=[[uid,'stock','wr'] for uid in reversed(pre['stock'][-stock:])]
    assert w['moves'][:stock]==paid
    assert t['before']['stock']==pre['stock'][:-stock]
    end=next((z['seq'] for z in rows[i+1:] if z['t']=='main_action' or z['turn']!=j['turn']),len(rows))
    moves=[m for z in rows[i:end] for m in z['moves']]
    if j['kind']=='play_event':
        assert t['kind']=='Effect' and u in pre['hand']
        paid.append([u,'hand','effect'])
        kind='event'
    else:
        assert t['kind']=='Act' and t['arg']==a['cost'] and t['body']==a['body']
        assert pre[j['menu'][3]][-1]==u
        if cost[1:]==['SendSelf','Memory']:
            paid.append([u,j['menu'][3],'memory'])
            assert u in t['before']['memory']
        else:
            assert cost[1:] in (['RestSelf'],['Discard','1','Any','RestSelf'])
            assert a['pos']=='Stand' and [b[1] for b in t['stats'] if b[0]==u]==['Rest']
            if 'Discard' in cost:
                uid=moves[stock][0]
                assert uid in pre['hand'] and uid not in t['before']['hand']
                if rows[i+1]['t']=='choose' and rows[i+1].get('parent') is None:
                    ask=rows[i+1]
                    assert ask['receipt'] and [ask['req_summary']['uids'][n] for n in ask['answer']]==[uid]
                else:assert pre['hand']==[uid]
                paid.append([uid,'hand','wr'])
        kind=next(op.split()[0] for op in t['body'] if op.strip() and not op.startswith('Message '))
    assert moves[:len(paid)+len(t['moves'])]==paid+t['moves']
    picked=[];asks=0
    for q in t['requests']:
        z=rows[q['seq']]
        assert i<q['seq']<end and q['seat']==z['seat'] and q['tx']==t['id']==z['parent']
        assert z['answer']==q['answer'] and z['receipt'] and q['t']==z['t']
        if q['seat']!=s:
            assert kind=='MillOpponent' and q['seat']==3-s and q['t']=='level'
            assert len(q['answer'])==1 and 0<=q['answer'][0]<len(q['uids'])
            assert [q['uids'][q['answer'][0]],'clock','level'] in z['moves']
        if q['t']=='choose':
            asks+=1
            assert all(type(n) is int and 0<=n<len(q['uids']) for n in q['answer'])
            ids=[q['uids'][n] for n in q['answer']]
            assert len(ids)<=q['amt'] and (q['opt'] or len(ids)==q['amt'])
            assert ids==z.get('picked_uids',ids)
            if q['meta'].startswith('Pay:'):
                assert len(ids)==1 and [ids[0],'hand','wr'] in z['moves']
            else:picked+=ids
    gained=[v for v,src,dst in t['moves'] if dst=='hand' and src in ('effect','clock') and v!=u]
    for uid in picked:assert uid in gained
    extra=0
    if kind=='event':
        assert any(v==u and src=='effect' and dst in ('hand','wr') for v,src,dst in moves)
        extra=sum(src=='hand' and dst=='wr' for _,src,dst in t['moves'])
        assert extra==int(t['paid']==[True])==int([u,'effect','hand'] in t['moves'])
    if kind=='MillOpponent':
        milled=[v for v,src,dst in t['moves'] if src=='deck' and dst=='wr']
        assert len(milled)==int(t['body'][0].split()[1]) and milled==t['targets']
        assert all((1 if v<=50 else 2)!=s for v in milled)
    if kind=='Brainstorm':
        assert sum(src=='deck' and dst=='trigger' for _,src,dst in t['moves'])==4
    if kind=='SearchLocationForTargets' and gained:
        assert all(v in pre['clock'] for v in gained)
    later=[m for z in rows[end:] if z['turn']==j['turn'] for m in z['moves']]
    def deployed(uid):
        exits=[dst for v,src,dst in later if v==uid and src=='hand']
        return bool(exits and exits[0] in STAGE)
    return dict(kind=kind,stock=stock,paid=paid,tx=t['id'],extra=extra,asks=asks,picked=picked,gained=gained,
                deployed=sum(deployed(uid) for uid in set(gained)))

def short(r,j):
    rows=r['rows'];s=j['seat']
    end=next((z['seq'] for z in rows[j['seq']:] if z['turn']==j['turn']+1),None)
    if end is None:return None
    rr=rows[j['seq']:end]
    own=lambda v:(1 if v<=50 else 2)==s
    mm=[m for z in rr for m in z['moves']]
    def net(zones):
        return sum((b in zones)-(a in zones) for v,a,b in mm if own(v))
    return dict(stock=net({'stock'}),hand=net({'hand'}),stage=net(STAGE),
        attacks=sum(own(m[0]) for z in rr for m in z['modes']),
        damage=sum(not own(v) and a=='damage' and b=='clock' for v,a,b in mm),
        injury=net({'clock'})+7*net({'level'}))

def verify(row):
    j=row['job'];i=j['seq']
    a,b=row['arms'].values()
    assert a['ok'] and b['ok'] and all(a[k]==b[k] for k in ('rng','shuffle','before'))
    result=dict(window=j['seed'],n=row['n'],seed=row['seed'],wins=[a['win'],b['win']])
    states=[]
    short_rows=[]
    for arm in (a,b):
        f=x/'raw'/(arm['tag']+'.json.gz')
        assert sha(f)==arm['sha']
        r=json.loads(gzip.decompress(f.read_bytes()))
        assert not r['training_eligible'] and not r['actor_rows'] and r['terminated'] and not any(r['errors'])
        assert r['winner']==(j['seat'] if arm['win'] else 3-j['seat'])
        w=r['rows'][i]
        assert w['receipt'] and w['source']=='intervention'
        states.append([w[k] for k in ('before','menu','state','mask','ids','before_rng','after_rng','future_rng','shuffle_rng')])
        short_rows.append(short(r,j))
        if arm is a:assert w['answer']['kind']=='pass'
        else:
            assert w['selected']==j['menu']
            result.update(inspect_use(r,j))
    assert states[0]==states[1]
    result['short']=None if None in short_rows else {k:v-short_rows[0][k] for k,v in short_rows[1].items()}
    return result

if __name__=='__main__':
    rows=list(map(json.loads,(x/'index.jsonl').read_bytes().splitlines()))
    plan=read(x/'plan.json')
    assert [r['job'] for r in rows]==plan['jobs']*plan['trials']
    assert len(set(r['seed'] for r in rows))==len(rows)
    results=[];errors=[]
    for row in rows:
        try:results.append(verify(row))
        except Exception:errors.append(dict(seed=row['seed'],exception=traceback.format_exc()))
    with (x/sys.argv[2]).open('x') as f:json.dump(dict(results=results,errors=errors),f)
    print(len(results),len(errors))
