"""Fixed-menu, fixed-successor reweighting. No fitting or new actions."""
from observer import *
from math import exp,isclose
from statistics import mean

FIELDS=('attacks','original_roster_retained','stock','hand','encore_cost','damage')
MODES=('E','stand','front','support')


def features(event,uid):
    c,=[c for c in event['stage'] if c['uid']==uid]
    active=event['continuous']
    sweep=max((t['sweep'] for ts in active.values() for t in ts),default=None)
    targets={d['uid'] for t in active.get(str(uid),[]) if t['sweep']==sweep
             and t['delta'].get('power',0)>0 for d in t['targets']
             if d['uid']!=uid and d['actual'].get('power',0)>d['prior'].get('power',0)}
    standing=int(c['pos']=='Stand')
    front=standing*int(c['slot'] in ('left','mid','right'))
    return dict(uid=uid,slot=c['slot'],pos=c['pos'],targets=sorted(targets),
                E=0,stand=standing,front=front,support=front+bool(targets))


def distribution(feats,prior,mode):
    p=[v*exp(-q[mode]) for q,v in zip(feats,prior,strict=True)]
    assert all(v>0 for v in p)
    return [v/sum(p) for v in p]


def run(x):
    check(x)
    a=x.parent/'r74'
    results=read(a/'outcomes.json')
    ref={j['seed']:j['original'] for j in read(a/'plan.json')['jobs']}
    menus=[]
    for row in read(a/'encoding.json'):
        s=row['seed']
        ev=read(x/'validated'/f"{s}-{ref[s]}.json")['events'][0]
        assert ev['kind']=='menu'
        fs=[features(ev,u) for u in row['uids']]
        probs={k:distribution(fs,row['prob']['E'],k) for k in MODES}
        for mode in MODES:
            reverse=distribution(fs[::-1],row['prob']['E'][::-1],mode)[::-1]
            assert all(isclose(p,q) for p,q in zip(probs[mode],reverse))
        outcomes=[next(r for r in results if r['seed']==s and r['uid']==u) for u in row['uids']]
        assert all(r['slot']==f['slot'] and r['pos']==f['pos'] for r,f in zip(outcomes,fs))
        means={k:{field:sum(v*r[field] for v,r in zip(probs[k],outcomes)) for field in FIELDS} for k in MODES}
        delta={k:{field:means[k][field]-means['E'][field] for field in FIELDS} for k in MODES}
        menus.append(dict(seed=s,features=fs,probabilities=probs,means=means,delta=delta))
        print(s,[f['uid'] for f in fs if f['targets']],[(k,round(z['attacks'],4),round(z['original_roster_retained'],4)) for k,z in delta.items()])
    avg={k:{f:mean(m['delta'][k][f] for m in menus) for f in FIELDS} for k in MODES}
    ok={k:avg[k]['attacks']>0 and min(m['delta'][k]['original_roster_retained'] for m in menus)>=-1e-10
        and all(avg[k][f]>=-1e-10 for f in ('hand','stock'))
        and all(avg[k][f]<=1e-10 for f in ('encore_cost','damage')) for k in MODES[1:]}
    with (x/'ablation.json').open('x') as f:json.dump(dict(menus=menus,avg=avg,passed=ok),f,indent=1)
    print(avg,ok)


if __name__=='__main__':
    run(Path(sys.argv[1]))
