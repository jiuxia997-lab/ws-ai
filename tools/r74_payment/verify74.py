from branches74 import *
from statistics import mean

x=Path(sys.argv[1])
rows=read(x/'outcomes.json')
jobs=read(x/'plan.json')['jobs']
for f,h in read(x/'plan.json')['pins'].items():
    assert sha(x.parent/f)==h
result=[]
for q in read(x/'encoding.json'):
    s=q['seed']
    a=[r for r in rows if r['seed']==s]
    base,=[r for r in a if r['original']]
    outer=[r for r in a if r['outside']]
    assert len(a)==len(q['uids'])==len(set(q['uids'])) and set(q['uids'])=={r['uid'] for r in a}
    for r in a:
        assert r['stock']==r['stock_in']-r['stock_out']
        assert r['stage']==len(set(r['survivor_uids']))
        assert len(r['modes'])==r['attacks']
    entry=dict(seed=s,alternatives=len(outer))
    for k in ('attacks','stage','original_roster_retained','never_left','stock','hand','damage','encore_cost','win'):
        entry[k]=mean(r[k] for r in outer)-base[k]
    for k,values in q['prob'].items():
        entry[k]=sum(v for u,v in zip(q['uids'],values) if u in {r['uid'] for r in outer})
    result.append(entry)
for j in jobs:
    original=load(x.parent/f"r64/raw/R64A{j['seed']}.json.gz",j['sha'])
    if (x/"raw").exists():
        bad=json.loads(gzip.decompress((x/f"raw/{j['seed']}-{j['uid']}.json.gz").read_bytes()))
        assert not bad['rows'] and not bad['training_eligible'] and 'engine identity' in str(bad['errors'])
    raw=json.loads(gzip.decompress((x/f"historical/{j['seed']}-{j['uid']}.json.gz").read_bytes()))
    assert raw['job']==original['job'] and not raw['training_eligible'] and not raw['actor_rows']
    assert [w['seq'] for w in raw['rows'] if w['source']=='intervention']==[j['seq']]
    assert raw['rows'][j['seq']]['choose_return']['request']['uids'][j['alt']]==j['uid']
advance=all(r['attacks']>0 and r['original_roster_retained']>=0 and r['encore_cost']<=0 for r in result)
print('per-seed mean contrasts', {k:mean(r[k] for r in result) for k in result[0] if k!='seed'})
print('survival gate',advance)
summary=dict(per_seed=result,survival_gate=advance)
dest=x/'comparison.json'
if dest.exists():
    assert read(dest)==summary
else:
    with dest.open('x') as f:
        json.dump(summary,f,indent=2)
