"""Independent receipt, permutation and public-history checks; no training."""
from replay import *
from stats80 import stats,agreement
from copy import deepcopy
import statistics
plan=read(x/'corrected/plan.json')

def validate(decks,controls,seed):
    rng=random.Random(seed)
    assert len(decks)==len(controls['sides'])==2
    for side,(d,spec) in sorted(enumerate(zip(decks,controls['sides'])), key=lambda pair: pair[1][1]['index']):
        free=set(spec['free'])
        available=[v for v in controls['log'][spec['index']]['order'] if v in free]
        assert len(free)==len(available) and free.isdisjoint(spec['locked'])
        assert sorted(d)==sorted(spec['deck']) and len(d)==len(set(d))
        assert all(v==u for v,u in zip(d,spec['deck']) if u not in free)
        rng.shuffle(available)
        assert [v for v in d if v in free]==available

def audit(entry):
    i,item,old_row=entry
    n,k=divmod(i,60)
    j=item['job']
    assert plan['jobs'][k]==j==old_row['job'] and n==item['n']==old_row['n']
    assert item['seed']==old_row['seed'] and item['hidden']==8100000+n*100+k
    if 'failure' in item:return None
    control=plan['controls'][k]
    ref=original(j)
    proof=item['arms']['use']['proof']
    assert proof==item['arms']['stop']['proof']
    validate(proof['decks'],control,item['hidden'])
    changed=[d!=v['deck'] for d,v in zip(proof['decks'],control['sides'])]
    for name in ('stop','use'):
        a=item['arms'][name];b=old_row['arms'][name]
        assert a['rng']==b['rng'] and a['shuffle']==b['shuffle']
        f=(x/'corrected' if k in plan['changed'] else x)/'raw'/(a['tag']+'.json.gz')
        assert sha(f)==a['sha']
        r=json.loads(gzip.decompress(f.read_bytes()))
        assert r['job']==ref['job'] and r['setup']==ref['setup']
        assert r['terminated'] and not r['truncated'] and not any(r['errors'])
        assert not r['actor_rows'] and not r['training_eligible']
        prefix=r['rows'][:j['seq']+1]
        assert gate.digest([w['request'] for w in prefix])==control['requests']==proof['requests']
        for w,t in zip(prefix,ref['rows'][:len(prefix)],strict=True):
            fields=('state','candidates','menu','mask','ids','before_rng','after_rng','seat','phase','t','turn')
            if w['seq']<j['seq']:fields+=('moves','modes','attacks','answer','receipt')
            assert all(w.get(key)==t.get(key) for key in fields)
        w=prefix[-1]
        assert w['before']==proof['actual'] and proof['original']==ref['rows'][j['seq']]['before']
        assert (proof['actual']!=proof['original'])==any(changed)
        assert w['anchor']['zones']['deck']==proof['decks'][j['seat']-1]
        assert w['selected']==w['menu'][j['idx'] if name=='use' else j['pass_idx']]
        assert w['receipt'] and w['source']=='intervention'
        if name=='use':
            result=receipts.inspect_use(r,j)
            assert all(item['receipt'][key]==v for key,v in result.items())
        assert item['receipt']['wins'][int(name=='use')]==int(r['winner']==j['seat'])
    return [int(changed[j['seat']-1]),int(changed[2-j['seat']])]

def adversarial(rows):
    n=Counter()
    for i,c in enumerate(plan['controls']):
        for side,spec in enumerate(c['sides']):
            decks=rows[i]['arms']['stop']['proof']['decks']
            validate(decks,c,8100000+i)
            for case in ('duplicate','locked','wrong_order'):
                bad=deepcopy(decks);d=bad[side]
                if len(d)<2:continue
                if case=='duplicate':d[0]=d[1]
                else:
                    pos=[d.index(uid) for uid in spec['locked' if case=='locked' else 'free']]
                    if case=='locked' and pos:a,b=pos[0],(pos[0]+1)%len(d)
                    elif case=='wrong_order' and len(pos)>1:a,b=pos[:2]
                    else:continue
                    d[a],d[b]=d[b],d[a]
                try:validate(bad,c,8100000+i)
                except AssertionError:n[case]+=1
                else:raise AssertionError(case)
    return dict(n)

if __name__=='__main__':
    assert __debug__ and plan['runner']==sha(Path(__file__).with_name('replay.py'))
    index=lambda d:list(map(json.loads,(d/'index.jsonl').read_bytes().splitlines()))
    rows=index(x)
    corrected=index(x/'corrected')
    fixes={(r['job']['seed'], r['n']):r for r in corrected}
    assert len(corrected)==len(fixes)==16*len(plan['changed']) and sha(Path(__file__).with_name('pin.py'))==plan['correction']
    for i,row in enumerate(rows):
        if i%60 in plan['changed']:rows[i]=fixes[row['job']['seed'],row['n']]
    assert len(rows)==len(index(old))==960
    with ProcessPoolExecutor(8) as pool:
        changed=list(pool.map(audit,[(i,v,b) for i,(v,b) in enumerate(zip(rows,index(old)))],chunksize=10))
    assert all(c is not None for c in changed), 'incomplete pairs, no labels'
    validated=x/'validated.jsonl'
    if validated.exists():
        assert list(map(json.loads,validated.read_bytes().splitlines()))==rows
    else:
        with validated.open('x') as f:
            for row in rows:print(json.dumps(row),file=f)
    rr=[v['receipt'] for v in rows]
    scores={k:stats([r for r in rr if k=='all' or r['kind']==k]) for k in ['all']+sorted({r['kind'] for r in rr})}
    before=read(old/'summary_full.json')['all']['windows']
    old_sign={s:a+b for s,a,b in before if a*b>0}
    assert len(old_sign)==25
    after={s:a+b for s,a,b in scores['all']['windows']}
    sensitive={j['seed'] for j,c in zip(plan['jobs'],plan['controls']) if min(len(q['free']) for q in c['sides'])>=2}
    compare=lambda keys:agreement([(v,after[s]) for s,v in old_sign.items() if s in keys])
    result=dict(primary=compare(old_sign),sensitivity=compare(sensitive),sensitive_n=len(sensitive),
                old_sign=old_sign,new_totals=after,changed=Counter(''.join(map(str,a)) for a in changed),
                negative=adversarial(rows))
    with (x/'summary.json').open('x') as f:json.dump(scores,f,indent=2)
    with (x/'audit.json').open('x') as f:json.dump(result,f,indent=2)
    print(result['primary'],result['sensitivity'],result['changed'],result['negative'])
