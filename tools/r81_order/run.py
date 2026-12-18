from replay import *

def paired(item):
    j,control,i,n=item
    seed=base['base']+100*n+i
    hidden=8100000+100*n+i
    rec=dict(job=j,n=n,seed=seed,hidden=hidden,arms={})
    for mode in ('stop','use'):
        tag=f"{j['seed']}-{n}-{mode}"
        result=dict(tag=tag,ok=False)
        rec['arms'][mode]=result
        try:
            w=Witness(j,control,hidden)
            r=w.play(mode,seed)
            result['proof']=w.witness
            file=x/'raw'/(tag+'.json.gz')
            with gzip.open(file,'xt',compresslevel=1) as f:
                json.dump(r,f,separators=(',',':'))
            result.update(sha=sha(file),errors=r['errors'])
            assert w.done and r['terminated'] and not r['truncated'] and not any(r['errors']),r.get('exception')
            assert not r['actor_rows'] and not r['training_eligible']
            assert [v['seq'] for v in r['rows'] if v['source']=='intervention']==[j['seq']]
            v=r['rows'][j['seq']]
            assert v['mask'][v['index']] and v['receipt']
            result.update(ok=True,win=int(r['winner']==j['seat']),before=v['before'],
                          rng=v['future_rng'],shuffle=v['shuffle_rng'])
        except Exception:
            result['exception']=traceback.format_exc()
    try:
        assert rec['arms']['stop']['proof']==rec['arms']['use']['proof']
        rec['receipt']=receipts.verify(rec)
    except Exception:
        rec['failure']=traceback.format_exc()
    return rec

if __name__=='__main__':
    assert __debug__
    plan=read(x/'plan.json')
    assert sha(Path(__file__).with_name('replay.py'))==plan['runner']
    assert all(sha(p/f)==h for f,h in base['pins'].items())
    assert plan['jobs']==base['jobs']
    jobs=[(j,plan['controls'][i],i,n) for n in range(16) for i,j in enumerate(plan['jobs'])]
    (x/'raw').mkdir()
    with (x/'index.jsonl').open('x') as f,ProcessPoolExecutor(14,initializer=prepare) as pool:
        for i,q in enumerate(pool.map(paired,jobs),1):
            print(json.dumps(q),file=f,flush=True)
            if i%60==0:print(i,flush=True)
