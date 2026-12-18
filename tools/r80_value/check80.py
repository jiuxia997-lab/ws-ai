"""Reconcile forks, verify identity pins, reject tampered evidence."""
from receipts import *
from copy import deepcopy

def check():
    plan=read(x/'plan.json')
    assert sha(x/'pool.json')==plan['pins'][str((x/'pool.json').relative_to(p))]
    assert sha(ck)==read(source/'plan.json')['parent']
    for name,h in read(p/'r69/plan.json')['pins'].items():
        if name.endswith('.pt'):
            assert sha(Path(name))==h
            d=arena.load_checkpoint(Path(name))
            arena.build_model_from_checkpoint(d).load_state_dict(d['model'],strict=True)
    sys.path.insert(0,str(Path('tools/r70_payment_risk').resolve()))
    import risk
    model=arena.build_model_from_checkpoint(arena.load_checkpoint(ck)).eval()
    fixed=[v for v in read(p/'r70/points.json') if v['group']=='fixed']
    scores={(q['seed'],q['seq']):q for q in read(p/'r70/scores.json') if q['group']=='fixed'}
    with torch.no_grad():
        prob=risk.logits(model,fixed).sigmoid().tolist()
    assert max(abs(v-scores[q['seed'],q['seq']]['risk']) for v,q in zip(prob,fixed))<1e-6
    lethal=[v for v,q in zip(prob,fixed) if scores[q['seed'],q['seq']]['lethal']]
    assert len(lethal)==13 and max(lethal)<.05
    print('lethal',sum(lethal)/len(lethal))
    idx=list(map(json.loads,(x/'index.jsonl').read_bytes().splitlines()))
    data=read(x/'receipts_full.json')
    assert len(idx)==960 and not data['errors']
    unique=set()
    bad=Counter()
    for i,(row,r) in enumerate(zip(idx,data['results'],strict=True)):
        n,j=divmod(i,60)
        assert row['job']==plan['jobs'][j] and row['n']==n and row['seed']==plan['base']+100*n+j
        assert r['window']==row['job']['seed'] and r['wins']==[row['arms'][mode]['win'] for mode in ('stop','use')]
        unique.add(row['arms']['use']['rng'])
        if i>=60:continue
        job=row['job']
        raw=json.loads(gzip.decompress((x/'raw'/(row['arms']['use']['tag']+'.json.gz')).read_bytes()))
        for mode in ('payment','source','return','selection'):
            rec=deepcopy(raw)
            w=rec['rows'][job['seq']]
            t=rec['programs'][w['anchor']['programs']]
            if mode=='payment':w['moves'][0][0]=-1
            if mode=='source':t['source']=-1
            if mode=='return':t['returned']=False
            if mode=='selection':
                ask=next((q for q in t['requests'] if q['t']=='choose' and q['answer']),None)
                if not ask:continue
                ask['uids'][ask['answer'][0]]=-1
            try:inspect_use(rec,job)
            except AssertionError:bad[mode]+=1
            else:raise ValueError('forgery accepted '+mode)
    assert len(unique)==960
    table=read(x/'summary_full.json')['all']
    assert table['stable']==read(x/'summary.json')['all']['stable']
    assert table['use']==sum(r['wins'][1] for r in data['results'])
    assert table['stop']==sum(r['wins'][0] for r in data['results'])
    print('rejected',bad,'PASS')

if __name__=='__main__':check()
