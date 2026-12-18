"""Exploratory public transfer check. No parameter fitting, tuning or model update."""
from common80 import *
import numpy as np

def test():
    plan=read(x/'plan.json')
    assert sha(Path(__file__).with_name('pair80.py'))==plan['runner']
    assert all(sha(p/k)==h for k,h in plan['pins'].items())
    jobs=plan['jobs']
    first=list(map(json.loads,(x/'index.jsonl').read_bytes().splitlines()[:60]))
    features=[]
    for j,item in zip(jobs,first,strict=True):
        assert item['job']==j
        raw=item['arms']['use']
        f=x/'raw'/(raw['tag']+'.json.gz')
        assert sha(f)==raw['sha']
        w=json.loads(gzip.decompress(f.read_bytes()))['rows'][j['seq']]
        # Only pre-action counts and public payment structure. No preview, UID, outcome or deck order.
        anchor=w['anchor'];cost=str(anchor['cost']).split();z=anchor['zones']
        stock=len(z['stock']);hand=len(z['hand'])
        front=('left','mid','right')
        features.append([stock/8,hand/7,len(z['level'])/3,len(z['clock'])/6,
            sum(bool(z[t]) for t in front)/3,(bool(z['leftback'])+bool(z['rightback']))/2,
            int(cost[0])/2, int('RestSelf' in cost),int('SendSelf' in cost),
            int('Discard' in cost),int(j['kind']=='play_event'),int(j['menu'][3] in front)])
    F=np.array(features)
    assert np.isfinite(F).all()
    distance=((F[:,None]-F[None,:])**2).sum(2)
    # Fixed 5-NN. Exclude either entire source definition or one whole episode.
    spec=dict(features=features,design='5 nearest non-tied first-half signs; predict non-tied second half. '
        'Primary leave-definition-out. Secondary leave-game-out. Test hit count against 10000 joint '
        'label-pair permutations within mechanisms. Require > majority baseline and p<.05 on primary. '
        'Exploratory, specified after terminal consistency analysis, cannot establish independent lift.')
    with (x/'public_plan.json').open('x') as f:json.dump(spec,f)
    data=read(x/'summary.json')
    table={s:(a,b) for s,a,b in data['all']['windows']}
    labels=np.sign(np.array([table[j['seed']] for j in jobs]))
    groups=np.array([j['card'] for j in jobs])
    assert len(set(groups))==5 and len(set(j['seed'] for j in jobs))==60
    rng=np.random.default_rng(805603)
    indices=np.tile(np.arange(60),(10001,1))
    for name in sorted(set(groups)):
        cols=np.flatnonzero(groups==name)
        indices[1:,cols]=rng.permuted(indices[1:,cols],axis=1)
    a,b=labels[indices,0],labels[indices,1]
    output={}
    for mode in ('definition','game'):
        hits=np.zeros(len(indices),dtype=int)
        predictions=[]
        for i in range(60):
            order=np.argsort(distance[i],kind='stable')
            order=order[groups[order]!=groups[i]] if mode=='definition' else order[order!=i]
            votes=a[:,order]
            signs=np.sign(np.where(np.cumsum(votes!=0,axis=1)<=5,votes,0).sum(1))
            assert not (signs==0).any()
            hits+=(signs==b[:,i])
            predictions.append(int(signs[0]))
        n=int(np.count_nonzero(b[0]))
        majority=int(max(sum(b[0]>0),sum(b[0]<0)))
        pv=float(np.mean(hits>=hits[0]))
        output[mode]=dict(n=n,hits=int(hits[0]),majority=majority,p=pv,passed=bool(hits[0]>majority and pv<.05))
        print(mode,output[mode])
        output[mode]['predictions']=predictions
    with (x/'public.json').open('x') as f:json.dump(output,f)

if __name__=='__main__':test()
