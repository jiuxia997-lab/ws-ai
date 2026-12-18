"""Fixed leave-seed-out ridge diagnostic. No policy updates or game calls."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import sys
import json
from pathlib import Path
import numpy as np


def fit(x,y,seeds):
    # Group deletion identity for ridge with unpenalized intercept.
    c=x-x.mean(0)
    gram=c@c.T
    residual=4*np.linalg.solve(gram+4*np.eye(len(x)),np.eye(len(x)))-1/len(x)
    full=residual@y
    pred=np.empty_like(y)
    for s in np.unique(seeds):
        i=np.flatnonzero(seeds==s)
        pred[i]=y[i]-np.linalg.solve(residual[np.ix_(i,i)],full[i])
    return pred


def study(rows, names):
    seeds=np.array([r['seed'] for r in rows])
    kinds=np.array([r['kind'] for r in rows])
    y=np.sign(np.array([[r['outcomes'][n] for n in names] for r in rows],dtype=float))
    blocks={k:np.array([r['features'][k] for r in rows]) for k in rows[0]['features']}
    base=blocks.pop('control')
    features=np.hstack(list(blocks.values()))
    def predict(extra):
        return fit(np.hstack([base,extra]),y,seeds)
    predictions={'control':fit(base,y,seeds),'full':predict(features)}
    for k in blocks:
        predictions['omit_'+k]=predict(np.hstack([v for key,v in blocks.items() if key!=k]))
    rng=np.random.default_rng(72071)
    null=[]
    for _ in range(200):
        shuf=features.copy()
        for k in np.unique(kinds):
            idx=np.flatnonzero(kinds==k)
            shuf[idx]=features[rng.permutation(idx)]
        null.append(np.mean((predict(shuf)-y)**2,axis=0))
    result={}
    for j,name in enumerate(names):
        def metrics(idx):
            truth=y[idx,j]
            return dict(n=len(truth),positive=int(sum(truth>0)),negative=int(sum(truth<0)),
                        **{k:float(np.mean((v[idx,j]-truth)**2)) for k,v in predictions.items()})
        result[name]=dict(all=metrics(np.arange(len(rows))),
                          null_beaten=int(sum(np.array(null)[:,j]>metrics(np.arange(len(rows)))['full'])),
                          **{str(k):metrics(kinds==k) for k in np.unique(kinds)})
    oof=[dict(seed=r['seed'],seq=r['seq'],kind=r['kind'],tasks=names,y=y[i].tolist(),
              **{k:v[i].tolist() for k,v in predictions.items()}) for i,r in enumerate(rows)]
    return result,oof


if __name__=='__main__':
    root=Path(sys.argv[1])
    rows=json.loads((root/'windows.json').read_bytes())
    results,oof=study([r for r in rows if 'attack' in r['outcomes']],
                       ['attack','deploy','converted','hand','stock','stage'])
    win,w=study(rows,['win'])
    results.update(win)
    for k,z in results.items():
        d=z['all']
        print(k,d['positive'],d['negative'],round(d['control'],5),round(d['full'],5),z['null_beaten'])
    def better(m):
        return m['full']<m['control']
    a=results['attack']
    results['advance']=bool(all(better(a[k]) for k in ('all','clock','reorder'))
        and a['null_beaten']>=190 and all(results[k]['all']['full']<=results[k]['all']['control']
                                          for k in ('win','deploy')))
    for f,obj in [('metrics',results),('oof',oof+w)]:
        with (root/(f+'.json')).open('x') as stream:
            json.dump(obj,stream,indent=1)
