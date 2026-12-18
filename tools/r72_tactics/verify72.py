"""Re-fit each fold directly, compare to block deletion, and check public boundaries."""
from probe import np, Path, json, sys
from public_windows import read, public, sha
from collections import Counter

root=Path(sys.argv[1])
rows=read(root/'windows.json')
out=read(root/'oof.json')
assert len(out)==185
error=0
for tasks in (['win'],['attack','deploy','converted','hand','stock','stage']):
    cases=[r for r in rows if tasks[0] in r['outcomes']]
    saved=[v for v in out if v['tasks']==tasks]
    assert [(v['seed'],v['seq']) for v in saved]==[(r['seed'],r['seq']) for r in cases]
    y=np.sign([[r['outcomes'][n] for n in tasks] for r in cases])
    for mode in ('control','full'):
        keys=['control'] if mode=='control' else ['control','slots','budget','opportunity']
        X=np.array([sum((r['features'][k] for k in keys),[]) for r in cases])
        for seed in set(q['seed'] for q in cases):
            test=np.array([r['seed']==seed for r in cases])
            train=X[~test]
            xmean=train.mean(0)
            ymean=y[~test].mean(0)
            x=train-xmean
            w=np.linalg.solve(x.T@x+4*np.eye(x.shape[1]),x.T@(y[~test]-ymean))
            pred=(X[test]-xmean)@w+ymean
            ref=np.array([r[mode] for r in saved])[test]
            error=max(error,float(abs(pred-ref).max()))
assert error<1e-10
print('direct 47-seed refits max error',error)
assert len({r['seed'] for r in rows})==47
points={(r['seed'],r['seq']):r for r in read(root.parent/'r70/points.json') if r['group']=='fixed'}
for r in rows:
    f=r['features']
    v=points[r['seed'],r['seq']]['vector']
    assert f['budget'][0]==min(1,(v[1]-v[6])/10)
    assert f['budget'][1]==min(1,(v[2]-v[7])/10)
    assert f['budget'][2]==(v[3]-v[8])/5
    assert f['opportunity'][0] or not any(f['opportunity'])
    assert not r['outcomes'].get('converted') or r['outcomes']['deploy']
z=[r for r in rows if r['outcomes'].get('converted')]
print('converted attack delta',Counter(r['outcomes']['attack'] for r in z))
print('opening branch, enemy-turn and risk controls')
state=[0.]*26
state[2]=1/15
state[3]=1/12
v=[1,1,1,0,2,6,1,0,0,1,0,0,0,1,0,0]
assert public(state,v,.4,True,True,'Main')['opportunity'][1]==1/3
assert not any(public(state,v,.4,False,False,'Main')['opportunity'])
v[4]=3
try:
    public(state,v,.4,True,False,'Main')
except AssertionError:
    pass
else:
    raise AssertionError('lethal included')
for file,h in read(root.parent/'r69/plan.json')['pins'].items():
    assert sha(Path(file))==h
print('PASS')
