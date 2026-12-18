from attack_delta import *
from collections import Counter
import numpy as np

root=Path(sys.argv[1])
rows=read(root/'traces.json')
assert contrast([1,1,2],[1,3])==dict(shared=[1],only_y=[1,2],only_n=[3],replacements=1,added=1,lost=0,net=1)
assert contrast([4],[4,4])['lost']==1
assert contrast([1],[2])['net']==0
changes=Counter()
for r in rows:
    def by_uid(arm):
        events=arm['modes']
        assert len(events)==len(set(m[0] for m in events))
        assert arm['stock_in']-arm['stock_out']==arm['short']['stock']
        return {m[0]:m[1:3] for m in events}
    a,b=by_uid(r['Y']),by_uid(r['N'])
    c=r['diff']
    assert set(c['shared'])==a.keys()&b.keys() and set(c['only_y'])==a.keys()-b.keys()
    assert set(c['only_n'])==b.keys()-a.keys()
    assert c['added']-c['lost']==r['net_resources']['attacks']
    assert len(a)==len(c['shared'])+c['added']+c['replacements']
    assert len(b)==len(c['shared'])+c['lost']+c['replacements']
    if r['converted']:
        assert r['incoming'] in c['only_y']
    if c['lost'] and r['kind']=='stage':
        assert r['paid_stage']==c['only_n']
    for u in c['shared']:
        changes['slot']+=int(a[u][0]!=b[u][0])
        changes['mode']+=int(a[u][1]!=b[u][1])
print('changed among shared',changes)


def summary(z):
    res=dict(n=len(z),added=sum(r['diff']['added'] for r in z),
             lost=sum(r['diff']['lost'] for r in z),
             stock_paid=sum(r['stock_paid'] for r in z),
             win_only=sum(r['win']==1 for r in z),loss_only=sum(r['win']==-1 for r in z))
    for key in ['stock','hand','stage','damage','attacks']:
        res[key]=sum(r['net_resources'][key] for r in z)
    res['other_stock_delta']=res['stock']+res['stock_paid']
    return res


groups={k:[r for r in rows if r['kind']==k] for k in ('stage','discard','clock','reorder')}
groups.update({str(i):[r for r in rows if r['diff']['net']==i] for i in (-1,0,1)})
groups['pure_replacement']=[r for r in groups['0'] if r['diff']['replacements']]
groups['converted']=[r for r in rows if r['converted']]
for k in ('clock','reorder'):
    for v in (True,False):
        groups[k+('_last' if v else '_more')]=[r for r in groups[k] if (r['stock_before']==1)==v]
results={k:summary(z) for k,z in groups.items()}
with (root/'resources.json').open('x') as f:
    json.dump(results,f,indent=2)
# Independent direct refits for primary and secondary folds.
windows=read(root.parent/'r72/windows.json')
known={(r['seed'],r['seq']):r for r in rows}
err=0.
for task in ('attack','deploy','win'):
    obs=[r for r in read(root/'oof.json') if r['task']==task]
    X=[]
    for w,r in zip([w for w in windows if task in w['outcomes']],obs,strict=True):
        s,i=w['seed'],w['seq']
        assert (s,i)==(r['seed'],r['seq'])
        if (s,i) in known:
            pre=known[s,i]['pre']
        else:
            rec=json.loads(gzip.decompress((root.parent/f'r64/raw/R64A{s}.json.gz').read_bytes()))
            pre=opportunity(rec,i,rec['programs'][rec['rows'][i]['parent']-1])
        X.append(sum(w['features'].values(),[])+pre['vector'])
    X=np.array(X)
    y=np.array([z['y'] for z in obs])
    for s in set(r['seed'] for r in obs):
        held=np.array([r['seed']==s for r in obs])
        xx=X[~held]
        centered=xx-xx.mean(0)
        weights=np.linalg.solve(centered.T@centered+4*np.eye(X.shape[1]),centered.T@(y[~held]-y[~held].mean()))
        pred=(X[held]-xx.mean(0))@weights+y[~held].mean()
        err=max(err,float(abs(pred-np.array([r['full73'] for r in obs])[held]).max()))
assert err<1e-9
print('PASS: UID, resource balances, held-out predictions',err)
