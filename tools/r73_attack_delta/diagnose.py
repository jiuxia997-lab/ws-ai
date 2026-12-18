"""Cost-menu evidence is post-answer diagnosis, not a yes/no predictor."""
from attack_delta import read,checked,contrast
from pathlib import Path
from collections import Counter
import sys,gzip,json
sys.path.insert(0,str(Path('tools/r72_tactics').resolve()))
from probe import fit,np


def menu(p,r,idx):
    rec=json.loads(gzip.decompress(checked(p/f"r64/raw/R64A{r['seed']}.json.gz",idx[r['seed']])))
    t=rec['programs'][rec['rows'][r['seq']]['parent']-1]
    paid,=r['paid_stage']
    requests=[a for a in t['requests'] if a['pc']==0 and a['t']=='choose']
    item=dict(seed=r['seed'],seq=r['seq'],paid=paid,missing=r['diff']['only_n'])
    if not requests:
        return dict(item,source='no_prompt')
    q,=requests
    w=rec['rows'][q['seq']]
    assert w['receipt'] and q['meta']=='Pay: StageSend' and not q['opt'] and q['amt']==1
    i,=q['answer']
    assert w['answer']==[i] and 0<=i<len(q['uids']) and q['uids'][i]==paid
    attackers={m[0] for m in r['N']['modes']}
    standing={a[0] for a in t['stats'] if a[1]=='Stand'}&set(r['front'])
    options=set(q['uids'])-{paid}
    return dict(item,source=w['source'],others=sorted(options),
                outside_standing_front=sorted(options-standing),not_attacking_in_N=sorted(options-attackers))


def study(root):
    rows=read(root/'traces.json')
    idx={z['cond']['seed']:z['arms']['A']['sha'] for z in map(json.loads,(root.parent/'r64/pairs.jsonl').read_bytes().splitlines())}
    menus=[menu(root.parent,r,idx) for r in rows if r['kind']=='stage']
    with (root/'menus.json').open('x') as f:
        json.dump(menus,f,indent=1)
    print('stage loss menus',Counter((q['source'],bool(q.get('outside_standing_front')),bool(q.get('not_attacking_in_N'))) for q in menus if q['missing']))
    for k in ['all','clock','reorder','stage','discard']:
        z=[r for r in rows if k=='all' or r['kind']==k]
        print(k,'shared replaced added lost',*[sum(len(r['diff'][v]) if v=='shared' else r['diff'][v] for r in z) for v in ('shared','replacements','added','lost')])
    windows=read(root.parent/'r72/windows.json')
    traces={(r['seed'],r['seq']):r for r in rows}
    metrics={}
    oof=[]
    for name in ['attack','deploy','win']:
        data=[w for w in windows if name in w['outcomes']]
        # Missing short horizon retains the public features for the win control.
        if name=='win':
            from attack_delta import opportunity
            for w in data:
                s=w['seed']
                if (s,w['seq']) not in traces:
                    rec=json.loads(gzip.decompress(checked(root.parent/f'r64/raw/R64A{s}.json.gz',idx[s])))
                    tx=rec['programs'][rec['rows'][w['seq']]['parent']-1]
                    traces[s,w['seq']]=dict(pre=opportunity(rec,w['seq'],tx))
        y=np.sign(np.array([[w['outcomes'][name]] for w in data],dtype=float))
        seeds=np.array([w['seed'] for w in data])
        kinds=np.array([w['kind'] for w in data])
        x=np.array([sum(w['features'].values(),[]) for w in data])
        add=np.array([traces[w['seed'],w['seq']]['pre']['vector'] for w in data])
        preds=dict(control=fit(np.array([w['features']['control'] for w in data]),y,seeds),
                   full72=fit(x,y,seeds),full73=fit(np.hstack((x,add)),y,seeds))
        for i,w in enumerate(data):
            oof.append(dict(seed=w['seed'],seq=w['seq'],task=name,y=float(y[i,0]),
                            **{k:float(v[i,0]) for k,v in preds.items()}))
        def measure(mask):
            return {k:float(np.mean((v[mask]-y[mask])**2)) for k,v in preds.items()}
        m=metrics[name]=dict(all=measure(seeds>0),**{k:measure(kinds==k) for k in np.unique(kinds)})
        old=read(root.parent/'r72/metrics.json')[name]['all']
        assert abs(old['full']-m['all']['full72'])<1e-10 and abs(old['control']-m['all']['control'])<1e-10
        rng=np.random.default_rng(73071)
        null=[]
        for _ in range(200):
            a=add.copy()
            for k in np.unique(kinds):
                ii=np.flatnonzero(kinds==k)
                a[ii]=add[rng.permutation(ii)]
            null.append(float(np.mean((fit(np.hstack((x,a)),y,seeds)-y)**2)))
        m['beaten']=sum(n>m['all']['full73'] for n in null)
        m['zero']=float(np.mean(y**2))
        print(name,m['all'],m['beaten'])
    a=metrics['attack']
    metrics['advance']=(a['all']['full73']<min(a['all']['control'],a['all']['full72'])
        and a['beaten']>=190 and all(a[k]['full73']<a[k]['full72'] for k in ('clock','reorder'))
        and all(metrics[k]['all']['full73']<=metrics[k]['all']['full72'] for k in ('win','deploy')))
    for file,data in [('oof',oof),('metrics',metrics)]:
        with (root/(file+'.json')).open('x') as f:
            json.dump(data,f,indent=1)


if __name__=='__main__':
    study(Path(sys.argv[1]))
