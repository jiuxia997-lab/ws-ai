"""Run from repository root with trainer/sim on PYTHONPATH, python -B."""
import argparse
import gzip
import hashlib
import json
import zipfile
from collections import Counter
from copy import deepcopy
from pathlib import Path
import torch
import arena
import yesno_policy as yn
from clock_probe import exposure, outcome, isolated_logp

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def read(f):
    return json.loads(f.read_bytes())

def batch(rows):
    def t(k,dtype=torch.long):
        return torch.tensor([r[k] for r in rows],dtype=dtype)
    return [t('state',torch.float),t('candidates',torch.float),t('ids'),t('categories'),
            t('mask',torch.bool),yn.batch([r['yesno_v1'] for r in rows])]

def live(m,x):
    s,c,i,k,b,v=x
    return m.policy_distribution(s,c,i,categories=k,mask=b,yesno_v1=v)[0]

def risk_cases(root,rows,models):
    records=[]
    rejected=0
    synthetic=0
    pins={w['cond']['seed']:w['arms'] for w in map(json.loads,(root/'r91/pairs.jsonl').read_bytes().splitlines())}
    for r in rows:
        v=r['yesno_v1']
        tag=exposure(v,r['size'])
        if tag!='conditional':
            continue
        f=root/'r91/eval'/('R91'+r['k']+str(r['seed'])+'.json.gz')
        assert sha(f)==pins[r['seed']][r['k']]['sha']
        rec=json.loads(gzip.decompress(f.read_bytes()))
        w=rec['rows'][r['seq']]
        tx=rec['programs'][w['parent']-1]
        assert len(tx['before']['deck'])==r['size'] and w['yesno_v1']==v
        result=outcome(rec,w,tx)
        case=dict(seed=r['seed'],arm=r['k'],learner=r['learner'],seq=r['seq'],result=result)
        records.append(case)
        if result!='refresh_loss':
            continue
        q=tx['requests'][-1]
        u=rec['rows'][q['seq']]
        probs={k:float(live(m,batch([dict(u,yesno_v1=None)]))[0,0].exp()) for k,m in models.items()}
        assert abs(probs[r['k'] if r['learner'] else 'P']-u['prob'])<1e-5
        case.update(take=probs,search=q['seq'])
        # Mutations are independent in-memory copies. Never overwrite recorded evidence.
        for i in range(7):
            altered=deepcopy(tx)
            if i==0:altered['moves'][2][0]=-1
            if i==1:altered['paid']=[False]
            if i==2:altered['requests'][-1]['opt']=False
            if i==3:altered['returned']=True
            if i==4:altered['requests'][-1]['tx']=-1
            if i==5:next(m for m in altered['moves'] if m[1:]==['deck','clock'])[0]=-1
            if i==6:altered['after']['level'].pop()
            try:outcome(rec,w,altered)
            except ValueError:rejected+=1
            else:raise AssertionError(('accepted mutation',i))
        # Local synthetic receipt for a legal skip. No claim about future play.
        sim=deepcopy(rec)
        alt=sim['programs'][w['parent']-1]
        alt['requests'][-1]['answer']=[]
        rw=sim['rows'][q['seq']]
        rw.update(index=1,answer=[],selected=rw['menu'][1])
        alt['moves']=alt['moves'][:2]
        alt['cmd_windows'][-1]['end']=2
        alt['after']=deepcopy(alt['before'])
        for uid,src,dst in alt['moves']:
            alt['after'][src].remove(uid)
            alt['after'][dst].append(uid)
        alt['returned']=True
        assert outcome(sim,w,alt)=='skip'
        synthetic+=1
    assert Counter(i['result'] for i in records)==dict(refresh_loss=2,no_selection_request=2,decline=1)
    return dict(records=records,rejected=rejected,synthetic_skip=synthetic)

def gradients(model,base,x):
    targets=[model.category_head.weight,model.category_head.bias,model.state_encoder[0].weight,
             model.category_head.yesno_learned_v1]
    def grad(lp):
        g=torch.autograd.grad(lp[:,1].mean(),targets,allow_unused=True)
        return [float(t.norm()) if t is not None else 0 for t in g]
    a=grad(live(model,x))
    b=grad(isolated_logp(model,base,*x))
    assert a[0]>0 and a[2]>0 and b[:3]==[0,0,0] and b[3]>0
    assert all(t.grad is None for t in model.parameters())
    return dict(normal=a,isolated=b)

def verify(root):
    if not __debug__: raise RuntimeError('assertions required')
    torch.set_num_threads(1)
    f=root/'WS-AI-R92-review.zip'
    assert sha(f)=='ef57dcca37411b7d6d3f2257ecb9f87e93cd2c36c462f6949d5c64ed3316bf37'
    with zipfile.ZipFile(f) as a:
        manifest=json.loads(a.read('r92/manifest.json'))
    raw=root/'r92/offers.gz'
    assert sha(raw)==manifest['files']['offers.gz']
    for f,h in manifest['dependencies'].items():assert sha(Path(f))==h
    pins=read(root/'r91/plan.json')['pins']
    models={}
    for f,h in pins.items():
        assert sha(Path(f))==h
        if not f.endswith('.pt'):continue
        ck=arena.load_checkpoint(Path(f))
        m=arena.build_model_from_checkpoint(ck).eval()
        m.load_state_dict(ck['model'],strict=True)
        assert all(torch.isfinite(t).all() for t in m.parameters())
        for k,s in manifest['models'].items():
            if h==s:models[k]=m
    rows=list(map(json.loads,gzip.open(raw)))
    assert len(rows)==9968 and len({(r['seed'],r['k'],r['seq']) for r in rows})==len(rows)
    x=batch(rows)
    tag=[exposure(r['yesno_v1'],r['size']) for r in rows]
    sizes=[r['size'] for r in rows]
    flagged=torch.tensor([t in ('direct','conditional') for t in tag])
    groups=dict(ordinary=[r['kind']=='clock' and r['learner'] and not r['direct'] for r in rows],
                direct=[t=='direct' for t in tag],edge=[t=='conditional' for t in tag],
                converted=[bool(r.get('deploy')) and r['learner'] for r in rows],
                other=[r['kind']!='clock' for r in rows])
    assert [sum(b) for b in groups.values()]==[1650,102,5,332,6514]
    result=dict(models=manifest['models'],n=len(rows),groups={k:sum(v) for k,v in groups.items()})
    result['grad']=gradients(models['A2'],models['A'],[t[groups['ordinary']][:64] for t in x])
    with torch.no_grad():
        result['risk']=risk_cases(root,rows,models)
        fixed=[dict(r,yesno_v1=r['vector']) for r in read(root/'r70/points.json') if r['group']=='fixed' and r['tag']=='loss']
        assert len(fixed)==13
        fx=batch(fixed)
        controls={}
        for k,m in models.items():
            normal=live(m,x)
            assert torch.equal(normal,isolated_logp(m,m,*x))
            assert torch.equal(normal,isolated_logp(m,m,*x,deck_counts=sizes))
            err=max(abs(float(prob)-r['prob']) for prob,r in zip(normal[:,1].exp(),rows) if (r['k'] if r['learner'] else 'P')==k)
            assert err<1e-5
            controls[k]=err
        result['initial_exact']=controls
        for i,j in [('P','A'),('A','A2'),('P','A2')]:
            a,b=models[i],models[j]
            real=live(b,x)
            test=isolated_logp(b,a,*x)
            guarded=isolated_logp(b,a,*x,deck_counts=sizes)
            assert torch.equal(guarded[flagged],real[flagged])
            assert torch.equal(guarded[~flagged],test[~flagged])
            assert torch.equal(real[groups['other']],test[groups['other']])
            rev=[x[0],*[t.flip(1) for t in x[1:5]],x[5]]
            torch.testing.assert_close(test,isolated_logp(b,a,*rev).flip(1),atol=1e-6,rtol=0)
            start,observed,probe=[t[:,1].exp() for t in (live(a,x),real,test)]
            vals={k:[float(t[v].mean()) for t in (start,observed,probe)] for k,v in groups.items()}
            vals['guarded']={k:float(guarded[v,1].exp().mean()) for k,v in groups.items()}
            vals['fixed_max']=float(isolated_logp(b,a,*fx)[:,1].exp().max())
            assert vals['fixed_max']<0.05
            result[i+'_'+j]=vals
    for f,h in pins.items():assert sha(Path(f))==h
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    res=verify(args.root)
    with args.output.open('x') as f:json.dump(res,f,indent=2)
    print(res['groups'],res['P_A2'],res['grad'])
