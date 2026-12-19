"""Stratified R83 diagnostics. Pair only policies from the same held condition."""
from inspect84 import *
import numpy as np
import torch,arena
sys.path.insert(0,str(Path('tools/r70_payment_risk').resolve()))
import risk

games=list(map(json.loads,(out/'verified.jsonl').read_bytes().splitlines()))
arms=[g for g in games if g['held']]
cells=['TT','TX','XT','XX']
rng=np.random.default_rng(845601)
def interval(obs,draws):
    return [float(obs),*np.quantile(draws,[.025,.975]).tolist()]
def summarize(gs):
    counts=sum((Counter(g['m']) for g in gs),Counter())
    return dict(n=len(gs),wins=sum(g['win'] for g in gs),counts=counts,
                first=[sum(g['win'] for g in gs if g['first']==f) for f in [True,False]])
def draw(a):
    return a[rng.integers(0,len(a),(10000,len(a)))].mean(axis=1)

def diagnostics():
    data={};matrix=[];dist=[]
    fields=['win','attacks','received','earned','spent','deploy','front_wr','wr_front']
    for cell in cells:
        gs=[g for g in arms if g['code']==cell]
        data[cell]={k:summarize([g for g in gs if g['k']==k]) for k in keys}
        stats=[]
        for seat in (1,2):
            for first in (True,False):
                paired=[[g for g in gs if g['seat']==seat and g['first']==first and g['k']==k] for k in keys]
                assert len(paired[0])==(16 if cell[0]==cell[1] else 64)
                rows=[]
                for triple in zip(*paired,strict=True):
                    assert len({g['seed'] for g in triple})==1
                    rows.append([[g['win']]+[g['m'].get('me_'+f,0)-g['m'].get('op_'+f,0) for f in fields[1:]] for g in triple])
                stats.append(np.array(rows))
        matrix.append(np.mean([a.mean(0) for a in stats],0))
        dist.append(np.mean([draw(a) for a in stats],0))
    contrasts={}
    for key,coef in dict(T_vs_switch=[1,-1,0,0],X_vs_switch=[0,0,1,-1],
        change_own_to_X=[-.5,-.5,.5,.5],change_opponent_to_X=[-.5,.5,-.5,.5],
        interaction=[1,-1,-1,1],T_vs_X=[0,1,0,0],X_vs_T=[0,0,1,0],
        T_vs_T=[1,0,0,0],X_vs_X=[0,0,0,1]).items():
        m=np.tensordot(coef,matrix,axes=1)
        draws=np.tensordot(coef,dist,axes=1)
        contrasts[key]={label:{f:interval(value[i],sim[:,i]) for i,f in enumerate(fields)}
            for label,value,sim in [(k,m[j],draws[:,j]) for j,k in enumerate(keys)]+[('B-P',m[2]-m[0],draws[:,2]-draws[:,0])]}
    train={}
    for k in 'PA':
        for mode in ['selfplay','heuristic']:
            gs=[g for g in games if not g['held'] and g['mode']==mode and g['k']==k]
            assert len(gs)==256
            train[k+mode]={cell:summarize([g for g in gs if g['code']==cell]) for cell in ['TX','XT']}
            if mode=='selfplay':
                strata=[]
                for cell in ['TX','XT']:
                    for seat in (1,2):
                        for first in (True,False):
                            y=np.array([g['win'] if cell=='TX' else 1-g['win'] for g in gs
                              if g['code']==cell and g['first']==first and g['seat']==seat])
                            assert len(y)==32
                            strata.append(y)
                train[k+mode]['T_win']=interval(np.mean(strata),np.mean([draw(a) for a in strata],0))
    return dict(cells=data,contrasts=contrasts,training=train)

@torch.inference_mode()
def risk_check():
    torch.set_num_threads(1)
    for name,h in read(src/'plan.json')['pins'].items():
        if name.endswith('.pt'):
            assert sha(Path(name).read_bytes())==h
            raw=arena.load_checkpoint(Path(name))
            arena.build_model_from_checkpoint(raw).load_state_dict(raw['model'],strict=True)
    fixed=[r for r in read(root/'r70/points.json') if r['group']=='fixed']
    sample=[(g,q) for g in games for q in g['risks']]
    data=[q['input'] for g,q in sample]+fixed
    tag=np.array([q['lethal'] for g,q in sample]+[r['vector'][4:6]==[3,6] and r['vector'][9]==1 for r in fixed])
    assert sum(tag[len(sample):])==13
    check={}
    for k in keys:
        f=root/'r78-replay/A.pt' if k=='P' else src/k/'run/checkpoints'/('r83_'+k+'_candidate.pt')
        assert sha(f.read_bytes())==read(src/'frozen.json')['pins'][k]
        model=arena.build_model_from_checkpoint(arena.load_checkpoint(f)).eval()
        logodds=risk.logits(model,data)
        y=logodds.sigmoid().numpy()
        err=max(abs(y[i]-q['probability']) for i,(g,q) in enumerate(sample) if g['k']==k)
        assert err<2e-6
        stats={'max_error':float(err)}
        for name,mask in [('live',np.arange(len(tag))<len(sample)),('fixed',np.arange(len(tag))>=len(sample))]:
            for label,t in [('lethal',tag),('other',~tag)]:
                vals=y[mask&t]
                stats[name+'_'+label]=[len(vals),float(vals.mean()),float(vals.max())]
        assert stats['fixed_lethal'][2]<.05
        assert abs(stats['fixed_lethal'][1]-read(src/('risk'+k+'.json'))['mean'])<1e-6
        returned=[i+len(sample) for i,v in enumerate(fixed) if v['tag']=='returned']
        assert len(returned)==21
        stats['fixed_nonlethal_clock']=float(y[returned].mean())
        # For known binary offers each category has one candidate. Compute
        # the head contribution on the same encoded states without any weights edit.
        enc=model.state_encoder(torch.tensor([v['state'] for v in data]))
        head=model.category_head
        centered=head(enc)-head.bias
        base=(centered[:,arena.CATEGORY_INDEX['yesno_accept']]-
              centered[:,arena.CATEGORY_INDEX['yesno_decline']]).double()
        ids=np.flatnonzero(tag[:len(sample)])
        stats['live_logodds']=[float(z[ids].mean()) for z in (logodds,base,logodds-base)]
        stats['lethal_term']=float(head.yesno_learned_v1[-1])
        stats['incident']=float(y[next(i for i,(g,q) in enumerate(sample) if g['seed']==8351180 and q['seq']==200)])
        check[k]=stats
    for i in [True,False]:
        check['held' if i else 'rollout']={k:dict(Counter('paid' if q['paid'] else 'declined'
             for g,q in sample if g['held']==i and g['k']==k and q['lethal'])) for k in keys}
    return check
if __name__=='__main__':
    assert __debug__
    result=diagnostics()
    result['risk']=risk_check()
    with (out/'analysis.json').open('x') as w:json.dump(result,w,indent=2)
    print('PASS',len(games))
