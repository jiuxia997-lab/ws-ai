"""Counterfactual integrity, observation and frozen-policy sensitivity checks."""
from plan76 import *
from math import isclose
import torch,arena
sys.path.insert(0,str(Path('tools/r70_payment_risk').resolve()))
import risk


@torch.no_grad()
def verify(x):
    p=x.parent
    torch.set_num_threads(1)
    for f,h in read(p/'r69/plan.json')['pins'].items():
        assert sha(Path(f))==h
        if f.endswith('.pt'):
            raw=arena.load_checkpoint(Path(f))
            arena.build_model_from_checkpoint(raw).load_state_dict(raw['model'],strict=True)
    delta=read(p/'r70/delta.json')
    parent=p/'r69/B/run/checkpoints/r69_B_candidate.pt'
    assert sha(parent)==delta['parent_sha256']
    E=arena.build_model_from_checkpoint(arena.load_checkpoint(p/'r55/init.pt')).eval()
    R=arena.build_model_from_checkpoint(arena.load_checkpoint(parent)).eval()
    risk.apply(R,torch.tensor(delta['delta'],dtype=torch.float64))
    idx=list(map(json.loads,(x/'index.jsonl').read_bytes().splitlines()))
    result=[]
    for k,q in enumerate(read(x/'paired.json')):
        j=q['job']
        e=q['pre']
        r=record(p,j)
        w=r['rows'][j['seq']]
        c=torch.tensor([w['candidates']])
        dim=arena.features.CARD_DIM
        assert w['categories']==[arena.CATEGORY_INDEX['attack_front'],arena.CATEGORY_INDEX['attack_side']]
        assert torch.equal(c[0,:,dim-8:dim-6],torch.eye(2))
        for pos,value in [(2,min(e['power'],12000)/12000),(3,min(e['soul'],6)/6),
                          (dim+8,max(0,e['def_level'])/4),(dim+9,min(16000,e['def_power'])/16000)]:
            assert torch.allclose(c[0,:,pos],torch.full((2,),float(value)),atol=1e-6)
        changes={}
        for name,m in [('E',E),('R70',R)]:
            def prob(v,rev=False):
                def field(a):
                    t=torch.tensor([w[a]])
                    return t.flip(1) if rev else t
                lp,cat,within,_=m.policy_distribution(torch.tensor([w['state']]),v.flip(1) if rev else v,
                     field('ids'),categories=field('categories'),mask=field('mask'))
                assert within.abs().max()<1e-6
                return lp.exp()[0,0 if rev else 1].item()
            orig=prob(c)
            if name=='E':
                assert abs(orig-q['side'])<1e-6
            assert abs(orig-prob(c,True))<1e-6
            item={'side':orig}
            for key,pos,value in [('power',2,1.),('facing',dim+9,1.),('level',dim+8,.75),('soul',3,1.)]:
                mutated=c.clone()
                mutated[:,:,pos]=value
                assert not torch.equal(c,mutated)
                item[key]=abs(prob(mutated)-orig)
            changes[name]=item
        for z in idx[2*k:2*k+2]:
            assert z['job']==j
            path=x/'raw'/(z['tag']+'.json.gz')
            assert sha(path)==z['sha']
            rec=json.loads(gzip.decompress(path.read_bytes()))
            row=rec['rows'][j['seq']]
            assert row['selected']==row['menu'][row['index']] and row['mask'][row['index']]
            assert row['selected'][0]==row['answer']==z['events']['mode']
            packet=z['events']['packet']
            moves=[m for u in rec['rows'][j['seq']:] for m in u['moves']]
            assert not packet or any(moves[l:l+len(packet)]==packet for l in range(len(moves)))
            assert rec['rows'][j['pay']]['moves'][0][0]==j['uid']
            assert rec['rows'][j['pay']]['moves'][0][-1]=='wr'
        result.append(dict(seed=j['seed'],paid=j['uid'],seq=j['seq'],**changes))
    for name in ('E','R70'):
        print(name,{k:max(t[name][k] for t in result) for k in ['power','facing','level','soul']})
    with (x/'sensitivity.json').open('x') as f:
        json.dump(result,f,indent=2)


if __name__=='__main__':
    verify(Path(sys.argv[1]))
