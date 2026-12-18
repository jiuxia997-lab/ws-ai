"""Real-menu probability checks and synthetic feature collision, no game calls."""
from branches74 import *
from types import SimpleNamespace as NS
import torch, arena
sys.path.insert(0,str(Path('tools/r70_payment_risk').resolve()))
import risk


def synthetic():
    def frame(slots,poses):
        cards={u:NS(id='probe',uid=u,card=NS(color='',cat='H',traits=[]),
                    level=lambda:1,cost=lambda:0,power=lambda:1000,soul=lambda:1,
                    on_stage=True,pos=pos,zone=NS(name=slot))
               for u,slot,pos in zip([1,2],slots,poses)}
        req=dict(t='choose',meta='Pay: StageSend',amt=1,opt=False,uids=[1,2],p=1)
        acts=arena.enumerate_actions(NS(gs=NS(cards_by_uid=cards)),req)
        assert [a.target for a in acts]==[1,2] and all(a.slot is None for a in acts)
        return arena.encode_decision(req,acts,{'stage':['probe','','','probe','']},
            {'stage':['']*5},own_turn=True,first_turn=False,known=(0,0),colors=([],[]),
            facing=[None]*5,feature_schema_version=arena.FEATURE_SCHEMA_V2)
    a,b=frame(['left','leftback'],['Stand','Stand'])
    c,d=frame(['leftback','left'],['Stand','Stand'])
    assert torch.equal(a,c) and torch.equal(b,d) and torch.equal(b[0],b[1])
    _,e=frame(['left','leftback'],['Rest','Reverse'])
    assert torch.equal(e[0],e[1]) and not torch.equal(b,e)


@torch.inference_mode()
def run(x):
    torch.set_num_threads(1)
    p=x.parent
    synthetic()
    for f,h in read(p/'r69/plan.json')['pins'].items():
        assert sha(Path(f))==h
        if f.endswith('.pt'):
            raw=arena.load_checkpoint(Path(f))
            arena.build_model_from_checkpoint(raw).load_state_dict(raw['model'],strict=True)
    delta=read(p/'r70/delta.json')
    parent=p/'r69/B/run/checkpoints/r69_B_candidate.pt'
    assert sha(parent)==delta['parent_sha256']
    E=arena.build_model_from_checkpoint(arena.load_checkpoint(p/'r55/init.pt')).eval()
    B=arena.build_model_from_checkpoint(arena.load_checkpoint(parent)).eval()
    R=arena.build_model_from_checkpoint(arena.load_checkpoint(parent)).eval()
    risk.apply(R,torch.tensor(delta['delta'],dtype=torch.float64))
    outcomes=read(x/'outcomes.json')
    output=[]
    for j in read(x/'plan.json')['jobs']:
        s=j['seed']
        if any(r['seed']==s for r in output):continue
        ref=load(p/f'r64/raw/R64A{s}.json.gz',j['sha'])
        row=ref['rows'][j['seq']]
        req=row['choose_request']
        options=[next(t for t in outcomes if t['seed']==s and t['uid']==uid) for uid in req['uids']]
        for candidate,t in zip(row['candidates'],options,strict=True):
            assert candidate[13]==1 and candidate[14]==int(t['pos']!='Stand')
            assert abs(candidate[16]-int(t['pos']=='Stand')/3)<1e-6
            assert not any(candidate[arena.features.CARD_DIM+1:arena.features.CARD_DIM+6])
        def probs(m,rev):
            tensor=lambda k:torch.tensor([row[k][::-1] if rev else row[k]])
            prob=m.policy_distribution(torch.tensor([row['state']]),tensor('candidates'),tensor('ids'),
                categories=tensor('categories'),mask=tensor('mask'))[0][0].exp()
            return prob.flip(0) if rev else prob
        ps={}
        for name,m in [('E',E),('B',B),('R70',R)]:
            q=probs(m,False)
            assert torch.allclose(q,probs(m,True),atol=1e-6) and abs(q.sum().item()-1)<1e-6
            ps[name]=q.tolist()
        assert abs(ps['E'][row['index']]-row['prob'])<1e-6
        assert ps['B']==ps['R70']
        output.append(dict(seed=s,uids=req['uids'],prob=ps))
        print(s,[(t['uid'],round(e,4),round(b,4)) for t,e,b in zip(options,ps['E'],ps['B'])])
    with (x/'encoding.json').open('x') as f:json.dump(output,f,indent=2)


if __name__=='__main__':
    run(Path(sys.argv[1]))
