from benefit import *
from rank import describe
sys.path.insert(0,str(Path('tools/r70_payment_risk').resolve()))
import risk
import torch
import arena
import copy

root=Path(sys.argv[1])
p=root.parent
torch.set_num_threads(1)
rows=read(root/'labels.json')
b=p/'r70'
points=[q for q in read(b/'points.json') if q['group']=='fixed']
scores={(q['seed'],q['seq']):q for q in read(b/'scores.json') if q['group']=='fixed'}
delta=read(b/'delta.json')
parent=p/'r69/B/run/checkpoints/r69_B_candidate.pt'
assert sha(parent)==delta['parent_sha256'] and sha(b/'points.json')==delta['points_sha256']
for name,h in read(p/'r69/plan.json')['pins'].items():
    f=Path(name)
    assert sha(f)==h
    if name.endswith('.pt'):
        raw=arena.load_checkpoint(f)
        arena.build_model_from_checkpoint(raw).load_state_dict(raw['model'],strict=True)
model=arena.build_model_from_checkpoint(arena.load_checkpoint(parent)).eval()
# Only pre-decision inputs. No observed outcomes are passed to policy_distribution.
for mode in ('base','risk'):
    if mode=='risk':
        risk.apply(model,torch.tensor(delta['delta'],dtype=torch.float64))
    inputs=[{k:q[k] for k in ('state','candidates','ids','mask','categories','vector')} for q in points]
    prob=risk.logits(model,inputs).sigmoid().tolist()
    error=max(abs(y-scores[q['seed'],q['seq']][mode]) for y,q in zip(prob,points,strict=True))
    print(mode,'max error',error)
    assert error<1e-6
    if mode=='risk':
        danger=[y for y,q in zip(prob,points) if scores[q['seed'],q['seq']]['lethal']]
        assert len(danger)==13 and max(danger)<.05
        print('lethal retained',sum(danger)/13)
assert len(rows)==93 and sum(r['short'] is not None for r in rows)==92
assert all(not scores[r['seed'],r['seq']]['lethal'] for r in rows)
assert all(r['deployed'] is None for r in rows if r['short'] is None)
assert all(r['uid'] is None for r in rows if r['reason']=='condition_miss')
assert any(r['children'] and r['uid'] is None for r in rows)
assert all([r['uid'],'hand','wr'] in r['pay'] for r in rows if r['reason']=='same_discard')
r=next(r for r in rows if r['kind']=='discard' and r['uid'] is not None)
t=json.loads(gzip.decompress((p/f"r64/raw/R64A{r['seed']}.json.gz").read_bytes()))['programs'][r['tx']-1]
for case in ('uid','gap','index'):
    q=copy.deepcopy(t)
    if case=='uid':
        next(m for m in q['moves'] if m[2]=='hand')[0]=-1
    elif case=='gap':
        q['cmd_windows'][1]['start']+=1
    else:
        next(u for u in q['requests'] if u['pc']==3)['answer']=[-1]
    try:primary(q,r['kind'],r['pay'])
    except AssertionError:continue
    raise ValueError(case)
seeds={r['seed'] for r in rows}
checks=[describe([r for r in rows if r['seed']!=s]) for s in sorted(seeds)]
for k in ['primary','different','deploy','scarcity','attacks','win']:
    vals=[d[k]['risk']['rank'] for d in checks if 'risk' in d[k]]
    print('omit one seed',k,len(vals),min(vals),max(vals))
print('PASS')
