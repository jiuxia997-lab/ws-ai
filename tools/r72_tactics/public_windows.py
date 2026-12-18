"""Frozen R71 inputs. Future instance identity is only read by label code."""
from pathlib import Path
import gzip
import hashlib
import json
import sys


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def public(state, vector, score, own, opening, phase):
    known, stock, hand, stage, level, clock, cost, discard, sacrifice, damage = vector[:10]
    assert known and not (level==3 and clock==6 and damage)
    slots = state[16:21]
    enemy = state[21:24][::-1]
    assert sum(slots)==stage and all(x in (0,1) for x in slots+enemy)
    assert abs(state[2]*15-min(stock,15))<1e-5 and abs(state[3]*12-min(hand,12))<1e-5
    front = 3-sum(slots[:3])
    back = 2-sum(slots[3:])
    open_lanes = sum((1-a)*(1-b) for a,b in zip(slots[:3],enemy))
    # A forecast before resolution: no actual sacrificed slot, trigger or draw.
    left = [stock-cost, hand-discard, stage-sacrifice]
    assert min(left)>=0
    main = int(own and phase=='Main')
    capacity = min(front,1) if opening else front
    scales = [1,10,10,5,3,6,10,1,1,1,1,1,1,1,9,1]
    return dict(control=state+[min(n/d,1) for n,d in zip(vector,scales,strict=True)]+[score],
                slots=[front/3,back/2,open_lanes/3,int(front==0)],
                budget=[min(n/d,1) for n,d in zip(left,(10,10,5))]
                       +[int(n==0) for n in left]+[int(clock+damage>=7)],
                opportunity=[main, main*capacity/3,main*open_lanes/3,
                             main*int(front>0 and left[0]>0),main*int(front>0 and left[1]==0)])


def labels(q,rows):
    if q['short'] is None:
        return {}
    i=q['seq']
    end=next(r['seq'] for r in rows[i+1:] if r['turn']==rows[i]['turn']+1)
    uid=q['uid']
    deployed=attacked=False
    for r in rows[i:end]:
        for u,src,dst in r['moves']:
            if uid is not None and u==uid and src=='hand' and dst in ('left','mid','right','leftback','rightback'):
                deployed=True
        if deployed and any(m[0]==uid for m in r['modes']):
            attacked=True
    assert int(deployed)==q['deployed']
    return dict(attack=q['short']['attacks'],deploy=int(deployed),converted=int(attacked),
                hand=q['short']['hand'],stock=q['short']['stock'],stage=q['short']['stage'])


def extract(root):
    p=root.parent
    for k,h in read(root/'plan.json')['pins'].items():
        assert sha(p/k)==h
    for n,files in [(70,['delta.json','points.json','scores.json']),(71,['labels.json'])]:
        pins={r['path']:r['sha256'] for r in read(p/f'WS-AI-R{n}.manifest.json')['files']}
        for f in files:
            assert sha(p/f'r{n}'/f)==pins[f]
    idx={v['cond']['seed']:v['arms']['A']['sha'] for v in
         map(json.loads,(p/'r64/pairs.jsonl').read_bytes().splitlines())}
    inputs={(r['seed'],r['seq']):r for r in read(p/'r70/points.json') if r['group']=='fixed'}
    scores={(r['seed'],r['seq']):r for r in read(p/'r70/scores.json') if r['group']=='fixed'}
    data=[]
    for q in read(p/'r71/labels.json'):
        s,i=q['seed'],q['seq']
        path=p/f'r64/raw/R64A{s}.json.gz'
        assert sha(path)==idx[s]
        rec=json.loads(gzip.decompress(path.read_bytes()))
        w=rec['rows'][i]
        z=inputs[s,i]
        assert z['state']==w['state'] and q['risk']==scores[s,i]['risk']
        assert w['seat']==rec['job']['seat'] and w['phase'] in ('Main','Attack','Climax','Encore')
        own=(w['seat']==rec['job']['first'])==(w['turn']%2==1)
        features=public(z['state'],z['vector'],q['risk'],own,w['turn']==1,w['phase'])
        outcomes=labels(q,rec['rows'])
        data.append(dict(seed=s,seq=i,kind=q['kind'],features=features,
                         outcomes=dict(win=q['win'],**outcomes)))
    assert len(data)==93 and len({r['seed'] for r in data})==47
    assert len({(r['seed'],r['kind']) for r in data})==93
    with (root/'windows.json').open('x') as f:
        json.dump(data,f)


if __name__=='__main__':
    extract(Path(sys.argv[1]))
