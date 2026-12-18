"""Bounded offline auxiliary supervision on the existing learned_v1 head."""
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
import arena
import yesno_policy as yn
from extract import read, sha


@torch.no_grad()
def logits(model, rows):
    result = []
    for i in range(0,len(rows),256):
        batch = rows[i:i+256]
        def t(k):
            return torch.tensor([r[k] for r in batch])
        lp = model.policy_distribution(t('state'), t('candidates'), t('ids'),
            categories=t('categories'), mask=t('mask'), yesno_v1=yn.batch([r['vector'] for r in batch]))[0]
        assert lp.shape==(len(batch),2) and torch.isfinite(lp).all()
        result.append(lp[:,1]-lp[:,0])
    return torch.cat(result).double()


def fit(initial, rows, indicator=True):
    assert all(r['group']=='train' and r['tag'] in ('loss','returned') for r in rows)
    v = yn.batch([r['vector'] for r in rows])
    assert (v[:,9]==1).all()
    death = torch.tensor([r['tag']=='loss' for r in rows])
    assert death.any() and (~death).any()
    # Exact additive basis of yesno_policy.adjust for clock and lethal.
    design = torch.stack([v[:,9], (v[:,4]==3)&(v[:,5]==6)&indicator],dim=1).double()
    delta = torch.zeros(2,dtype=torch.float64,requires_grad=True)
    target = initial[~death].sigmoid().detach()
    for _ in range(2000):
        score = initial + design @ delta
        loss = (F.softplus(score[death]).mean()
                + 10*F.binary_cross_entropy_with_logits(score[~death],target)
                + .0001*delta.square().sum())
        grad, = torch.autograd.grad(loss,delta)
        assert torch.isfinite(grad).all()
        with torch.no_grad():
            delta.sub_(.25*grad)
    return delta.detach()


def apply(model, delta):
    with torch.no_grad():
        param = model.category_head.yesno_learned_v1
        assert param.numel()==20 and torch.isfinite(delta).all()
        param[9].add_(delta[0])
        param[-1].add_(delta[1])


def run(out):
    torch.set_num_threads(1)
    p = out.parent
    pins = read(out/'plan.json')['pins']
    for f,h in pins.items():
        assert sha(p/f)==h
    parents = read(p/'r69/plan.json')['pins']
    for f,h in parents.items():
        assert sha(Path(f))==h
        if f.endswith('.pt'):
            arena.build_model_from_checkpoint(arena.load_checkpoint(Path(f))).eval()
    parent = p/'r69/B/run/checkpoints/r69_B_candidate.pt'
    digest = read(p/'r69/frozen.json')['pins']['B']
    assert sha(parent)==digest
    def load():
        return arena.build_model_from_checkpoint(arena.load_checkpoint(parent)).eval()
    rows = read(out/'points.json')
    train = [r for r in rows if r['group']=='train' and r['tag'] in ('loss','returned')]
    assert len(train)==179 and sum(r['tag']=='loss' for r in train)==8
    m = load()
    initial = logits(m,train)
    deltas = {k:fit(initial,train,k=='risk') for k in ['clock_only','risk']}
    artifact = dict(parent_sha256=digest,features='learned_v1',indices=[9,19],
                    delta=deltas['risk'].tolist(),points_sha256=sha(out/'points.json'),
                    production=False)
    with (out/'delta.json').open('x') as f:
        json.dump(artifact,f)
    base = logits(m,rows)
    preds = dict(base=base.sigmoid())
    for k,delta in deltas.items():
        candidate = load()
        if k=='risk':
            delta = torch.tensor(read(out/'delta.json')['delta'],dtype=torch.float64)
        apply(candidate,delta)
        names = [n for n,t in m.state_dict().items() if not torch.equal(t,candidate.state_dict()[n])]
        assert names==['category_head.yesno_learned_v1']
        s = logits(candidate,rows)
        v = yn.batch([r['vector'] for r in rows])
        lethal = (v[:,9]==1)&(v[:,4]==3)&(v[:,5]==6)
        assert (s-base-v[:,9].double()*delta[0]-lethal.double()*delta[1]).abs().max()<2e-5
        assert torch.equal(s[v[:,9]==0],base[v[:,9]==0])
        preds[k] = s.sigmoid()
    result = []
    for i,r in enumerate(rows):
        v=r['vector']
        result.append(dict(**{k:r[k] for k in ('seed','seq','deck','group','tag','kind','win','hand') if k in r},
                           clock=v[9],lethal=bool(v[9] and v[4:6]==[3,6]),
                           **{k:float(pred[i]) for k,pred in preds.items()}))
    with (out/'scores.json').open('x') as f:
        json.dump(result,f)
    assert sha(parent)==digest and all(sha(Path(f))==h for f,h in parents.items())
    print({k:d.tolist() for k,d in deltas.items()})


if __name__=='__main__':
    run(Path(sys.argv[1]))
