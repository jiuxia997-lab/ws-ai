"""Freeze only pre-existing attack-mode requests from R74."""
import gzip,hashlib,json,sys
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(p,j):
    f=p/j['path']
    assert sha(f)==j['sha']
    return json.loads(gzip.decompress(f.read_bytes()))


def freeze(x):
    p=x.parent
    a=p/'r74'
    pins={}
    for n,files in [(66,['branch.py','scan.py','diagnostic.py','plan.json']),
                     (74,['outcomes.json','plan.json','historical.jsonl']),
                     (75,['ablation.json','plan.json'])]:
        refs={f['path']:f['sha256'] for f in read(p/f'WS-AI-R{n}.manifest.json')['files']}
        for name in files:
            assert sha(p/f'r{n}'/name)==refs[name]
            pins[f'r{n}/{name}']=refs[name]
    for k in ['r69/plan.json','r70/delta.json','r74-ref-c02b9d8/trainer/sim/rules.py']:
        pins[k]=sha(p/k)
    hist=list(map(json.loads,(a/'historical.jsonl').read_bytes().splitlines()))
    jobs=[]
    for arm in read(a/'outcomes.json'):
        s,u=arm['seed'],arm['uid']
        payment=next(z for z in hist if z['seed']==s)
        if arm['original']:
            h=payment['sha']
            path=f'r64/raw/R64A{s}.json.gz'
        else:
            h=next(z['raw_sha'] for z in hist if z['seed']==s and z['uid']==u)
            path=f'r74/historical/{s}-{u}.json.gz'
        job=dict(seed=s,uid=u,pay=payment['seq'],path=path,sha=h,original=arm['original'])
        r=record(p,job)
        assert r['rows'][job['pay']]['picked_uids']==[u]
        for attacker,slot,mode,i in arm['modes']:
            w=r['rows'][i]
            assert w['t']=='attack_mode' and w['source']=='model' and w['answer']==mode
            assert [m[0] for m in w['menu']]==['frontal','side'] and w['mask']==[True,True]
            assert w['modes']==[[attacker,slot,mode,'Rest']]
            jobs.append(dict(**job,seq=i,mode=mode,attacker=attacker,slot=slot))
    assert len(jobs)==14
    with (x/'plan.json').open('x') as f:
        json.dump(dict(base='7a768800b5de6a4891b2051326121820ede62539',pins=pins,jobs=jobs,
            design='All R74 two-mode windows; replay original and toggle one only. Keep all, no retries for outcomes. Compare direct packet and turn to next turn prompt. Probe +1 side logit if current power <= facing power and no soul loss, probabilities from E. Compare seed-balanced attacker survival, enemy survival, damage and resources. Only consider optional features if at least 2 distinct affected seeds, strict survival gain, no per-affected-seed cost to damage, stock, paid encore or opposing survivors. No training or automatic production changes.'),f,indent=2)


if __name__=='__main__':
    freeze(Path(sys.argv[1]))
