"""Isolated alternative StageSend selections. Original simulator and E only."""
from pathlib import Path
import sys, gzip, json, hashlib, traceback

def read(f):
    return json.loads(f.read_bytes())

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def load(f,h):
    assert sha(f)==h
    return json.loads(gzip.decompress(f.read_bytes()))

def freeze(x):
    p=x.parent
    files=['r64/pairs.jsonl','r69/plan.json','r70/delta.json']
    for n,names in [(66,['branch.py','diagnostic.py','scan.py','plan.json']),(73,['menus.json','traces.json'])]:
        manifest=read(p/f'WS-AI-R{n}.manifest.json')
        refs={f['path']:f['sha256'] for f in manifest['files']}
        for name in names:
            assert sha(p/f'r{n}'/name)==refs[name]
            files.append(f'r{n}/{name}')
    idx={q['cond']['seed']:q['arms']['A']['sha'] for q in map(json.loads,(p/'r64/pairs.jsonl').read_bytes().splitlines())}
    jobs=[]
    for q in read(p/'r73/menus.json'):
        if not q['missing'] or not q.get('outside_standing_front'):
            continue
        s=q['seed']
        rec=load(p/f'r64/raw/R64A{s}.json.gz',idx[s])
        i=q['seq']+1
        w=rec['rows'][i]
        req=w['choose_request']
        assert rec['rows'][i-1]['answer'] is True and req['meta']=='Pay: StageSend'
        assert w['t']=='choose' and w['source']=='model' and w['receipt'] and all(w['mask'])
        assert req['amt']==1 and not req['opt'] and req['uids'][w['index']]==q['paid']
        assert len(w['menu'])==len(set(req['uids'])) and sorted(set(req['uids'])-{q['paid']})==q['others']
        for uid in q['others']:
            jobs.append(dict(seed=s,seq=i,alt=req['uids'].index(uid),uid=uid,original=q['paid'],sha=idx[s]))
    assert len(jobs)==8 and len({j['seed'] for j in jobs})==4
    with (x/'plan.json').open('x') as f:
        json.dump(dict(base='eb527b7b6123041fa07b5c97c8c02344306f8d4a',jobs=jobs,
            pins={k:sha(p/k) for k in files},design='No new seeds. Use all alternatives once with R66 frozen E, compare original accepted branch through next turn first prompt plus descriptive terminal. Primary non-standing-front alternative vs original, paired per seed. Require attack recovery in all four without lower mean survivor count or higher mean paid encore stock per seed, and missing public input before considering opt-in encoding only. No policy updates. No promotion.'),f,indent=2)

def run(x):
    p=x.parent
    plan=read(x/'plan.json')
    for name,h in plan['pins'].items():
        assert sha(p/name)==h
    sys.path.insert(0,str(p/'r66'))
    import branch
    branch.prepare()
    (x/'historical').mkdir()
    with (x/'historical.jsonl').open('x') as out:
        for j in plan['jobs']:
            s=j['seed']
            path=x/'historical'/f"{s}-{j['uid']}.json.gz"
            result=dict(**j,valid=False)
            try:
                src=load(p/f'r64/raw/R64A{s}.json.gz',j['sha'])
                r=branch.diagnostic(src['job'],branch.db,branch.decks,branch.model,'alt',j,src['rows'])
                with gzip.open(path,'xt') as f:
                    json.dump(r,f,separators=(',',':'))
                result.update(raw_sha=sha(path),errors=r['errors'])
                assert r['terminated'] and not r['truncated'] and not any(r['errors'])
                assert not r['training_eligible'] and not r['actor_rows']
                w,=[t for t in r['rows'] if t['source']=='intervention']
                assert w['seq']==j['seq'] and w['answer']==[j['alt']] and w['receipt']
                assert w['choose_request']['uids'][j['alt']]==j['uid']
                result['valid']=True
            except Exception:
                result['exception']=traceback.format_exc()
            print(json.dumps(result),file=out,flush=True)
            print(s,j['uid'],result['valid'],str(result.get('errors'))[:120])

if __name__=='__main__':
    {'freeze':freeze,'run':run}[sys.argv[2]](Path(sys.argv[1]))
