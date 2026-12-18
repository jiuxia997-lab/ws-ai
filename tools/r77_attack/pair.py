"""R77. Run freeze in current tree and run in pinned R64-compatible checkout."""
import sys, json, gzip, traceback
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'r76_attack_mode'))
from plan76 import sha, read, record
from observe76 import observe


def freeze(x):
    p = x.parent
    src = p/'r64/pairs.jsonl'
    counts = Counter()
    jobs = []
    for line in src.read_bytes().splitlines():
        a = json.loads(line)
        c = a['cond']
        seed = c['seed']
        j = dict(path=f'r64/raw/R64A{seed}.json.gz', sha=a['arms']['A']['sha'],
                 seed=seed, deck=c['learner_deck'])
        if sum(n for key,n in counts.items() if key[0]==j['deck']) == 16:
            continue
        r = record(p,j)
        for w in r['rows']:
            if w['t']!='attack_mode' or w['source']!='model':
                continue
            v = w['candidates'][0]
            level = round(4*v[98])
            if level <= 0:
                continue
            key = (j['deck'], min(level,2), round(v[2]*12000)>round(v[99]*16000))
            if counts[key] >= 4:
                continue
            counts[key] += 1
            jobs.append(dict(j, seq=w['seq'], level=level, ahead=key[-1]))
            break
    assert len(jobs)==len({j['seed'] for j in jobs})==32
    pins = {f:sha(p/f) for f in ('r64/pairs.jsonl','r66/branch.py','r66/diagnostic.py',
                                 'r55/init.pt','r74-ref-c02b9d8/trainer/sim/rules.py')}
    assert pins['r74-ref-c02b9d8/trainer/sim/rules.py']==read(p/'r76/plan.json')['pins']['r74-ref-c02b9d8/trainer/sim/rules.py']
    plan = dict(jobs=jobs,pins=pins, script=sha(Path(__file__)),
                criteria='Require exact reference and prefix. Encode only reproducible directional '
                         'damage loss and conditional reversal risk in both decks. No win claim. '
                         'Separate terminal, canceled and trigger exceptions. No updates.')
    with (x/'plan.json').open('x') as f:
        json.dump(plan,f,indent=2)


def trace(i,e):
    base = observe(i,e)
    def hook(frame,event,arg):
        if frame.f_code.co_name!='perform_attack':
            return None
        base(frame,event,arg)
        if event=='line' and frame.f_lineno in (775,851,854) and 'uid' in e:
            d = frame.f_locals
            if d['card'].uid==e['uid'] and 'finished' not in e:
                if frame.f_lineno==775:
                    e['modifier']=d['soul_modifier']
                elif frame.f_lineno==851:
                    e['post_reverse']=[str(d[k].pos) for k in ('card','facing')]
                else:
                    e['finished']=True
        return hook
    return hook


def run(x):
    p=x.parent
    plan=read(x/'plan.json')
    assert plan['script']==sha(Path(__file__))
    assert all(sha(p/k)==v for k,v in plan['pins'].items())
    sys.path.insert(0,str(p/'r66'))
    import branch,rules
    assert Path(rules.__file__).resolve()==(p/'r74-ref-c02b9d8/trainer/sim/rules.py').resolve()
    branch.prepare()
    (x/'raw').mkdir()
    with (x/'index.jsonl').open('x') as log:
        for j in plan['jobs']:
            ref=record(p,j)
            i=j['seq']
            rows=ref['rows']
            for n in (0,1):
                e={}
                tag=f"{j['seed']}-{n}"
                item=dict(job=j,tag=tag,events=e,valid=False)
                try:
                    try:
                        sys.settrace(trace(i,e))
                        r=branch.diagnostic(ref['job'],branch.db,branch.decks,branch.model,
                                            'arm',dict(seq=i,arm=n),rows)
                    finally:
                        sys.settrace(None)
                    path=x/'raw'/(tag+'.json.gz')
                    with gzip.open(path,'xt',compresslevel=1) as stream:
                        json.dump(r,stream,separators=(',',':'))
                    item['sha']=sha(path)
                    item['errors']=r['errors']
                    assert r['terminated'] and not r['truncated'] and not any(r['errors'])
                    assert not r['training_eligible'] and not r['actor_rows']
                    assert [w['seq'] for w in r['rows'] if w['source']=='intervention']==[i]
                    w=r['rows'][i]
                    assert w['receipt'] and w['answer']==e['mode']==('frontal','side')[n]
                    assert w['modes']==[[e['uid'],rows[i]['modes'][0][1],w['answer'],'Rest']]
                    assert e['def_level']==j['level'] and e['modifier']==-n*j['level']
                    assert e['dealt']==(0 if e['canceled'] else max(0,e['amount']))
                    end=i
                    if n==rows[i]['index']:
                        assert r['final']==ref['final'] and r['winner']==ref['winner']
                        assert len(r['rows'])==len(rows)
                        end=len(rows)
                    assert all(a[k]==b[k] for a,b in zip(r['rows'][:end],rows[:end],strict=True)
                               for k in ('answer','before','after','moves','modes','receipt'))
                    item['valid']=True
                except Exception:
                    item['exception']=traceback.format_exc()
                print(json.dumps(item),file=log,flush=True)
                print(tag,item['valid'],str(item.get('errors'))[:130],flush=True)
                if not item['valid'] and j==plan['jobs'][0]:
                    return


if __name__=='__main__':
    assert __debug__
    {'freeze':freeze,'run':run}[sys.argv[2]](Path(sys.argv[1]))
