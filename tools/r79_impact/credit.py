"""Shared-action credit diagnostics. Never pool heterogeneous branch labels."""
from impact import *
import statistics
p=root.parent
mean=statistics.mean

def exposure():
    data=src/'A/data'
    assert sha(data/'manifest.json')==read(src/'A/audit/independent_audit_manifest.json')['manifest_sha256']
    summary=defaultdict(Counter)
    for e in read(data/'manifest.json')['episodes']:
        f=data/e['dataset_path']
        assert sha(f)==e['dataset_sha256']
        r=read(f)
        assert r['meta']['seat']==e['seat']
        turn=Counter()
        for w in r['transitions']:
            if w['decision_type']!='main_action':continue
            menu=w['menu']
            assert all(w['action_mask'])
            kind=menu[w['action']][0]
            offered=set(a[0] for a in menu)
            for name in offered:
                c=summary[e['learner_deck']+'.'+name]
                c.update(offered=1,selected=int(kind==name))
                if kind==name:
                    turn[name]=1
                    c.update(positive=int(w['advantage']>0),adv=w['advantage'],abs_adv=abs(w['advantage']))
            if kind=='pass' and 'play_char' in offered:
                summary[e['learner_deck']+'.pass']['has_char']+=1
        for k in turn:summary[e['learner_deck']+'.'+k]['episodes']+=1
    return summary

def branches(models):
    rows=[]
    for q in map(json.loads,(p/'r62/branches.jsonl').read_bytes().splitlines()):
        if q['kind']=='mirror':continue
        pick=q['pick']
        records=[]
        for a in ['hi','lo']:
            f=p/f"r62/raw/{q['seed']}-{q['kind']}-{a}.json"
            assert sha(f)==q['results'][a]['sha'] and q['results'][a]['valid']
            r=read(f)
            w=r['rows'][pick['seq']]
            assert w['receipt'] and w['index']==pick[a] and r['terminated'] and not r['truncated']
            records.append(w)
        w,z=records
        assert all(w[k]==z[k] for k in ('before','before_rng','menu','state','categories','mask','ids','candidates'))
        scores=score(models,[w])
        vals={k:float(np.log(arr[0,pick['hi']])-np.log(arr[0,pick['lo']])) for k,arr in scores.items()}
        assert all(math.isfinite(a) for a in vals.values())
        rows.append(dict(seed=q['seed'],kind=q['kind'],seq=pick['seq'],gap=vals,
                         outcome=q['results']['hi']['win']-q['results']['lo']['win']))
    assert len(rows)==144
    return rows

def offers(models):
    labels=read(p/'r71/labels.json')
    fixed=[q for q in read(p/'r70/points.json') if q['group']=='fixed']
    for q in fixed:q['yesno_v1']=q['vector']
    scores=score(models,fixed)
    lut={(q['seed'],q['seq']):{k:float(v[i,1]) for k,v in scores.items()} for i,q in enumerate(fixed)}
    result=[]
    for q in labels:
        vals=lut.pop((q['seed'],q['seq']))
        assert abs(q['risk']-vals['P'])<1e-6
        result.append(dict(seed=q['seed'],seq=q['seq'],kind=q['kind'],reason=q['reason'],
                           deployed=q['deployed'],short=q['short'],win=q['win'],prob=vals))
    assert len(result)==93 and len(lut)==13
    return dict(nonlethal=result,lethal={k:[v[k] for v in lut.values()] for k in models})

@torch.inference_mode()
def run_credit():
    torch.set_num_threads(1)
    check()
    models={k:arena.build_model_from_checkpoint(arena.load_checkpoint(ck if k=='P' else candidate(k))).eval() for k in 'PAB'}
    out=dict(branches=branches(models),offers=offers(models),training=exposure())
    with (root/'credit.json').open('x') as f:json.dump(out,f,indent=2)

if __name__=='__main__':run_credit()
