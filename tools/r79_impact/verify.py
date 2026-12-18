"""Reconcile findings with archived inputs and verify retained risk."""
from parent import *
from collections import Counter
from statistics import mean

def verify():
    conditions=check()
    p=root.parent
    refs={}
    for n,files in [('62',['branches.jsonl']),('70',['points.json','delta.json']),
                    ('71',['labels.json']),('78-data',['r78-replay/A.pt','r78-replay/A/data/manifest.json',
                                                       'r78-replay/A/audit/independent_audit_manifest.json']),
                    ('78-final',['r78-replay/frozen.json','r78-replay/pairs.jsonl'])]:
        paths={q['path']:q['sha256'] for q in read(p/f'WS-AI-R{n}.manifest.json')['files']}
        for name in files:
            f=(p if n.startswith('78') else p/('r'+n))/name
            assert sha(f)==paths[name]
            refs[f.relative_to(p).as_posix()]=paths[name]
    for name,digest in read(p/'r69/plan.json')['pins'].items():
        if not name.endswith('.pt'):continue
        assert sha(Path(name))==digest
        obj=arena.load_checkpoint(Path(name))
        arena.build_model_from_checkpoint(obj).load_state_dict(obj['model'],strict=True)
    h=read(root/'plan.json')
    assert sha(Path(__file__).with_name('parent.py'))==h['runner']
    assert sha(ck)==h['parent'] and sha(src/'frozen.json')==h['frozen']
    idx=list(map(json.loads,(root/'parent.jsonl').read_bytes().splitlines()))
    assert [r['cond'] for r in idx]==conditions and all(r['valid'] for r in idx)
    assert all(not r['audit']['training_eligible'] for r in idx)
    assert all(sha(root/'eval'/("R79P%d.json.gz"%r['cond']['seed']))==r['sha'] for r in idx)
    d=read(root/'impact.json')
    for k in 'AB':
        counts=Counter((g['P'],g[k]) for g in d['games'])
        w=d['wins'][k+'.all']
        assert sum(counts.values())==512 and w['flips']==[counts[0,1],counts[1,0]]
        assert w['wins']==read(src/'stats.json')['all'][k]
        assert not any(g['first'][k]=='same' and g['P']!=g[k] for g in d['games'])
        assert sum(d['menus'][k+'.'+name]['n'] for name in ('tuizi','xingta'))==d['menus'][k+'.all']['n']
    credit=read(root/'credit.json')
    for k,t in credit['offers']['lethal'].items():
        orig=read(src/('risk_pre.json' if k=='P' else 'risk_post.json'))['A' if k=='P' else k]
        assert len(t)==13 and max(t)<.05 and abs(mean(t)-orig['mean'])<1e-6
    for deck in ('tuizi','xingta'):
        assert sum(v['selected'] for k,v in credit['training'].items() if k.startswith(deck))==credit['training'][deck+'.pass']['offered']
    for k,table in read(root/'planning.json').items():
        for name in ('use_act','play_event'):
            assert table[name]==sum(v for a,v in table.items() if a.startswith(name+'_last_'))+table.get(name+'_used',0)
    print('PASS',refs)
    print('Parent audit actor rows',sum(r['audit']['actor_count'] for r in idx))

if __name__=='__main__':verify()
