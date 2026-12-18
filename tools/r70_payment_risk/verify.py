from risk import *
from extract import outcome
out=Path(sys.argv[1])
rows=read(out/'points.json')
scores=read(out/'scores.json')
train=[r for r in rows if r['group']=='train' and r['tag'] in ('loss','returned')]
test=[r for r in rows if r['group']!='train']
assert not {r['seed'] for r in train}.intersection(r['seed'] for r in test)
assert not {tuple(r['state']) for r in train}.intersection(tuple(r['state']) for r in test)
assert len(rows)==len(scores)
for r,s in zip(rows,scores):
    assert all(r[k]==s[k] for k in ['seed','seq','tag','group'])
    if r['tag'] in ('loss','returned'):
        assert s['lethal']==(r['tag']=='loss')
    if not s['clock']:
        assert s['base']==s['risk']
    if s['lethal']:
        assert 0<s['risk']<.05
    elif s['clock']:
        assert abs(s['base']-s['risk'])<.01
rec=dict(terminated=True,reward=-1,rows=[dict(parent=1)])
tx=dict(moves=[[1,'stock','wr'],[1,'wr','clock'],[2,'clock','level']],id=1,paid=[True],returned=False)
assert outcome(rec,dict(answer=True),tx)=='loss'
assert outcome(rec,dict(answer=False),tx)=='declined'
for bad in [dict(tx,id=2),dict(tx,paid=[]),dict(tx,moves=tx['moves'][:2]),dict(tx,moves=tx['moves'][1:])]:
    assert outcome(rec,dict(answer=True),bad)=='unverified'
for bad in [dict(rec,terminated=False),dict(rec,reward=1)]:
    assert outcome(bad,dict(answer=True),tx)=='unverified'
for bad in [test[:1], [r for r in train if r['tag']=='returned'], [dict(train[0],tag='declined')]]:
    try:fit(torch.zeros(len(bad)),bad)
    except AssertionError:continue
    raise RuntimeError('bad training subset')
for f,h in read(out.parent/'r69/plan.json')['pins'].items():
    if not f.endswith('.pt'):continue
    assert sha(Path(f))==h
    raw=arena.load_checkpoint(Path(f))
    m=arena.build_model_from_checkpoint(raw)
    m.load_state_dict(raw['model'],strict=True)
    assert all(torch.isfinite(t).all() for t in m.state_dict().values())
print('PASS: split, outcome evidence, negative controls, probability boundaries, M3/E/R68 strict reload')
