"""Read-only observer on the pinned R66 Python engine; cannot emit training rows."""
import gzip, json, sys, hashlib
from pathlib import Path


def read(f):
    return json.loads(f.read_bytes())


def checked(f,h):
    data=f.read_bytes()
    assert hashlib.sha256(data).hexdigest()==h
    return data


def check(out):
    p=out.parent
    for k,h in read(out/'plan.json')['pins'].items():
        checked(p/k,h)
    for n,files in [(66,['branch.py','scan.py','diagnostic.py','plan.json']),
                    (74,['outcomes.json','plan.json','encoding.json','historical.jsonl'])]:
        pins={r['path']:r['sha256'] for r in read(p/f'WS-AI-R{n}.manifest.json')['files']}
        for name in files:
            checked(p/f'r{n}'/name,pins[name])


def stats(c):
    if c is None:return None
    return dict(uid=c.uid,card=c.id,slot=c.zone.name,base=c.card.power,
                static=c.static_bonus.get('power',0),timed=sum(v for k,v,_ in c.timed_bonuses if k=='power'),
                counter=c.counter_power,power=c.power(),pos=c.pos)


def watch(events,i):
    def hook(frame,event,arg):
        name=frame.f_code.co_name
        if name not in ('diagnostic','perform_attack','offer_encore'):return None
        if event!='line':return hook
        line=frame.f_lineno
        if name=='diagnostic':
            if line not in (129,141) or (line==141)!=(Path(frame.f_code.co_filename).parent.name=='r64'):return hook
            obj=frame.f_locals
            if obj['r']['seq']!=i:return hook
            eng=obj['eng']
            p=eng.gs.players[obj['seat']-1]
            active={}
            for t in eng.continuous:
                if t['source'] not in obj['req']['uids']:continue
                active.setdefault(t['source'],[]).append(t)
            # Keep only facts available at payment. Do not consult later sweeps.
            events.append(dict(kind='menu',seq=i,stage=[stats(c) for c in p.all_stage_cards()],
                continuous=active,blocks={c.uid:[[b.label,b.arg,b.body] for b in c.card.blocks] for c in p.all_stage_cards()}))
            return hook
        if line not in (771,833,1033,1039):return hook
        obj=frame.f_locals
        eng=obj['self']
        w=eng.rows[-1]
        if w['seq']<=i or w['turn']!=eng.rows[i]['turn']:return hook
        row=dict(seq=w['seq'],line=line,unit=stats(obj['card']))
        if name=='perform_attack':
            row.update(kind='mode' if line==771 else 'battle',mode=obj['mode'],defender=stats(obj['facing']))
            if line==833:
                assert row['unit']['power']==obj['atk_power'] and row['defender']['power']==obj['def_power']
                row.update(reversed=obj['reverse_attacker'],opp_reversed=obj['reverse_defender'])
        else:
            row.update(kind='offer' if line==1033 else 'answer',stock=obj['owner'].stock.size,
                       accepted=obj.get('accepted'))
        events.append(row)
        return hook
    return hook


def run(out):
    p=out.parent
    check(out)
    sys.path.insert(0,str(p/'r66'))
    import branch,rules
    assert Path(rules.__file__).resolve()==(p/'r74-ref-c02b9d8/trainer/sim/rules.py').resolve()
    branch.prepare()
    import runpy
    old=p/'r64/diagnostic.py'
    pin,=[e for e in read(p/'WS-AI-R64.manifest.json')['files'] if e['path']=='diagnostic.py']
    checked(old,pin['sha256'])
    collect64=runpy.run_path(str(old))['diagnostic']
    refs={}
    a=p/'r74'
    for j in read(a/'plan.json')['jobs']:
        s=j['seed']
        if s not in refs:
            rec=json.loads(gzip.decompress(checked(p/f'r64/raw/R64A{s}.json.gz',j['sha'])))
            refs[s]=rec
    tasks=[(s,r) for s,r in refs.items()]
    for j in map(json.loads,(a/'historical.jsonl').read_bytes().splitlines()):
        if j['seed']==6440390:
            tasks.append((j['seed'],json.loads(gzip.decompress(checked(a/f"historical/{j['seed']}-{j['uid']}.json.gz",j['raw_sha'])))))
    for s,ref in tasks:
        i=next(j['seq'] for j in read(a/'plan.json')['jobs'] if j['seed']==s)
        uid,=ref['rows'][i]['picked_uids']
        events=[]
        try:
            sys.settrace(watch(events,i))
            r=collect64(ref['job'],branch.db,branch.decks,branch.model,'A') if ref is refs[s] else branch.diagnostic(ref['job'],branch.db,branch.decks,branch.model,'alt',
                              dict(seq=i,alt=ref['rows'][i]['index']),refs[s]['rows'])
        finally:
            sys.settrace(None)
        with (out/'validated'/f'{s}-{uid}.json').open('x') as f:
            json.dump(dict(seed=s,uid=uid,events=events,errors=r['errors'],final=r.get('final')),f)
        assert not any(r['errors']) and r['terminated'] and not r['training_eligible'] and not r['actor_rows']
        assert r['final']==ref['final'] and r['winner']==ref['winner']
        for u,v in zip(json.loads(json.dumps(r['rows'])),ref['rows'],strict=True):
            assert all(u.get(k)==v.get(k) for k in ('before','after','before_rng','after_rng','moves','modes','answer','receipt','menu','mask','candidates')), (u['seq'],[k for k in u if u[k]!=v.get(k)])
        assert events[0]['kind']=='menu'
        print(s,uid,len(r['rows']),len(events),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
