"""Patch the archived diagnostic harness in memory, never the engine."""
from plan76 import *
import inspect
import traceback


def harness(branch):
    src=inspect.getsource(branch.diagnostic)
    def replace(old,new):
        nonlocal src
        assert src.count(old)==1
        src=src.replace(old,new)
    replace("if r['seq']==pick.get('seq'):","if r['seq'] in pick['override']:")
    replace("j=pick[mode]", "j=pick['override'][r['seq']]")
    replace("require(r[key]==ref[key], 'prefix '+key)",
            "require(r[key]==(ref['natural'][key] if key=='index' and 'natural' in ref else ref[key]), 'prefix '+key)")
    namespace=dict(inspect.unwrap(branch.diagnostic).__globals__)
    exec(src,namespace)
    return namespace['diagnostic']


def observe(i,events):
    target=None
    def hook(frame,event,arg):
        nonlocal target
        if frame.f_code.co_name!='perform_attack':return None
        if event!='line' or frame.f_lineno not in (771,822,824,833):return hook
        obj=frame.f_locals
        eng=obj['self']
        if frame.f_lineno==771 and eng.rows[-1]['seq']==i:
            target=frame
        if target is not frame:return hook
        a=obj['card']
        d=obj['facing']
        if frame.f_lineno==771:
            events.update(uid=a.uid,defender=d.uid,mode=obj['mode'],power=a.power(),def_power=d.power(),
                          soul=a.soul(),def_level=d.level(),pos=d.pos)
        elif frame.f_lineno==822:
            events.update(amount=obj['dmg'],offset=len(eng.gs.moves))
        elif frame.f_lineno==824:
            moves=eng.gs.moves[events['offset']:]
            events.update(packet=moves,dealt=sum(src=='damage' and dst=='clock' for _,src,dst in moves),
                          canceled=any(src=='damage' and dst=='wr' for _,src,dst in moves))
        else:
            events.update(battle=[obj['atk_power'],obj['def_power']],reversed=obj['reverse_attacker'],
                          defender_reversed=obj['reverse_defender'])
        return hook
    return hook


def play(out):
    p=out.parent
    plan=read(out/'plan.json')
    assert all(sha(p/f)==h for f,h in plan['pins'].items())
    sys.path.insert(0,str(p/'r66'))
    import branch,rules
    assert Path(rules.__file__).resolve()==(p/'r74-ref-c02b9d8/trainer/sim/rules.py').resolve()
    branch.prepare()
    diag=harness(branch)
    (out/'raw').mkdir()
    with (out/'index.jsonl').open('x') as f:
        for j in plan['jobs']:
            ref=record(p,j)
            i=j['seq']
            rows=ref['rows']
            for toggle in (False,True):
                events={}
                tag=f"{j['seed']}-{j['uid']}-{i}-{int(toggle)}"
                item=dict(tag=tag,job=j,toggle=toggle,events=events,valid=False)
                try:
                    override={i:rows[i]['index']^int(toggle)}
                    if not j['original']:
                        override[j['pay']]=rows[j['pay']]['index']
                    try:
                        sys.settrace(observe(i,events))
                        r=diag(ref['job'],branch.db,branch.decks,branch.model,'mode',dict(override=override),rows)
                    finally:
                        sys.settrace(None)
                    path=out/'raw'/(tag+'.json.gz')
                    with gzip.open(path,'xt',compresslevel=1) as stream:
                        json.dump(r,stream,separators=(',',':'))
                    item['sha']=sha(path)
                    item['errors']=r['errors']
                    assert r['terminated'] and not r['truncated'] and not any(r['errors'])
                    assert not r['training_eligible'] and not r['actor_rows']
                    assert [u['seq'] for u in r['rows'] if u['source']=='intervention']==sorted(override)
                    w=r['rows'][i]
                    pay=r['rows'][j['pay']]
                    assert pay['receipt'] and pay['picked_uids']==[j['uid']] and pay['answer']==rows[j['pay']]['answer']
                    assert w['receipt'] and w['modes']==[[j['attacker'],j['slot'],w['answer'],'Rest']]
                    assert events['mode']==w['answer'] and events['uid']==j['attacker']
                    assert (w['answer']!=j['mode'])==toggle
                    assert w['natural']['prob']==rows[i]['prob']
                    if not toggle:
                        assert r['final']==ref['final'] and r['winner']==ref['winner']
                        for a,b in zip(r['rows'],rows,strict=True):
                            assert all(a[k]==b[k] for k in ('answer','before','after','moves','modes','receipt'))
                    item['valid']=True
                except Exception:
                    item['exception']=traceback.format_exc()
                print(json.dumps(item),file=f,flush=True)
                print(tag,item['valid'],str(item.get('errors'))[:90],flush=True)


if __name__=='__main__':
    play(Path(sys.argv[1]))
