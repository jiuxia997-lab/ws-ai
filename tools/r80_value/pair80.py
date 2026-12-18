"""R80 paired continuations, isolated from all training paths."""
from common80 import *
from concurrent.futures import ProcessPoolExecutor
import inspect, traceback, random, itertools

def freeze():
    pool=read(x/'pool.json')
    rng=random.Random(805001)
    rng.shuffle(pool)
    jobs=[]
    for order in ('first','second'):
        groups=defaultdict(list)
        for j in pool:
            if j['order']==order:groups[j['card']].append(j)
        assert len(groups)==5
        for group in sorted(groups.values(),key=len):
            chosen=[]
            for j in group:
                if any(k['seed']==j['seed'] for k in jobs):continue
                jobs.append(j);chosen.append(j)
                if len(chosen)==6:break
            assert len(chosen)==6
    assert len(jobs)==len({j['seed'] for j in jobs})==60
    pins={str(f.relative_to(p)):sha(f) for f in [ck,p/'r66/diagnostic.py',source/'parent.jsonl',x/'pool.json']}
    plan=dict(jobs=jobs,pins=pins,base=8051000,trials=16,runner=sha(Path(__file__)),
            protocol='Independent groups 0..7 and 8..15. Same frozen state, deck and common future policy/reshuffle seeds per pair. First legal substitution only. Complete pairs only, no replacements. Primary sign of mean terminal win difference per half. Need >=20 independent nonzero pairs of signs, >=2/3 agreement, one-sided exact p<.05 against 50% and positive association beyond constant direction by one-sided Fisher p<.05. Require independently verified execution and public predictive generalization before adding loss. Secondary resource outcomes descriptive only.')
    with (x/'plan.json').open('x') as f:json.dump(plan,f,indent=2)

def observe(eng,r):
    player=eng.gs.players[r['seat']-1]
    a=r['answer']
    r['anchor']=dict(programs=len(eng.programs),start=len(eng.gs.moves),
        zones=gate.ec.area(player),stats=gate.ec.attributes(player))
    if a['kind']=='use_act':
        source=player.stage[a['slot']].top
        block=eng.supported_main_act(player,source,a['ability'])
        assert source.uid==a['uid'] and block is not None
        r['anchor'].update(cost=block.arg,body=[l.strip() for l in block.body],pos=source.pos)
    elif a['kind']=='play_event':
        c=eng.gs.cards_by_uid[r['selected'][1]]
        assert c.zone is player.hand
        r['anchor'].update(cost=c.cost())
    else:assert a['kind']=='pass'

def prepare():
    global model,db,decks,diag
    torch.set_num_threads(1)
    sys.path.insert(0,str(p/'r66'))
    import diagnostic
    game=Path(os.environ['WS_GAME_ROOT'])
    db=cards.CardDB(game/'Weiss Schwarz_Data/StreamingAssets/Cards')
    decks=arena.load_decks(db,game,['tuizi','xingta'])
    model=arena.build_model_from_checkpoint(arena.load_checkpoint(ck)).eval()
    code=inspect.getsource(diagnostic.diagnostic)
    anchor='                r["answer"] = ans'
    assert code.count(anchor)==1
    code=code.replace(anchor,anchor+'''
                if r.get('intervention'):
                    observe(eng,r)
                    rng_learn.manual_seed(pick['continuation'])
                    eng.rng.seed(pick['continuation']+1000003)
                    r['future_rng']=rng_hash(rng_learn)
                    r['shuffle_rng']=digest(eng.rng.getstate())
''')
    ns=dict(inspect.unwrap(diagnostic.diagnostic).__globals__,observe=observe)
    exec(code,ns)
    diag=ns['diagnostic']

def arm(item):
    j,n,seed=item
    ref=original(j)
    i=j['seq']
    rows=ref['rows']
    assert rows[i]['selected'][0]=='pass' and rows[i]['menu'][j['idx']]==j['menu']
    out=dict(job=j,n=n,seed=seed,arms={})
    for mode in ('stop','use'):
        tag=f"{j['seed']}-{n}-{mode}"
        result=dict(tag=tag,ok=False)
        out['arms'][mode]=result
        try:
            pick=dict(seq=i,stop=j['pass_idx'],use=j['idx'],continuation=seed)
            r=diag(ref['job'],db,decks,model,mode,pick,rows)
            file=x/'raw'/(tag+'.json.gz')
            with gzip.open(file,'xt',compresslevel=1) as f:json.dump(r,f,separators=(',',':'))
            result.update(sha=sha(file),errors=r['errors'])
            assert r['terminated'] and not r['truncated'] and not r['actor_rows'] and not r['training_eligible']
            assert not any(r['errors'])
            assert [w['seq'] for w in r['rows'] if w['source']=='intervention']==[i]
            w=r['rows'][i]
            assert w['receipt'] and w['index']==pick[mode] and w['selected']==rows[i]['menu'][pick[mode]]
            assert w['mask'][w['index']] and all(w[k]==rows[i][k] for k in ('turn','seat','before','before_rng','after_rng','menu','mask','ids','state','categories','candidates'))
            result.update(ok=True,win=int(r['winner']==j['seat']),before=w['before'],rng=w['future_rng'],shuffle=w['shuffle_rng'])
        except Exception:
            result['exception']=traceback.format_exc()
    return out

if __name__=='__main__':
    assert __debug__
    if sys.argv[2]=='freeze':freeze()
    else:
        plan=read(x/'plan.json')
        assert sha(Path(__file__))==plan['runner'] and all(sha(p/f)==h for f,h in plan['pins'].items())
        (x/'raw').mkdir()
        items=[(j,n,plan['base']+n*100+i) for n in range(plan['trials']) for i,j in enumerate(plan['jobs'])]
        with (x/'index.jsonl').open('x') as f,ProcessPoolExecutor(14,initializer=prepare) as workers:
            for i,r in enumerate(workers.map(arm,items),1):
                print(json.dumps(r),file=f,flush=True)
                if i%60==0:print(i,flush=True)
