"""Development-only paired CPU benchmark. Each pool imports its own pinned tree."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter as now, process_time

import psutil

BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
OUT = BASE/"perf02-e2e"
ROOT = Path(__file__).resolve().parents[1]
SMOKE = BASE/"r174/gate_r_a8_retest_8779d86/smoke"
PATHS = dict(serial=BASE/"perf02/reference",batch=ROOT)
ORDER = [("serial","batch"),("batch","serial"),("batch","serial"),("serial","batch")]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path,obj):
    with path.open("x",encoding="utf8") as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False,separators=(",",":"))


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def signature(obj):
    return sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def schedule():
    assert digest(SMOKE/"plan.json")=="6b04c6ff778c800e4211ad7f193b7990ba8d160f2b462b79c55e75ad64052a5c"
    specs = read(SMOKE/"plan.json")["games"]
    assert [(s[0],s[4],s[5]) for s in specs]==[
        (seed,p,"raw") for seed in range(1749000000,1749000008) for p in (1,2)]
    return specs


def preflight():
    m = read(SMOKE/"manifest.json")
    assert all(os.environ.get(k)==v for k,v in m["env"].items())
    assert all(digest(Path(k))==v for t in ("definitions","weights") for k,v in m[t].items())
    for mode,path in PATHS.items():
        commit = "426a1d7" if mode=="serial" else "a053b67"
        assert not subprocess.check_output(["git","diff","--name-only",commit,"--","trainer/sim",
                                            "trainer/python","tools/r174*.py","decks/ch07"],cwd=path)
        if mode=="serial":
            assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=path).decode().startswith(commit)
        assert all(digest(path/"decks/ch07"/f"{k}.txt")==v for k,v in m["decks"].items())
    return dict(schedule=schedule(),weights=m["weights"],env=m["env"],decks=m["decks"],
                definitions=signature(m["definitions"]),order=ORDER,tool=digest(Path(__file__)))


def lane():
    return dict(menus=[],answers=[],inputs=[])


def target(eng):
    return getattr(eng,"_perf_lane",trace["actual"])


def menu(acts):
    return signature([vars(a) for a in acts or []])


def count(kind,size,batched):
    scope = ("outside" if current is None else
             ("probe" if current["reverse"] else "search")+"/"+current["kind"])
    path = "batch" if batched else "scalar"
    metrics[scope+"/"+kind+"/"+path][size] += 1
    if current is not None and mode_name=="batch" and not batched:
        raise RuntimeError("unexpected scalar branch inference")


def hook(model,batched):
    policy = model.policy_distribution
    critic = model.critic.forward

    def actor(*args,**kwargs):
        size = (args[0] if args else kwargs["states"]).size(0)
        t = now()
        result = policy(*args,**kwargs)
        meter["actor_s"] += now()-t
        count("actor",size,batched)
        item = current if current is not None else trace["actual"]
        for i in range(size):
            item["policy"].append(sha256(b"".join(t[i].numpy().tobytes() for t in result[:3])).hexdigest())
        return result

    def value(x):
        count("critic",x.size(0),batched)
        return critic(x)

    model.policy_distribution = actor
    model.critic.forward = value


def instrument(model):
    original = run.CheckedSearch
    restore = run.ls.reconstruct_game_state
    enumerate_actions = run.a.enumerate_actions
    observe = run.a.observe
    answer = run.a.ArenaDriver.answer
    search_step = run.search_step

    def reconstruct(*args):
        gs,eng,p = restore(*args)
        zones = [[[(c.uid,c.id,c.face_up) for c in z.cards]
                  for z in (*q.zones.values(),*q.stage.values())] for q in gs.players]
        item = lane()
        item.update(seed=args[-1],world=signature((zones,gs.rng.getstate(),eng.rng.getstate())))
        eng._perf_lane = item
        current["worlds"].append(item)
        return gs,eng,p

    def actions(eng,req,*args,**kwargs):
        acts = enumerate_actions(eng,req,*args,**kwargs)
        target(eng)["menus"].append([req["t"],menu(acts)])
        return acts

    def observe_menu(eng,req,acts,**kwargs):
        result = observe(eng,req,acts,**kwargs)
        target(eng)["inputs"].append([req["t"],menu(acts),sha256(result[0].numpy().tobytes()).hexdigest()])
        if current is not None and model is not None and not kwargs.get("state_only"):
            arrivals.append(now())
        return result

    def record(driver,req,ans):
        target(driver.eng)["answers"].append([req["p"],req["t"],ans])
        return ans

    def scalar_answer(driver,req):
        return record(driver,req,answer(driver,req))

    def step(eng,req,acts,*args):
        result = search_step(eng,req,acts,*args)
        trace["actual"]["answers"].append([req["p"],req["t"],result])
        return result

    run.search_step = step
    run.ls.reconstruct_game_state = reconstruct
    run.a.enumerate_actions = actions
    run.a.observe = observe_menu
    run.a.ArenaDriver.answer = scalar_answer
    hook(run._MODEL,False)
    if model is not None:
        import world_batch as wb
        hook(model,True)

        class Batch(wb.WorldBatch):
            def answer(self,driver,req,audit):
                ans = yield from super().answer(driver,req,audit)
                return record(driver,req,ans)

            def policy(self,requests):
                start = now()
                before = meter["actor_s"]
                if requests:
                    meter["wait_sum_s"] += sum(start-t for t in arrivals)
                    meter["wait_n"] += len(arrivals)
                    arrivals.clear()
                    metrics["waves"][len(requests)] += 1
                    if len(requests)==1:
                        metrics["tail"][current["kind"]] += 1
                result = super().policy(requests)
                meter["pack_dispatch_s"] += now()-start-(meter["actor_s"]-before)
                return result

        class Parent(wb.BatchSearchMixin,original):
            def __init__(self,*args,**kwargs):
                kwargs.setdefault("k_det", 6)
                kwargs.setdefault("max_cands", 5)
                super().__init__(*args,**kwargs)
                self.batch = Batch(model,batch_values=True)
    else:
        Parent = original

    class Checked(Parent):
        def select_action(self,frame,result):
            global current
            current = dict(decision=frame["decision"],kind=frame["t"],reverse=self.reverse,worlds=[],policy=[])
            trace["roots"].append(current)
            try:
                result = super().select_action(frame,result)
                current["policy"].sort()
                return result
            finally:
                current = None

    if model is not None and hasattr(run, "WorldChecked"):
        run.WorldChecked = Checked
    # Fixed-root replay calls CheckedSearch directly on both historical trees.
    run.CheckedSearch = Checked

def init(mode,sync):
    global run,mode_name,barrier,loaded
    mode_name,barrier = mode,sync
    path = PATHS[mode]
    sys.path[:0] = [str(path/"trainer/sim"),str(path/"tools")]
    import r174_audit_livesearch_v4 as run
    assert run.REPO.resolve()==path.resolve()
    assert all(Path(m.__file__).resolve().is_relative_to(path) for m in (run.a,run.ls,run.g,run.wire))
    start = now()
    load_policy = run.wire.load_policy

    def timed_load(*args,**kwargs):
        tick = now()
        net = load_policy(*args,**kwargs)
        loaded["policy_s"] = now()-tick
        return net

    loaded = dict(pid=os.getpid(),root=str(path))
    run.wire.load_policy = timed_load
    run._init_worker(str(run.CHAMP_CKPT))
    assert run.torch.get_num_threads()==1 and run._MODEL.feature_schema_version==3
    assert run.POLICIES["v4"]["k"]==6 and run.POLICIES["v4"]["max_cands"]==5
    assert run.torch.__version__=="2.15.0+cpu"
    loaded["init_s"] = now()-start
    tick = now()
    model = None
    if mode=="batch":
        import world_batch
        model = world_batch.cpu_model(run._MODEL)
    loaded["copy_s"] = now()-tick
    instrument(model)


def reset():
    global current,trace,metrics,meter,arrivals
    current = None
    trace = dict(actual=dict(lane(),policy=[]),roots=[])
    metrics = defaultdict(Counter)
    meter = Counter()
    arrivals = []


def ready(i):
    barrier.wait(timeout=120)
    return loaded


def game(number):
    spec = schedule()[number]
    reset()
    barrier.wait(timeout=120)
    begin,cpu = now(),process_time()
    row = run.play(spec)
    end = now()
    stats = dict(pid=os.getpid(),begin=begin,end=end,cpu=process_time()-cpu,
                 peak=psutil.Process().memory_info().peak_wset,meter=meter,calls=metrics)
    path = OUT/mode_name/f"{number:02}.json"
    save(path,dict(row=row,trace=trace,stats=stats))
    assert not row["errors"] and row["ended"] and not row["truncated"],row.get("trace",row["errors"])
    assert len(trace["actual"]["answers"])==row["steps"]
    assert not arrivals
    return stats["pid"]


def validate_trace(data):
    row,record = data["row"],data["trace"]
    primary = [r for r in record["roots"] if not r["reverse"]]
    probes = [r for r in record["roots"] if r["reverse"]]
    events = [e for e in row["events"] if "info" in e]
    assert len(primary)==len(events)
    assert len(probes)==sum("isolation" in e for e in events)
    assert row["ended"] and row["winner"] in (0,1) and not row["errors"] and not row["truncated"]
    assert len(record["actual"]["answers"])==len(row["events"])==row["steps"]
    for e,ans in zip(row["events"],record["actual"]["answers"],strict=True):
        assert [e["seat"],e["kind"]]==ans[:2] and e["source"] in ("model","forced","prior","searched")
    for e,r in zip(events,primary,strict=True):
        assert e["decision"]==r["decision"] and e["kind"]==r["kind"]
        assert len(e["branches"])==(6*len(e["proposed"]) if e["info"]["searched"] else 0)
        for branch,w in zip(e["branches"],r["worlds"],strict=True):
            assert branch["applied"] and "error" not in branch and branch["seed"]==w["seed"]
            assert len(w["answers"])==branch["steps"]
            for ans,src in zip(w["answers"],branch["answers"],strict=True):
                assert ans[:2]==src[:2] and src[2] in ("model","forced")
        if "isolation" in e:
            probe = next(x for x in probes if x["decision"]==r["decision"])
            groups = [r["worlds"][i:i+6] for i in range(0,len(r["worlds"]),6)]
            assert probe["worlds"]==[w for group in reversed(groups) for w in group]
            assert probe["policy"]==r["policy"]


def compare(i):
    pair = [read(OUT/m/f"{i:02}.json") for m in PATHS]
    for data in pair:
        assert data["row"]["spec"]==schedule()[i]
        validate_trace(data)
        del data['row']['seconds']
        for e in data["row"]["events"]:
            if "info" in e:
                del e["info"]["elapsed_ms"]
    a,b = pair
    for j,(x,y) in enumerate(zip(a["row"]["events"],b["row"]["events"],strict=True)):
        assert x==y,(i,j,x["kind"],"event")
    assert a["row"]==b["row"],(i,"row")
    for x,y in zip(a["trace"]["roots"],b["trace"]["roots"],strict=True):
        assert x==y,(i,x["decision"],x["kind"],"root")
    assert a["trace"]==b["trace"],(i,"actual")

    def samples(item):
        return {k.rsplit("/",1)[0]:sum(int(size)*count for size,count in v.items())
                for k,v in item["stats"]["calls"].items() if "/" in k}
    assert samples(a)==samples(b)


def smoke(mode):
    init(mode,None)
    import benchmark_live_search_v4 as ref
    for item in ref.roots()[50:55]:
        reset()
        with run.torch.inference_mode():
            ref.search(item)
        assert trace["roots"][0]["worlds"] and not arrivals
    print(mode,"five fixed roots passed")


def execute(modes, resume):
    assert set(modes)==set(PATHS) and len(modes)==2
    manifest = preflight()
    first = 1 if resume else 0
    suffix = '_resume' if resume else ''
    if resume:
        old = read(OUT/'manifest.json')
        assert {k:v for k,v in old.items() if k!='tool'} == {
            k:v for k,v in json.loads(json.dumps(manifest)).items() if k!='tool'}
        for i in range(4):
            compare(i)
    assert not any((OUT/m/f'{n:02}.json').exists() for m in modes for n in range(first*4,16))
    save(OUT/f'manifest{suffix}.json',manifest)
    pools = {}
    ctx = mp.get_context("spawn")
    syncs = {}
    for m in modes:
        (OUT/m).mkdir(exist_ok=resume)
        syncs[m] = ctx.Barrier(4)
        pools[m] = ProcessPoolExecutor(4,mp_context=ctx,initializer=init,initargs=(m,syncs[m]))
    try:
        for m in modes:
            start = now()
            info = list(pools[m].map(ready,range(4)))
            assert len({x["pid"] for x in info})==4
            save(OUT/m/f"init{suffix}.json",dict(wall=now()-start,workers=info))
        for block,order in enumerate(ORDER):
            if block < first:
                continue
            indices = range(4*block,4*block+4)
            for m in order:
                tick = now()
                pids = list(pools[m].map(game,indices))
                save(OUT/m/f"block{block}.json",dict(wall=now()-tick,pids=pids))
                print(block,m,now()-tick,flush=True)
            for i in indices:
                compare(i)
            print("exact",block,flush=True)
    finally:
        for m in modes:
            tick = now()
            pools[m].shutdown()
            save(OUT/m/f"shutdown{suffix}.json",dict(wall=now()-tick))


def summary():
    from statistics import mean, median
    from math import ceil

    def distribution(xs):
        values = sorted(xs)
        return dict(mean=mean(xs),p50=median(xs),p95=values[ceil(.95*len(xs))-1],
                    p99=values[ceil(.99*len(xs))-1],total=sum(xs))

    def network(hist):
        n = sum(hist.values())
        rows = sum(k*v for k,v in hist.items())
        return dict(calls=n,samples=rows,mean=rows/n,coverage=1-hist[1]/rows,hist=hist)

    def stats(mode):
        path = OUT/mode
        starts = [read(path/name) for name in ('init.json','init_resume.json')]
        workers = [w for init in starts for w in init['workers']]
        startup = sum(x['wall'] for x in starts)
        shutdown = sum(read(path/name)['wall'] for name in ('shutdown.json','shutdown_resume.json'))
        blocks = [read(path/f'block{i}.json')['wall'] for i in range(4)]
        wall = startup+shutdown+sum(blocks)
        pure = 0
        cpu = 0
        peaks = []
        rows = []
        counters = defaultdict(Counter)
        timings = Counter()
        games = []
        for i in range(16):
            item = read(path/f'{i:02}.json')
            st = item['stats']
            if i%4==0:
                block = []
            block.append(st)
            if i%4==3:
                assert len(set(v['pid'] for v in block))==4
                pure += max(v['end'] for v in block)-min(v['begin'] for v in block)
            cpu += st['cpu']
            peaks.append(st['peak'])
            timings.update(st['meter'])
            for key,h in st['calls'].items():
                if key=='tail':
                    counters[key].update(h)
                else:
                    counters[key].update({int(k):v for k,v in h.items()})
            row = item['row']
            rows.append(row)
            games.append(dict(spec=row['spec'],seconds=row['seconds'],steps=row['steps'],winner=row['winner']))
        events = [e for row in rows for e in row['events']]
        roots = [e for e in events if e['source']=='searched']
        times = [e['info']['elapsed_ms'] for e in roots]
        branches = [b for e in roots for b in e['branches']]
        kinds = sorted({e['kind'] for e in roots})
        windows = {}
        for k in kinds:
            evs = [e for e in roots if e['kind']==k]
            windows[k] = dict(searches=len(evs),ms=distribution([e['info']['elapsed_ms'] for e in evs]))
            for name in ('actor','critic'):
                hist = sum((h for key,h in counters.items() if key.startswith(f'search/{k}/{name}/')),Counter())
                windows[k][name] = network(hist)
        nets = {}
        for scope in ('search','probe','outside','branches','all'):
            nets[scope] = {}
            for name in ('actor','critic'):
                hist = Counter()
                for key,h in counters.items():
                    if '/'+name+'/' not in key:
                        continue
                    if scope=='all' or (scope=='branches' and not key.startswith('outside/')) or key.startswith(scope+'/'):
                        hist.update(h)
                nets[scope][name] = network(hist)
        if mode=='batch':
            assert all('/scalar' not in k or k.startswith('outside/') for k in counters)
            assert nets['branches']['actor']['samples']==timings['wait_n']
            assert all(x['actor']['coverage']>0 and x['critic']['coverage']>0 for x in windows.values())
        return dict(wall=wall,init=[x['wall'] for x in starts],policy=mean(w['policy_s'] for w in workers),
                    worker_init=mean(w['init_s'] for w in workers),copy=mean(w['copy_s'] for w in workers),
                    shutdown=shutdown,blocks=blocks,pure=pure,cpu=cpu,cores=cpu/pure,peak_mib=max(peaks)/2**20,
                    games=games,game_seconds=distribution([r['seconds'] for r in rows]),windows=windows,
                    events=len(events),multi=sum('info' in e for e in events),searches=len(roots),
                    candidates=sum(len(e['proposed']) for e in roots),branches=len(branches),
                    answers=sum(b['steps'] for b in branches),isolation=sum('isolation' in e for e in roots),
                    changed=sum(e['info']['changed'] for e in roots),search_ms=distribution(times),
                    net=nets,tails=counters['tail'],meter=timings,games_s=16/wall,searches_s=len(roots)/wall,
                    branches_s=len(branches)/wall)

    for i in range(16):
        compare(i)
    a,b = map(stats,PATHS)
    ratios = [x['seconds']/y['seconds'] for x,y in zip(a['games'],b['games'])]
    return dict(serial=a,batch=b,ratios=ratios,faster=sum(r>1 for r in ratios),
                speedup={k:a[k]/b[k] for k in ('wall','pure','cpu')},
                files={str(f.relative_to(OUT)):digest(f) for f in OUT.glob('*/*.json')})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",action="append",choices=PATHS,required=True)
    parser.add_argument("--execute",action="store_true")
    parser.add_argument('--resume-after-first-block',action='store_true')
    parser.add_argument('--report',action='store_true')
    args = parser.parse_args()
    if args.report:
        assert not args.execute and set(args.mode)==set(PATHS)
        result = summary()
        save(OUT/'summary.json',result)
        print(result['speedup'])
        sys.exit(0)
    if args.execute:
        execute(args.mode,args.resume_after_first_block)
    else:
        assert len(args.mode)==1
        preflight()
        smoke(args.mode[0])
