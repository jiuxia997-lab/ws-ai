"""C0 integration tests. No production data reader or match runner is launched."""
import argparse
import copy
import gc
import json
from pathlib import Path
import statistics
import tempfile
from time import perf_counter
import unittest

import torch

from r190_train import ROOT, Trainer, Runtime, cert, parent_model
from r190_dataset import (PARENT, DEVELOPMENT, WINDOWS, Certified, collate, coverage,
                          load_index, shuffled, validate_pairs)
from r190_eval import PurePolicy, independent, paired, schedule
from r190_metrics import Metrics, acceptance
from r190_model import MODES, drop_ids
from test_r190_semantics import Block, Card, index_for, menu
import test_r190_semantics as tests_a
import test_r190_training as tests_b

INDEX = ROOT/"r190-a/semantic_index.json"
CONFIG = Path(__file__).resolve().parents[1]/"configs/r190-c0"
PINS = dict(source="ENGINEERING_ONLY", fixture="c0-public-v1")


def config(mode):
    cfg = json.loads((CONFIG/f"{mode}.json").read_text())
    assert not cfg["manifest"] and not cfg["train_samples"]
    cfg.update(targets=["main_action"], windows=["main_action"])
    if mode not in ("B","C"):
        cfg["semantic"] = None
    return cfg


def make(mode, precision="fp32"):
    cfg = config(mode)
    torch.manual_seed(190)
    encoder = API.SemanticEncoder(433) if cfg["semantic"] else None
    return Trainer(cfg,PINS,Runtime("cuda",precision),encoder,engineering=True)


def rows_for(parent):
    rows = tests_b.fixture(parent)
    known = sorted(set(INDEX_DATA["rows"]) & set(parent.card_vocab))
    other = sorted(set(INDEX_DATA["rows"]) - set(parent.card_vocab))
    assert known
    for i,(x,y,deck) in enumerate(rows):
        n = len(x["actions"])
        kind = ("main_action","clock","climax_play","attack_choice" if i%8==3 else "attack_mode")[i%4]
        y["window"] = kind
        if kind == "attack_mode":
            x["categories"] = [12+j%2 for j in range(n)]
        for j,action in enumerate(x["actions"]):
            cid = known[i%len(known)] if j<2 else (None if j==2 else (other or known)[j%len(other or known)])
            action.update(kind="play_char" if cid else "skip",card=cid)
            x["card_ids"][j] = parent.card_lookup.get(cid,0)
        cert.validate(x,y)
    return rows


def pack(rows, runner, observe=False):
    sem = (API,INDEX_DATA) if runner.net.encoder else None
    return collate(rows,runner.parent.card_lookup,runner.cfg["targets"],sem,runner.cfg["windows"],
                   (API,INDEX_DATA) if observe else None)


def contract(parent):
    vocab = INDEX_DATA["vocab"]
    key = next(cid for cid in INDEX_DATA["rows"] if cid in parent.card_lookup)
    def card(cid, effects):
        return Card(cid, blocks=[Block("Auto","OnPlay",effects)])
    new = index_for(card(key,["DrawCard 1"]),card("fresh",["DrawCard 1"]),
                    card("other",["Heal 1"]),card("partial",["FutureOp","DrawCard 1"]),
                    card("long",["GainPower 500"]*120+["Heal 1"]),
                    card("future",["FutureOperation"]),vocab=vocab)
    actions = [dict(card=k) for k in (key,"fresh","other","partial","long","future","missing",None)]
    actions.append(dict(kind="use_act",card=key,ability=999))
    feats = menu(new,*actions)
    flags = coverage(dict(actions=actions),feats,parent.card_lookup,vocab)
    assert flags[0]==["complete"] and "unseen_id" in flags[1]
    assert "unknown" in flags[3] and vocab["DrawCard"] in feats["tokens"][3]
    assert "compressed" in flags[4] and vocab["TRUNC"] in feats["tokens"][4]
    assert "unknown" in flags[5] and "missing" in flags[6] and "absent" in flags[7]
    assert "unresolved" in flags[8]
    partial = index_for(card(key,["FutureOp","DrawCard 1"]),vocab=vocab)
    assert menu(partial,dict(card=key))["dense"][0,-2] == 1
    enc = API.SemanticEncoder(433).cuda()
    z = enc(**{k:v[None].cuda() for k,v in feats.items()})[0]
    assert torch.equal(z[0],z[1]) and not torch.equal(z[1],z[2]) and not z[7].any()
    z[1].square().sum().backward()
    assert enc.embedding.weight.grad.abs().sum()>0
    ids = torch.tensor([[1,1,0],[1,1,0]],device="cuda")
    _,d = drop_ids(ids,ids>=0,.3)
    assert torch.equal(d[:,0],d[:,1]) and not d[:,2].any()
    return flags


def protocol():
    reject = tests_b.reject
    games, splits, items = [], [], []
    for i in range(192):
        split = ("train","dev","diagnostic")[i%3]
        splits.append(split)
        for j in (0,1):
            spec = [cert.FIRST_SEED+i,DEVELOPMENT[j],DEVELOPMENT[1-j],1,0,"v4"]
            items.append(dict(id=f"C{len(games):04d}",spec=spec,split=split))
            games.append(spec)
    plan = dict(games=games,splits=splits,eligible=DEVELOPMENT,stage="C",freeze="synthetic")
    manifest = dict(plan=plan,shards=items[:372],quarantine={i["id"]:"test" for i in items[372:]})
    validate_pairs(manifest)
    reject(lambda: validate_pairs(dict(manifest,shards=items[:-1])))
    reject(lambda: validate_pairs(dict(manifest,engineering_only=True)))
    bad = copy.deepcopy(manifest)
    bad["shards"][1]["split"] = "dev"
    reject(lambda: validate_pairs(bad))
    bad = copy.deepcopy(manifest)
    bad["shards"][0]["spec"][2] = "out-of-pool"
    reject(lambda: validate_pairs(bad))
    assert list(shuffled(items,191)) == list(shuffled(items,191)) != list(shuffled(items,192))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        path = root/"manifest.json"
        plan.update(schema=1,dataset="legacy",parent=PARENT,rules=cert.RULES,version=cert.VERSION)
        path.write_text(json.dumps(manifest))
        reject(lambda: Certified(root,cert.digest(path),{}))
        path.write_text(json.dumps(dict(split="independent",pool=DEVELOPMENT,seeds=[333],games=["x"])))
        reject(lambda: independent(None,None,manifest=path,sha=cert.digest(path),used_seeds={333},
                                   used_games=set(),used_shas=set()))
        # Exercise the official digest rejection path with synthetic, untrusted shards.
        (root/"frozen").mkdir()
        dictionary = root/"frozen/dictionary.json"
        dictionary.write_text("{}")
        plan.update(schema=2,dataset="R189-C2-v1",dictionary=cert.digest(dictionary))
        for k in ("audit","x","y"):
            (root/f"C0000.{k}.gz").write_bytes(b"synthetic")
        items[0]["sha"] = ["0"*64]*3
        path.write_text(json.dumps(manifest))
        reject(lambda: list(cert.load(root,cert.digest(path))))
    metrics = Metrics(DEVELOPMENT,"independent")
    reject(metrics.report)
    # Two reliable corrections and two untouched agreements per deck.
    n = 40
    p = torch.tensor([[.75,.25]]*n).log()
    s = torch.tensor([[.25,.75],[.75,.25]]*(n//2)).log()
    cats = torch.zeros(n,2,dtype=torch.long)
    x = dict(categories=cats,mask=cats==0)
    y = dict(worlds=torch.zeros(n,2,6),searched=cats==0,target=torch.arange(n)%2==0)
    rows = [("main_action",DEVELOPMENT[i//4],dict(seed=i//2,pick=1-i%2,tier="reliable",mean=[0.,.5]))
            for i in range(n)]
    cp = torch.zeros(n,1)
    metrics.add((s,cp,s),(p,cp,p),x,y,rows)
    result = metrics.report()
    audit = dict(assets=85,isolated=True,category_ok=True,truncated=0,leak=0,teacher=0,fallback=0)
    assert acceptance(result,audit) and not acceptance(result,{})
    assert not acceptance(result,dict(audit,isolated=False))
    assert not acceptance(dict(result,positive=7),audit)
    assert not acceptance(dict(result,pool=["bd2"]+DEVELOPMENT[1:]),audit)
    jobs = schedule([(1,"bd2","x"),(2,"8shutuizi","x"),(3,"airen","x")],set())
    outcomes = [dict(j,winner=j["candidate_seat"],truncated=False,illegal=0,leak=0,teacher=0) for j in jobs]
    result = paired(outcomes,jobs)
    assert result["total"]["two_sided"]==.25 and len(result["strata"])==3
    reject(lambda: paired(outcomes[:-1],jobs))
    reject(lambda: schedule([(1,"a","b")],{1}))
    return result

def bench(r, rows, size):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    group = (rows*(size//len(rows)+1))[:size]
    t = perf_counter()
    data = pack(group,r)
    prep = perf_counter()-t
    x,sem,y,_ = r.move(data)
    events = []
    if sem:
        def stamp(*args):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            events.append(event)
        pre = r.net.encoder.register_forward_pre_hook(stamp)
        post = r.net.encoder.register_forward_hook(stamp)
    warm = r.update([data])
    measured = [r.update([data]) for _ in range(2)]
    if sem:
        pre.remove()
        post.remove()
    assert not r.skips and all(v["peak_mib"] < 3072 for v in measured)
    seconds = {k:statistics.mean(a["seconds"][k] for a in measured) for k in warm["seconds"]}
    elapsed = sum(seconds.values())
    result = dict(size=size,precision=r.rt.precision,mode=r.cfg["mode"],prep=prep,
                  peak_mib=torch.cuda.max_memory_allocated()/2**20,seconds=seconds,
                  update_ms=elapsed*1000,rate=size/elapsed,with_prep=size/(elapsed+prep),
                  encoder_ms=statistics.mean(events[i].elapsed_time(events[i+1]) for i in (2,4)) if sem else 0,
                  warm=warm,measured=measured)
    r.net.eval()
    with torch.no_grad():
        full = r.net(x,sem)
        with r.rt.amp():
            mixed = r.net(x,sem)
        result.update(prob_max=float((full[0].exp()-mixed[0].float().exp()).abs().max()),
                      top1_changes=int((full[0].argmax(1)!=mixed[0].argmax(1)).sum()))
    print(r.cfg["mode"],size,r.rt.precision,round(result["rate"]),round(result["peak_mib"]),flush=True)
    return result


def integration(rows,path):
    modes, timings = {}, []
    for mode in MODES:
        r = make(mode)
        batch = pack(rows*2,r,True)
        x,sem,y,_ = r.move(batch)
        r.net.eval()
        with torch.no_grad():
            ref = r.parent.policy_distribution(**x)
            before = r.net(x,sem)
            assert all(torch.equal(a,b) for a,b in zip(before,ref))
            assert torch.equal(before[0].isfinite(),x["mask"])
        if mode == "C":
            # Mask all identities in a development menu. The public DSL still backpropagates.
            original = x["card_ids"].clone()
            hidden = dict(x,card_ids=torch.zeros_like(original))
            with torch.no_grad():
                assert torch.isfinite(r.net(hidden,sem)[0][x["mask"]]).all()
            assert torch.equal(x["card_ids"], original)
        first = r.update([batch])
        second = r.update([batch])
        assert r.steps == 2
        drift = r.drift()
        if sem:
            assert first["gradients"]["fusion"]>0 and second["gradients"]["encoder"]>0
            assert any(v for k,v in drift.items() if k.startswith("encoder."))
            z = torch.ones(1,1,64,device="cuda")
            h = torch.ones(1,1,192,device="cuda")
            assert torch.equal(r.net.fusion(h,z,torch.zeros(1,1,dtype=torch.bool,device="cuda")),h)
        if mode == "C":
            r.net.eval()
            r.net.zero_grad(set_to_none=True)
            out = r.net(hidden,sem)
            out[0][:,0].mean().backward()
            assert r.net.encoder.embedding.weight.grad.norm() > 0
            r.net.zero_grad(set_to_none=True)
        metrics = r.evaluate([batch],tests_pool,"synthetic")
        assert all("window/"+k in metrics["slices"] for k in WINDOWS)
        with torch.no_grad():
            after = r.net(x,sem)
            assert torch.equal(after[3],ref[3]) and r.net.drop_counts == (0,0)
            assert all(torch.equal(a,b) for a,b in zip(ref,r.parent.policy_distribution(**x)))
        modes[mode] = dict(total=sum(p.numel() for p in r.net.parameters()),trainable=sum(r.names.values()),
                           first=first,second=second,metrics=metrics,drift=drift)
        print(mode,modes[mode]["total"],modes[mode]["trainable"],flush=True)
        if mode != "C":
            timings.append(bench(r,rows,256))
    assert modes["C"]["total"] == 973996
    assert sum(p.numel() for p in r.net.encoder.parameters()) == 138497
    assert sum(p.numel() for p in r.net.fusion.parameters()) == 115328
    r.epoch = 1
    r.save(path/"ENGINEERING_ONLY_C.pt")
    torch.save(after[0].cpu(),path/"ENGINEERING_ONLY_output.pt")
    next_rows = list(shuffled(rows,r.cfg["seed"]+r.epoch))
    expected = r.update([pack(next_rows,r)])
    fresh = make("C")
    fresh.restore(path/"ENGINEERING_ONLY_C.pt")
    resumed_rows = list(shuffled(rows,fresh.cfg["seed"]+fresh.epoch))
    assert next_rows == resumed_rows
    actual = fresh.update([pack(resumed_rows,fresh)])
    assert actual["dropped"] == expected["dropped"] and fresh.steps == r.steps
    delta = max(float((v-fresh.net.state_dict()[k]).abs().max()) for k,v in r.net.state_dict().items())
    assert delta < 1e-6
    del r, fresh
    for prec,n in [("fp32",32),("fp32",256),("fp32",512),("fp16",256),("fp16",512),("bf16",256)]:
        gc.collect()
        timings.append(bench(make("C",prec),rows,n))
    return dict(modes=modes,bench=timings,resume_delta=delta,updates=42)


def cpu(rows,path):
    ck = path/"ENGINEERING_ONLY_C.pt"
    cfg = config("C")
    policy = PurePolicy(ck,INDEX,PINS,cfg,engineering=True)
    r = policy.runner
    batch = pack(rows*2,r)
    old, new = policy.compare(*batch[:2])
    gpu = torch.load(path/"ENGINEERING_ONLY_output.pt",weights_only=True)
    diff = float((new[0].exp()-gpu.exp()).abs().max())
    changes = int((new[0].argmax(1)!=gpu.argmax(1)).sum())
    assert diff < 1e-4
    reject = tests_b.reject
    bad = dict(cfg,semantic=dict(cfg["semantic"],vocab_sha256="0"*64))
    reject(lambda: load_index(INDEX,bad))
    state = torch.load(ck,weights_only=True,map_location="cpu")
    for key in ("version","parameter"):
        invalid = copy.deepcopy(state)
        if key=="version":
            invalid["header"]["version"] = "old"
        else:
            invalid["model"]["encoder.position"] = torch.zeros(1)
        with tempfile.TemporaryDirectory(dir=path) as d:
            out = Path(d)/"bad.pt"
            torch.save(invalid,out)
            reject(lambda: r.restore(out,False))
    single = copy.deepcopy(rows[:1])
    single[0][0]["actions"][0]["card"] = "unseen-card"
    single[0][0]["card_ids"][0] = 0
    x,sem = pack(single,r)[:2]
    with torch.no_grad():
        assert r.net(x,sem)[0].isfinite().all()
        def ms(fn):
            fn()
            times = []
            for _ in range(12):
                t = perf_counter()
                fn()
                times.append((perf_counter()-t)*1000)
            return statistics.median(times)
        return dict(cpu_torch=str(torch.__version__),prob_max=diff,top1_changes=changes,
                    parent_ms=ms(lambda:r.parent.policy_distribution(**x)),
                    full_ms=ms(lambda:r.net(x,sem)),encoder_ms=ms(lambda:r.net.encoder(**sem)),
                    static_ms=ms(lambda:API.encode_menu(single[0][0],INDEX_DATA)))


tests_pool = ["deck"+str(i) for i in range(10)]


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["gpu","cpu"])
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    path = args.output
    API,INDEX_DATA = load_index(INDEX,config("C"))
    parent = parent_model()
    rows = rows_for(parent)
    if args.stage == "gpu":
        suite = unittest.defaultTestLoader.loadTestsFromModule(tests_a)
        assert unittest.TextTestRunner().run(suite).wasSuccessful()
        report = dict(precision="fp32",seed=190,engine="ENGINEERING_ONLY",torch=str(torch.__version__),
                      semantic=API.get_semantic_metadata(INDEX_DATA),index_sha=cert.digest(INDEX),
                      flags=contract(parent),synthetic_stats=protocol())
        report.update(integration(rows,path))
        with (path/"gpu.json").open("x") as f:
            json.dump(report,f,allow_nan=False,indent=2)
    else:
        result = cpu(rows,path)
        print(result)
        with (path/"cpu.json").open("x") as f:
            json.dump(result,f,allow_nan=False,indent=2)
