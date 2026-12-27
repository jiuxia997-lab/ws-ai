"""R190 predeclared probes and training. No independent data used for selection."""
import argparse
import gc
import itertools
import json
import math
import random
import statistics
import subprocess
from time import perf_counter

import torch

from r190_release import OUT, DATA, INDEX, CFG, read, write, batches, cert, load_index
from r190_dataset import PARENT, MANIFEST, DEVELOPMENT, WINDOWS, COUNTS
from r190_model import MODES
from r190_train import Trainer, Runtime
from r190_eval import STRATA, schedule

SEED = 190
PLAN = OUT/"plan.json"


def schedule_plan():
    # Round robin. Each of the first two rounds of nine matchdays covers all 45 matchups.
    wheel = DEVELOPMENT.copy()
    days = []
    for _ in range(9):
        days.append(list(zip(wheel[:5],reversed(wheel[5:]))))
        wheel = [wheel[0],wheel[-1],*wheel[1:-1]]
    g2 = []
    for i,(a,b) in enumerate(sum(days[:4],[])):
        for x,y in ((a,b),(b,a)):
            g2.append([1906100000+i,x,y,1,0,"v4"])
    assert len(g2)==40
    games = []
    for i,(a,b) in enumerate((sum(days,[])*3)[:128]):
        a,b = (a,b) if i%2==0 else (b,a)
        games.append((1906200000+i,a,b))
    transfer = []
    for key,decks in STRATA.items():
        for a in decks:
            for j in range(12 if key=="core" else 8):
                i = len(transfer)
                b = DEVELOPMENT[(i+i//10)%10]
                transfer.append((1906300000+i,a,b) if j%2==0 else (1906300000+i,b,a))
    assert len(transfer)==64 and len({frozenset((a,b)) for _,a,b in games})==45
    return dict(g2=g2, formal=schedule(games,set()), generalization=schedule(transfer,set()))


def freeze():
    verified = read(OUT/"verified.json")
    assert all(read(OUT/f"health-{d}.json")["quarantine_rejected"]==12 for d in ("cpu","cuda"))
    assert cert.digest(DATA/"manifest.json")==MANIFEST
    cfgs = {}
    for mode in MODES:
        cfg = read(CFG/f"{mode}.json")
        cfg.update(manifest=MANIFEST,dictionary=verified["pins"]["dictionary"],train_samples=COUNTS["train"],
                   windows=list(WINDOWS),targets=sorted(set(WINDOWS.values())),epochs=10,clip=1.,gamma=.95,
                   decay_steps=1000,weight_decay=.01)
        for key in cfg["rates"]:
            cfg["rates"][key] = (3e-4 if key in ("fusion","encoder") else
                                 2e-5 if key in ("base.action_bias","base.fuse") else 1e-5)
        cfg["objective"].update(temperature=.1,advantage=1.,replay=1.)
        cfgs[mode] = cfg
    plan = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                parent=PARENT,verification=cert.digest(OUT/"verified.json"),pins=verified["pins"],
                data=COUNTS,configs=cfgs,schedules=schedule_plan(),seed=SEED,
                probe="first 8 deterministic shuffled 1024-row buffers of train, width sorted; 32 updates; full dev",
                supervision="reliable 1, weak .25, tie 0 on rank and soft; KL all, keep reliable agreements",
                g1="per window any mode n>=100, reliable disagreements>=10, stable accuracy>.5, net>0, agreement keep>=.95, safe; union, reset all five; no passes stop",
                safety="zero illegal/mask errors and category marginal shift <=5 percentage points per window",
                full="FP32 256; 138 updates/epoch; max 10 epochs; no improvement in 3 epochs after first eligible or three consecutive keep failures stops that arm; eval train fixed probe set and all dev",
                select="dev safe, net>0, agreement_keep>=.95, non-target top1_keep>=.99 if present; lex max net, per1000, lower covered value loss, positive decks, net excluding top two, unknown net, other keep, lower CPU cost class A<B/C, earlier epoch then A0 A1 A2 B C",
                diagnostic="post-selection only; report same probe dev slices + ID masking for B/C; no reselection",
                g2="one frozen winner; 40 certified v4 games all required. 10 decks, .95/.99 keep, net>0, >=8 per 1000, >=.05 per edit, >=8 positive, excluding top 2 positive, safety and audit complete incl 85 assets, no errors. Missing denominators fail. Report absorption only.",
                matches="frozen pure greedy, no search, first seat starts, candidate swaps seats; all valid, independent recount, zero prohibited interventions, errors or truncation; paired bootstrap 95%, two-sided exact sign; win>.5 and p<.05 else stop",
                transfer="if significant only: all valid; core and overall >=.50, nonnegative same-deck win difference >=3/4 core; no unsupported rules, no reselection; no deployment")
    write(PLAN,plan)
    print("frozen",cert.digest(PLAN),flush=True)


def make(plan,mode,windows):
    cfg = dict(plan["configs"][mode],windows=windows,targets=sorted({WINDOWS[k] for k in windows}))
    api,_ = load_index(INDEX,cfg)
    torch.manual_seed(SEED)
    encoder = None
    if mode in ("B","C"):
        encoder = api.SemanticEncoder(433)
    else:
        cfg.update(observed_semantic=cfg["semantic"],semantic=None)
    return Trainer(cfg,plan["pins"],Runtime("cuda"),encoder)


def dataset(split,limit=None):
    known = set(read(OUT/"verified.json")["splits"]["train"]["ids"])
    result = []
    for x,f,y,meta in itertools.islice(batches(split),limit):
        for _,_,z in meta:
            z["new_to_train"] = bool(set(z["ids"])-known)
            z["unknown_trained"] = bool(set(z["unknown_ids"]) & known)
        result.append((x,f,y,meta))
    return result


def stream(data,r,mask=False):
    for x,f,y,meta in data:
        if mask:
            x = dict(x,card_ids=torch.zeros_like(x["card_ids"]))
        target = torch.tensor([row["window"] in r.cfg["windows"] for _,_,row in meta])
        yield x,f if r.net.encoder is not None else None,dict(y,target=target),meta


def evaluate(r,data,split,mask=False):
    return r.evaluate(stream(data,r,mask),DEVELOPMENT,split)


def safe(report,window=None):
    a = report["scopes"]["all"] if window is None else report["slices"]["window/"+window]
    shift = max(report["category_delta"].values()) if window is None else report["category_delta"][window]
    return not a["counts"]["illegal"] and not a["counts"]["mask_errors"] and shift<=.05


def passes(report,window):
    a = report["slices"]["window/"+window]
    return (a["counts"]["n"]>=100 and a["counts"]["high"]>=10 and (a["stable_accuracy"] or 0)>.5
            and a["net"]>0 and (a["agreement_keep"] or 0)>=.95 and safe(report,window))


def score(z,mode,epoch):
    a = z["scopes"]["all"]
    other = z["scopes"]["other"]
    keep = other["top1_keep"]
    if not safe(z) or a["net"]<=0 or (a["agreement_keep"] or 0)<.95 or (keep is not None and keep<.99):
        return None
    return [a["net"],a["per1000"],-a["value_loss"],z["positive"],z["without_best_two"],
            z["slices"].get("semantic/unseen_id",{}).get("net",0),keep or 0,int(mode[0]=="A"),-epoch,-MODES.index(mode)]


def epoch_run(r,train,dev,epoch,folder,probe):
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    order = list(range(len(train)))
    random.Random(SEED+epoch).shuffle(order)
    steps = []
    for b in stream((train[i] for i in order),r):
        entry = r.update([b])
        assert not entry["skipped"]
        steps.append(entry)
    elapsed = perf_counter()-start
    drift = r.drift()
    train_report = evaluate(r,train[:32],"train-probe")
    report = evaluate(r,dev,"dev")
    r.epoch = epoch
    a = report["scopes"]["all"]
    key = score(report,r.cfg["mode"],epoch)
    rec = dict(epoch=epoch,train=train_report,dev=report,score=key,steps=steps,drift=drift,
               train_seconds=elapsed,rate=sum(t["samples"] for t in steps)/elapsed,
               losses={k:statistics.mean(t["losses"][k] for t in steps) for k in steps[0]["losses"]},
               peak=torch.cuda.max_memory_allocated()/2**20,wall=perf_counter()-start)
    write(folder/f"{epoch}.json",rec)
    r.history.append(report)
    r.save(folder/f"{epoch}.pt")
    print(folder.name,epoch,a["net"],a["agreement_keep"],report["scopes"]["other"]["top1_keep"],
          round(rec["rate"]),round(rec["peak"]),flush=True)
    return rec


def run(probe):
    plan = read(PLAN)
    assert cert.digest(OUT/"verified.json")==plan["verification"]
    windows = list(WINDOWS) if probe else read(OUT/"g1.json")["passed"]
    if not windows:
        raise ValueError("G1 stopped")
    train = dataset("train",32 if probe else None)
    dev = dataset("dev")
    directory = OUT/("probe" if probe else "formal")
    directory.mkdir()
    passes_by_mode, best = {},{}
    for mode in MODES:
        folder = directory/mode
        folder.mkdir()
        r = make(plan,mode,windows)
        write(folder/"config.json",dict(config=r.cfg,trainable=r.names))
        failures = 0
        for e in range(1,2 if probe else 11):
            rec = epoch_run(r,train,dev,e,folder,probe)
            if probe:
                passes_by_mode[mode] = [w for w in windows if passes(rec["dev"],w)]
                print(mode,passes_by_mode[mode],flush=True)
                if mode in ("B","C"):
                    write(folder/"masked.json",evaluate(r,dev,"dev-mask",True))
                continue
            if rec["score"] and (mode not in best or rec["score"]>best[mode]["score"]):
                path = folder/f"{e}.pt"
                best[mode] = dict(mode=mode,epoch=e,score=rec["score"],path=str(path),sha=cert.digest(path))
            scopes = rec["dev"]["scopes"]
            other = scopes["other"]["top1_keep"]
            failed = (scopes["all"]["agreement_keep"] or 0)<.95 or (other is not None and other<.99)
            failures = failures+1 if failed else 0
            if failures>=3 or (mode in best and e-best[mode]["epoch"]>=3):
                break
        del r
        gc.collect()
        torch.cuda.empty_cache()
    if probe:
        write(OUT/"g1.json",dict(modes=passes_by_mode,passed=[k for k in windows if any(k in a for a in passes_by_mode.values())]))
    else:
        winner = max(best.values(),key=lambda z:z["score"]) if best else None
        write(OUT/"selected.json",dict(best=best,winner=winner))


if __name__=="__main__":
    torch.set_num_threads(1)
    if not __debug__:
        raise RuntimeError("checks require assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["freeze","probe","formal"])
    stage = parser.parse_args().stage
    if stage=="freeze":
        freeze()
    else:
        run(stage=="probe")
