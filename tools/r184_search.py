"""Training roots only. Uses checked v4 rollouts without changing its deployed proposal."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import random
import sys
import traceback
import numpy as np
import torch
from r183_screen import OUT as BASE, CACHE, load, r, read, write, verify
from r181_cache import old,project
from r178_roots import replay
from r179_cache import extract
from stage_relations import spatial

OUT = BASE.parent/"r184"
LIMIT = 128
CFG = dict(seed=184,natural=LIMIT,target_cap=LIMIT,extra=4,batches=3,worlds=6,
    gap=.015,confirm="discovery best omitted exceeds best incumbent by >=.015; same action beats best incumbent by >=.015 in BOTH validation batches",
    targeted="only mechanisms confirmed on >=2 distinct natural games; round robin over shuffled eligible remaining training roots",
    proposal="add up to 4 by least represented mechanism then parent probability; compare top prior extras at equal width",
    learning="fixed R183 optimizer and architecture, train sextets only. Natural control unchanged; compare matched re-search, diversified and confirmed targeted supplementation. Same menu count.",
    gate="unchanged R183 G1 on original held-out menus, G2 per AGENTS.md; no new formal games")


def init():
    r.DECK_POOL = list(old.SEEN)
    old.init()
    assert set(r._DECKS)==set(old.SEEN)


def tiers():
    h = read(r.REPO/"decks/ch07/holdout.json")
    groups = h["evaluation_tiers"]
    reserved = set(h["existing"]+list(h["owner_supplied"]))
    assert set(sum(groups.values(),[]))==reserved and sum(map(len,groups.values()))==6
    assert not reserved.intersection(old.SEEN)
    return groups


def kind(a,stage):
    return "replace" if a["kind"]=="play_char" and stage[a["slot"]] else a["kind"]


def eligible(a,sync):
    if a["kind"]!="move":
        return True
    last = sync["last"]
    return sync["moves"]<2 and (not last or {a["slot"],a["destination"]}!={last["from"],last["to"]})


def propose(base,allowed,kinds,p,focus=()):
    rest = sorted(set(allowed)-set(base),key=lambda i:(-p[i],i))
    prior = rest[:CFG["extra"]]
    diverse = []
    counts = Counter(kinds[i] for i in base)
    while rest and len(diverse)<len(prior):
        i = min(rest,key=lambda i:(bool(focus and not diverse and kinds[i] not in focus),counts[kinds[i]],-p[i],i))
        diverse.append(i)
        counts[kinds[i]]+=1
        rest.remove(i)
    return prior,diverse


def schedule(tag,plan,train):
    rng = random.Random(184)
    order = list(range(len(train)))
    rng.shuffle(order)
    focus = []
    if tag=="natural":
        selected = order[:LIMIT]
    else:
        from r184_metrics import analyze
        natural = analyze("natural")
        focus = sorted(k for k,n in natural["confirmed_games"].items() if n>=2)
        bins = defaultdict(list)
        for idx in order[LIMIT:]:
            z = train[idx]
            stage = stages[z["seed"]][z["number"]]["me"]["stage"]
            for k in sorted({kind(json.loads(a),stage) for j,a in enumerate(z["keys"])
                             if z["allowed"][j] and j not in z["ids"]}.intersection(focus)):
                bins[k].append(idx)
        selected = []
        while len(selected)<LIMIT and any(bins.values()):
            for k in focus:
                while bins[k] and bins[k][-1] in selected:
                    bins[k].pop()
                if bins[k] and len(selected)<LIMIT:
                    selected.append(bins[k].pop())
    jobs = defaultdict(dict)
    for idx in selected:
        z = train[idx]
        jobs[z["seed"]][z["number"]] = (idx,z["allowed"],z["ids"])
    dest = OUT/f"{tag}-plan.json"
    if dest.exists():
        assert read(dest)==dict(indices=selected,focus=focus)
    else:
        write(dest,dict(indices=selected,focus=focus))
    return [(tag,s,jobs[s[0]],focus) for s in plan["parts"]["train"] if s[0] in jobs]


def simulate(search,frame,ids,seed):
    search.branches = []
    values = []
    for i in ids:
        v = list(search._candidate_values(frame,i,seed))
        assert len(v)==6 and all(x is not None and np.isfinite(x) for x in v)
        branches = search.branches[-6:]
        assert [b["seed"] for b in branches]==list(range(seed+1,seed+7))
        assert all(b["index"]==i and b["applied"] and not b.get("error") and
                   all(src in ("model","forced") for _,_,src in b["answers"]) for b in branches)
        values.append(v)
    assert len(search.branches)==6*len(ids)
    return np.array(values)


def job(args):
    tag,spec,requests,focus = args
    records = []
    def visit(z,both,search):
        if z["decision"] not in requests:
            return
        frame,view = both
        idx,mask,ids = requests[z["decision"]]
        assert z["proposed"]==ids and z["kind"]=="main_action"
        allowed = [i for i,a in enumerate(z["order"]) if mask[i] and eligible(a,frame["sync"])]
        base = [i for i in ids if mask[i]]
        assert set(base)<=set(allowed) and z["raw"] in base
        kinds = [kind(a,frame["me"]["stage"]) for a in z["order"]]
        prior,diverse = propose(base,allowed,kinds,z["probabilities"],focus)
        pool = base+sorted(set(allowed if tag=="natural" else diverse)-set(base))
        seeds = [1840000000+idx*100+10*j for j in range(3)]
        item = dict(idx=idx,game=spec[0],number=z["decision"],base=base,pool=pool,kinds=kinds,
                    prior=prior,diverse=diverse,seeds=seeds,valid=False)
        records.append(item)
        try:
            item["values"] = np.stack([simulate(search,frame,pool,s) for s in seeds])
            chosen = base+diverse
            vals = dict(zip(pool,item["values"][0]))
            row = extract(dict(z,proposed=chosen,values=vals),view,{})
            row["space"],_ = spatial(view,chosen,r._DB)
            assert all(row["valid"])
            item.update(features={k:row[k] for k in ("base","extra","blocks","space","values")},valid=True)
        except Exception:
            item["error"] = traceback.format_exc()
    replay(spec,visit,project_view=lambda frame,eng,acts:(frame,project(frame,eng,acts)))
    assert len(records)==len(requests)
    with (OUT/tag/f"{spec[0]}.pt").open("xb") as f:
        torch.save(records,f)
    return len(records),sum(x["valid"] for x in records)


if __name__=="__main__":
    tag = sys.argv[1]
    assert tag in ("natural","target")
    plan = read(BASE/"plan.json")
    assert plan["parent"]==r.digest(r.CHAMP_CKPT) and verify()["protected"]==85
    assert all(set(s[1:3])<=set(old.SEEN) for part in plan["parts"].values() for s in part)
    if tag=="natural" and not (OUT/"plan.json").exists():
        OUT.mkdir()
        write(OUT/"plan.json",dict(config=CFG,tiers=tiers(),source=r.digest(BASE/"plan.json"),
            code={k:r.digest(r.REPO/k) for k in ("trainer/sim/live_search.py","tools/r183_value.py")}))
    else:
        stages = {s[0]:torch.load(CACHE/f"{s[0]}.pt",weights_only=False) for s in plan["parts"]["train"]}
    (OUT/tag).mkdir()
    jobs = schedule(tag,plan,load(plan,"train"))
    n = ok = 0
    with ProcessPoolExecutor(6,initializer=init) as pool:
        for i,(total,valid) in enumerate(pool.map(job,jobs)):
            n+=total
            ok+=valid
            if i%10==0:
                print(tag,n,ok,flush=True)
    print(tag,n,ok)
