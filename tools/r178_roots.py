"""Replay public R175 roots without running search on the historical trajectory."""
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import sys

import torch
import numpy as np
from r176_protocol import BASE, a, old, r, read, verify, write, Moves

OUT = old.OUT.parent/"r178"
PARTS = read(old.OUT.parent/"r177/plan.json")["splits"]
KINDS = old.POL["windows"]
PLAN = dict(seed=178,groups=8,ref_start=4,quota=dict(high=40,low=22,agree=22),
    quality=">=20 high roots in >=10 games, 95% clustered width <=.45; A >=.80 and positive direction >=.80; B >=.65 else C",
    tie=.015,stable="K24 winner beats parent by >= .015 and >=2 paired SE",
    reliable="absolute gap >= .015 and >=1 paired SE",
    G1=">=80 reliable pairs, >=20 of either sign against parent, >=12 games; balanced direction >=.60; pair accuracy gain >=.02 vs A or parent, >A; net>0, retention>=.95",
    probe="shared per-window MLP 48, 8 epochs; C precision weights only A/B quality; choose correction threshold on dev max net with retention>=.95",
    G2="original six-world high absorption >=.20, retention>=.95, non-target>=.99, net>0; unsupported category shifts <=5pp per group, zero safety errors",
    final_seeds=list(range(1789000000,1789000032)),parent=r.digest(BASE))


def shard(spec):
    tag = "smoke" if spec[0]//10000==175920 else "sample"
    data = torch.load(old.OUT/tag/f"{spec[0]}.pt",weights_only=False)
    assert data["game"]["valid"] and data["game"]["spec"]==spec
    return data["rows"]


def select():
    bins = defaultdict(list)
    rng = random.Random(178)
    for spec in PARTS["train"]:
        for z in shard(spec):
            label = "agree" if not z["changed"] else "high" if z["confidence"]>=.5 else "low"
            bins[z["kind"],label].append((spec[0],z["decision"]))
    chosen = {}
    for (kind,label),pool in sorted(bins.items()):
        take = min(len(pool),PLAN["quota"][label])
        for key in rng.sample(pool,take):
            chosen[key] = (len(chosen),len(pool)/take,label)
    return chosen


@torch.inference_mode()
def replay(spec,callback,*,records=None,project_view=None):
    labels = {z["decision"]:z for z in (shard(spec) if records is None else records)}
    number = 0
    class Replay(a.ArenaDriver):
        def answer(self,req):
            nonlocal number
            if req["t"] not in KINDS or self.eng.gs.turn!=req["p"]-1:
                return super().answer(req)
            acts = a.enumerate_actions(self.eng,req)
            if len(acts)<2:
                return super().answer(req)
            number += 1
            p = req["p"]
            if not hasattr(self,"search"):
                self.search = r.make_search(r._MODEL,r._DB,r._DECK_IDS[spec[p]],
                                             r._DECK_IDS[spec[3-p]],old.POL)
                assert isinstance(self.search,r.WorldChecked)
            search = self.search
            frame,prior = r.project(self.eng,req,acts,number,search)
            # v4 can prune a main menu down to pass only. Never resample a missing label.
            search._moves_this_turn = frame["sync"]["moves"]
            last = frame["sync"]["last"]
            search._last_move_pair = None if not last else (last["from"],last["to"])
            proposed = search._propose_candidates(frame,prior["probabilities"])
            z = labels.pop(number,None)
            if z is None:
                assert len(proposed)==1,(spec,number,proposed)
                index = proposed[0]
            else:
                assert z["seat"]==p and z["kind"]==req["t"]
                assert all(z[k]==prior[k] for k in ("order","mask","state","candidates","categories","card_ids"))
                assert np.allclose(z["probabilities"],prior["probabilities"],atol=2e-6)
                assert proposed==z["proposed"],(number,proposed,z["proposed"])
                callback(z,frame if project_view is None else project_view(frame,self.eng,acts),search)
                index = z["choice"]
            self.decision_sources[req["t"],"model"]+=1
            return acts[index].answer
    result,_ = old.game(spec,r._MODEL,1,driver_cls=Replay)
    assert result["valid"] and not labels,(spec,result.get("error"),len(labels))


def winner(ids,probs,values):
    q = np.mean(values,axis=1)
    raw = int(np.argmax(probs))
    original = ids.index(raw) if raw in ids else 0
    best = max(range(len(ids)),key=lambda i:q[i]+.001*probs[ids[i]])
    return original if q[best]-q[original]<.015 else best


def repeat(job):
    spec,selection = job
    rows = []
    def visit(z,frame,search):
        if z["decision"] not in selection:
            return
        i,w,label = selection[z["decision"]]
        ids = z["proposed"]
        data = dict(index=i,spec=spec,decision=z["decision"],deck=z["deck"],kind=z["kind"],
                    turn=z["turn"],width=len(z["mask"]),weight=w,label=label,
                    stock=frame["me"]["stk"],ids=ids,raw=z["raw"],choice=z["choice"],
                    confidence=z["confidence"],prob=z["probabilities"],runs=[])
        for j in range(8):
            seed = 1780000000+100*i+10*j
            search.branches = []
            values = [list(search._candidate_values(frame,k,seed)) for k in ids]
            assert all(v is not None and np.isfinite(v) for vs in values for v in vs)
            assert len(search.branches)==len(ids)*6
            for b in search.branches:
                assert b["applied"] and not b.get("error")
                assert all(src in ("model","forced") for _,_,src in b["answers"])
            for k in ids:
                assert [b["seed"] for b in search.branches if b["index"]==k]==list(range(seed+1,seed+7))
            data["runs"].append(values)
        rows.append(data)
    replay(spec,visit)
    assert len(rows)==len(selection)
    return rows


def main():
    start = time.monotonic()
    OUT.mkdir()
    assert verify()["protected"]==85
    chosen = select()
    jobs = [(spec,{n:v for (seed,n),v in chosen.items() if seed==spec[0]}) for spec in PARTS["train"]]
    jobs = [(s,v) for s,v in jobs if v]
    write(OUT/"plan.json",dict(config=PLAN,splits=PARTS,selected=jobs))
    print(len(chosen),len(jobs),flush=True)
    count = 0
    with (OUT/"roots.jsonl").open("x") as f, ProcessPoolExecutor(8,initializer=old.init) as pool:
        for i,result in enumerate(pool.map(repeat,jobs)):
            for row in result:
                f.write(r.json.dumps(row)+"\n")
            f.flush()
            count += len(result)
            if i%25==0:
                print(i,count,round(time.monotonic()-start),flush=True)
    print(count,time.monotonic()-start)


if __name__=="__main__":
    main()
