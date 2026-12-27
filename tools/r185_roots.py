"""Predeclare R185 and sample public decisions on disjoint frozen-parent trajectories."""
from concurrent.futures import ProcessPoolExecutor
import os
import random
import sys
import time
import traceback
import numpy as np
import torch
from r184_search import init,eligible,simulate,tiers,old,read,write,r,verify,OUT as PREV
from r181_cache import project
from r176_protocol import Projected,WINDOWS
from r183_screen import load,fit,OUT as R183
from r180_candidate import Candidate

OUT = PREV.parent/"r185"
RULES = dict(dev=128,accept=256,reference="all v4-eligible candidates, three independent CRN sextets. pooled mean+.001 prior; keep eligible raw if advantage <.015",
    reliable="pooled reference winner beats eligible parent in each sextet by >=.015. Miss if absent from fine list. Main only, common denominator",
    proposal="prefix width v4 count for equal-cost replay, one extra when available for expanded execution",
    select="B vs C by least expanded Main regret, then misses then latency. D uses winning structure plus R180 Main proposal prior. Pick best G1-eligible expanded variant the same way, or best diagnostic if none.",
    G1="Main >=12 roots and >=4 changes, positive actual net vs v4, lower regret, keep>=.95 and no violations. Non-Main unchanged. No training beyond exact reproduction.",
    G2="all sampled roots; v4 vs independent reference; net>0, per1000>=8, net/changes>=.05, keep>=.95, non-target keep>=.99, >=6 positive decks, drop2>0, unsupported category shift<=.05 per window, zero errors, 85 assets. absorption monitored",
    extra="Main relative miss reduction >=20%, lower Main and global regret, global mean search latency <=1.5x A, P95 goal 800ms. G1 also required",
    formal="only if all gates; 128 matched pairs, two-sided exact sign p<.05 and rate>.50, 20000 pair bootstrap seed185, all valid, no fallback, independent recount",
    cohort="16 uniformly sampled multi-action own-turn v4 windows per game. No tuning on acceptance. No replacement.",
    worlds="online original decision*1009+turn*37; reference 1850000000+100*root_id+10*batch+[1..6]")


def freeze():
    assert verify()["protected"]==85
    decks = list(old.SEEN)
    assert not set(decks).intersection(sum(tiers().values(),[]))
    rng = random.Random(185)
    grid = {}
    for i,(tag,offsets) in enumerate((("dev",[3]),("accept",[1,6]),("smoke",[2,5]))):
        grid[tag] = [[1851000000+i*10000+j*8+k,x,decks[(k+off)%8],1+(k+j)%2]
                     for j,off in enumerate(offsets) for k,x in enumerate(decks)]
    formal = [(a,b,f) for a in decks for b in decks for f in (1,2)]
    rng.shuffle(formal)
    grid["formal"] = [[1852000000+i,*s] for i,s in enumerate(formal)]
    assert len({s[0] for v in grid.values() for s in v})==168
    OUT.mkdir()
    plan = read(R183/"plan.json")
    assert plan["parent"]==r.digest(r.CHAMP_CKPT)
    write(OUT/"plan.json",dict(rules=RULES,schedule=grid,parent=plan["parent"],v4=r.digest(r.REPO/"trainer/sim/live_search.py"),
        decks={k:r.digest(r.REPO/"decks/ch07"/f"{k}.txt") for k in decks},
        R180=plan["models"]["r180"],R183=r.digest(r.REPO/"tools/r183_value.py"),workers=6))
    torch.set_num_threads(1)
    for k in ("train","dev"):
        assert all(set(s[1:3])<=set(decks) for s in plan["parts"][k])
        assert r.digest(R183.parent/"r181"/f"{k}.pt")==plan["hashes"][k]
    model = fit(load(plan,"train"),load(plan,"dev"))
    np.testing.assert_allclose(model[2],read(R183/"summary.json")["dev_loss"],atol=1e-6)
    with (OUT/"ranker.pt").open("xb") as f:
        torch.save(model,f)
    assert r.digest(R183.parent/"r180/candidate.pt")==plan["models"]["r180"]
    Candidate()
    write(OUT/"ranker.json",dict(sha=r.digest(OUT/"ranker.pt"),loss=model[2]))


def trajectory(job):
    tag,offset,spec = job
    roots = []
    class Driver(Projected):
        decks = spec[1:3]
        def answer(self,req):
            eng = self.eng
            p = req["p"]
            if req["t"] in WINDOWS and eng.gs.turn==p-1:
                acts = r.a.enumerate_actions(eng,req)
                if len(acts)>1:
                    search = r.make_search(r._MODEL,r._DB,r._DECK_IDS[spec[p]],r._DECK_IDS[spec[3-p]],old.POL)
                    frame,prior = r.project(eng,req,acts,len(roots)+1,search)
                    view = project(frame,eng,acts) if req["t"]=="main_action" else None
                    roots.append(dict(spec=spec,p=p,frame=frame,prior=prior,view=view))
            return super().answer(req)
    game,_ = old.game(spec,r._MODEL,1,driver_cls=Driver)
    assert game["valid"] and game["fb"]==0 and len(roots)>=16,(game.get("error"),len(roots))
    indices = sorted(random.Random(spec[0]).sample(range(len(roots)),16))
    for j,i in enumerate(indices):
        z = roots[i]
        z["id"] = offset+j
        with (OUT/tag/f"{offset+j}.pt").open("xb") as f:
            torch.save(z,f)
    return game


def root(tag,i):
    return torch.load(OUT/tag/f"{i}.pt",weights_only=False)


def searcher(z):
    p,s = z["p"],z["spec"]
    return r.make_search(r._MODEL,r._DB,r._DECK_IDS[s[p]],r._DECK_IDS[s[3-p]],old.POL)


def legal(frame):
    return [i for i,a in enumerate(frame["actions"]) if frame["t"]!="main_action" or eligible(a,frame["sync"])]


@torch.inference_mode()
def reference(job):
    tag,i = job
    z = root(tag,i)
    frame = z["frame"]
    ids = legal(frame)
    search = searcher(z)
    seeds = [1850000000+100*i+10*j for j in range(3)]
    item = dict(id=i,ids=ids,seeds=seeds,valid=False)
    try:
        vals = [simulate(search,frame,ids,s) for s in seeds]
        item.update(values=np.stack(vals),valid=True)
    except Exception:
        item["error"] = traceback.format_exc()
    with (OUT/tag/f"ref-{i}.pt").open("xb") as f:
        torch.save(item,f)
    return item["valid"],len(ids),item.get("error","")[-240:]


def sample(tag):
    plan = read(OUT/"plan.json")
    if tag=="accept":
        assert read(OUT/"selected.json")["name"] in ("B","C","D")
    base = 0 if tag=="dev" else 128
    specs = plan["schedule"][tag]
    (OUT/tag).mkdir()
    jobs = [(tag,base+16*i,s) for i,s in enumerate(specs)]
    with ProcessPoolExecutor(plan["workers"],initializer=init) as pool:
        games = list(pool.map(trajectory,jobs))
        write(OUT/tag/"games.json",games)
        print(tag,"games",len(games),flush=True)
        ok = count = 0
        for j,(valid,width,error) in enumerate(pool.map(reference,[(tag,base+n) for n in range(len(specs)*16)]),1):
            ok+=valid
            count+=width
            if j%32==0 or not valid:
                print(tag,j,ok,count,error,flush=True)


if __name__=="__main__":
    tag = sys.argv[1]
    assert tag in ("dev","accept")
    if tag=="dev":
        freeze()
    sample(tag)
