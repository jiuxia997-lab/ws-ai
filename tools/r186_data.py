"""Fresh, game-disjoint samples and checked CRN labels for proposal learning."""
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from r185_roots import (OUT as REF, RULES, r, old, verify, read, write, tiers, init,
                        legal, searcher, simulate, Projected, WINDOWS, project)
from r184_search import kind
from action_afterstate import afterstates

OUT = REF.parent/"r186"
START = dict(train=0,dev=4000,accept=5000)


def freeze():
    assert verify()["protected"]==85
    decks = list(old.SEEN)
    assert len(decks)==8 and not set(decks).intersection(sum(tiers().values(),[]))
    grid = {}
    for i,(tag,n) in enumerate(zip(("train","dev","accept","smoke"),(80,16,32,16))):
        grid[tag] = [[1861000000+i*10000+j,decks[j%8],decks[(j+j//8+2*i+1)%8],1+(j+j//8)%2]
                     for j in range(n)]
    pairs = [(a,b,f) for a in decks for b in decks for f in (1,2)]
    random.Random(186).shuffle(pairs)
    grid["formal"] = [[1862000000+i,*s] for i,s in enumerate(pairs)]
    assert len({s[0] for v in grid.values() for s in v})==272
    rules = dict(RULES,dev=256,accept=512,
        cohort="uniform shuffle by stratum, train Main 512 then up to 3072 if G1. dev/accept 75% Main, rest other own-turn windows",
        worlds="online v4 untouched. reference 1860000000+100*id+10*batch+[1..6]. train repeat top and anchor plus all within .015 of best if best > anchor by .001, dev/accept 3 full",
        proposal="A v4 B R185 C. C/D DeepSets without/with prior at A width incl eligible anchor. E better learned +1",
        G1="C/D Main vs A >=128 roots >=20 reliable winners. reliable recall +5pp or proposal loss -10%, neither worse by >2pp or >5% respectively. >=2 reliable target mechanisms gain hits (>=5 each, including nonmove). >=4 changes, positive actual net, lower final regret, keep>=.95, nonMain identical, zero violations",
        select="G1 passing first then lowest Main final regret, proposal regret, name. E only after choosing C/D. No retries. After expansion recheck G1. Select one passing C/D or E (same criteria) before acceptance.",
        low="prior <.05. Cross-mechanism pairs with all 3 differences same sign >=.015, ties half",
        formal=RULES["formal"].replace("185","186"))
    prev = read(REF/"plan.json")
    assert prev["parent"]==r.digest(r.CHAMP_CKPT)
    assert prev["decks"]=={k:r.digest(r.REPO/"decks/ch07"/f"{k}.txt") for k in decks}
    OUT.mkdir()
    write(OUT/"plan.json",dict(schedule=grid,rules=rules,parent=prev["parent"],decks=prev["decks"],workers=6))


def save(path,z):
    with path.open("xb") as f:
        torch.save(z,f)


def load(path):
    return torch.load(path,weights_only=False,map_location="cpu")


def trajectory(job):
    tag,spec = job
    rows = []
    class Driver(Projected):
        decks = spec[1:3]
        def answer(self,req):
            eng,p = self.eng,req["p"]
            if req["t"] in WINDOWS and eng.gs.turn==p-1:
                acts = r.a.enumerate_actions(eng,req)
                if len(acts)>1:
                    search = r.make_search(r._MODEL,r._DB,r._DECK_IDS[spec[p]],r._DECK_IDS[spec[3-p]],old.POL)
                    frame,prior = r.project(eng,req,acts,len(rows)+1,search)
                    main = req["t"]=="main_action"
                    if main or tag!="train":
                        view = project(frame,eng,acts) if main else None
                        save(OUT/tag/f"{spec[0]}-{len(rows)}.pt",dict(spec=spec,p=p,frame=frame,prior=prior,view=view))
                    rows.append(main)
            return super().answer(req)
    game,_ = old.game(spec,r._MODEL,1,driver_cls=Driver)
    assert game["valid"] and game["fb"]==0,game.get("error")
    return game,rows


def root(tag,i):
    z = load(OUT/tag/(read(OUT/tag/"roots.json")[i-START[tag]]+".pt"))
    z["id"] = i
    return z


@torch.inference_mode()
def reference(job):
    tag,i = job
    z = root(tag,i)
    frame = z["frame"]
    ids = legal(frame)
    search = searcher(z)
    if z["view"] is not None:
        sync = frame["sync"]
        search._moves_this_turn = sync["moves"]
        last = sync["last"]
        search._last_move_pair = (last["from"],last["to"]) if last else None
    p = np.asarray(z["prior"]["probabilities"])
    base = search._propose_candidates(frame,p.tolist())
    assert base and set(base)<=set(ids)
    anchor = ids.index(base[0])
    seed = 1860000000+100*i
    v = simulate(search,frame,ids,seed)
    q = v.mean(1)
    repeat = list(range(len(ids)))
    batches = 3
    if tag=="train":
        batches = 2 if q.max()-q[anchor]>.001 else 1
        repeat = sorted({anchor,*np.where(q>=q.max()-.015)[0].tolist()}) if batches==2 else []
    values = np.full((batches,len(ids),6),np.nan)
    values[0] = v
    seeds = [seed+10*j for j in range(batches)]
    for j in range(1,batches):
        values[j,repeat] = simulate(search,frame,[ids[k] for k in repeat],seeds[j])
    adv = values-values[:,anchor:anchor+1]
    kinds = [kind(a,frame["me"]["stage"]) for a in frame["actions"]]
    save(OUT/tag/f"ref-{i}.pt",dict(id=i,ids=ids,seeds=seeds,valid=True,values=values,
        v4=base,mask=[j in ids for j in range(len(p))],rank=(p[:,None]>p).sum(0)+1,
        kinds=kinds,adv=np.nanmean(adv,(0,2)),sd=np.nanstd(adv,(0,2)),repeat=repeat,
        after=afterstates(z["view"],r._DB) if z["view"] is not None else None))
    return np.isfinite(values).sum()


def sample(tag):
    plan = read(OUT/"plan.json")
    if tag in ("expand","accept"):
        assert read(OUT/("probe.json" if tag=="expand" else "selected.json"))["passed"]
    t = time.time()
    with ProcessPoolExecutor(plan["workers"],initializer=init) as pool:
        if tag=="expand":
            tag,start = "train",512
            keys = read(OUT/tag/"roots.json")
        else:
            start = 0
            (OUT/tag).mkdir()
            specs = plan["schedule"][tag]
            rows = list(pool.map(trajectory,[(tag,s) for s in specs]))
            write(OUT/tag/"games.json",[g for g,_ in rows])
            rng = random.Random(186+START[tag])
            keys = []
            for main,n in ([(True,3072)] if tag=="train" else [(True,len(specs)*12),(False,len(specs)*4)]):
                group = [f"{s[0]}-{j}" for s,(_,flags) in zip(specs,rows) for j,m in enumerate(flags) if m==main]
                rng.shuffle(group)
                assert len(group)>=(512 if tag=="train" else n),len(group)
                keys.extend(group[:n])
            write(OUT/tag/"roots.json",keys)
            print(tag,len(specs),len(keys),flush=True)
        end = 512 if tag=="train" and not start else len(keys)
        jobs = [(tag,START[tag]+j) for j in range(start,end)]
        count = 0
        for j,n in enumerate(pool.map(reference,jobs),1):
            count+=n
            if j%16==0 or j==len(jobs):
                print(tag,start+j,end,count,round(time.time()-t),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="start":
        freeze()
        sample("train")
        sample("dev")
    else:
        sample(sys.argv[1])
