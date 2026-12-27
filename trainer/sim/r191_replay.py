"""Atomic paired admission, bounded FIFO replay and deterministic sampling."""
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import random

import training_cert
from r191_policy import ROOT, digest, require, sha, validate, sem
from r191_losses import targets

DECKS = "tuizi xingta airen_v2 hyj mxd 8ytjll gay jukufll tdc dct".split()
BLOCKED = set("8yfc wuyue bd2 anima doro wangxuan 8shutuizi airen".split())
SPLITS = ("train","dev","diagnostic","independent")


def registry(names=DECKS, approvals=None):
    pool = {}
    for name in names:
        require(name.isidentifier() or name.replace("_","").isalnum(),"deck path")
        require(name.lower() not in BLOCKED and (name in DECKS or name in (approvals or {})),
                "unapproved deck")
        pin = sha(ROOT/"decks/ch07"/(name+".txt"))
        if name not in DECKS:
            require(approvals[name]==pin,"deck SHA")
        pool[name] = pin
    require(pool and len(pool)==len(names),"pool")
    return pool


def pins(pool):
    def files(names):
        return digest({n:sha(Path(__file__).with_name(n+".py")) for n in names.split()})
    return dict(schema="r191_pair_v1", pool=digest(pool),
                rules=files("rules state training_gate training_cert live_search world_batch r191_rollout"),
                projection=digest([sha(ROOT/"tools"/f) for f in ("r172_validate_live_search_ab.py",
                                  "r174_observer_pairs.py","r174_wire.py")]),
                dsl=files("cards python_acts effects r190_dsl"),
                features=files("arena encode quest_features yesno_policy r190_semantics r191_policy"),
                models=files("arena r190_model r190_semantics"),
                semantic=sem.get_semantic_metadata({"vocab":sem.dsl.VOCAB}))


def schedule(pool,current,parent,history,mix,seed,split="train",mirror=True,cross=True):
    require(split in SPLITS and (mirror or cross) and set(mix)<={"self","parent","history"}
            and all(math.isfinite(v) and v>=0 for v in mix.values()) and sum(mix.values())>0
            and (history or not mix.get("history")), "schedule")
    rng = random.Random(seed)
    names = sorted(pool)
    rng.shuffle(names)
    # One complete round-robin. A bye on odd rounds balances participation.
    rounds = [[(d,d) for d in names]] if mirror else []
    ring = names + [None]*(len(names)%2)
    if cross:
        for _ in range(len(ring)-1):
            rounds.append([(a,b) for a,b in zip(ring[:len(ring)//2],reversed(ring)) if a and b])
            ring = ring[:1]+ring[-1:]+ring[1:-1]
    rng.shuffle(rounds)
    for pairs in rounds:
        rng.shuffle(pairs)
        for a,b in pairs:
            mode = rng.choices(list(mix),weights=list(mix.values()))[0]
            opponent = rng.choice(history) if mode=="history" else parent if mode=="parent" else current
            game_seed = rng.randrange(2**31)
            pair = digest([game_seed,a,b,current.version,opponent.version,split])
            yield [dict(pair_id=pair,game_id=pair+"-"+str(i),seed=game_seed,first=0,
                        generation=current.generation,split=split,leg=i,
                        decks=[pool[a],pool[b]][::1-2*i], names=[a,b][::1-2*i],
                        versions=[current.version,opponent.version][::1-2*i])
                   for i in range(2)]


def seal(row):
    return digest({k:v for k,v in row.items() if k not in ("receipt","outcome","target")})


def certify(games, contract, pool, catalog, split):
    require(len(games)==2, "incomplete pair")
    a,b = [g["spec"] for g in games]
    require(a["leg"]==0 and b["leg"]==1 and a["first"]==b["first"]==0 and
            all(a[k]==b[k] for k in ("seed","pair_id","generation","split")) and
            all(a[k]==b[k][::-1] for k in ("versions","names","decks")) and
            a["generation"]==catalog[a["versions"][0]]["generation"] and
            a["pair_id"]==digest([a["seed"],*a["names"],*a["versions"],split]), "pair mismatch")
    for game in games:
        s = game["spec"]
        require(len(s["versions"])==len(s["names"])==len(s["decks"])==2 and
                s["split"]==split and game["pins"]==contract and
                s["decks"]==[pool[d] for d in s["names"]] and
                game["models"]==[catalog[v] for v in s["versions"]] and
                s["game_id"]==s["pair_id"]+"-"+str(s["leg"]), "provenance")
        require(game["ended"] is True and game["truncated"] is False and not game["errors"]
                and game["rows"] and training_cert.terminal_valid(game["terminal"],game["winner"]),
                "abnormal path or terminal")
        rows = game["rows"]
        expected = [dict(r) for r in rows]
        targets(expected,game["winner"],**game["returns"])
        for i,(r,e) in enumerate(zip(rows,expected)):
            x = r["x"]
            validate(x)
            n = len(x["mask"])
            j = r["pick"]
            require(type(r["turn"]) is int and r["turn"]>=0 and isinstance(r["phase"],str)
                    and isinstance(r["decision"],str) and r["seq"]==i and r["receipt"]==seal(r) and r["player"] in (0,1)
                    and r["actor"]==s["versions"][r["player"]] and r["observed"] is True
                    and r["outcome"]==e["outcome"] and r["target"]==e["target"] and
                    type(j) is int and 0<=j<n and x["mask"][j] and
                    r["executed"]==x["actions"][j], "decision mismatch")
            p = r["prior"]
            require(len(p)==len(r["q"])==len(r["coverage"])==n and
                    math.isclose(sum(p),1.,abs_tol=1e-5) and all(
                        0<=v<=1 and (x["mask"][k] or v==0) for k,v in enumerate(p)),
                    "behavior prior")
            require(all(flag is (v is not None) and (v is None or x["mask"][k] and math.isfinite(v))
                        for k,(flag,v) in enumerate(zip(r["coverage"],r["q"]))),"search mask")
            if r["source"]=="model":
                require(r["behavior"]==p[j]>0 and not any(r["coverage"]) and r["leaf"] is None,
                        "behavior mismatch")
            else:
                require(r["source"]=="v4" and r["behavior"] is None and
                        r["branch_version"]==r["actor"] and
                        (not any(r["coverage"]) or r["coverage"][j] and sum(r["coverage"])>=2),
                        "unknown policy or search")
                leaves = r["leaf"]
                require(len(leaves)==6*sum(r["coverage"]) and
                        r["branch_weights"]==catalog[r["actor"]]["branch_weights"],"branch evidence")
                seeds = None
                for k,v in enumerate(r["q"]):
                    if v is None:
                        continue
                    group = [leaf for leaf in leaves if leaf["candidate"]==k]
                    order = [leaf["seed"] for leaf in group]
                    require(len(group)==len(set(order))==6 and (seeds is None or seeds==order)
                            and all(type(l["terminal"]) is bool and
                                    (not l["terminal"] or abs(l["value"])==1) for l in group)
                            and math.isclose(sum(l["value"] for l in group)/6,v),"world mismatch")
                    seeds = order
        digest(game)


def manifest(snapshot):
    from r191_policy import state_hash, base
    return dict(branch_weights=state_hash(base(snapshot._net)),generation=snapshot.generation,mode=snapshot.mode,architecture=snapshot.structure,
                weights=snapshot.weights,semantic=snapshot.semantic)


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False),encoding="utf8")
    os.replace(tmp,path)


class Replay:
    """Single writer. Commit shard before manifest. Unlisted shards never load."""
    def __init__(self, root, pool, catalog, split, capacity=10000, source="official"):
        require(split in SPLITS and capacity>0 and source in ("official","ENGINEERING_ONLY"),"replay")
        self.root = Path(root)/source/split
        self.root.mkdir(exist_ok=True,parents=True)
        require(not BLOCKED.intersection(k.lower() for k in pool),"blocked deck")
        self.pool,self.catalog,self.split,self.capacity = pool,catalog,split,capacity
        self.contract = pins(pool)
        self.path = self.root/"manifest.json"
        self.key = digest([source,split,self.contract,capacity])
        self.entries,self.seen = [],set()
        if self.path.exists():
            m = json.loads(self.path.read_bytes())
            require(m["key"]==self.key and m["checksum"]==digest([m["entries"],m["seen"]]),"manifest")
            self.entries,self.seen = m["entries"],set(m["seen"])
            for entry in self.entries:
                self.read(entry)

    def read(self,entry):
        path = self.root/entry["file"]
        require(path.parent==self.root and sha(path)==entry["sha"],"shard SHA")
        games = json.loads(path.read_bytes())
        certify(games,self.contract,self.pool,self.catalog,self.split)
        require(entry["status"]=="certified" and entry["id"]==games[0]["spec"]["pair_id"] and
                entry["generation"]==games[0]["spec"]["generation"] and
                entry["size"]==sum(len(g["rows"]) for g in games),"shard manifest")
        return games

    def add(self,games):
        try:
            certify(games,self.contract,self.pool,self.catalog,self.split)
            spec = games[0]["spec"]
            key = spec["pair_id"]
            require(key not in self.seen,"duplicate pair")
            size = sum(len(g["rows"]) for g in games)
            require(size<=self.capacity,"capacity")
        except (ValueError,TypeError,KeyError,IndexError,AttributeError) as exc:
            with (self.root/"quarantine.jsonl").open("a",encoding="utf8") as f:
                print(json.dumps(dict(status="isolated",reason=str(exc),games=games),default=str),file=f)
            raise ValueError("pair isolated: "+str(exc)) from exc
        path = self.root/f'g{spec["generation"]}-{key}.json'
        atomic(path,games)
        entries = self.entries+[dict(id=key,size=size,generation=spec["generation"],
                                     file=path.name,sha=sha(path),status="certified")]
        removed = []
        while sum(e["size"] for e in entries)>self.capacity:
            removed.append(entries.pop(0))
        seen = sorted(self.seen|{key})
        atomic(self.path,dict(entries=entries,seen=seen,key=self.key,checksum=digest([entries,seen])))
        self.entries,self.seen = entries,set(seen)
        for e in removed:
            (self.root/e["file"]).unlink()

    def sample(self, count, current, seed, *, fresh=1., max_age=2, objective="joint"):
        require(self.split=="train" and objective in ("joint","value","policy","pg")
                and 0<=fresh<=1 and count>0, "sampling")
        buckets = [[],[]]
        for entry in self.entries:
            for game in self.read(entry):
                for r in game["rows"]:
                    age = current.generation-self.catalog[r["actor"]]["generation"]
                    new = r["actor"]==current.version
                    if not 0<=age<=max_age or objective=="policy" and sum(r["coverage"])<2:
                        continue
                    if objective=="pg" and not (new and r["source"]=="model" and r["behavior"]):
                        continue
                    buckets[int(new)].append(r)
        rng = random.Random(seed)
        n = round(count*fresh)
        batch = rng.sample(buckets[1],n)+rng.sample(buckets[0],count-n)
        rng.shuffle(batch)
        return batch

    def stats(self):
        stats = defaultdict(Counter)
        for entry in self.entries:
            for g in self.read(entry):
                for i,v in enumerate(g["spec"]["versions"]):
                    stats[v]["games"] += 1
                    stats[v]["wins"] += i==g["winner"]
                for r in g["rows"]:
                    c = stats[r["actor"]]
                    c["decisions"] += 1
                    c["phase/"+r["phase"]] += 1
                    c["pick/"+str(r["executed"]["kind"])] += 1
                    for kind in {a["kind"] for a in r["x"]["actions"]}:
                        c["offer/"+str(kind)] += 1
        for c in stats.values():
            c["win_rate"] = c["wins"]/c["games"]
        return dict(stats)
