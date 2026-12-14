"""Isolated R30 comparison only. Never import this runner in a learner.
python tools/layered_round30.py REPO RUN_ROOT NEW_OUTPUT
"""
from collections import Counter
from hashlib import sha256
import gc
import json
from pathlib import Path
import platform
import sys
from time import perf_counter as clock, process_time
from unittest.mock import patch

import psutil
from audit_round27 import base, repo, out, inputs, g, arena, pool, torch
import continuous_gate as cg

# The read-only R29 job and definition artifacts anchor the experiment,
# independent of any output being checked. No reference answers enter play.
REFERENCE = (
    "d6669019cc14bdd8e382cd04549681b4f4e13db7bbdffcfe45ec75bdaee76d2e",
    "8658a05dc933128e37e404e80a1451c0e015812113ddd6c58d99003b055067c9",
    "1ce67c99c31334f389b620acd37e9f399817b221b8c447a51ae4ac9274709312",
    "4cc02670731837b276a7711c308fa77d282d73413fbde87fbcbf02d98586f062",
)
PINS = {
    "continuous_gate": "485c8eb0b2a36b0e79b8dfb94674dd3cf49131cd09dba84589169cd041eb11d4",
    "effect_contracts": "80ee03a44e035128e3a0e11917e5d7ff1015e52c427f5f5a7df30b248931b4fe",
    "test_engine": "83f9b754fe52a4c8b5f77994497eb534556d66be1d9462855d642f67aed0e2f2",
    "test_continuous_gate": "850649c7103ec61a7e5ff5d20191c2b7ab9aef1f637bb3069190bde5cf8a251f",
}
require = g.require


def pinned(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest()==expected, "version "+path.name)
    return data


def reference(i):
    return json.loads(pinned(base/f"r29/after/w1-{i}.json",REFERENCE[i]))


def certify(db, jobs):
    for name, pin in PINS.items():
        pinned(repo/f"trainer/sim/{name}.py",pin)
    hashes = json.loads(pinned(base/"r27/input-hashes.json",
        "10ef427c72743863e914180e0d29b5e1a16020365b8cb38803ca0fdfb47d3cbf"))
    for key,pin in hashes.items():
        pinned(base/key if "/" in key else repo/"decks/ch07"/key,pin)
    matrix = json.loads(pinned(base/"r29/matrix.json",
        "c6625c10ffd7e18747d7484b1e5fdb434496784997c084475e260f84a033a395"))
    verified = {x["hash"] for x in matrix if x["verified"]==x["count"] and x["count"]}
    require(len(verified)==14 and len(jobs)==4,"qualification")
    allowed = {}
    for i,job in enumerate(jobs):
        ref = reference(i)
        require(dict(job,version=ref["job"]["version"])==ref["job"],"frozen inputs")
        for r in ref["continuous"]:
            card, idx = db.get(r["card"]), r["block"]
            block = card.blocks[idx]
            h = g.digest(block.body)
            require(h in verified and block.arg==r["scope"] and block.label=="Cont"
                    and not block.granted and not block.grants and not r["dynamic"]
                    and r["obligation"].endswith(" static "+h),"definition")
            allowed[id(block.body)] = (card,idx,block.arg,h)
    require({v[-1] for v in allowed.values()}==verified, "coverage")
    return allowed


class Light(cg.Sweep):
    """Reuse R29 enumeration, reset, cache and lifecycle. No independent
    per-recipient branch evaluation or addition. Keep a small effect witness."""
    def start(self, body, src, p, targets, obligation):
        self.current = None
        key = (src,id(body))
        if key not in self.expected:
            return
        owner,idx,scope,domain,ops = self.expected[key]
        card,j,kind,h = self.e.registry[id(body)]
        require(src.card is card and idx==j and scope==kind and p is owner
                and card.blocks[idx].arg==scope and obligation.endswith(" static "+h),"definition")
        if scope=="MemoryGiveHand" or any(x[2]=="if" for x in ops):
            require(len(targets)==min(1,len(domain)),"arity")
        else:
            require(tuple(targets)==domain,"group")
        for t in targets:
            require(t in domain and t in self.reset and t.owner==p.idx
                    and self.e.gs.cards_by_uid[t.uid] is t,"recipient")
            self.seen[key,t]+=1
            require(self.seen[key,t]==1,"duplicate")
        self.current = (src,tuple(targets),p,dict(obligation=obligation,sweep=self.sweep_id,
            source=src.uid,block=idx,scope=scope,seat=p.idx+1,slot=src.zone.name,pos=src.pos))
        self.special = self.extras()

    def extras(self):
        return [(tuple(map(cg.grant,c.static_grants)),tuple(c.extra_triggers)) for c in self.members]

    def finish(self,ctx):
        if self.current:
            src,targets,p,r = self.current
            require(ctx.source is src and ctx.owner is p and not ctx.unsupported
                    and tuple(ctx.continuous_recipients)==targets,"return")
            require(self.extras()==self.special,"grant")
            for c in self.reset:
                if c not in targets:
                    require(c.static_bonus==self.bonuses[c],"nonrecipient")
            r["targets"] = [[t.uid,cg.vector(t)] for t in targets]
            self.proofs.append(r)
        for c in self.reset:
            self.bonuses[c]=dict(c.static_bonus)
        self.current=None


def project(x):
    r = {k:x[k] for k in ("obligation","sweep","source","block","scope","seat","slot","pos")}
    return dict(r,targets=[[t["uid"],t["final"]] for t in x["targets"]])


def compare(r, ref, job, mode):
    g.check_results([r],[job])
    require("exception" not in r and r["status"]=="rejected" and not r["actor_rows"],"verdict")
    for k in ("rows","programs","setup","initial","final","truncated","terminated",
              "winner","reward","reasons"):
        require(r[k]==ref[k],k)
    rules = Counter(ref["rules"])
    if mode=="base":
        rules.update(x["obligation"] for x in ref["continuous"])
        require(not r["continuous"],"base")
    elif mode=="light":
        require(r["continuous"]==[project(x) for x in ref["continuous"]],"witness")
    else:
        require(mode=="strict" and r["continuous"]==ref["continuous"],"strict")
    require(Counter(r["rules"])==rules,"obligations")


class Diagnostic(g.StrictEngine):
    # Same sampling, instrumentation and transport, only CONT verification off.
    recompute_static = arena.Engine.recompute_static
    hand_continuous = arena.Engine.hand_continuous


def timed(mode,registry,metrics):
    parent = Diagnostic if mode=="base" else g.StrictEngine

    class Meter(parent):
        def recompute_static(self):
            start=clock()
            super().recompute_static()
            metrics["board"]+=clock()-start

        def hand_continuous(self,p):
            start=clock()
            super().hand_continuous(p)
            metrics["hand"]+=clock()-start
    Meter.registry = registry
    return Meter


def trial(mode, jobs, args, registry, folder):
    folder.mkdir()
    proc=psutil.Process()
    stats=Counter()
    gc.collect()
    engine=timed(mode,registry,stats)
    sweep=Light if mode=="light" else cg.Sweep
    # Single-process diagnostic. Restore even on unexpected failure.
    with patch.object(g,"StrictEngine",engine),patch.object(cg,"Sweep",sweep):
        for i,job in enumerate(jobs):
            start,cpu=clock(),process_time()
            r=g.collect(job,*args)
            collected=clock()
            packet=g.pack(r)
            data=g.unpack(packet)
            stats["cpu"]+=process_time()-cpu
            stats["collect"]+=collected-start
            stats["transport"]+=clock()-collected
            stats["max_rss_sample"]=max(stats["max_rss_sample"],proc.memory_info().rss)
            stats["bytes"]+=len(packet[1])
            stats["calls"]+=len(data["continuous"])
            stats["model"]+=sum(x["source"]=="model" for x in data["rows"])
            stats["learner"]+=sum(x["source"]=="model" and x["seat"]==job["seat"] for x in data["rows"])
            (folder/f"{i}.z").write_bytes(packet[1])
            # Disk I/O and retrospective reference comparison outside timing.
            compare(data,reference(i),job,mode)
            del r,data,packet
    stats["seconds"]=stats["collect"]+stats["transport"]
    stats["games_s"]=4/stats["seconds"]
    stats["actor_s"]=stats["learner"]/stats["seconds"]
    stats["continuous"]=stats["board"]+stats["hand"]
    return dict(stats,mode=mode)


def setup():
    db,decks,model,meta=inputs()
    jobs=[dict(meta,episode=f"R27-D{i}",seed=270001+i,seat=i%2+1,first=1,
               decks=[name,pool[(i+1)%4]],frozen=False) for i,name in enumerate(pool)]
    return jobs,(db,decks,model),certify(db,jobs)


if __name__=="__main__":
    out.mkdir()
    start=clock()
    jobs,args,registry=setup()
    modes=["strict","light","base"]
    order=[modes]+[modes[i:]+modes[:i] for i in (0,1,2,2,1,0)]
    (out/"plan.json").write_bytes(g.canonical(dict(jobs=jobs,order=order,setup=clock()-start,
        cpu=platform.processor(),python=sys.version,script=sha256(Path(__file__).read_bytes()).hexdigest(),
        before=g.weights(args[-1]),training_eligible=False)))
    with (out/"times.jsonl").open("w") as f:
        for rep,sequence in enumerate(order):
            for mode in sequence:
                row=trial(mode,jobs,args,registry,out/f"{rep}-{mode}")
                print(json.dumps(dict(row,rep=rep)),file=f,flush=True)
                print(rep,mode,row["seconds"],flush=True)
    after=g.weights(args[-1])
    require(after==jobs[0]["weights"],"weights")
    print(after)
