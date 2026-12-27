"""Read existing evidence only. No simulation or parameter updates."""
import gzip
import json
from collections import Counter
import sys
import torch
from r189_c2 import OUT, OLD, BASE_SHA, CONTROL, POOL, validate, schedule, run, r, r188, cert, read, put


def history():
    from r189_release import terminal_issue
    assert cert.digest(OLD/"manifest.json")==BASE_SHA
    counts = Counter()
    for item in read(OLD/"manifest.json")["shards"]:
        p = OLD/(item["id"]+".audit.gz")
        assert cert.digest(p)==item["sha"][0]
        a = json.loads(gzip.decompress(p.read_bytes()))
        counts[terminal_issue(a) or "root_ok"]+=1
        counts[item["split"]]+=a["game"]["samples"]
        for e in a["events"]:
            for b in e.get("branches",[]):
                counts["worlds"]+=1
                counts["terminal_proof"]+="terminal" in b
                counts["absolute_one"]+=abs(b["value"])==1
    result = dict(manifest=BASE_SHA,counts=counts,status="RESEARCH_ONLY",
                  reason="No independent terminal boundary or post-terminal trace for old search worlds")
    put(OUT/"history.json",result)
    print(result)


@torch.inference_mode()
def verify():
    run.init()
    sha = cert.digest(OUT/"manifest.json")
    manifest = read(OUT/"manifest.json")
    stats = read(OUT/"manifest-stats.json")
    plan = read(OUT/"C-continuation.json")
    base = read(OUT/"C-plan.json")
    assert plan["original_plan"]==cert.digest(OUT/"C-plan.json")
    assert plan["previous_freeze"]==base["freeze"] and plan["resume_index"]==64
    assert all(plan[k]==v for k,v in base.items() if k!="freeze")
    assert stats["manifest_sha"]==sha and plan==manifest["plan"]
    assert (plan["games"],plan["splits"])==schedule() and plan["eligible"]==POOL
    assert cert.digest(CONTROL/"controls.json")==plan["controls"]
    assert cert.digest(CONTROL/"dictionary.json")==plan["dictionary"]
    assert r.digest(r.CHAMP_CKPT)==plan["parent"]
    dictionary = read(CONTROL/"dictionary.json")
    assert set(dictionary)==set(POOL)
    known = {cid:c for d in dictionary.values() for cid,c in d["cards"].items()}
    for cid,c in known.items():
        assert c["model_id"]==r._MODEL.card_lookup.get(cid,0)
        assert c["model_known"]==bool(c["model_id"]) and isinstance(c["programs"],list)
    for suffix in ("start","terminal.json","source.gz","audit.gz","x.gz","y.gz"):
        assert len(list(OUT.glob("C????."+suffix)))==384
    shards = {item["id"]:item for item in manifest["shards"]}
    assert len(shards)==len(manifest["shards"])
    decisions = set()
    worlds = branches = cleanup = failures = 0
    totals,labels,sides = Counter(),Counter(),Counter()
    splits = {s:Counter() for s in ("train","dev","diagnostic")}
    seeds = {}
    for i,spec in enumerate(plan["games"]):
        gid = f"C{i:04d}"
        g,w = validate(plan,i)
        failures += len(g["failed_searches"])
        cleanup += bool(g["terminal"] and g["terminal"]["tail"])
        assert (gid in shards)==(f"C{i^1:04d}" in shards)
        if gid not in shards:
            assert gid in manifest["quarantine"]
            continue
        worlds += w
        item = shards[gid]
        split = item["split"]
        assert g["data_status"]==cert.READY and g["valid"] and not g["errors"]
        assert item["sha"]==g["sha"] and item["spec"]==spec and split==plan["splits"][i//2]
        assert seeds.setdefault(spec[0],split)==split
        splits[split].update(spec[1:3])
        sides.update([spec[1]])
        totals[split]+=g["samples"]
    assert totals==stats["split"] and len(seeds)*2==len(shards)
    largest = 0
    for split,n in totals.items():
        def checked():
            nonlocal branches
            for x,y in cert.load(OUT,sha,split):
                for a,index in zip(x["actions"],x["card_ids"],strict=True):
                    cid = a["card"]
                    if cid in (None,""):
                        assert (cid,a["kind"],index) in ((None,"skip",0),("","pass",0))
                    else:
                        assert cid in known
                    assert index==r._MODEL.card_lookup.get(cid,0)
                branches += 6*sum(y["evaluated"])
                yield x,y
        count = 0
        for inputs,mask,ys in cert.batches(checked()):
            assert not (mask & ~inputs["mask"]).any()
            lp,*_ = r._MODEL.policy_distribution(**inputs)
            for probs,y in zip(lp.exp().tolist(),ys,strict=True):
                key = (y["game"],y["decision"])
                assert key not in decisions
                decisions.add(key)
                count+=1
                labels[shards[y["game"]]["spec"][y["seat"]]]+=1
                largest = max(largest,max(abs(a-b) for a,b in zip(probs,y["prior"])))
        assert count==n
    assert labels==stats["labels"] and largest<1e-4
    protected = r188.verify()["protected"]
    assert protected==85 and cert.digest(OLD/"manifest.json")==BASE_SHA
    result = dict(sha=sha,planned=384,started=384,terminal=384,valid=len(shards),pairs=len(seeds),
        samples=len(decisions),split=totals,labels=labels,first=sides,participation=splits,
        protected=protected,forward_max_error=largest,terminal_worlds=worlds,worlds=branches,
        cleanup=cleanup,failed_searches=failures,unknown=sum(not c["model_known"] for c in known.values()),
        cards=len(known),post_terminal_prohibited=0)
    put(OUT/"verification.json",result)
    print(result,flush=True)


if __name__=="__main__":
    {"verify":verify,"history":history}[sys.argv[1]]()
