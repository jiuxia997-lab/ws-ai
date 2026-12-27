"""Recompute admission from frozen game shards and publish only qualified C games."""
import gzip
import json
import sys
import time
from collections import Counter

import training_cert as cert
from r189 import OUT, read, put, freeze, batch, DECKS, r188


def historical():
    rows = [json.loads(line) for line in (r188.OUT/"games.jsonl").read_text("utf8").splitlines()]
    certs = [cert.classify(g) for g in rows]
    changed = sum(a["status"] != g["data_status"] for a,g in zip(certs,rows))
    counts = Counter(a["status"] for a in certs)
    assert changed == 20 and counts == dict(REJECT=2,EXCLUDE_INCOMPLETE=6,REVIEW=23,UNCERTIFIED=17)
    evidence = []
    for g in rows:
        if g["valid"]:
            continue
        seed = g["spec"][0]
        before = read(OUT/f"replay-{seed}.json")
        causal = read(OUT/f"causal-{seed}.json")
        assert all(before["row"][k] == g[k] for k in ("spec","steps","trace_actions","sources","winner"))
        failures = before["failures"]
        assert len(failures)==g["sources"]["search_failure"]
        assert failures[0]["pending"][0]["card"]=="LHS/W122-053"
        assert all(len(x["floating"]) in (2,4) and set(failures[0]["floating"]) <= set(x["floating"])
                   and x["fallback"] and not x["root_changed"] for x in failures)
        assert all(w["exception"]=="PublicFrameMismatch" for x in failures for w in x["worlds"])
        evidence.append(dict(seed=seed, failures=len(failures),worlds=sum(len(x["worlds"]) for x in failures),
                             residual=Counter(len(x["floating"]) for x in failures),first=failures[0]["decision"],causal=len(causal["failures"]),
                             baseline=len(read(OUT/f"before-{seed}.json")["failures"])))
    return dict(counts=counts,changed=changed,reproduction=evidence,
                decisions=[dict(spec=g["spec"],cert=a) for g,a in zip(rows,certs)])


def inspect(plan,i):
    gid = plan["stage"]+f"{i:04d}"
    row = read(OUT/(gid+".json"))
    paths = [OUT/(gid+"."+suffix+".gz") for suffix in ("audit","x","y")]
    assert row["sha"] == [cert.digest(p) for p in paths]
    audit, xs, ys = [json.loads(gzip.decompress(p.read_bytes())) for p in paths]
    g = audit["game"]
    assert g == {k:v for k,v in row.items() if k!="sha"}
    assert g["spec"]==plan["games"][i] and g["id"]==gid
    assert cert.classify(g,plan)==g["cert"] and g["data_status"]==g["cert"]["status"]
    if g["data_status"]=="REJECT":
        return row, xs, ys
    events = audit["events"]
    assert Counter(e["source"] for e in events)==g["sources"]
    assert len(events)==len(audit["answers"])==g["steps"]
    assert len(xs)==len(ys)==g["samples"]
    assert len(set(y["decision"] for y in ys))==len(ys)
    assert all(b["applied"] and not b.get("error") and all(a[2] in ("forced","model") for a in b["answers"])
               for e in events for b in e.get("branches",[]))
    for x,y in zip(xs,ys):
        cert.validate(x,y)
        e = events[y["seq"]]
        assert e["kind"]==y["window"] and e["decision"]==y["decision"] and e["source"]=="searched"
        assert e["legal"]==len(x["mask"]) and e["probabilities"]==y["prior"]
        assert e["index"]==y["pick"] and e["seat"]==y["seat"]
        assert y["value"] == (1 if g["winner"]==y["seat"]-1 else -1)
        assert {j for j,v in enumerate(y["worlds"]) if v} == set(e["proposed"])
        for j in e["proposed"]:
            branches = [b for b in e["branches"] if b["index"]==j]
            assert y["worlds"][j]==[b["value"] for b in branches]
            assert y["seeds"]==[b["seed"] for b in branches]
    return row,xs,ys


def acceptance():
    plan = read(OUT/"A-plan.json")
    decks, controls = read(OUT/"dictionary.json"),read(OUT/"controls.json")
    rows, missing, metrics = [], [], Counter()
    windows, mechanisms, tiers, labels = Counter(), Counter(), Counter(), Counter()
    for i,spec in enumerate(plan["games"]):
        gid = f"A{i:04d}"
        assert read(OUT/(gid+".start"))==spec
        if not (OUT/(gid+".json")).exists():
            missing.append(gid)
            failure = dict(id=gid,spec=spec,valid=False,bad=["missing artifact"],issues={},rules={},
                           sources={},checks={},stats=[{},{}],errors=["missing artifact"],
                           ended=False,truncated=False,fb=0,branch_errors=0)
            failure["cert"] = cert.classify(failure,plan)
            failure["data_status"] = failure["cert"]["status"]
            rows.append(failure)
            continue
        g,xs,ys = inspect(plan,i)
        rows.append(g)
        metrics["saved"]+=1
        metrics["samples"]+=len(ys)
        metrics["event_records"]+=sum("event" in a for a in g["trace_actions"])
        for x,y in zip(xs,ys):
            windows[y["window"]]+=1
            labels[spec[y["seat"]]]+=1
            mechanisms[x["actions"][y["pick"]]["kind"] or y["window"]]+=1
            tiers[y["tier"]]+=1
            metrics["searched"]+=sum(v is not None for v in y["worlds"])
            metrics["offered"]+=len(x["actions"])
            metrics["qualified"]+=int(g["data_status"]==cert.READY)
    put(OUT/"admission.json",[dict(id=g["id"],spec=g["spec"],cert=g["cert"]) for g in rows])
    put(OUT/"legacy.json",historical())
    for a,b in zip(rows[::2],rows[1::2]):
        seed,d1,d2,*tail = a["spec"]
        assert b["spec"]==[seed,d2,d1,*tail]
    matrix = {}
    for dk in DECKS:
        stats = Counter()
        for g in rows:
            if dk in g["spec"][1:3]:
                if g["id"] in missing:
                    stats["missing"]+=1
                    continue
                stats.update(g["stats"][g["spec"].index(dk)-1])
                stats[g["spec"][-1]]+=1
        assert stats["v4"]+stats["raw"]+stats["missing"]==8
        printed = [a for c in decks[dk]["cards"].values() for a in c["acts"] if not a["granted"]]
        ready = sum(dk in g["spec"][1:3] and g["data_status"]==cert.READY for g in rows)
        status = "TRAINING READY" if not missing and ready and not plan["blocked"][dk] else (
            "HOLD" if any(a["reason"] for a in printed) or not stats["v4"] else "CONDITIONAL")
        matrix[dk] = dict(static=sum(len(c["programs"]) for c in decks[dk]["cards"].values()),
                          printed=len(printed),bound=sum(a["index"] is not None for a in printed),
                          represented=sum("error" not in x for x in controls[dk].values()),stats=stats,
                          blocked=plan["blocked"][dk],ready_games=ready,status=status)
    result = dict(matrix=matrix,completed=sum(g["ended"] for g in rows),recomputed=48-len(missing),
                  missing=missing,metrics=metrics,windows=windows,mechanisms=mechanisms,tiers=tiers,
                  labels=labels,complete_pairs=sum(a["valid"] and b["valid"] for a,b in zip(rows[::2],rows[1::2])),
                  status=Counter(g["data_status"] for g in rows),protected=r188.verify()["protected"],
                  valid=sum(g["valid"] for g in rows),truncated=sum(g["truncated"] for g in rows),
                  sources=sum((Counter(g["sources"]) for g in rows),Counter()),
                  branches=sum(g["branch_errors"] for g in rows),fb=sum(g["fb"] for g in rows),
                  checks=sum((Counter(g["checks"]) for g in rows),Counter()),
                  errors=[g["id"] for g in rows if g["data_status"]=="REJECT"])
    result["eligible"] = [k for k,v in matrix.items() if v["status"]=="TRAINING READY"]
    result["passed"] = (not result["errors"] and result["protected"]==85 and
                        result["valid"]==48 and matrix["tdc"]["stats"]["branches"]>0)
    put(OUT/"acceptance.json",result)
    print({k:v for k,v in result.items() if k!="matrix"})
    return result


def publish(plan,n,tag):
    stats = {k:Counter() for k in ("status","games","qualified_games","labels","windows",
        "offered","searched","picked","tiers","split","costs","effects","resources",
        "act_menu","act_searched","act_played","reasons","storage","coverage")}
    shards = []
    for i in range(n):
        g,xs,ys = inspect(plan,i)
        decks = g["spec"][1:3]
        stats["games"].update(decks)
        stats["status"][g["data_status"]]+=1
        for suffix in ("audit","x","y"):
            stats["storage"][suffix]+=(OUT/(g["id"]+"."+suffix+".gz")).stat().st_size
        if g["data_status"] != cert.READY:
            stats["reasons"].update(g["cert"]["reasons"])
            continue
        stats["qualified_games"].update(decks)
        # Alternate held-out pair positions across deck cycles.
        fold = ((i//2)%10 + (i//20)*3)%10
        split = {8:"dev",9:"diagnostic"}.get(fold,"train")
        shards.append(dict(id=g["id"],spec=g["spec"],split=split,sha=g["sha"]))
        stats["split"][split]+=len(ys)
        stats["coverage"]["prior_only"]+=g["sources"].get("prior",0)
        audit = json.loads(gzip.decompress((OUT/(g["id"]+".audit.gz")).read_bytes()))
        for side in (0,1):
            stats["act_menu"].update(g["offers"][side])
            stats["act_searched"].update(g["searched"][side])
        for item in g["trace_actions"]:
            if "ability" in item and item.get("paid"):
                stats["act_played"][item["card"]+"#"+str(item["ability"])]+=1
                stats["costs"][item["cost"]]+=1
        for tx in audit["programs"]:
            for j in tx["path"]:
                line = tx["body"][j].strip()
                if line:
                    stats["effects"][line.split()[0]]+=1
                    if line.startswith("PayCost "):
                        stats["costs"][line]+=1
        for uid,src,dst in audit["moves"]:
            stats["resources"][str(src)+"->"+str(dst)]+=1
        for x,y in zip(xs,ys):
            stats["labels"][decks[y["seat"]-1]]+=1
            stats["windows"][y["window"]]+=1
            stats["tiers"][y["tier"]]+=1
            stats["coverage"]["decisions"]+=1
            for j,a in enumerate(x["actions"]):
                kind = a["kind"] or y["window"]
                stats["offered"][kind]+=1
                if y["worlds"][j] is not None:
                    stats["searched"][kind]+=1
                if j==y["pick"]:
                    stats["picked"][kind]+=1
                    if kind=="play_char":
                        seq = y["seq"]
                        start = audit["answers"][seq][3]
                        end = audit["answers"][seq+1][3] if seq+1<len(audit["answers"]) else None
                        if any(src==a["slot"] and dst=="wr" for _,src,dst in audit["moves"][start:end]):
                            stats["coverage"]["replacement"]+=1
    manifest = dict(plan=plan,shards=shards)
    path = OUT/(tag+".json")
    put(path,manifest)
    sha = cert.digest(path)
    if tag=="manifest":
        for split in ("train","dev","diagnostic"):
            assert sum(1 for _ in cert.load(OUT,sha,split))==stats["split"][split]
    stats["manifest_sha"] = sha
    stats["games_total"] = n
    stats["elapsed"] = time.time()-(OUT/"C-plan.json").stat().st_mtime
    put(OUT/(tag+"-stats.json"),stats)
    print(tag,stats["status"],stats["split"],stats["storage"],flush=True)
    return stats


def generate():
    accepted = read(OUT/"acceptance.json")
    assert accepted["passed"] and len(accepted["eligible"])>=2
    plan = freeze("C",accepted["eligible"])
    batch(plan,0,32)
    stats = publish(plan,32,"pilot")
    if stats["status"].get("REJECT") or not stats["coverage"]["decisions"]:
        return
    batch(plan,32,512)
    publish(plan,512,"manifest")


if __name__=="__main__":
    if sys.argv[1]=="report":
        acceptance()
    if sys.argv[1]=="generate":
        generate()
