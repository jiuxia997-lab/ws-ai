"""Recompute admission from frozen game shards and publish only qualified C games."""
import gzip
import json
import sys
import time
from collections import Counter

import training_cert as cert
from r189 import CONTROL, PREVIOUS, execution, OUT, read, put, freeze, batch, DECKS, r188


def inspect(plan,i):
    gid = plan["stage"]+f"{i:04d}"
    terminal = read(OUT/(gid+".terminal.json"))
    assert terminal["spec"]==plan["games"][i] and terminal["sha"]==cert.digest(OUT/(gid+".json"))
    row = read(OUT/(gid+".json"))
    assert terminal["status"]==row["data_status"]
    paths = [OUT/(gid+"."+suffix+".gz") for suffix in ("audit","x","y")]
    assert row["sha"] == [cert.digest(p) for p in paths]
    audit, xs, ys = [json.loads(gzip.decompress(p.read_bytes())) for p in paths]
    g = audit["game"]
    assert g == {k:v for k,v in row.items() if k!="sha"}
    assert g["spec"]==plan["games"][i] and g["id"]==gid
    assert cert.classify(g,plan)==g["cert"] and g["data_status"]==g["cert"]["status"]
    if g["data_status"]=="REJECT":
        return row, xs, ys
    assert audit["execution"]==[execution(a) for a in g["trace_actions"]]
    events = audit["events"]
    assert Counter(e["source"] for e in events)==g["sources"]
    assert len(events)==len(audit["answers"])==g["steps"]
    assert len(xs)==len(ys)==g["samples"]
    assert len(set(y["decision"] for y in ys))==len(ys)
    assert all(b["applied"] and not b.get("error") and all(a[2] in ("forced","model") for a in b["answers"])
               for e in events for b in e.get("branches",[]))
    for x,y in zip(xs,ys):
        e = events[y["seq"]]
        cert.verify_sample(x,y,e,audit)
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
    decks, controls = read(CONTROL/"dictionary.json"),read(CONTROL/"controls.json")
    rows, missing, metrics = [], [], Counter()
    windows, mechanisms, tiers, labels = Counter(), Counter(), Counter(), Counter()
    for i,spec in enumerate(plan["games"]):
        gid = f"A{i:04d}"
        terminal = read(OUT/(gid+".terminal.json"))
        assert terminal["spec"]==spec
        metrics["terminal_"+terminal["category"]]+=1
        if not (OUT/(gid+".json")).exists() or not terminal.get("sha"):
            missing.append(gid)
            failure = dict(id=gid,spec=spec,valid=False,bad=["missing artifact"],issues={},rules={},
                           sources={},checks={},stats=[{},{}],errors=["missing artifact"],
                           ended=False,truncated=False,fb=0,branch_errors=0)
            failure["cert"] = cert.classify(failure,plan)
            failure["data_status"] = failure["cert"]["status"]
            rows.append(failure)
            continue
        assert read(OUT/(gid+".start"))==spec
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
    result["previous"] = read(PREVIOUS/"acceptance.json")["matrix"]
    result["eligible"] = [k for k,v in matrix.items() if v["status"]=="TRAINING READY"]
    result["passed"] = (not result["errors"] and result["protected"]==85 and
                        result["valid"]==48 and metrics["terminal_complete"]==48 and result["complete_pairs"]==24 and matrix["tdc"]["stats"]["branches"]>0)
    put(OUT/"acceptance.json",result)
    print({k:v for k,v in result.items() if k!="matrix"})
    return result


def publish(plan,n,tag,*,quarantine=None):
    stats = {k:Counter() for k in ("status","games","qualified_games","labels","windows",
        "offered","searched","picked","tiers","split","costs","effects","resources",
        "act_menu","act_searched","act_played","reasons","storage","coverage","uncertainty",
        "main_legal","main_searched","main_recommended","triggers","payments","split_games")}
    shards = []
    dictionary = read(CONTROL/"dictionary.json")
    known = {cid:c for dk in plan["eligible"] for cid,c in dictionary[dk]["cards"].items()}
    for i in range(n):
        g,xs,ys = inspect(plan,i)
        decks = g["spec"][1:3]
        stats["games"].update(decks)
        stats["status"][g["data_status"]]+=1
        stats["coverage"]["all_searched"]+=len(ys)
        for suffix in ("audit","x","y"):
            stats["storage"][suffix]+=(OUT/(g["id"]+"."+suffix+".gz")).stat().st_size
        if quarantine and g["id"] in quarantine:
            stats["reasons"][quarantine[g["id"]]]+=1
            continue
        if g["data_status"] != cert.READY:
            stats["reasons"].update(g["cert"]["reasons"])
            continue
        stats["qualified_games"].update(decks)
        # Alternate held-out pair positions across deck cycles.
        fold = ((i//2)%10 + (i//20)*3)%10
        split = (plan["splits"][i//2] if "splits" in plan
                 else {8:"dev",9:"diagnostic"}.get(fold,"train"))
        shards.append(dict(id=g["id"],spec=g["spec"],split=split,sha=g["sha"]))
        stats["split"][split]+=len(ys)
        stats["split_games"][split]+=1
        stats["coverage"]["prior_only"]+=g["sources"].get("prior",0)
        audit = json.loads(gzip.decompress((OUT/(g["id"]+".audit.gz")).read_bytes()))
        for side in (0,1):
            stats["act_menu"].update(g["offers"][side])
            stats["act_searched"].update(g["searched"][side])
        for payment in audit["payments"]:
            if payment["paid"]:
                stats["payments"][payment["cost"]]+=1
        for item in g["trace_actions"]:
            if "trigger" in item:
                stats["triggers"][item["trigger"]]+=1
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
            stats["coverage"]["changed" if y["changed"] else "kept"]+=1
            stats["uncertainty"]["<.01" if y["se"]<.01 else "<.05" if y["se"]<.05 else ">=.05"]+=1
            for j,a in enumerate(x["actions"]):
                kind = a["kind"] or y["window"]
                if a["card"]:
                    assert a["card"] in known, a["card"]
                    if kind=="use_act":
                        assert any(act["index"]==a["ability"] for act in known[a["card"]]["acts"])
                if y["window"]=="main_action":
                    slots = ["left","mid","right","leftback","rightback"]
                    key = ("replace" if kind=="play_char" and x["occupied"][slots.index(a["slot"])] else kind)
                    stats["main_legal"][key]+=1
                    if y["evaluated"][j]:
                        stats["main_searched"][key]+=1
                    if j==y["pick"]:
                        stats["main_recommended"][key]+=1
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
    if quarantine:
        manifest.update(quarantine=quarantine,scope=(
            "C2 complete pairs only, subject to independent verification" if n==384 and "splits" in plan
            else "partial production, no R190 clearance"))
    path = OUT/(tag+".json")
    put(path,manifest)
    sha = cert.digest(path)
    for split in ("train","dev","diagnostic"):
        assert sum(1 for _ in cert.load(OUT,sha,split,path.name))==stats["split"][split]
    if tag=="pilot":
        import torch
        from r189 import r,init
        init()
        largest = 0
        with torch.inference_mode():
            for split in stats["split"]:
                for inputs,evaluated,labels in cert.batches(cert.load(OUT,sha,split,path.name)):
                    assert not (evaluated & ~inputs["mask"]).any()
                    lp,*_ = r._MODEL.policy_distribution(**inputs)
                    for probs,y in zip(lp.exp().tolist(), labels):
                        largest = max(largest,max(abs(a-b) for a,b in zip(probs,y["prior"])))
        assert largest < 1e-4
        stats["forward_max_error"] = largest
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
    def run(start,stop):
        results = batch(plan,start,stop)
        if any(v["category"]!="complete" or v["status"]=="REJECT" for v in results.values()):
            raise RuntimeError("incomplete production block")
        return sum(v["samples"] for v in results.values() if v["status"]==cert.READY)

    total = run(0,32)
    stats = publish(plan,32,"pilot")
    if (stats["status"].get("REJECT") or total!=stats["coverage"]["decisions"]
            or not total or len(stats["labels"])<2 or len(stats["split"])!=3):
        return
    n = 32
    while n<512 and total<50000:
        stop = min(n+32,512)
        total += run(n,stop)
        n = stop
        print("qualified",n,total,flush=True)
    publish(plan,n,"manifest")


if __name__=="__main__":
    if sys.argv[1]=="report":
        acceptance()
    if sys.argv[1]=="generate":
        generate()
