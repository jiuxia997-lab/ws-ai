"""Single post-freeze acceptance pass; analyze saved decisions independently."""
import json
from collections import Counter
import numpy as np
from r179_plan import OUT,BASE,a,r,read,write,verify,RULES
from r179_cache import load
from r179_raw import decode
from r179_value import Policy


def count(rows):
    out = Counter()
    original,final,teacher,shift = (Counter() for _ in range(4))
    for z in rows:
        i,j,k = z["parent"],z["selected"],z["search"]
        out.update(n=1,high=int(z["high"]),absorbed=int(z["high"] and k==j),
            agree=int(i==k),kept=int(i==k==j),gain=int(i!=k==j),lost=int(i==k!=j),
            modified=int(j!=i),non_target=int(not z["target"]),non_target_change=int(not z["target"] and j!=i))
        x,y,w = z["categories"]
        original[x]+=1
        final[y]+=1
        teacher[w]+=1
        if y!=w and y!=x:
            shift[y]+=1
            shift[x]-=1
    return dict(out,net=out["gain"]-out["lost"],absorption=out["absorbed"]/max(out["high"],1),
        retention=out["kept"]/max(out["agree"],1),non_target_keep=1-out["non_target_change"]/max(out["non_target"],1),
        precision=out["gain"]/max(out["modified"],1),rate=out["modified"]/len(rows),
        unsupported=max(map(abs,shift.values()),default=0)/len(rows),
        classes=dict(parent=original,candidate=final,search=teacher))


def inference(policy,z):
    args = {k:z[k] for k in ("raw","kind","base","extra","blocks","context","valid")}
    index,q = policy.decide(args)
    j,prob = decode(z["prior"],z["allowed"],z["ids"],index)
    i,base = decode(z["prior"],z["allowed"],z["ids"],z["raw"])
    assert z["allowed"][j] and prob[j]==prob.max() and abs(prob.sum()-1)<1e-6
    k = z["ids"][z["choice"]]
    def category(p):
        return a.ACTION_CATEGORIES[(z["details"][z["ids"].index(p)] if p in z["ids"] else z["original"])[-1]]
    pos = base>0
    return dict(game=z["seed"],deck=z["deck"],kind=z["kind"],decision=z["number"],parent=i,
                selected=j,search=k,high=bool(z["high"]),target=z["kind"] in policy.ck["selected"],
                categories=[category(x) for x in (i,j,k)],kl=float((base[pos]*np.log(base[pos]/prob[pos])).sum()))


def costs():
    smoke = read(OUT/"smoke.json")
    m = smoke["meter"]
    return dict(target=m["target"],base_ms=m["base_ns"]/m["target"]/1e6,extra_ms=m["extra_ns"]/m["target"]/1e6,
        smoke_games=len(smoke["games"]),smoke_changes=m["change"],smoke_untouched=m["untouched"],
        valid=len(smoke["games"])==8 and all(z["valid"] and not z["fb"] for z in smoke["games"]))


def development():
    rows = load("dev")
    result = {}
    for tag in ("A","B"):
        path = OUT/f"{tag}_best.pt"
        if not path.exists():
            continue
        policy = Policy(path)
        result[tag] = count([inference(policy,z) for z in rows])
        if tag=="B":
            # Only for dev attribution at the same saved thresholds, never reselection.
            policy.ck["tag"]="A"
            result["B_no_penalty"] = count([inference(policy,z) for z in rows])
    return result


def main():
    meta = read(OUT/"candidate.json")
    assert meta["sha"]==r.digest(OUT/"candidate.pt") and meta["parent"]==r.digest(BASE)
    assert read(OUT/"plan.json")["rules"]==RULES
    policy = Policy(OUT/"candidate.pt")
    dev = development()
    path = OUT/"offline.jsonl"
    games = read(OUT/"g2/games.json")
    assert [g["spec"] for g in games]==read(OUT/"plan.json")["parts"]["g2"]
    with path.open("x",encoding="utf8") as f:
        for z in load("g2"):
            f.write(json.dumps(inference(policy,z))+"\n")
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    assert len(rows)==sum(z["labels"] for z in games if z["valid"])
    assert len(set((x["game"],x["decision"]) for x in rows))==len(rows)
    total = count(rows)
    by = {col:{v:count([x for x in rows if x[col]==v]) for v in sorted({x[col] for x in rows})}
          for col in ("kind","deck")}
    assert total["net"]==sum((x["selected"]==x["search"])-(x["parent"]==x["search"]) for x in rows)
    for group in by.values():
        assert all(sum(v[key] for v in group.values())==total[key] for key in ("gain","lost","high","absorbed","agree","kept"))
    protected = verify()["protected"]
    perf = costs()
    valid = all(z["valid"] and z["fb"]==0 and set(z["sources"])<=
                {"forced","model","searched","prior"} for z in games)
    checks = dict(absorption=total["absorption"]>=.20,retention=total["retention"]>=.95,
        non_target=total["non_target_keep"]>=.99,net=total["net"]>0,
        distribution=all(m["unsupported"]<=.05 for m in by["kind"].values()),
        parent=r.digest(BASE)==meta["parent"],protected=protected==85,valid=valid and perf["valid"])
    report = dict(plan=read(OUT/"plan.json"),g1=read(OUT/"g1-report.json"),training=meta,development=dev,
        offline=dict(total=total,**by,kl=float(np.mean([z["kl"] for z in rows])),games=len(games)),
        checks=checks,passed=all(checks.values()),protected_after=protected,performance=perf,
        tests=dict(core=266,engine=111,r179=5),offline_sha256=r.digest(path))
    if not report["passed"]:
        report.update(formal_games=0,decision="retain H_yn_all3 + LiveSearch v4")
    write(OUT/("accepted.json" if report["passed"] else "summary.json"),report)
    print(checks)
    print({k:v for k,v in total.items() if k!="classes"})


if __name__=="__main__":
    main()
