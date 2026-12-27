"""One frozen G2 evaluation. Recount using original complete action identities."""
import json
from collections import Counter
import torch
from r180_data import OUT,PREV,read,write,r,verify
from r180_candidate import Candidate
from r180_screen import public,attach,report,count,record,clock,Policy


def recount(rows,records):
    signs = Counter()
    for z,a in zip(rows,records,strict=True):
        assert (z["seed"],z["number"])==(a["seed"],a["number"])
        i,j,k = a["indices"]
        assert len(set(z["keys"]))==len(z["keys"])
        assert k==z["ids"][z["choice"]] and z["allowed"][j]
        b = record(z,z["ids"].index(j) if j in z["ids"] else -1)
        assert b["indices"]==a["indices"] and b["out"]==a["out"]
        a.update(sub=b["sub"],detail=b["detail"])
        signs.update(net=int(j==k)-int(i==k),high=int(z["high"]),agree=int(i==k),
                     absorbed=int(z["high"] and j==k),changes=int(i!=j),third=int(len({i,j,k})==3))
    result = report(records)
    assert all(result[k]==n for k,n in signs.items())
    return result


def g1_summary():
    # Reconstruct role/slot slices from the recorded actions, without new predictions.
    g = read(OUT/"g1.json")
    rows = attach("g1")
    data = read(OUT/"g1-records.json")
    for m,records in data.items():
        total = recount(rows,records)
        assert count(records)=={k:g["overall"][m][k] for k in count(records)}
        g["overall"][m] = total
        main = g["groups"]["main_action"][m]
        main.update(report([a for a in records if a["kind"]=="main_action"]))
    selected = [data[g["selected"].get(z["kind"],"A")][i] for i,z in enumerate(rows)]
    g["total"] = report(selected)
    return g


def special(rows,records):
    out = Counter()
    for z,a in zip(rows,records,strict=True):
        i,j,k = a["indices"]
        x,y,w = a["categories"]
        if z["kind"]=="main_action":
            out.update(cross_wrong=int(y!=w),char_move_wrong=int(x==0 and y==3 and y!=w))
            if x==w==0:
                args = [json.loads(z["keys"][h]) for h in (i,j,k)]
                if args[0]["instance"]==args[2]["instance"] and i!=k:
                    out.update(position_opportunities=1,position_fixed=int(j==k))
        if z["kind"]=="clock":
            out.update(wrong_execute=int(y==6 and w==7),wrong_skip=int(y==7 and w==6),
                wrong_card=int(y==w==6 and j!=k),correct_execute_wrong_card=int(x==y==w==6 and j!=k))
    return out


def evaluate():
    torch.set_num_threads(1)
    plan,meta,smoke = [read(OUT/f"{name}.json") for name in ("plan","frozen","smoke")]
    g = g1_summary()
    policy = Candidate()
    selected = policy.ck["selected"]
    games = read(OUT/"g2/games.json")
    assert [a["spec"] for a in games]==plan["parts"]["g2"]
    rows = attach("g2")
    assert len(rows)==sum(a["labels"] for a in games if a["valid"])
    assert len(set((z["seed"],z["number"]) for z in rows))==len(rows)
    models = {"R180":policy,"R179":Policy(PREV/"candidate.pt"),"parent":None}
    results = {}
    path = OUT/"g2-records.json"
    write(path,{m:[record(z,p.decide(public(z))[0] if p else z["raw"]) for z in rows] for m,p in models.items()})
    for m,records in read(path).items():
        results[m] = dict(total=recount(rows,records),special=special(rows,records),
            groups={k:report([a for a in records if a["kind"]==k]) for k in sorted({z["kind"] for z in rows})},
            updated=count([a for a in records if a["kind"] in selected]),
            frozen=count([a for a in records if a["kind"] not in selected]))
    result = results["R180"]
    total = result["total"]
    nt = result["frozen"]
    meter = smoke["meter"]
    perf = dict(base_ms=meter["base_ns"]/meter["target"]/1e6,extra_ms=meter["extra_ns"]/meter["target"]/1e6,
                added=meter["extra_ns"]/meter["base_ns"],meter=meter)
    protected = verify()["protected"]
    valid = all(a["valid"] and a["fb"]==0 and set(a["sources"])<=
                {"model","forced","searched","prior"} for a in games+smoke["games"])
    checks = dict(absorption=total["absorption"]>=.2,keep=total["keep"]>=.95,
        non_target=1-nt["changes"]/nt["n"]>=.99,net=total["net"]>0,
        match=total["kept"]+total["gain"]>=total["agree"],
        shift=all(a["unsupported"]<=.05 for a in result["groups"].values()),
        parent=r.digest(r.CHAMP_CKPT)==plan["parent"]==meta["parent"],
        protected=protected==85,valid=valid,candidate=r.digest(OUT/"candidate.pt")==meta["sha"])
    passed = all(checks.values())
    summary = dict(plan=plan,g1=g,training=meta,g2=results,clock=clock(rows),checks=checks,
        passed=passed,protected=protected,performance=perf,games=len(games),valid=sum(a["valid"] for a in games),
        tests=dict(core=271,r180=6,engine=111),offline_sha=r.digest(path),
        reproduction={k:read(OUT/f"{k}.json") for k in ("before","after")})
    if not passed:
        summary.update(formal_games=0,decision="retain H_yn_all3 + LiveSearch v4")
    write(OUT/("accepted.json" if passed else "summary.json"),summary)
    print(checks,{k:total[k] for k in count([])})


if __name__=="__main__":
    evaluate()
