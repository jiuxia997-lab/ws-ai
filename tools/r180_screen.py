"""Single-pass development selection, grouped transfer and G1 accounting."""
import json
import math
from time import perf_counter
from collections import Counter
import numpy as np
import torch
from r180_data import OUT,PREV,read,write,load,r,verify
from r179_raw import decode,Policy
from r180_model import GROUPS,public,fit,predict,calibrate,scores,choose


def tune(rows,opts,k,m):
    items = [(z,o) for z,o in zip(rows,opts) if z["kind"]==k]
    agree = sum(z["raw"]==z["choice"] for z,_ in items)
    grid = [0,.03,.07,.12,.2,.35,.55,1e6]
    best = (-1,)
    cuts = [1e6]*2
    for a in grid:
        for b in grid:
            gain = lost = hit = 0
            for z,o in items:
                i = z["raw"]
                j = choose(o,i,[a,b],m)
                if j!=i:
                    lost += int(i==z["choice"])
                    gain += int(j==z["choice"])
                    hit += int(j==z["choice"] and z["high"])
            score = (gain-lost+.5*hit,-lost,a+b)
            if lost<=.04*agree and score>best:
                cuts,best = [a,b],score
    return cuts


def options(model,rows):
    return [list(scores(public(z),out,model["cal"])) for z,out in zip(rows,predict(model,rows))]


def probe(parts,exclude=(),**kw):
    def select(tag):
        return [z for z in parts[tag] if z["kind"] in GROUPS and not set(exclude).intersection(z["decks"])]
    tr,dev,cal = map(select,("train","dev","calibration"))
    model = fit(tr,dev,**kw)
    model["cal"] = calibrate(cal,predict(model,cal))
    opts = options(model,dev)
    model["cuts"] = {k:{m:tune(dev,opts,k,m) for m in "CD"} for k in GROUPS}
    return model


def attach(tag):
    rows = load(tag)
    source = {}
    for game in read(OUT/tag/"games.json"):
        if game["valid"]:
            seed = game["spec"][0]
            for a in torch.load(OUT/tag/f"{seed}.pt",weights_only=False)["rows"]:
                source[seed,a["decision"]] = a
    assert len(source)==len(rows)
    for z in rows:
        a = source.pop((z["seed"],z["number"]))
        assert a["proposed"]==z["ids"] and a["choice"]==z["ids"][z["choice"]]
        z["keys"] = [json.dumps(x,sort_keys=True) for x in a["order"]]
        z["cats"] = a["categories"]
        assert all(a["mask"]) and len(z["keys"])==z["width"]
    return rows


def record(z,index):
    ids = z["ids"]
    i,base = decode(z["prior"],z["allowed"],ids,z["raw"])
    j,p = decode(z["prior"],z["allowed"],ids,index)
    k = ids[z["choice"]]
    assert z["allowed"][j] and p[j]==max(p) and abs(p.sum()-1)<1e-6
    a,b,c = (z["keys"][h] for h in (i,j,k))
    x,y,w = (z["cats"][h] for h in (i,j,k))
    outcome = ("kept" if b==a else "lost") if a==c else ("gain" if b==c else "third" if b!=a else "stay")
    sub = []
    if a!=b:
        sub += ["cross" if x!=y else "within",f"{x}>{y}"]
        if x==y==0:
            sub.append("position" if json.loads(a)["instance"]==json.loads(b)["instance"] else "character")
        if 3 in (x,y):
            sub.append("move")
        if 4 in (x,y):
            sub.append("end")
    detail = {}
    if outcome=="third":
        detail["unsearched"] = j not in ids
        if j in ids:
            v = z["values"]
            diff = v[z["choice"]]-v[ids.index(j)]
            detail.update(gap=float(diff.mean()),near=bool(abs(diff.mean())<=.01),
                tie=bool(abs(diff.mean())<=diff.std(ddof=1)/np.sqrt(len(diff))),
                position=y==w==0 and json.loads(b)["instance"]==json.loads(c)["instance"],
                cost=bool(z["blocks"]["resources"][ids.index(j),42]!=z["blocks"]["resources"][z["choice"],42]),
                earlier=ids.index(j)<z["choice"])
            if i in ids:
                detail["worse"] = bool(v[ids.index(j)].mean()<v[ids.index(i)].mean())
    return dict(seed=z["seed"],deck=z["deck"],kind=z["kind"],number=z["number"],out=outcome,
        categories=[x,y,w],indices=[i,j,k],high=bool(z["high"]),sub=sub,detail=detail,
        reachable=bool(i in ids and z["allowed"][k] and base[k]<base[i] and z["allowed"][z["prior"].argmax()]))


def count(rows):
    c = Counter(a["out"] for a in rows)
    gain,lost,third,kept,stay = [c[k] for k in ("gain","lost","third","kept","stay")]
    high = sum(a["high"] for a in rows)
    hit = sum(a["high"] and a["out"]=="gain" for a in rows)
    shift = Counter()
    for a in rows:
        x,y,w = a["categories"]
        if x!=y and y!=w:
            shift[y]+=1
            shift[x]-=1
    moves = gain+lost+third
    return dict(n=len(rows),games=len({a["seed"] for a in rows}),high=high,absorbed=hit,
        reachable=sum(a["high"] and a["reachable"] for a in rows),absorption=hit/max(1,high),
        kept=kept,agree=lost+kept,stay=stay,keep=1-lost/max(1,lost+kept),gain=gain,lost=lost,
        third=third,net=gain-lost,changes=moves,precision=gain/max(1,moves),error=lost/max(1,moves),
        invalid_rate=third/max(1,moves),unsupported=max(map(abs,shift.values()),default=0)/max(1,len(rows)),
        per1000=1000*(gain-lost)/max(1,len(rows)),budget=(lost+kept)//20-lost)


def report(rows):
    out = count(rows)
    by = lambda key:{k:count([a for a in rows if a[key]==k]) for k in sorted({a[key] for a in rows})}
    decks = by("deck")
    nets = sorted([v["net"] for v in decks.values()],reverse=True)
    games = np.array([v["net"] for v in by("seed").values()])
    boot = np.random.default_rng(180).choice(games,(2000,len(games))).sum(1)
    third = [a["detail"] for a in rows if a["out"]=="third"]
    out.update(decks=decks,positive=sum(x>0 for x in nets),negative=sum(x<0 for x in nets),
        worst=min(nets),macro=sum(nets)/len(nets),macro1000=np.mean([v["per1000"] for v in decks.values()]),
        drop1=sum(nets[1:]),drop2=sum(nets[2:]),ci=np.percentile(boot,[2.5,97.5]).tolist(),
        game_sign=[int((np.sign(games)==s).sum()) for s in (1,0,-1)],
        third_analysis={k:sum(a.get(k,False) for a in third) for k in
            ("unsearched","near","tie","worse","position","cost","earlier")},
        subsets={k:count([a for a in rows if k in a["sub"]]) for k in sorted({v for a in rows for v in a["sub"]})})
    return out


def compare(a,b):
    return (a["changes"]>=.8*b["changes"] and a["lost"]<=b["lost"]-2 or
        a["keep"]>=b["keep"]-.01 and (a["net"]>=b["net"]+2 or a["absorbed"]>=b["absorbed"]+2) or
        abs(a["net"]-b["net"])<=2 and a["positive"]>=b["positive"]+2)


def execute(model,rows,m):
    return [record(z,choose(o,z["raw"],model["cuts"][z["kind"]][m],m) if z["kind"] in GROUPS else z["raw"])
            for z,o in zip(rows,options(model,rows))]


def folds(parts,rows,plan):
    cv = []
    for hold in plan["folds"]:
        model = probe(parts,hold)
        test = [z for z in rows if set(hold).intersection(z["decks"])]
        entry = dict(hold=hold,cuts=model["cuts"],loss=model["loss"])
        for m in "CD":
            records = execute(model,test,m)
            entry[m] = {}
            for k in GROUPS:
                subset = [(a,z) for a,z in zip(records,test) if a["kind"]==k]
                entry[m][k] = dict(control=count([a for a,z in subset if z["deck"] in hold]),
                    facing=count([a for a,z in subset if any(h in hold for h in other(z))]))
        cv.append(entry)
        print("fold",hold,flush=True)
    return cv


def other(z):
    decks = list(z["decks"])
    decks.remove(z["deck"])
    return decks


def diagnostics(rows,opts):
    samples = [(z,o) for z,os in zip(rows,opts) for o in os]
    y = np.array([o[0]==z["choice"] for z,o in samples],int)
    p = np.array([o[4][0] for z,o in samples])
    order = np.argsort(-p)
    tp = y[order].cumsum()
    fp = (1-y[order]).cumsum()
    ends = np.r_[p[order][1:]!=p[order][:-1],True]
    tpr = np.r_[0,tp[ends]/max(1,tp[-1])]
    fpr = np.r_[0,fp[ends]/max(1,fp[-1])]
    d = np.array([(z["values"][o[0]]-z["values"][z["raw"]]).mean() for z,o in samples])
    q = np.array([o[5][0] for z,o in samples])
    return dict(auc=float(np.dot(np.diff(fpr),(tpr[1:]+tpr[:-1])/2)),
        ap=float(np.dot(np.diff(tpr),tp[ends]/(tp+fp)[ends])),
        ece=float(sum(abs((y-p)[(p*10).astype(int)==i].sum()) for i in range(11))/len(y)),
        balanced=float(np.mean([(q[d>0]>0).mean(),(q[d<0]<0).mean()])),
        parent_pair=float(((d*q)[d!=0]>0).mean()),
        curve={str(c):count([record(z,choose(o,z["raw"],[c,c],"D")) for z,o in zip(rows,opts)])
               for c in (0,.05,.1,.2,.35,.55)})


def clock(rows):
    counts = Counter()
    for z in rows:
        if z["kind"]!="clock":
            continue
        cats = [z["cats"][i] for i in z["ids"]]
        both = 6 in cats and 7 in cats
        counts.update(both=int(both),within_only=int(not both and cats.count(6)>1),
            partial=int(len(cats)<len(z["cats"])),unknown=int(not both or len(cats)<len(z["cats"])))
    return counts


def screen():
    torch.set_num_threads(1)
    plan = read(OUT/"plan.json")
    parts = {k:load(k) for k in ("train","dev","calibration")}
    model = probe(parts)
    print("development frozen",model["cuts"],flush=True)
    rows = attach("g1")
    cv = folds(parts,rows,plan)
    baseline = Policy(PREV/"candidate.pt")
    start = perf_counter()
    opts = options(model,rows)
    ms = (perf_counter()-start)*1000/len(rows)
    records = dict(A=[record(z,z["raw"]) for z in rows],
                   B=[record(z,baseline.decide(public(z))[0]) for z in rows])
    for m in "CD":
        records[m] = [record(z,choose(o,z["raw"],model["cuts"][z["kind"]][m],m)
                        if z["kind"] in GROUPS else z["raw"]) for z,o in zip(rows,opts)]
    overall = {m:report(a) for m,a in records.items()}
    groups,selected,aux = {},{},{}
    for k in GROUPS:
        groups[k] = results = {m:report([a for a in seq if a["kind"]==k]) for m,seq in records.items()}
        aux[k] = diagnostics(*zip(*[(z,o) for z,o in zip(rows,opts) if z["kind"]==k]))
        eligible = []
        for m in "BCD":
            a = results[m]
            a["transfer"] = sum(f[m][k]["control"]["net"]>0 for f in cv) if m!="B" else None
            a["pass"] = (all(a[key]>=n for key,n in plan["rules"]["minimum"].items()) and
                a["net"]>0 and a["keep"]>=.95 and a["unsupported"]<=.05 and a["positive"]>=2
                and (m=="B" or a["transfer"]>=2 and compare(a,results["B"])))
            if a["pass"]:
                eligible.append((a["net"],a["precision"],a["absorption"],m))
        if eligible:
            selected[k] = max(eligible)[-1]
    active = [records[selected.get(z["kind"],"A")][i] for i,z in enumerate(rows)]
    total = report(active)
    updated = count([a for a in active if a["kind"] in selected])
    high = total["high"]
    result = dict(selected=selected,overall=overall,groups=groups,aux=aux,cv=cv,ms=ms,
        cuts=model["cuts"],loss=model["loss"],clock=clock(rows),total=total,updated=updated,
        coverage=updated["high"]/high,upper=updated["reachable"]/high,
        need=max(0,math.ceil(.2*high)-total["absorbed"]),protected=verify()["protected"])
    write(OUT/"g1-records.json",records)
    write(OUT/"g1.json",result)
    print(selected,result["upper"],count(active))


if __name__=="__main__":
    screen()
