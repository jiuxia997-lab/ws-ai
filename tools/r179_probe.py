"""Whole-game R179 comparison. No threshold fitting on diagnostic rows."""
from collections import Counter,defaultdict
from itertools import combinations
import math
import json
import sys
import numpy as np
import torch
from r179_plan import OUT,HISTORY,KINDS,RULES,read,write,r
from r179_cache import load
import r178_probe as p


def with_blocks(rows,drop=None):
    out = []
    for z in rows:
        blocks = [x if k!=drop else np.zeros_like(x) for k,x in z["blocks"].items()]
        extra = np.column_stack(blocks)
        assert extra.shape[1]<=z["extra"].shape[1]
        out.append(dict(z,extra=np.pad(extra,((0,0),(0,z["extra"].shape[1]-extra.shape[1])))))
    return out


def threshold(rows,pred,keep):
    h,i = p.alerts(rows,pred)
    agree = np.array([x["raw"]==x["choice"] for x in rows])
    correct = i==[x["choice"] for x in rows]
    best = (0,0,1e6)
    for cut in np.unique(h[h>0]):
        fire = h>=cut
        lost = int((agree & fire).sum())
        gain = int((~agree & fire & correct).sum())
        if lost<=(1-keep)*agree.sum():
            best = max(best,(gain-lost,-lost,float(cut)))
    return best[2],p.select(rows,pred)[1]


def probe_fit():
    archive = torch.load(HISTORY/"probes.pt",weights_only=False)
    train,dev = load("train"),load("dev")
    models = {}
    for kind in KINDS:
        rows = [x for x in train if x["kind"]==kind]
        val = [x for x in dev if x["kind"]==kind]
        prior = archive["weights"][kind]
        models[kind] = pack = {}
        for key,method in (("B","A"),("C","B"),("H",archive["selected"][kind]),("D",None)):
            if method is None:
                net = p.fit(with_blocks(rows),"B",{})
            else:
                net = prior[method][0]
            pred = p.predict(net,with_blocks(val) if key=="D" else val,method or "B")
            cuts = prior[method][1] if key=="H" else threshold(val,pred,.99 if kind=="attack_mode" else .96)
            score = p.metrics(p.observe(val,pred,cuts),True)
            pack[key] = (net,cuts,score)
        print(kind,[(k,v[2]["net"]) for k,v in pack.items()],flush=True)
    with (OUT/"probes.pt").open("xb") as f:
        torch.save(models,f)


def action(z,i):
    return z["original"] if i<0 else z["details"][i]


def confusion(x,y):
    k,m = x[0],y[0]
    pair = {k,m}
    play = {"play_char","replace"}
    if "play_event" in pair:
        return "event-other"
    if "move" in pair:
        return "move-move" if k==m else "move-stay"
    if pair & play:
        if "pass" in pair:
            return "play-pass"
        if "use_act" in pair:
            return "act-play"
        if pair <= play:
            if k!=m:
                return "empty-replace"
            return "different-character" if x[2]!=y[2] else "different-position"
    return "act-pass" if pair=={"use_act","pass"} else "other"


def breakdown(rows,raw,pred,cuts):
    shifts = Counter()
    counts = defaultdict(Counter)
    changes = Counter()
    h,alt = p.alerts(rows,pred)
    for len_index,(z,ev,i,score) in enumerate(zip(rows,raw,alt,h)):
        chosen = i if score>=cuts[0] else z["raw"]
        before = z["original"]
        selected = action(z,chosen)
        target = action(z,z["choice"])
        if ev["modified"]:
            changes[f"{before[0]}->{selected[0]}"]+=1
            if selected[-1]!=target[-1] and selected[-1]!=before[-1]:
                shifts[selected[-1]]+=1
                shifts[before[-1]]-=1
        if z["kind"]=="clock":
            key = "clock-skip" if "skip" in (before[0],target[0]) else "which-card"
        else:
            key = confusion(before,target) if z["kind"]=="main_action" else f"{before[0]}->{target[0]}"
        if not ev["keep"]:
            counts[key].update(opportunities=1,gained=int(ev["gain"]),high=int(ev["high"]))
        if ev["lost"]:
            key = confusion(before,selected) if z["kind"]=="main_action" else f"{before[0]}->{selected[0]}"
            counts[key]["lost"]+=1
        for j,k in combinations(range(len(z["ids"])),2):
            if z["kind"]!="main_action":
                continue
            d = z["values"][j]-z["values"][k]
            if abs(d.mean())>=max(.015,d.std(ddof=1)/np.sqrt(6)):
                key = confusion(action(z,j),action(z,k))
                counts[key].update(reliable=1,wrong=int((pred[len_index][j]-pred[len_index][k])*d.mean()<0))
    return dict(transitions=changes,confusion=dict(counts),unsupported=max(map(abs,shifts.values()),default=0)/len(rows))


def bootstrap(raw,baseline):
    seeds = sorted({x["game"] for x in raw})
    values = np.zeros((len(seeds),8))
    for x,y in zip(raw,baseline,strict=True):
        row = values[seeds.index(x["game"])]
        row[:6] += [x["gain"],x["lost"],x["keep"],x["absorbed"],x["high"],x["modified"]]
        if x["pair"]:
            row[6:] += [np.mean(x["pair"])-np.mean(y["pair"]),1]
    n = len(seeds)
    gain,lost,keep,absorbed,high,modified,diff,count = (np.random.default_rng(179).multinomial(n,np.ones(n)/n,2000)@values).T
    def ci(v):
        return np.quantile(v,[.025,.975]).tolist()
    return dict(net=ci(gain-lost),keep=ci(1-lost/keep),absorption=ci(absorbed/np.maximum(high,1)),
                rank=ci(diff/np.maximum(1,count)))


def assess(m,reference,kind):
    by_deck = [v["net"] for v in m["decks"].values()]
    return dict(support=m["pairs"]>=50 and min(m["pos"],m["neg"])>=10 and m["games"]>=12 and m["high"]>=12,
        balanced=m["balanced"]>=.6,net=m["net"]>0,
        retention=m["retention"]>=(.985 if kind=="attack_mode" else .95),
        decks=sum(x>0 for x in by_deck)>=2 and sum(by_deck)>max(by_deck),
        shift=m["unsupported"]<=.05,rank=m["rank"]>=reference["rank"]-.03)


def test():
    models = torch.load(OUT/"probes.pt",weights_only=False)
    data = load("g1")
    report,selected = {},{}
    games = read(OUT/"g1/games.json")
    n_high = sum(int(z["high"]) for z in data)
    n_agree = sum(int(z["raw"]==z["choice"]) for z in data)
    for kind in KINDS:
        rows = [z for z in data if z["kind"]==kind]
        results,observed = {},{}
        for name in ("A","B","C","H","D"):
            if name=="A":
                pred = p.predict(None,rows,"parent")
                cuts = (1e6,1e6)
            else:
                net,cuts,_ = models[kind][name]
                pred = p.predict(net,with_blocks(rows) if name=="D" else rows,"A" if name=="B" else "B")
            events = observed[name] = p.observe(rows,pred,cuts)
            metrics = results[name] = p.metrics(events)
            metrics.update(breakdown(rows,events,pred,cuts))
            metrics.update(cut=cuts[0],selective_precision=metrics["gain"]/max(1,metrics["modified"]),
                 coverage=metrics["modified"]/len(rows),trigger_high=sum(int(x["high"] and x["modified"]) for x in events))
            metrics["ci"] = bootstrap(events,observed.get("C",events))
            if name=="D" and kind=="main_action":
                metrics["zero_block"] = {}
                for block in rows[0]["blocks"]:
                    ab = p.predict(net,with_blocks(rows,block),"B")
                    metrics["zero_block"][block] = p.metrics(p.observe(rows,ab,cuts),True)
        for name in ("B","C","H","D"):
            m = results[name]
            m["checks"] = assess(m,results["C"],kind)
            m["passed"] = all(m["checks"].values())
        def priority(key):
            m = results[key]
            return (m["passed"],m["net"],-m["lost"])
        prior = max(("H","C","B"),key=priority)
        d,b = results["D"],results[prior]
        ci = bootstrap(observed["D"],observed[prior])
        improve = ((d["net"]>b["net"] and d["retention"]>=b["retention"]-.01)
                   or (d["net"]>=b["net"]-2 and d["lost"]<=b["lost"]-2)
                   or (ci["rank"][0]>0 and d["net"]>0))
        if d["passed"] and improve:
            selected[kind]="D"
        elif b["passed"]:
            selected[kind]=prior
        report[kind] = dict(results=results,prior=prior,improvement=improve,comparison=ci)
        print(kind,[(k,x["net"],round(x["retention"],4),round(x["balanced"],3)) for k,x in results.items()],selected.get(kind))
    active = [report[k]["results"][name] for k,name in selected.items()]
    def total(key):
        return sum(m[key] for m in active)
    bound = dict(eligible=total("high"),high=n_high,agree=n_agree,upper=total("high")/n_high,
          triggered=total("trigger_high"),absorbed=total("absorbed"),gain=total("gain"),lost=total("lost"),
          retention=1-total("lost")/n_agree,needed=math.ceil(n_high*.2)-total("absorbed"))
    print(bound)
    result = dict(groups=report,selected=selected,valid=sum(x["valid"] for x in games),
          probes=r.digest(OUT/"probes.pt"),menus=len(data),**bound)
    write(OUT/"g1-report.json",json.loads(json.dumps(result,default=lambda x:x.item())))


if __name__=="__main__":
    {"fit":probe_fit,"test":test}[sys.argv[1]]()
