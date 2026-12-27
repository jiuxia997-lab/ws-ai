"""G1 matched capacity comparison, no optimizer ever sees diagnostic games."""
from itertools import combinations
import json
import numpy as np
import torch
from torch import nn
from r178_roots import OUT, PARTS, KINDS, PLAN, read, write, r
from r177_metrics import curve


def load_part(part):
    rows = []
    for spec in PARTS[part]:
        records = torch.load(OUT/"cache"/f"{spec[0]}.pt",weights_only=False)
        assert all(z["seed"]==spec[0] for z in records)
        rows.extend(records)
    return rows


def samples(rows,config,repeats):
    n = len(rows)
    dim = sum(rows[0][k].shape[-1] for k in ("context","base","extra"))
    x = np.zeros((n,5,dim),np.float32)
    weights = np.zeros((n,5,5),np.float32)
    target = np.zeros_like(weights)
    for h,z in enumerate(rows):
        m = len(z["ids"])
        assert 2<=m<=5
        context = np.broadcast_to(z["context"],(m,len(z["context"])))
        x[h,:m] = np.column_stack((context,z["base"],z["extra"] if config!="A" else np.zeros_like(z["extra"])))
        v = z["values"]
        if config=="C" and (z["seed"],z["number"]) in repeats:
            item = repeats[z["seed"],z["number"]]
            assert z["ids"]==item["ids"]
            v = np.concatenate(item["runs"][:4],axis=1)
        paired = v[:,None,:]-v[None,:,:]
        d = paired.mean(-1)
        se = paired.std(-1,ddof=1)/np.sqrt(v.shape[1])
        target[h,:m,:m] = d
        w = np.triu(np.ones_like(d),1)
        if config=="C":
            w *= (.015+abs(d))/(.015+abs(d)+2*se)
        weights[h,:m,:m] = w/(m*(m-1)/2)
    return tuple(torch.from_numpy(v) for v in (x,target,weights))


def fit(train,config,repeats):
    torch.manual_seed(178)
    x,d,w = samples(train,config,repeats)
    useful = (w.sum(1)+w.sum(2))>0
    mu,sd = x[useful].mean(0),x[useful].std(0).clamp_min(.05)
    x = ((x-mu)/sd).clamp(-6,6)
    model = nn.Sequential(nn.Linear(x.shape[-1],48),nn.SiLU(),nn.Linear(48,1))
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    for _ in range(8):
        for ix in torch.randperm(len(x)).split(128):
            opt.zero_grad()
            s = model(x[ix]).squeeze(-1)
            diff = s[:,:,None]-s[:,None,:]
            loss = nn.functional.huber_loss(diff,10*d[ix],delta=.5,reduction="none")
            (loss*w[ix]).sum((1,2)).mean().backward()
            opt.step()
    return model.eval(),mu,sd


def predict(net,rows,config):
    if config=="parent":
        return [z["base"][:,-3] for z in rows]
    x,_,_ = samples(rows,config,{})
    model,mu,sd = net
    with torch.no_grad():
        q = model(((x-mu)/sd).clamp(-6,6)).squeeze(-1).numpy()/10
    return [v[:len(z["ids"])] for z,v in zip(rows,q)]


def alerts(rows,pred):
    scores,choices = [],[]
    for z,p in zip(rows,pred):
        raw = z["raw"]
        other = [j for j,b in enumerate(z["valid"]) if j!=raw and b]
        alt = max(other,key=lambda i:p[i]) if other else raw
        scores.append(float(p[alt]-p[raw]) if raw>=0 and other else -1e6)
        choices.append(alt)
    return np.array(scores),np.array(choices)


def select(rows,pred):
    scores,choice = alerts(rows,pred)
    pos = np.array([z["high"] for z in rows])
    keep = np.array([z["choice"]==z["raw"] for z in rows])
    good = np.array([z["choice"] for z in rows])==choice
    cut = 1e6
    best = (0,0)
    # Different operating points for diagnostic precision and deployable corrections.
    for t in np.unique(scores[scores>0]):
        use = scores>=t
        lost = int((keep & use).sum())
        net = int((~keep & good & use).sum())-lost
        if lost<=.05*keep.sum() and (net,-lost)>best:
            best,cut = (net,-lost),float(t)
    q = np.sort(scores[pos])[::-1]
    return cut,float(q[max(0,int(np.ceil(len(q)*.25))-1)])


def observe(rows,pred,cuts):
    scores,choices = alerts(rows,pred)
    result = []
    for z,v,h,i in zip(rows,pred,scores,choices):
        raw = z["raw"]
        action = i if h>=cuts[0] else raw
        base = raw==z["choice"]
        pair,actual,estimate = [],[],[]
        direction = []
        for j,k in combinations(range(len(v)),2):
            diff = z["values"][j]-z["values"][k]
            d,se = diff.mean(),diff.std(ddof=1)/np.sqrt(len(diff))
            if abs(d)<max(PLAN["tie"],se):
                continue
            score = v[j]-v[k]
            pair.append(float(score*d>0) if score else .5)
            actual.append(d)
            estimate.append(score)
            if raw in (j,k):
                sign = 1 if k==raw else -1
                direction.append((sign*d>0,sign*score>0))
        result.append(dict(game=z["seed"],deck=z["deck"],kind=z["kind"],high=z["high"],
            keep=base,lost=base and action!=raw,gain=not base and action==z["choice"],
            absorbed=z["high"] and action==z["choice"],modified=action!=raw,
            value=h,trigger=h>=cuts[1],pair=pair,direction=direction,true=actual,pred=estimate))
    return result


def metrics(rows,small=False):
    def total(k):
        return int(sum(z[k] for z in rows))
    reliable = [z for z in rows if z["pair"]]
    pairs = sum(len(z["pair"]) for z in reliable)
    acc = np.mean([np.mean(z["pair"]) for z in reliable]) if pairs else None
    keep,gain,lost,high = map(total,("keep","gain","lost","high"))
    d = dict(n=len(rows),games=len({z["game"] for z in reliable}),pairs=pairs,
             rank=acc,agree=keep,gain=gain,lost=lost,net=gain-lost,retention=1-lost/max(1,keep),
             high=high,absorbed=total("absorbed"),modified=total("modified"))
    if small:
        return d
    y = np.array([1 if z["high"] else -1 if z["keep"] else 0 for z in rows])
    roc,ap = curve(y,np.array([z["value"] for z in rows]))
    tp = sum(z["high"] and z["trigger"] for z in rows)
    fp = sum(z["keep"] and z["trigger"] for z in rows)
    recall = tp/max(1,high)
    dirs = [p for z in reliable for p in z["direction"]]
    pos = [b for a,b in dirs if a]
    neg = [not b for a,b in dirs if not a]
    t,p = (np.concatenate([z[k] for z in reliable]) for k in ("true","pred"))
    d.update(auc=roc,ap=ap,recall=recall,precision=tp/max(1,tp+fp) if recall>=.20 else None,
             pos=len(pos),neg=len(neg),direction=float(np.mean(pos+neg)),
             balanced=float((np.mean(pos)+np.mean(neg))/2) if pos and neg else 0.,
             corr=float(np.corrcoef(t,p)[0,1]) if np.std(p)>0 else None,
             mae=float(np.abs(t-p).mean()),constant_mae=float(np.abs(t).mean()),
             decks={k:metrics([z for z in rows if z["deck"]==k],True) for k in sorted({z["deck"] for z in rows})})
    return d


def interval(rows,baseline):
    seeds = sorted({z["game"] for z in rows})
    per = np.zeros((len(seeds),3))
    for z,b in zip(rows,baseline,strict=True):
        i = seeds.index(z["game"])
        if z["pair"]:
            per[i,0] += np.mean(z["pair"])-np.mean(b["pair"])
            per[i,1] += 1
        per[i,2] += int(z["gain"])-int(z["lost"])
    n = len(seeds)
    result = np.random.default_rng(178).multinomial(n,np.ones(n)/n,2000)@per
    return dict(rank_vs_A=np.quantile(result[:,0]/result[:,1],[.025,.975]).tolist(),
                net=np.quantile(result[:,2],[.025,.975]).tolist())


def run():
    quality = read(OUT/"stability.json")
    repeats = {(z["spec"][0],z["decision"]):z for z in
               map(json.loads,(OUT/"roots.jsonl").read_text().splitlines())}
    train,dev = load_part("train"),load_part("dev")
    weights,selected = {},{}
    for kind in KINDS:
        tr,va = [[z for z in part if z["kind"]==kind] for part in (train,dev)]
        methods = ["parent","A","B"]+(["C"] if quality[kind]["grade"] in ("A","B") else [])
        weights[kind] = {}
        for k in methods:
            net = fit(tr,k,repeats) if k!="parent" else None
            p = predict(net,va,k)
            cuts = select(va,p)
            scores = metrics(observe(va,p,cuts),True)
            weights[kind][k] = (net,cuts,scores)
        selected[kind] = max(methods[2:],key=lambda k:(weights[kind][k][2]["net"],weights[kind][k][2]["rank"]))
        print(kind,selected[kind],flush=True)
    with (OUT/"probes.pt").open("xb") as f:
        torch.save(dict(weights=weights,selected=selected),f)
    diagnostic = load_part("diagnostic")
    report,raw = {},{}
    for kind in KINDS:
        rows = [z for z in diagnostic if z["kind"]==kind]
        raw[kind],report[kind] = {},{}
        for method,(net,cuts,dev_score) in weights[kind].items():
            result = observe(rows,predict(net,rows,method),cuts)
            raw[kind][method] = result
            report[kind][method] = dict(metrics(result),cuts=cuts,dev=dev_score)
        rec = report[kind]
        win = rec[selected[kind]]
        win["ci"] = interval(raw[kind][selected[kind]],raw[kind]["A"])
        rec["selected"] = selected[kind]
        rec["pass"] = bool(win["pairs"]>=80 and min(win["pos"],win["neg"])>=20 and win["games"]>=12
            and win["balanced"]>=.60 and win["rank"]>rec["A"]["rank"]
            and win["rank"]-min(rec["A"]["rank"],rec["parent"]["rank"])>=.02
            and win["net"]>0 and win["retention"]>=.95)
        print(kind,rec["pass"],win["rank"],win["balanced"],win["net"],flush=True)
    report["attack"] = {method:metrics(sum([raw[k][selected[k] if method=="selected" else method]
        for k in ("attack_choice","attack_mode")],[])) for method in ("parent","A","B","selected")}
    write(OUT/"g1.json",report)


if __name__=="__main__":
    run()
