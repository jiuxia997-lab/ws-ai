"""Frozen operating point and game-cluster uncertainty. Scores are logits."""
import numpy as np
from r177_gate import OUT, CONFIG, GROUPS, read, write, r, verify, torch


def curve(y,scores,weights=None):
    """Tie-grouped ROC trapezoids and non-interpolated PR area (AP)."""
    idx = np.flatnonzero(y!=0)
    idx = idx[np.argsort(-scores[idx])]
    if not len(idx) or len(np.unique(y[idx]))<2:
        return None,None
    end = np.r_[np.diff(scores[idx])!=0,True]
    w = np.ones(len(idx)) if weights is None else weights[idx]
    tp = np.cumsum(w*(y[idx]==1))[end]
    fp = np.cumsum(w*(y[idx]==-1))[end]
    if not tp[-1] or not fp[-1]:
        return None,None
    auc = np.sum(np.diff(fp,prepend=0)*(tp+np.r_[0,tp[:-1]])*.5)/(tp[-1]*fp[-1])
    ap = np.sum(np.diff(tp,prepend=0)*tp/np.maximum(1,tp+fp))/tp[-1]
    return float(auc),float(ap)


def measure(m,s,c,ci=False):
    y = m["label"]
    hit = s>=c
    pos,neg = y==1,y==-1
    tp,fp = int(sum(pos&hit)),int(sum(neg&hit))
    n,p = int(neg.sum()),int(pos.sum())
    au,ap = curve(y,s)
    rc,pr = tp/max(1,p),tp/max(1,tp+fp)
    result = dict(n=len(y),positive=p,negative=n,low=len(y)-p-n,base=p/max(1,p+n),
        auc=au,ap=ap,precision=pr,recall=rc,precision_at_recall20=pr if rc>=.20 else None,
        tp=tp,fp=fp,tn=n-fp,fn=p-tp,triggered=int(hit.sum()),trigger_rate=float(hit.mean()),
        trigger_games=len(np.unique(m["seed"][hit & (pos|neg)])),
        low_triggered=int(hit.sum())-tp-fp,all_precision=tp/max(1,int(hit.sum())))
    if ci:
        seeds,ij = np.unique(m["seed"],return_inverse=True)
        rng = np.random.default_rng(177)
        dist = []
        for w in rng.multinomial(len(seeds),np.ones(len(seeds))/len(seeds),CONFIG["boot"]):
            sample = w[ij]
            t,f = sample[pos & hit].sum(),sample[neg & hit].sum()
            dist.append([*curve(y,s,sample),t/(t+f) if t+f else np.nan,
                t/sample[pos].sum() if sample[pos].sum() else np.nan,sample[hit].sum()/sample.sum()])
        result["ci95"] = dict(zip(("auc","ap","precision","recall","trigger_rate"),
                                  np.nanquantile(np.asarray(dist,float),[.025,.975],axis=0).T.tolist()))
    return result


def grade(x):
    if (x["positive"]<CONFIG["min_positive"] or x["negative"]<CONFIG["min_negative"]
        or x["tp"]+x["fp"]<CONFIG["min_binary_triggers"] or x["trigger_games"]<CONFIG["min_trigger_games"]):
        return "D"
    for k,(auc,pr,rc) in CONFIG["grades"].items():
        if x["auc"]>=auc and x["precision"]>=pr and x["recall"]>=rc:
            return k
    return "C"


def metrics(tag):
    with np.load(OUT/f"{tag}.npz") as data:
        m,s,c = data["meta"],data["scores"],data["cuts"]
    result = {}
    for k in (*GROUPS,"attack_choice","attack_mode"):
        ix = m["group"]==GROUPS.index(k) if k in GROUPS else m["kind"]==k
        stat = measure(m[ix],s[ix],c[ix],tag=="diagnostic")
        stat["by_deck"] = {}
        for d in np.unique(m["deck"][ix]):
            sub = ix & (m["deck"]==d)
            stat["by_deck"][str(d)] = measure(m[sub],s[sub],c[sub])
        if k in GROUPS and tag=="diagnostic":
            stat["grade"] = grade(stat)
        result[k] = stat
    return result


def bound(stats,enabled):
    p = sum(stats[k]["positive"] for k in GROUPS)
    n = sum(stats[k]["negative"] for k in GROUPS)
    possible = sum(stats[k]["positive"] for k in enabled)
    tp = sum(stats[k]["tp"] for k in enabled)
    fp = sum(stats[k]["fp"] for k in enabled)
    low = sum(stats[k]["low_triggered"] for k in enabled)
    return dict(high=p,agree=n,eligible_high=possible,eligible_share=possible/p,
        frozen_share=1-possible/p,tp=tp,fp=fp,trigger_low=low,upper=tp/p,
        worst_retention=1-fp/n,all_probe_tp=sum(stats[k]["tp"] for k in GROUPS))


def run():
    plan = read(OUT/"plan.json")
    assert CONFIG==plan["config"]
    dev,diag = metrics("dev"),metrics("diagnostic")
    active = [k for k in GROUPS if diag[k]["grade"] in ("A","B")]
    bounds = dict(dev=bound(dev,active),diagnostic=bound(diag,active))
    stop = not active or max(b["upper"] for b in bounds.values())<.20
    models = torch.load(OUT/"probes.pt",weights_only=True)
    for k,x in diag.items():
        print(k,x.get("grade","-"),x["positive"],x["negative"],x["auc"],x["ap"],
              x["tp"],x["fp"],x["precision"],x["recall"],x["triggered"],x["n"])
    print(bounds,stop,flush=True)
    report = dict(plan=plan,weights=r.digest(OUT/"probes.pt"),
        models={GROUPS[g]:dict(name=m["name"],threshold=m["cut"]) for g,m in models.items()},
        dev=dev,diagnostic=diag,active=active,bounds=bounds,stop=stop)
    if stop:
        report.update(protected_after=verify()["protected"],residual_runs=0,formal_games=0,
            acceptance_used=False,decision="retain H_yn_all3 + LiveSearch v4",
            unchanged_parent=dict(absorbed=0,kept=bounds["diagnostic"]["agree"],gain=0,lost=0,net=0))
    write(OUT/("summary.json" if stop else "gate.json"),report)


if __name__=="__main__":
    run()
