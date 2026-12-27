"""R182 G1 only. No deck loading, new supervision, or formal evaluation."""
from collections import Counter
from itertools import combinations
import numpy as np
import torch
from r181_cache import OUT as PREV,read,write,verify,r
from r181_probe import dataset,fit
from r180_screen import count,record
from r182_position import actions,groups,predict,proposal,quality,top,train

OUT = PREV.parent/"r182"
PLAN = dict(seed=182,epochs=8,width=32,lr=.002,weights=dict(stable=1,sensitive=.35,weak=.1),
    quality="weak if |mean|<=.01; sensitive if remaining |mean|<=2 SE or leave-one-out reversal/tie; stable otherwise",
    cuts=[0,.1,.2,.35,.5,.75,1,1.5,2,3,1e9],
    tune="dev only: maximize actual gain minus lost at >=95% eligible keep; ties fewer losses, fewer third, higher threshold",
    rank="conditional on same instance and legal evaluated slots; top excludes exact label ties; pair ties half credit",
    gate="G1 >=12 games, >=50 eligible agreements, >=10 position opportunities; raw conditional top1 improves "
         "over prior and stable pair accuracy >.5; >=4 gated changes, eligible keep>=.95, positive actual net "
         "with positive 95% whole-game bootstrap lower bound and >=2 positive decks",
    bootstrap="2000 whole-game percentile draws seed 182; descriptive only",
    followup="R180 historical g2 is descriptive only; no new G2, training expansion, or matches")


def freeze():
    p = read(PREV/"plan.json")
    registry = read(r.REPO/"decks/ch07/holdout.json")
    excluded = set(registry["existing"]+list(registry["owner_supplied"]))
    assert len(excluded)==6 and verify()["protected"]==85
    specs = [s for part in p["parts"].values() for s in part]
    assert len(specs)==len({s[0] for s in specs}) and not any(excluded.intersection(s[1:3]) for s in specs)
    assert p["parent"]==r.digest(r.CHAMP_CKPT)
    OUT.mkdir()
    write(OUT/"plan.json",dict(config=PLAN,excluded=sorted(excluded),parent=p["parent"],
        parts=p["parts"],hashes={tag:r.digest(PREV/f"{tag}.pt") for tag in p["parts"]}))


def data(tag):
    specs = read(OUT/"plan.json")["parts"][tag]
    expected = {s[0]:s[1:3] for s in specs}
    rows = torch.load(PREV/f"{tag}.pt",weights_only=False)
    assert {z["seed"] for z in rows}==set(expected)
    for z in rows:
        assert z["decks"]==expected[z["seed"]] and z["kind"]=="main_action"
        assert z["values"].shape==(len(z["ids"]),6) and np.isfinite(z["values"]).all()
    return rows


def rank(rows,scores):
    total = Counter()
    by = {k:Counter() for k in ("stable","sensitive","weak")}
    for z,s in zip(rows,scores,strict=True):
        q = z["values"].mean(1)
        prior = z["base"][:,-3]
        for ids in groups(actions(z),z["valid"]):
            total["groups"]+=1
            best = [j for j in ids if q[j]==max(q[ids])]
            if len(best)==1:
                i = max(ids,key=lambda j:prior[j])
                j = top(s,ids,i)
                total.update(n=1,parent=int(i==best[0]),predicted=int(j==best[0]))
            for i,j in combinations(ids,2):
                delta = z["values"][i]-z["values"][j]
                a = by[quality(delta)]
                a["pairs"]+=1
                gap = float(delta.mean())
                if not gap:
                    a["tie"]+=1
                    continue
                a["n"]+=1
                for key,x in (("model",s),("prior",prior)):
                    a[key]+=float((1+np.sign((x[i]-x[j])*gap))/2)
                # Ten distinct ways to divide the six worlds into two disjoint halves.
                for pair in combinations(range(1,6),2):
                    left = delta[[0,*pair]].sum()
                    right = delta.sum()-left
                    a.update(splits=1,opposite=int(left*right<0),tied=int(left*right==0))
    for a in by.values():
        a.update(accuracy=a["model"]/max(1,a["n"]),parent_accuracy=a["prior"]/max(1,a["n"]))
    return dict(total,quality=by)


def candidates(rows,scores):
    result = []
    for z,s in zip(rows,scores,strict=True):
        i = z["raw"]
        j,margin,ids = proposal(s,actions(z),z["valid"],i)
        before,after = record(z,i),record(z,j)
        opportunity = z["choice"]!=i and z["choice"] in ids
        grade = quality(z["values"][z["choice"]]-z["values"][i]) if opportunity else None
        if j!=i:
            assert after["indices"][1]==z["ids"][j] and "position" in after["sub"]
        result.append((before,after,margin,bool(ids),grade))
    return result


def evaluate(rows,cut,details=False):
    seq = [a if margin>cut else b for b,a,margin,_,_ in rows]
    eligible = [x for x,row in zip(seq,rows) if row[3]]
    result = dict(main=count(seq),eligible=count(eligible))
    if details:
        for grade in ("stable","sensitive","weak","all"):
            sample = [x for x,row in zip(seq,rows) if row[4] and grade in ("all",row[4])]
            result[grade] = count(sample)
        def by(key):
            return {k:count([x for x in seq if x[key]==k])["net"] for k in sorted({x[key] for x in seq})}
        nets = list(by("seed").values())
        boot = np.random.default_rng(182).choice(nets,(2000,len(nets))).sum(1)
        result.update(decks=by("deck"),ci=np.percentile(boot,[2.5,97.5]).tolist())
        assert result["main"]["changes"]==result["eligible"]["changes"]
    return result


def select(rows):
    curve = {str(c):evaluate(rows,c)["eligible"] for c in PLAN["cuts"]}
    return max((v["net"],-v["lost"],-v["third"],float(c)) for c,v in curve.items() if v["keep"]>=.95)[-1],curve


def baseline(parts):
    # Regenerate the R181 space probe with its original shuffle and epoch selection.
    tr = parts["train"]
    vocab = {c:i+2 for i,c in enumerate(sorted({c for z in tr for c in z["cids"] if c}))}
    training = dataset(tr,vocab)
    dev = dataset(parts["dev"],vocab,training[2])
    net,hist = fit("space",training,dev,vocab)
    np.testing.assert_allclose(hist,read(PREV/"summary.json")["main"]["space"]["loss"],atol=1e-6)
    def score(rows):
        with torch.no_grad():
            _,local,_ = net(*dataset(rows,vocab,training[2])[0])
        return local.numpy()
    return score


def run():
    torch.set_num_threads(1)
    freeze()
    parts = {k:data(k) for k in ("train","dev","g1","g2")}
    net = train(parts["train"],PLAN["seed"])
    result = {}
    for name,scorer in (("R181_space",baseline(parts)),("conditional",lambda rows:[predict(net,z) for z in rows])):
        dev = parts["dev"]
        cut,curve = select(candidates(dev,scorer(dev)))
        res = result[name] = dict(cut=cut,dev_curve=curve)
        for tag in ("train","dev","g1","g2"):
            rows = parts[tag]
            scores = scorer(rows)
            choices = candidates(rows,scores)
            res[tag] = dict(rank=rank(rows,scores),raw=evaluate(choices,0,True),gated=evaluate(choices,cut,True))
            if tag in ("g1","g2"):
                write(OUT/f"{name}-{tag}.json",[dict(before=b,raw=a,margin=m,eligible=e,grade=g,
                    gated=a if m>cut else b) for b,a,m,e,g in choices])
        assert res["g2"]["raw"]["all"]["n"]==77
    main = result["conditional"]["g1"]
    rank_stats,gated = main["rank"],main["gated"]
    a = gated["eligible"]
    checks = dict(support=a["games"]>=12 and a["agree"]>=50 and gated["all"]["n"]>=10,
        ranking=rank_stats["predicted"]>rank_stats["parent"],stable=rank_stats["quality"]["stable"]["accuracy"]>.5,
        changes=a["changes"]>=4,keep=a["keep"]>=.95,net=a["net"]>0,interval=gated["ci"][0]>0,
        breadth=sum(x>0 for x in gated["decks"].values())>=2)
    write(OUT/"summary.json",dict(plan=read(OUT/"plan.json"),results=result,checks=checks,passed=all(checks.values()),
        protected=verify()["protected"],fresh_games=0,formal_games=0))
    print(checks)


if __name__=="__main__":
    run()
