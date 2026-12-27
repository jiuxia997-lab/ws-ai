"""R183 historical Main G1, with unchanged R180 Clock reference."""
from collections import Counter,defaultdict
from itertools import combinations
import json
import numpy as np
import torch
from r181_cache import OUT as CACHE,LAST,PREV,r,read,write,verify
from r180_candidate import Candidate
from r180_screen import Policy,public,record,count,report,compare,other
from r183_value import fit,predict,decide,grade,WEIGHTS

OUT = CACHE.parent/"r183"
TAGS = ("train","dev","g1","g2")


def freeze():
    plan = read(CACHE/"plan.json")
    hold = read(r.REPO/"decks/ch07/holdout.json")
    excluded = set(hold["existing"]+list(hold["owner_supplied"]))
    specs = [x for tag in TAGS for x in plan["parts"][tag]]
    assert len(excluded)==6 and all(not excluded.intersection(x[1:3]) for x in specs)
    assert len(specs)==len(set(s[0] for s in specs))
    assert plan["parent"]==r.digest(r.CHAMP_CKPT) and verify()["protected"]==85
    rules = read(LAST/"plan.json")["rules"]
    info = dict(parts=plan["parts"],excluded=sorted(excluded),parent=plan["parent"],
        hashes={k:r.digest(CACHE/f"{k}.pt") for k in TAGS},
        models={str(p.parent.name):r.digest(p) for p in (PREV/"candidate.pt",LAST/"candidate.pt")},
        folds=plan["config"]["folds"],seed=183,epochs=6,lr=.002,weights=WEIGHTS,
        quality="zero mean tie; abs mean <=.01 weak; <=2 paired SE or leave-one-world-out reversal uncertain; rest stable",
        choice="max predicted pair advantage minus .35 predicted SE >=.015; no threshold fitting",
        g1={k:rules[k] for k in ("minimum","grades","compare","shift","cluster")},
        reference="R179=B; R180 frozen Main also reported. Clock frozen R180. R180 g2 descriptive only.",
        g2="current AGENTS.md unchanged; no fresh G2 in this screen")
    OUT.mkdir()
    write(OUT/"plan.json",info)
    return info


def load(plan,tag):
    expected = {s[0]:s[1:3] for s in plan["parts"][tag]}
    rows = torch.load(CACHE/f"{tag}.pt",weights_only=False)
    assert {x["seed"] for x in rows}==expected.keys()
    for z in rows:
        assert z["decks"]==expected[z["seed"]] and z["kind"]=="main_action"
        assert z["values"].shape==(len(z["ids"]),6) and np.isfinite(z["values"]).all()
        assert z["valid"][z["choice"]] and z["raw"]>=0 and z["valid"][z["raw"]]
        assert z["ids"][z["raw"]]==int(z["prior"].argmax())
    return rows


def coverage(plan,tag,rows):
    full,chosen,labels,menus,quality = (Counter() for _ in range(5))
    paired = defaultdict(Counter)
    complete = 0
    # Replacement depends on the public pre-action stage, not merely the category.
    frames = {s[0]:torch.load(CACHE/f"{s[0]}.pt",weights_only=False) for s in plan["parts"][tag]}
    for z in rows:
        f = frames[z["seed"]][z["number"]]
        kinds = ["replace" if a["kind"]=="play_char" and f["me"]["stage"][a["slot"]]
                 else a["kind"] for a in f["actions"]]
        assert [kinds[i] for i in z["ids"]]==[x[0] for x in z["details"]]
        allowed = [k for k,v in zip(kinds,z["allowed"],strict=True) if v]
        ids = np.flatnonzero(z["valid"])
        names = [kinds[z["ids"][j]] for j in ids]
        full.update(allowed)
        chosen.update(names)
        labels[z["details"][z["choice"]][0]]+=1
        menus.update(set(names))
        complete+=int(len(allowed)==len(ids))
        for i,j in combinations(ids,2):
            key = "/".join(sorted([z["details"][i][0],z["details"][j][0]]))
            g = grade(z["values"][i]-z["values"][j])
            quality[g]+=1
            paired[key][g]+=1
    return dict(n=len(rows),complete=complete,legal=full,evaluated=chosen,menus=menus,
                recommended=labels,quality=quality,pairs=paired)


def direction(rows,q):
    buckets = defaultdict(Counter)
    for z,pred in zip(rows,q):
        for i,j in combinations(np.flatnonzero(z["valid"]),2):
            delta = z["values"][i]-z["values"][j]
            truth = float(delta.mean())
            names = [z["details"][k][0] for k in (i,j)]
            for key in ("all",grade(delta),"within" if names[0]==names[1] else "cross","/".join(sorted(names))):
                b = buckets[key]
                b.update(n=1,absolute_error=abs(float(pred[i,j])-truth))
                if truth:
                    b.update(non_tie=1,correct=float((1+np.sign(truth*pred[i,j]))/2),
                        prior=float((1+np.sign(truth*(z["base"][i,-3]-z["base"][j,-3])))/2))
    return {k:dict(c,accuracy=c["correct"]/max(1,c["non_tie"]),parent=c["prior"]/max(1,c["non_tie"]),
            mae=c["absolute_error"]/c["n"]) for k,c in buckets.items()}


def ledger(z,j):
    item = record(z,j)
    i = z["raw"]
    assert item["indices"][:2]==[z["ids"][i],z["ids"][j]]
    q = z["values"].mean(1)
    best = q[z["valid"]].max()
    src,dst = (z["details"][k][0] for k in (i,j))
    return dict(item,src=src,dst=dst,delta=float(q[j]-q[i]),regret=float(best-q[j]),
                parent_regret=float(best-q[i]),quality=grade(z["values"][j]-z["values"][i]))


def evaluate(model,rows):
    q,e = predict(model,rows)
    seq = []
    for z,p,u in zip(rows,q,e):
        i = z["raw"]
        j = decide(i,z["valid"],z["base"][:,-3],p,u)
        seq.append(dict(ledger(z,j),predicted=float(p[j,i]),se=float(u[j,i]) if j!=i else 0.))
    return seq,direction(rows,q)


def values(seq):
    c = count(seq)
    changed = [a for a in seq if a["indices"][0]!=a["indices"][1]]
    c.update(mean_regret=float(np.mean([a["regret"] for a in seq])),
        mean_delta=float(np.mean([a["delta"] for a in seq])),
        positive_q=sum(a["delta"]>0 for a in changed),negative_q=sum(a["delta"]<0 for a in changed),
        equal_q=sum(a["delta"]==0 for a in changed),
        quality=Counter(a["quality"] for a in changed))
    return c


def summary(seq):
    by = defaultdict(list)
    for a in seq:
        by[a["src"]].append(a)
        if a["src"]!=a["dst"]:
            by[a["src"]+"->"+a["dst"]].append(a)
    game = defaultdict(float)
    for a in seq:
        game[a["seed"]]+=a["delta"]
    boot = np.random.default_rng(180).choice(list(game.values()),(2000,len(game))).sum(1)/len(seq)
    return dict(report(seq),value=values(seq),by_source={k:values(v) for k,v in by.items()},
                delta_ci=np.percentile(boot,[2.5,97.5]).tolist())


def transfer(parts,hold):
    tr,va = [[z for z in parts[tag] if not set(hold).intersection(z["decks"])] for tag in ("train","dev")]
    rows = [z for z in parts["g1"] if set(hold).intersection(z["decks"])]
    m = fit(tr,va)
    seq,_ = evaluate(m,rows)
    return dict(held=hold,loss=m[2],control=values([a for a in seq if a["deck"] in hold]),
        facing=values([a for z,a in zip(rows,seq) if set(hold).intersection(other(z))]))


def main():
    torch.set_num_threads(1)
    plan = freeze()
    parts = {k:load(plan,k) for k in TAGS}
    coverage_data = {k:coverage(plan,k,v) for k,v in parts.items()}
    net = fit(parts["train"],parts["dev"])
    cv = [transfer(parts,h) for h in plan["folds"]]
    refs = {"R179":Policy(PREV/"candidate.pt"),"R180":Candidate()}
    results = {}
    for tag in ("g1","g2"):
        rows = parts[tag]
        seq,sign = evaluate(net,rows)
        records = dict(parent=[ledger(z,z["raw"]) for z in rows],R183=seq)
        for k,p in refs.items():
            records[k] = [ledger(z,p.decide(public(z))[0]) for z in rows]
        write(OUT/f"{tag}-main.json",records)
        results[tag] = dict(direction=sign,models={k:summary(v) for k,v in records.items()})
    g = results["g1"]["models"]
    a = g["R183"]
    checks = dict(support=all(a[k]>=n for k,n in plan["g1"]["minimum"].items()),positive=a["net"]>0,
        keep=a["keep"]>=.95,shift=a["unsupported"]<=.05,breadth=a["positive"]>=2,
        transfer=sum(f["control"]["net"]>0 for f in cv)>=2,comparison=compare(a,g["R179"]))
    assert verify()["protected"]==85 and r.digest(r.CHAMP_CKPT)==plan["parent"]
    write(OUT/"summary.json",dict(plan=plan,coverage=coverage_data,dev_loss=net[2],transfer=cv,results=results,
        checks=checks,passed=all(checks.values()),protected=85,new_games=0,formal_games=0))
    print(checks)


if __name__=="__main__":
    main()
