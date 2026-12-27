"""Fixed R183 learning under different training coverage, original diagnostic menus."""
from collections import Counter
import numpy as np
import torch
from r184_search import OUT,BASE,read,write,load,verify,r,tiers
from r184_metrics import analyze,records,confirmed,paired_coverage
from r183_screen import fit,evaluate,summary,compare,transfer


def supplement(z,item,expand):
    base = item["base"]
    assert z["seed"]==item["game"] and z["number"]==item["number"]
    assert base==[i for i,v in zip(z["ids"],z["valid"]) if v]
    n = len(base)
    ids = base+item["diverse"] if expand else base
    features = item["features"]
    valid = np.flatnonzero(z["valid"])
    def take(x,orig):
        np.testing.assert_allclose(x[:n],orig[valid],rtol=1e-5,atol=1e-6)
        return x[:len(ids)]
    blocks = {k:take(x,z["blocks"][k]) for k,x in features["blocks"].items()}
    updates = {k:take(features[k],z[k]) for k in ("base","extra","space")}
    v = features["values"][:len(ids)]
    assert np.array_equal(v,item["values"][0,[item["pool"].index(i) for i in ids]])
    # Only the first sextet trains the unchanged loss. No winner or repeat signal in inputs.
    return dict(seed=z["seed"],decks=z["decks"],deck=z["deck"],kind=z["kind"],number=z["number"],
        context=z["context"],raw=ids.index(z["ids"][z["raw"]]),valid=[True]*len(ids),
        blocks=blocks,values=v,ids=ids,**updates)


def build(original,natural,target,mode):
    train = original.copy()
    counts = Counter()
    for tag,items in (("natural",natural),("target",target)):
        for item in items:
            if not item["valid"] or mode=="old":
                continue
            if tag=="target" and mode!="supplement":
                continue
            idx = item["idx"]
            more = mode in ("diverse","supplement")
            if tag=="target" and not confirmed(item,item["diverse"]):
                continue
            train[idx] = supplement(original[idx],item,more)
            counts[tag]+=1
            if more:
                counts.update("extra_"+item["kinds"][j] for j in item["diverse"])
    return train,counts


def run():
    torch.set_num_threads(1)
    frozen = read(OUT/"plan.json")
    assert tiers()==frozen["tiers"] and r.digest(BASE/"plan.json")==frozen["source"]
    assert all(r.digest(r.REPO/path)==h for path,h in frozen["code"].items())
    plan = read(BASE/"plan.json")
    assert all(r.digest(BASE.parent/"r181"/f"{k}.pt")==h for k,h in plan["hashes"].items())
    parts = {k:load(plan,k) for k in ("train","dev","g1","g2")}
    original = parts["train"]
    prior = read(BASE/"summary.json")["results"]["g1"]["models"]
    natural,target = records("natural"),records("target")
    assert not {x["idx"] for x in natural}.intersection(x["idx"] for x in target)
    searches = {k:analyze(k) for k in ("natural","target")}
    experiments = {}
    for mode in ("old","repeat","diverse","supplement"):
        train,counts = build(original,natural,target,mode)
        if mode=="supplement" and not counts["target"]:
            continue
        net = fit(train,parts["dev"])
        entry = experiments[mode] = dict(counts=counts,loss=net[2])
        for tag in ("g1","g2"):
            seq,sign = evaluate(net,parts[tag])
            entry[tag] = dict(metrics=summary(seq),direction=sign)
            write(OUT/f"{mode}-{tag}.json",seq)
        a = entry["g1"]["metrics"]
        if mode=="old":
            assert all(a[k]==prior["R183"][k] for k in ("gain","lost","third","absorbed"))
        checks = dict(support=all(a[k]>=n for k,n in plan["g1"]["minimum"].items()),
            positive=a["net"]>0,keep=a["keep"]>=.95,shift=a["unsupported"]<=.05,
            breadth=a["positive"]>=2,comparison=compare(a,prior["R179"]))
        if all(checks.values()) and mode!="supplement":
            entry["cv"] = [transfer(dict(parts,train=train),h) for h in plan["folds"]]
            checks["transfer"] = sum(f["control"]["net"]>0 for f in entry["cv"])>=2
        elif all(checks.values()):
            # Target mechanisms were discovered across all development decks.
            # Use only fold-local independent evidence for a positive transfer claim.
            checks["transfer"] = None
        entry.update(checks=checks,passed=all(checks.values()))
        print(mode,counts,a["net"],a["keep"],checks,flush=True)
    assert verify()["protected"]==85 and r.digest(r.CHAMP_CKPT)==plan["parent"]
    write(OUT/"summary.json",dict(frozen=frozen,searches=searches,paired=paired_coverage(),experiments=experiments,
        failed_audit_shape=128,protected=85,formal_games=0,new_games=0))


if __name__=="__main__":
    run()
