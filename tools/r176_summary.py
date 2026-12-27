"""Consolidate offline results without reselecting on acceptance data."""
from collections import Counter
import torch
from r176_rank import CFG, OUT, BASE, load, data, evaluate, preserve, read, write, r, old, pack, chunks


@torch.inference_mode()
def categories(model,rows):
    result = Counter()
    for chunk in chunks(rows):
        args = pack(chunk)[0]
        chosen = model.policy_distribution(**args)[0].argmax(1)
        for z,i in zip(chunk,chosen):
            result[r.a.ACTION_CATEGORIES[int(z["categories"][i])]] += 1
    return result


def finish():
    results = {tag:read(OUT/f"{tag}.json") for tag in ("A","B") if (OUT/f"{tag}.json").exists()}
    for tag,record in results.items():
        assert r.digest(OUT/f"{tag}.pt")==record["sha256"]
        total = record["test"]["all"]
        for col in ("hit","base","agree","kept","high","absorbed","n"):
            assert sum(x[col] for x in record["test"]["games"].values())==total["counts"][col]
    parent = load(BASE)
    dev = data("dev",parent)
    aux = {}
    for key,path in (("historical_soft",old.OUT/"merged.pt"),("diagnostic",OUT/"B_last.pt")):
        if not path.exists():
            continue
        model = load(path)
        aux[key] = dict(sha256=r.digest(path),development=evaluate(model,dev,True),
                        categories=categories(model,dev),effects=preserve(parent,model))
    final = list(results.values())[-1]
    assert not final["passed"]
    write(OUT/"summary.json",dict(plan=CFG,inputs=read(OUT/"inputs.json"),routes=results,
          controls=aux,parent_categories=categories(parent,dev),smoke=read(OUT/"smoke.json")["audit"],
          branch_replay=read(OUT/"branch-replay.json")["valid"],
          cycle_replay=read(OUT/"smoke.json")["replay"]["valid"],
          tests=dict(engine=111,core_including_r175=252,r176=4),
          protected=final["protected"],formal_games=0,decision="retain H_yn_all3 + LiveSearch v4"))


if __name__=="__main__":
    finish()
