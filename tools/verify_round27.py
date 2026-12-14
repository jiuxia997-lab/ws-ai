"""Read only R27 paired records. No fitting or candidate-loss construction."""
from collections import Counter
import json

from audit_round27 import out, inputs, g, torch


def reject(reason, fn, *args):
    try:
        fn(*args)
    except ValueError as exc:
        if str(exc) == reason:
            return
        raise
    raise AssertionError(reason)


@torch.inference_mode()
def verify():
    db,decks,model,meta = inputs()
    jobs = json.loads((out/"plan.json").read_bytes())
    g.require(len(jobs)==4 and all(all(job[k]==v for k,v in meta.items() if k!="version")
                                  for job in jobs),"input signature")
    reports = []
    for workers in (1,2):
        records = [json.loads((out/f"w{workers}-{i}.json").read_bytes()) for i in range(len(jobs))]
        g.check_results(records,jobs)
        reports.append(records)
    g.require(reports[0]==reports[1],"worker mismatch")
    reject("worker count",g.check_results,reports[1][:-1],jobs)
    reject("worker identity",g.check_results,reports[1][::-1],jobs)
    counts, moves = Counter(), Counter()
    for job, record in zip(jobs,reports[0]):
        reject("quarantine",g.review,record,job,model,db,decks)
        # Removing only the diagnostic tag must not release these games.
        reasons = dict(record["reasons"])
        del reasons["diagnostic only"]
        g.require(reasons and record["rules"] and not record["actor_rows"],"independent refusal")
        rng = torch.Generator().manual_seed(job["seed"])
        previous = record["initial"]
        for n,r in enumerate(record["rows"]):
            g.require(r["before"] == previous and r["episode"]==job["episode"] and r["seq"]==n,"chain")
            previous = r["after"]
            if r["receipt"]:
                g.validate_row(r,job["episode"],n)
            else:
                reject("missing successor",g.validate_row,r,job["episode"],n)
            counts[(r["source"],r["t"])] += 1
            if r["source"] not in ("model","forced"):
                continue
            g.require(g.rng_hash(rng)==r["before_rng"],"rng")
            if r["source"] == "forced":
                continue
            s = torch.tensor(r["state"])[None]
            a = torch.tensor(r["candidates"])[None]
            ids = torch.tensor(r["ids"])[None]
            mask = torch.tensor(r["mask"])
            logits,_ = model(s,a,ids)
            probs = logits[0].masked_fill(~mask,-torch.inf).softmax(0)
            i = int(torch.multinomial(probs,1,generator=rng))
            g.require(i==r["index"] and float(probs[i])==r["prob"]
                      and g.math.log(r["prob"])==r["log_prob"]
                      and g.rng_hash(rng)==r["after_rng"],"behavior")
            if r["selected"][0]=="move":
                _,uid,_,src,dst,*_ = r["selected"]
                g.require(r["receipt"] and r["moves"][0]==[uid,src,dst],"move receipt")
                moves["moves"] += 1
                if len(r["moves"])>1 and r["moves"][1][1:] == [dst,src]:
                    g.require(r["moves"][1][0]!=uid,"swap identity")
                    moves["occupied"] += 1
        g.require(previous==record["final"],"terminal chain")
    g.require(g.weights(model)==meta["weights"],"parameter change")
    print("Rejected all diagnostics, deletion and reordering. Verified both complete ledgers.")
    print(counts,moves,meta["weights"])


if __name__ == "__main__":
    verify()
