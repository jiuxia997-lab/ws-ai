"""One synthetic-only, non-optimizing positive path and explicit refusals."""
import copy
from audit_round27 import g, out, ck, torch, native_arena


def refuse(reason, fn, *args):
    try:
        fn(*args)
    except ValueError as exc:
        if str(exc)==reason:
            return
        raise
    raise AssertionError(reason)


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    out.mkdir(exist_ok=False)
    db,decks = g.synthetic_inputs()
    model = native_arena.load_policy(ck)
    job = g.synthetic_job(model,ck)
    (out/"plan.json").write_bytes(g.canonical(job))
    r = g.unpack(g.pack(g.collect(job,db,decks,model)))
    (out/"record.json").write_bytes(g.canonical(r))
    print(r["status"],len(r["rows"]),len(r["actor_rows"]),r.get("exception"),r["reasons"])
    loss = g.preview(r,job,model,db,decks,0.01,checkpoint=ck)
    for k,value,reason in [
        ("frozen",True,"synthetic freeze"),("plan","wrong","plan mismatch: plan"),
        ("gate","wrong","plan mismatch: gate"),("policy","wrong","plan mismatch: policy"),
        ("teacher",["choose"],"plan mismatch: teacher"),("kind","natural","no approved natural plan")]:
        refuse(reason,g.check_plan,dict(job,**{k:value}),db,decks,model,ck)
    def audit(record):
        return g.review(record,record["job"],model,db,decks,checkpoint=ck)

    def reseal(record):
        del record["seal"]
        record["seal"] = g.digest(record)
        return record

    altered = copy.deepcopy(r)
    altered["job"]["kind"]="natural"
    altered["job"]["frozen"]=True
    altered["status"]="candidate_only"
    refuse("no approved natural plan",audit,reseal(altered))
    altered = copy.deepcopy(r)
    altered["rows"][r["actor_rows"][0]]["before_rng"]="changed"
    refuse("replay mismatch",audit,reseal(altered))
    g.require(job["weights"]==g.weights(model),"parameter change")
    print(loss,job["weights"])
    (out/"loss.json").write_bytes(g.canonical(loss))


if __name__=="__main__":
    run()
