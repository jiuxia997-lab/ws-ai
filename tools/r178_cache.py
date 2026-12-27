"""Recreate R175 public views for relation extraction. No new labels."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from r178_roots import OUT,PARTS,old,replay,a,r,Moves
from r177_gate import menu
from action_relations import relations


def build(spec):
    records = []
    moves = {}
    def visit(z,frame,search):
        ids = z["proposed"]
        rel = relations(frame,r._DB)
        assert np.array_equal(rel,relations(dict(frame),r._DB))
        np.testing.assert_allclose(rel[::-1],relations(dict(frame,actions=frame["actions"][::-1],
            cards=frame["cards"][::-1]),r._DB),rtol=1e-5,atol=1e-5)
        valid = [True]*len(ids)
        if z["kind"]=="main_action":
            guard = moves.setdefault((z["seat"],z["turn"]),Moves())
            mask = guard.mask(z["order"])
            valid = [mask[i] for i in ids]
            guard.commit(z["order"][z["choice"]])
        prior = np.asarray(z["probabilities"],np.float32)
        # R177 context plus the same candidate readout in both comparisons.
        context = menu(z)
        cand = np.asarray(z["candidates"],np.float32)
        cats = np.eye(len(a.ACTION_CATEGORIES),dtype=np.float32)[z["categories"]]
        base = np.column_stack([cand,cats,prior,np.log(prior.clip(1e-30)),prior==prior.max()])
        records.append(dict(seed=spec[0],deck=z["deck"],kind=z["kind"],number=z["decision"],
            raw=ids.index(z["raw"]) if z["raw"] in ids else -1,
            choice=ids.index(z["choice"]),high=z["changed"] and z["confidence"]>=.5,
            valid=valid,ids=ids,context=context,base=base[ids],extra=rel[ids],
            values=np.array([z["values"][i] for i in ids])))
    replay(spec,visit)
    with (OUT/"cache"/f"{spec[0]}.pt").open("xb") as f:
        r.torch.save(records,f)
    return len(records)


if __name__=="__main__":
    (OUT/"cache").mkdir()
    with ProcessPoolExecutor(8,initializer=old.init) as pool:
        for tag,specs in PARTS.items():
            print(tag,sum(pool.map(build,specs)),flush=True)
