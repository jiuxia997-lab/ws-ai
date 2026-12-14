"""Offline only. REPO PRIVATE_ROOT FRESH_OUTPUT"""
import json
from collections import Counter
from pathlib import Path
import attacks_round33 as r
from audit_round27 import inputs,base,out,g

def read(p):
    return list(map(json.loads,p.read_bytes().splitlines()))

def extract():
    out.mkdir()
    db,decks,model,meta=inputs()
    inventory=base/"r33/final/inventory.jsonl"
    ledger=inventory.with_name("ledger.jsonl")
    g.require(r.sha(inventory)=="a73d4d6decd206306cab083304a41c0fdaa51f5a6b2f33661e54215421e4e0df" and
              r.sha(ledger)=="455b202c7d5addd7eac0dd8e0451e4b5cf4c002587563912c0916b30efb8584c","prior")
    paths={}
    for x in read(r.OLD/"inventory.jsonl"):
        p=Path(x["path"])
        for q in (p,base/p.parent.name/p.name):
            if q.is_file():
                paths[x["sha"]]=q
    selected=[x for x in read(ledger) if x.get("reason")=="single attacker"]
    seen={(x["game"],x["seq"]) for x in json.loads((base/"r37/samples.json").read_bytes())}
    counts=Counter()
    for info in read(inventory):
        label=info["batch"]
        subset=[x for x in selected if x["batch"]==label]
        if not subset:
            continue
        path=paths[info["tape"]]
        for name,digest in info["hashes"].items():
            q=path.with_name(name)
            if not q.exists() and name=="com.ws.train.cfg" and label.startswith("r13-"):
                q=base/("r13run"+label[4:])/name
            g.require(r.sha(q)==digest,"evidence")
        runs=r.replay.read_tape(path)
        rows=runs[1]
        gid=info["game"]
        g.require(r.parity.game_id(rows)==gid and not info["first"] and not info.get("excluded")
                  and rows[-1]["type"]=="winner" and info["split"]==r.split(gid)
                  and not r.replay.run_evidence(path,runs,"natural")["errors"],"original cohort")
        result=r.replay.compare_game(db,1,rows,tape_type=r.parity.CardParityTape)
        frames={f["seq"]:f for f in result["card_frames"]+result["frames"]}
        g.require(not result["first_difference"],"difference")
        ids={c["uid"]:c["id"] for c in rows[0]["cards"]}
        ctx=dict(game=gid,batch=label,tape=info["tape"],decks=info["decks"],first=rows[0]["first"],
                 split=r.split(gid),engine=meta["engine"],encoding=2,vocab=meta["vocab"],
                 plugin=info["plugin"],purpose="continue_only")
        for x in subset:
            seq=x["seq"]
            g.require((gid,seq) not in seen and x["compared"] and rows[seq-1]["answer"]==x["answer"]
                      and rows[seq-1]["decision"]==r.CHOICE and x["seat"]==rows[seq-1]["seat"],"identity")
            seen.add((gid,seq))
            try:
                item=r.sample(rows,seq-1,frames,ids,model,ctx,continuation=True)
            except ValueError as e:
                reason=str(e)
            else:
                r.emit("continue.jsonl",item)
                reason="accepted"
            counts[reason]+=1
            r.emit("review.jsonl",dict(batch=label,seq=seq,reason=reason,split=ctx["split"]))
    g.require(sum(counts.values())==len(selected)==339,"coverage")
    print(counts)

if __name__=="__main__":
    extract()
