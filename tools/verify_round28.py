"""Offline R28 comparison and single-defect mutations. Run after before/after."""
from collections import Counter
import sys
import copy
import json

baseline = sys.argv.pop() if __name__=="__main__" and len(sys.argv)==5 else None
from audit_round27 import out, inputs, g
from loops_round28 import repeats
import effect_contracts as ec


def negative(reason, fn, *args):
    try:
        fn(*args)
    except ValueError as exc:
        if str(exc) == reason:
            return
        raise
    raise AssertionError(reason)


def read(batch,worker,i):
    root = out/batch
    if batch=="before" and baseline:
        from pathlib import Path
        root = Path(baseline)
    return json.loads((root/f"w{worker}-{i}.json").read_bytes())


def compare():
    db,decks,model,meta=inputs()
    stats=Counter()
    evidence=[]
    for i in range(4):
        before,r = read("before",1,i),read("after",1,i)
        g.require(r==read("after",2,i) and before==read("before",2,i),"worker mismatch")
        g.require(all(r["job"][k]==meta[k] for k in ("gate","engine","policy","effects","weights","decks_sha")),
                  "inputs")
        negative("quarantine",g.review,r,r["job"],model,db,decks)
        a,b = before["rows"],r["rows"]
        gs = g.arena.GameState(db,[decks[k] for k in r["job"]["decks"]],seed=r["job"]["seed"])
        g.require(len(a)==len(b) and all(before[k]==r[k] for k in ("winner","reward","truncated","final")),
                  "length or terminal")
        for j,(x,y) in enumerate(zip(a,b)):
            g.require(all(y[k]==v for k,v in x.items() if k not in ("receipt","source")),f"divergence {i}/{j}")
            if y["source"]=="effect_teacher":
                g.require(x["source"]=="fallback" and y["receipt"],"authority")
                stats["resolved "+x["t"]]+=1
            else:
                g.require(y["source"]==x["source"],"source changed")
            if y["source"]=="fallback":
                stats["remaining "+y["t"]]+=1
            if y.get("selected",[None])[0]!="move":
                continue
            stats["move"]+=1
            if j+1==len(b) or b[j+1]["t"]!="main_action":
                continue
            z=b[j+1]
            stats["successors"]+=1
            stats["attackers_changed"]+=int(set(y["attackers"])!=set(z["attackers"]))
            stats["attributes_changed"]+=int(sorted(y["stats"])!=sorted(z["stats"]))
            stats["distinct_identity"]+=int(y["zones"]!=z["zones"])
            stats["same_state"]+=int(y["state"]==z["state"])
            g.require(y["after"]==z["before"],"discontinuous")
            if len(y["moves"])==2:
                uid,src,dst=y["moves"][0]
                other=y["moves"][1][0]
                def verify_swap(zones):
                    g.require(zones[src]==[other] and zones[dst]==[uid] and uid!=other,"swap identity")
                verify_swap(z["zones"])
                if gs.cards_by_uid[uid].id==gs.cards_by_uid[other].id:
                    stats["same_template"]+=1
                    negative("swap identity",verify_swap,dict(z["zones"],**{src:[uid],dst:[other]}))
        stats["returns"]+=repeats(b)
        for t in r["programs"]:
            if not t.get("proof"):
                continue
            g.require(ec.prove(t)==t["proof"],"parent")
            evidence.append([i,t["id"],t["card"],t["ability"],t["proof"],[q["seq"] for q in t["requests"]]])
            if t["act"] is not None:
                offset=ec.check_act(t,b)
                g.require(b[offset]["receipt"] and not a[offset]["receipt"],"act delta")
                negative("act payment",ec.check_act,dict(t,payment_moves=t["payment_moves"][:1]),b)
                negative("act identity",ec.check_act,dict(t,act=dict(t["act"],source=-1)),b)
                negative("act successor",ec.check_act,t,b[:offset+2])
                negative("incomplete parent",ec.prove,dict(t,returned=False))
                negative("target domain",ec.prove,dict(t,requests=[dict(t["requests"][0],uids=[])]))
        # Editing only the local ledger and recomputing its transport checksum cannot release this game.
        bad=copy.deepcopy(r)
        bad["rules"].clear()
        del bad["seal"]
        bad["seal"]=g.digest(bad)
        negative("deleted program rejection",g.review,bad,bad["job"],model,db,decks)
    g.require(stats["same_template"]>0 and stats["returns"]==186,"instance coverage")
    g.require(len(evidence)==14 and stats["resolved choose"]==14 and stats["resolved yesno"]==7,"proof coverage")
    print(stats)
    (out/"comparison.json").write_bytes(g.canonical(dict(stats=stats,evidence=evidence)))


if __name__=="__main__":
    compare()
