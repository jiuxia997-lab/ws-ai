"""Offline R24 diagnostics. Only component witnesses; no episode admission or sample output."""
import json
from copy import deepcopy
from collections import Counter
import native_transactions as tx

KEY = ("session","episode","seat","turn","phase")
CALL = KEY + ("id","parent","kind","at","source","template","uid")


def need(ok, reason):
    if not ok:
        raise ValueError("shadow: " + reason)


def delta(state, token, origin, dest):
    new = deepcopy(state)
    need(origin != dest and origin in new and dest in new and token > 0
         and sum(zone.count(token) for zone in new.values()) == 1
         and token in new[origin], "object")
    if origin == "deck":
        need(new[origin][-1] == token, "deck order")
    new[origin].remove(token)
    new[dest].append(token)
    return new


def ordinary(a, z):
    need(a["kind"] == "move" and (a["from"],a["to"]) in
         (("deck","waiting"),("deck","scry"),("scry","waiting"),("scry","hand"),
          ("scry","deck"),("hand","waiting"),("stock","waiting")), "unsupported movement")
    need(z["seq"] == a["seq"]+1 and z["located"] is True
         and all(a[k] == z[k] for k in CALL)
         and z.get("final_zone",a["to"]) == a["to"]
         and z["state"] == delta(a["state"],a["source"],a["from"],a["to"]), "move result")


def directed(trace, log):
    """One isolated fixture only. A consistent refresh delta is not proof of shuffle randomness."""
    events,_ = tx.read_log(log)
    lines = log.splitlines()
    arrivals = [j for j,s in enumerate(lines) if " TX_ARRIVAL " in s]
    seals = [j for j,s in enumerate(lines) if "TX_ARRIVAL_END " in s]
    positions = [j for j,s in enumerate(lines) if " TX " in s]
    need("MIXED_REJECT directed_refresh_probe" in log and len(arrivals)==len(seals)==1
         and lines[seals[0]].endswith("TX_ARRIVAL_END events=1")
         and positions[5]<arrivals[0]<positions[6]<positions[-1]<seals[0], "arrival seal")
    row = json.loads(lines[arrivals[0]].split(" TX_ARRIVAL ")[1])
    root, a, b, c, d, m, end, done = events[:8]
    need(root["kind"]=="fixture" and root["parent"]==0 and root["seat"]==trace[0]["controlled_seat"]
         and all(root[k]==trace[0][k] for k in ("session","episode"))
         and all(root[k]==done[k] for k in CALL)
         and [x["id"] for x in events[:8]]==[1,2,2,3,3,4,4,1]
         and [x["event"] for x in events[:8]]==["begin","begin","return","begin","return","begin","return","return"]
         and all(x["parent"]==1 for x in events[1:7])
         and all(x["seq"]==i and x["offset"]==root["offset"] and all(x[k]==root[k] for k in KEY)
                 for i,x in enumerate(events[:8],1)), "fixture context")
    ordinary(a,b)
    ordinary(c,d)
    need(root["state"]==a["state"] and b["state"]==c["state"] and
         (a["from"],a["to"],c["from"],c["to"])==("deck","waiting","deck","scry"), "setup")
    before=deepcopy(d["state"])
    before["waiting"].extend(before["deck"])
    before["deck"]=[]
    token=m["source"]
    need(before==m["state"] and m["kind"]=="move" and (m["from"],m["to"])==("scry","waiting")
         and c["source"]==token==row["reference"] and d["final_uid"]==m["uid"]
         and row["seq"]==1 and row["tx_seq"]==m["seq"] and row["offset"]==m["offset"]==end["offset"]
         and trace[row["offset"]]["event"]=="execution"
         and all(m[k]==row[k]==end[k] for k in CALL)
         and all(row["live"][k]==m[k] for k in KEY), "arrival identity")
    mid=delta(before,token,"scry","waiting")
    need(row["state"]==mid and row["in_waiting"] is True and not mid["scry"]
         and row["current_uid"]==end["final_uid"] and end["located"] is False
         and end["final_zone"]=="deck", "intermediate")
    final=end["state"]
    need(token in final["deck"] and not final["waiting"] and final==done["state"]
         and final["clock"][:-1]==mid["clock"] and len(final["clock"])==len(mid["clock"])+1
         and Counter(mid["waiting"])==Counter(final["deck"]+final["clock"][-1:])
         and all(final[k]==mid[k] for k in ("stage","hand","scry","stock")), "conservation")
    return dict(training_eligible=False,status="rejected",fixture="verified",reference=token,
                uids=[c["uid"],m["uid"],row["current_uid"],end["final_uid"]],penalty=final["clock"][-1])


def compare(trace,log,seat):
    bad=[i for i,x in enumerate(trace) if x.get("reason") in
         ("v6_illegal_attacker_swap","v6_swap_check_failed")]
    result=dict(training_eligible=False,status="rejected" if bad else "insufficient_evidence",
                unsafe_swap=bad, scope="component evidence only", moves=[], queue=[],payments=[],
                isolated=[(i,x["kind"],x.get("reason")) for i,x in enumerate(trace) if x["event"]=="fallback"])
    if any(("hand" in x.get("op",{}) or "deck_order" in x.get("me",{}) or "oracle" in x)
           for x in trace if x["event"]=="decision"):
        return dict(result,status="rejected",risk="hidden field")
    if any(x["event"]=="fallback" and x.get("reason") not in
           ("teacher_unsupported","v6_illegal_attacker_swap","v6_swap_check_failed",
            "bridge_or_reply","policy_rejected","isolated_counter_pass") for x in trace):
        return dict(result,status="rejected",risk="unknown delegation")
    if " TX " not in log:
        return result
    events, windows=tx.read_log(log)
    opened,ends,_=tx.ledger(trace,events,windows,seat)
    for i,a in opened.items():
        if a["kind"]!="move":
            continue
        try:
            ordinary(a,ends[i])
            status="verified"
        except ValueError as exc:
            status="unsupported" if "unsupported" in str(exc) else "insufficient_evidence"
        result["moves"].append([i,a["seq"],status])
    if " REL " in log:
        relations=tx.relations(trace,log,seat)
        result["payments"]=relations.get("stock_self",[])+relations.get("compound",[])
        result["unverified"]=relations.get("unverified",[])
        rows=[json.loads(l.split(" REL ")[1]) for l in log.splitlines() if " REL " in l]
        for j,x in enumerate(rows):
            if x["kind"]!="resolve":
                continue
            item=x["item"]
            related=[r for r in rows[j+1:] if r.get("item")==item]
            if [r["kind"] for r in related]!=["effect_entry","resolved"]:
                continue
            entry,done=related
            i=entry["effect"]
            a,z=opened[i],ends[i]
            drain=next((r for r in rows[done["seq"]:] if "pool" in r),None)
            if (item["ref"] in x["pool"] and drain and item["ref"] not in drain["pool"]
                    and a["kind"]=="effect" and a["source"]==item["source"] and a["ability"]==item["ability"]
                    and entry["offset"]==a["offset"] and done["offset"]==z["offset"]
                    and all(r[k]==a[k] for r in (x,entry,done) for k in KEY)
                    and z["unchanged"] is True and z["line"]==len(a["lines"])):
                result["queue"].append([x["seq"],i,done["seq"],drain["seq"]])
    # Lifecycle witnesses cannot prove dynamic status, permissions or model visibility.
    if not bad:
        result["status"]="unsupported" if " REL " in log else "insufficient_evidence"
    return result
