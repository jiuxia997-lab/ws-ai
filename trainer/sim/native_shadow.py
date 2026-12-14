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


def selected_cycle(rows, j, opened, ends):
    """Only an explicit two-item selection followed by singleton drain."""
    order = rows[j]
    pool = order["pool"]
    selected = order["selected"]
    need(len(pool)==len(set(pool))==2 and selected in pool
         and [x["ref"] for x in order["options"]]==pool, "options")
    cursor = j+1
    offset = order["offset"]
    previous = 0
    for ref in (selected,next(v for v in pool if v!=selected)):
        item = order["options"][pool.index(ref)]
        start,entry = rows[cursor:cursor+2]
        need(start["kind"]=="resolve" and entry["kind"]=="effect_entry", "dispatch order")
        need(start["chosen"]==selected, "chosen")
        need(start["pool"]==(pool if ref==selected else [ref])
             and start["item"]==entry["item"]==item, "item")
        need(sum(x.get("item",{}).get("ref")==ref for x in rows)==3
             and sum(x.get("effect")==entry["effect"] for x in rows)==1, "reuse")
        i=entry["effect"]
        need(i in opened and i in ends, "missing effect return")
        a,z=opened[i],ends[i]
        need(a["kind"]=="effect" and a["parent"]==0 and a["seq"]>previous
             and a["source"]==item["source"] and a["ability"]==item["ability"]
             and z["unchanged"] is True and z["line"]==len(a["lines"])
             and start["offset"]==entry["offset"]==offset==a["offset"], "effect")
        cursor+=2
        while rows[cursor]["kind"] in ("check","use_effect","payment","stock","stock_return","discard"):
            cursor+=1
        done=rows[cursor]
        need(done["kind"]=="resolved" and done["item"]==item and done["offset"]==z["offset"]
             and all(a[k]==order[k] for k in KEY), "completion")
        if ref==selected:
            witness=[start["seq"],i,done["seq"]]
        offset=z["offset"]
        previous=z["seq"]
        cursor+=1
    need(cursor<len(rows), "missing drain")
    drain=rows[cursor]
    need(drain["kind"]=="after_queue" and drain["pool"]==[] and drain["offset"]==offset, "drain")
    need(all(x["seq"]==n+1 and all(x[k]==order[k] for k in KEY)
             for n,x in enumerate(rows[j:cursor+1],j)), "queue context")
    return witness+[drain["seq"]]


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
        result["queue_errors"]=[]
        for j,x in enumerate(rows):
            if x["kind"]!="order":
                continue
            try:
                result["queue"].append(selected_cycle(rows,j,opened,ends))
            except (KeyError,ValueError,IndexError,TypeError) as exc:
                result["queue_errors"].append([x["seq"],str(exc)])
    # Lifecycle witnesses cannot prove dynamic status, permissions or model visibility.
    if not bad:
        result["status"]="unsupported" if " REL " in log else "insufficient_evidence"
    return result

SLOTS=("LC","MC","RC","LB","RB")


def swap_pair(start,end):
    need(start["kind"]=="swap" and end["kind"]=="swap_return" and end["request"]==start["seq"]
         and end["seq"]==start["seq"]+1 and start["phase"]=="Main"
         and start["own"] is end["own"] is True
         and all(start[k]==end[k] for k in KEY+("slots","offset")), "swap envelope")
    need(start["origin"] in ("model","teacher_window") and start["call"]==0
         and len(set(start["slots"]))==2 and set(start["slots"])<=set(SLOTS), "swap provenance")
    left,right=start["objects"]
    need(left and start["can"]==[True,True if right else None]
         and all(v is True or v is None for v in start["can"]), "mobility")
    for obj,ref in zip(start["objects"],start["cards"],strict=True):
        need((obj is None and ref==0) or (obj and obj["source"]==ref>0 and obj["uid"]>0
             and obj["template"] and obj["located"] is True), "swap object")
    need(len(set(start["cards"]))==2 and end["cards"]==start["cards"][::-1]
         and end["objects"]==start["objects"][::-1], "swap successor")
    return "occupied" if right else "empty"


def model_swap(trace,start,end):
    shape=swap_pair(start,end)
    i=start["offset"]
    frame,receipt,after=trace[i:i+3]
    need(start["origin"]=="model" and start["legal"] is True and start["window"]==0
         and frame["event"]==after["event"]=="decision" and frame["t"]==after["t"]=="main_action"
         and receipt["event"]=="execution" and receipt["source"] in ("model","forced")
         and start["decision"]==frame["decision"]==receipt["decision"]<after["decision"]
         and start["seat"]==frame["p"]==after["p"]==receipt["seat"]
         and start["turn"]==frame["turn"]==after["turn"] and all(
            row[k]==start[k] for row in (frame,receipt,after) for k in ("session","episode")), "model owner")
    a,b=map(SLOTS.index,start["slots"])
    idx=receipt["index"]
    act=receipt["action"]
    board=frame["me"]["stage"][:]
    need(0<=idx<len(frame["actions"]) and frame["actions"][idx]==act and act["kind"]=="move"
         and act["slot"]==a and act["destination"]==b and act["instance"]==start["objects"][0]["uid"]
         and [board[a],board[b]]==[x["template"] if x else "" for x in start["objects"]], "model menu")
    board[a],board[b]=board[b],board[a]
    need(after["me"]["stage"]==board, "model board")
    return shape


def control(trace, predictions, pair, policy):
    """One non-nested main handoff. Proves control transfer only."""
    from native_active import requires_teacher
    from native_arena import identity, _same_wire_value
    start,end=pair
    i=start["offset"]
    need(2<=i and i+3<len(trace) and start["phase"]=="enter" and end["phase"]=="return"
         and start["kind"]==end["kind"]=="teacher_main" and not start["calls"]
         and i==end["offset"]==start["cursor"]==end["cursor"]
         and all(start[k]==end[k] for k in ("window","turn","seat","session","episode")), "control window")
    frame,refusal,enter,leave,after,receipt=trace[i-2:i+4]
    need(sum(x.get("event")=="teacher_main" and x.get("phase")=="enter"
             and x.get("turn")==start["turn"] and x.get("seat")==start["seat"] for x in trace)==1,
         "duplicate control")
    need(frame["event"]=="decision" and frame["t"]=="main_action" and requires_teacher(frame)
         and refusal["event"]=="fallback" and refusal["reason"]=="policy_rejected"
         and refusal["kind"]=="main_action" and refusal["decision"]==frame["decision"]
         and enter["event"]=="teacher_main" and enter["phase"]=="enter"
         and leave==dict(enter,phase="return"), "teacher authority")
    need(after["event"]=="decision" and after["t"]=="climax_play"
         and frame["decision"]+1==after["decision"] and receipt["event"]=="execution"
         and receipt["decision"]==after["decision"] and receipt["source"] in ("model","forced")
         and all(x[k]==start[k] for x in trace[i-2:i+4] for k in ("session","episode"))
         and all(x["turn"]==start["turn"] for x in (frame,enter,after))
         and start["seat"]==frame["p"]==after["p"]==enter["seat"]==refusal["seat"]==receipt["seat"],
         "control recovery")
    key=list(identity(frame))
    positions=[j for j,p in enumerate(predictions) if p["identity"]==key]
    need(len(positions)==1 and 0<positions[0]<len(predictions)-1 and
         not any(x["event"]=="execution" and x["decision"]==key[2] for x in trace), "control reuse")
    j=positions[0]
    prev,reject,resume=predictions[j-1:j+2]
    need(reject.get("error")=="teacher_before_sampling" and
         not {"index","action","behavior","logits"}.intersection(reject)
         and prev["behavior"]["rng_after"]==reject["rng_unchanged"]==resume["behavior"]["rng_before"]
         and all(x["policy_sha256"]==policy for x in (prev,reject,resume))
         and _same_wire_value(reject["candidate_order"],frame["actions"]), "teacher sampling")
    need(resume["identity"]==list(identity(after)) and resume["index"]==receipt["index"]
         and 0<=resume["index"]<len(after["actions"]) and resume["behavior"]["source"]==receipt["source"]
         and _same_wire_value(resume["candidate_order"],after["actions"])
         and after["actions"][resume["index"]]==receipt["action"], "resume receipt")
    return dict(window=start["window"],decision=key[2],resume=after["decision"],
                calls=end["calls"],status="control_only",training_eligible=False)
