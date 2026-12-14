"""Sealed, isolated coroutine evidence. Never exports training rows."""
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
import re


def require(ok, field):
    if not ok:
        raise ValueError("transaction: " + field)


def read_log(log):
    lines = log.splitlines()
    events = [json.loads(s.split(" TX ", 1)[1]) for s in lines if " TX " in s]
    seals = [s.split("TX_END ", 1)[1] for s in lines if "TX_END " in s]
    require(seals == [f"events={len(events)} pending=0"], "seal")
    windows = defaultdict(list)
    for line in lines:
        if " WINDOW " in line:
            w = json.loads(line.split(" WINDOW ", 1)[1])
            windows[w["window"]].append(w)
    return events, windows


def ledger(trace, events, windows, seat):
    opened, ends, choices, templates, abilities = {}, {}, {}, {}, {}
    previous = -1
    key = ("session", "episode", "seat", "turn", "phase")
    header = key + ("id", "kind", "parent", "at", "source", "template", "uid")
    for seq, row in enumerate(events, 1):
        i, off = row["id"], row["offset"]
        require(type(i) is int and i > 0 and row["seq"] == seq and previous <= off < len(trace)
                and row["seat"] == seat and row["session"] == trace[0]["session"]
                and row["episode"] == trace[0]["episode"], "identity/order")
        previous = off
        if row["event"] == "begin":
            require(row["kind"] in ("effect", "move", "pay", "dispatch"), "unknown call")
            parent = row["parent"]
            require(i not in opened and i == len(opened)+1 and (parent == 0 or
                    (parent in opened and parent not in ends and
                     all(row[k] == opened[parent][k] for k in key))), "parent")
            opened[i] = row
            token = row["source"]
            require(token > 0 and templates.setdefault(token, row["template"]) == row["template"], "object")
            if row["kind"] == "effect":
                raw = json.dumps(row["lines"], ensure_ascii=False, separators=(",", ":")).encode()
                require(sha256(raw).hexdigest() == row["hash"] and row["ability"] > 0
                        and abilities.setdefault(row["ability"], row["hash"]) == row["hash"], "fingerprint")
        elif row["event"] == "return":
            require(i in opened and i not in ends and all(row[k] == opened[i][k] for k in header)
                    and not any(c["parent"] == i and j not in ends for j, c in opened.items()), "completion")
            ends[i] = row
        elif row["event"] == "choice":
            require(i in opened and i not in ends and all(row[k] == opened[i][k] for k in key), "orphan or duplicate choice")
            start, finish = windows[row["window"]]
            request = start["offset"]
            require(0 <= request <= off and request not in choices, "duplicate request")
            fallback = trace[request]
            require(fallback["event"] == "fallback" and fallback["kind"] == row["kind"]
                    and fallback["reason"] == "teacher_unsupported" and fallback["decision"] == 0
                    and all(fallback[k] == row[k] for k in key[:3]), "teacher identity")
            options, selected = row["options"], row["selected"]
            require(len(set(options)) == len(options) and len(set(selected)) == len(selected)
                    and set(selected) <= set(options) and len(selected) <= row["amount"]
                    and (row["optional"] or len(selected) == row["amount"]), "illegal choice")
            require(all(all(w[k] == row[k] for k in key[:3]) and w["window"] == row["window"]
                        for w in (start, finish)) and start["phase"] == "enter" and finish["phase"] == "return"
                    and start["offset"] == start["cursor"] == finish["offset"] <= off == finish["cursor"]
                    and start["amount"] == row["amount"] and len(start["options"]) == len(options), "window")
            if row["kind"] == "target":
                require(start["kind"] == finish["kind"] == "target" and finish["valid"] is True
                        and start["source"] == row["uid"] and start["optional"] == row["optional"]
                        and all(type(j) is int and 0 <= j < len(options) for j in finish["indices"])
                        and [options[j] for j in finish["indices"]] == selected
                        and [start["options"][j] for j in finish["indices"]] == finish["selected"], "target")
            else:
                require(row["kind"] == "discard" and opened[i]["kind"] == "pay"
                        and start["kind"] == finish["kind"] == "discard_cost"
                        and finish["matched"] is True and len(set(start["options"])) == len(options)
                        and [options[start["options"].index(j)] for j in start["selected"]] == selected,
                        "discard")
            choices[request] = row
        else:
            raise ValueError("transaction: interrupted")
    require(opened.keys() == ends.keys(), "missing return")
    require({s["window"] for s in choices.values()} ==
            {n for n, rows in windows.items() if rows[0]["kind"] in ("target", "discard_cost")},
            "missing or residual teacher window")
    return opened, ends, choices


def reveal_discard(trace, events, windows, root):
    """Narrow observed full-reveal branch. Resolve by commands, not by template."""
    a = root
    require(a["parent"] == 0 and a["category"] == "Auto" and type(a["ordinal"]) is int and a["ordinal"] > 0 and a["uid"] > 0
            and a["lines"] == ["{", "RevealUpTo Deck 3", "If HasTarget", "{",
                                "ChooseCardsFromTargets 0 1 HasTrait 芸能界", "MoveCard Hand",
                                "PutTheRestIntoTheWaitingRoom", "Discard 1 Any", "}", "}"], "rule")
    stream = iter(events[a["seq"]:])
    state = deepcopy(a["state"])
    require(len(state["deck"]) >= 3 and not state["scry"], "incomplete reveal")
    require(a["source"] in state["waiting"] and not state["scry"], "source location")
    actor = ("source", "uid", "template")
    def take(kind, event, parent, at):
        x = next(stream, None)
        require(x and x["kind"] == kind and x["event"] == event and x["at"] == at
                and (x["id"] if event == "choice" else x["parent"]) == parent["id"], "call order")
        return x

    def move(parent, line, token, origin, dest):
        m = take("move", "begin", parent, line)
        require(m["state"] == state and m["source"] == token and m["from"] == origin and m["to"] == dest
                and state[origin].count(token) == 1 and token not in state[dest], "move request")
        state[origin].remove(token)
        state[dest].append(token)
        done = take("move", "return", parent, line)
        require(done["id"] == m["id"] and done["located"] is True and done["state"] == state, "move result")
        return m

    revealed = [move(a, 1, state["deck"][-1], "deck", "scry") for _ in range(3)]
    target = take("target", "choice", a, 4)
    require(all(target[k] == a[k] for k in actor) and target["amount"] == 1 and target["optional"] is True
            and target["options"] == state["scry"] and len(target["selected"]) == 1, "target identity")
    chosen, = target["selected"]
    chosen_move = move(a, 5, chosen, "scry", "hand")
    require(chosen_move["uid"] == windows[target["window"]][1]["selected"][0], "chosen instance")
    for _ in range(2):
        move(a, 6, state["scry"][-1], "scry", "waiting")
    pay = take("pay", "begin", a, 7)
    require(pay["state"] == state and all(pay[k] == a[k] for k in actor)
            and pay["simple"] is True and pay["cost"] == "Discard" and pay["amount"] == 1, "cost")
    discard = take("discard", "choice", pay, -1)
    require(discard["options"] == state["hand"] and discard["amount"] == 1
            and discard["optional"] is False and len(discard["selected"]) == 1, "cost candidates")
    paid, = discard["selected"]
    sent = move(pay, -1, paid, "hand", "waiting")
    req, rec = windows[discard["window"]]
    require(req["selected"] == [sent["uid"]] and len(rec["paid"]) == 1
            and rec["waiting"][-1:] == rec["paid"] and req["hand"] == req["options"]
            and rec["hand"] == [j for j in req["hand"] if j != sent["uid"]], "payment receipt")
    receipt = take("pay", "return", a, 7)
    require(receipt["id"] == pay["id"] and receipt["done"] is True and receipt["paid"] == [paid]
            and receipt["state"] == state, "unpaid")
    end = next(stream, None)
    require(end and end["event"] == "return" and end["id"] == a["id"] and end["unchanged"] is True
            and end["line"] == len(a["lines"]) and end["state"] == state and
            target["offset"] == a["offset"] + 1 and discard["offset"] == end["offset"] == target["offset"] + 1,
            "parent not settled")
    before, after = trace[a["offset"]], trace[end["offset"]+1]
    require(before["event"] == "execution" and before["seat"] == a["seat"]
            and after["event"] == "decision" and after["p"] == a["seat"] and after["turn"] == a["turn"]
            and after["t"] == "main_action" and all(x[k] == a[k] for x in (before, after)
                for k in ("session", "episode")) and after["decision"] > before["decision"], "successor identity")
    me = after["me"]
    require(all(me[k] == len(state[z]) for k,z in (("hnd","hand"),("dk","deck"),("wr","waiting"),
                ("stk","stock"),("clk","clock"))) and chosen_move["template"] == me["hand"][-1], "successor")
    return dict(parent=a["id"], source=a["source"], template=a["template"], ability=a["ability"],
                fingerprint=a["hash"], target=chosen, payment=pay["id"], discarded=paid,
                revealed=[m["template"] for m in revealed], successor=after["decision"],
                offsets=[target["offset"],discard["offset"]], status="observed_chain", training_eligible=False)


def check_main(trace, windows, opened, ends, seat):
    """Per-dispatch evidence, not proof of a complete phase or subsequent auto effects."""
    covered = []
    summaries = []
    for number, pair in windows.items():
        if pair[0]["kind"] != "teacher_main":
            continue
        first, last = pair
        start, stop = first["offset"], last["cursor"]
        require(first["phase"] == "enter" and last["phase"] == "return" and first["calls"] == []
                and start == first["cursor"] == last["offset"] and 2 <= start <= stop < len(trace)-2
                and all(first[k] == last[k] for k in ("session", "episode", "seat", "window", "kind", "turn")),
                "main boundary")
        request, reject, enter = trace[start-2:start+1]
        leave, after = trace[stop+1:stop+3]
        require(request["event"] == "decision" and request["t"] == "main_action" and request["p"] == seat
                and reject["event"] == "fallback" and reject["decision"] == request["decision"]
                and reject["reason"] == "policy_rejected" and reject["seat"] == seat
                and enter["event"] == "teacher_main" and enter["phase"] == "enter" and enter["seat"] == seat
                and leave == dict(enter, phase="return") and after["event"] == "decision"
                and after["p"] == seat and after["t"] == "climax_play" and after["decision"] > request["decision"]
                and all(row["turn"] == first["turn"] for row in (request, enter, after))
                and all((x["session"],x["episode"]) == (first["session"],first["episode"])
                        for x in trace[start-2:stop+3]), "main successor")
        calls = [i for i, a in opened.items() if a["kind"] == "dispatch" and start <= a["offset"] <= stop]
        actual = [v for v in last["calls"] if v.split(":")[0] in ("place","act","hand","event")]
        require(actual == [f'place:{opened[i]["uid"]}' for i in calls], "missing dispatch")
        for i in calls:
            a = opened[i]
            children = [m for m in opened.values() if m["parent"] == i and m["kind"] == "move"
                        and m["source"] == a["source"] and m["from"] == "hand"]
            require(a["turn"] == first["turn"] and a["phase"] == "Main" and len(children) == 1
                    and ends[children[0]["id"]]["located"] is True and ends[i]["offset"] <= stop,
                    "placement movement")
        covered.extend(calls)
        summaries.append(dict(window=number, decision=request["decision"], placements=calls,
                              other_calls=last["calls"], successor=after["decision"], eligible=False))
    require(covered == [i for i, a in opened.items() if a["kind"] == "dispatch"]
            and len(summaries) == sum(x["event"] == "teacher_main" and x["phase"] == "enter" for x in trace),
            "missing main observation")
    return summaries


def audit(trace, log, seat):
    events, windows = read_log(log)
    opened, ends, choices = ledger(trace, events, windows, seat)
    chains, dispatches = [], []
    for i, a in opened.items():
        if a["kind"] == "effect" and "RevealUpTo Deck 3" in a["lines"] and "Discard 1 Any" in a["lines"]:
            chains.append(reveal_discard(trace, events, windows, a))
        if a["kind"] == "dispatch":
            candidates = [j for j, name in enumerate(a["options"])
                          if name == f'{a["action"]}:{a["ability"]}']
            require(len(candidates) == 1 and candidates == a["matches"] and a["slot_ok"]
                    and a["action"] == "PlayFromHand" and a["slot"] > 0 and ends[i]["placed"]
                    and a["source"] in a["state"]["hand"] and a["source"] in ends[i]["state"]["stage"],
                    "unverified dispatch")
            dispatches.append((i, a["template"], a["uid"], a["slot"]))
    return dict(calls=len(opened), choices=len(choices), chains=chains, dispatches=dispatches,
                main=check_main(trace, windows, opened, ends, seat),
                training_eligible=False)


# Scope is deliberately narrower than the native interpreter. Only independently
# sealed definitions and the observed full three-card reveal branch qualify.
S133_SHA = "f54a77f2b56a130717977b12a277d53f1aa1137f0a2cc9c47d738e0cbebaf79e"


def definitions(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == S133_SHA, "untrusted card data")
    result = {}
    for block in re.split(r"(?m)^(?:Character|Event|Climax): ", raw.decode("utf-8-sig"))[1:]:
        name, *lines = block.splitlines()
        require(name not in result, "duplicate definition")
        result[name] = [v.strip() for v in lines]
    return result


def verify_reveal_domain(trace, opened, ends, chain, cards):
    a = opened[chain["parent"]]
    lines = cards[a["template"]]
    index = lines.index("Auto: OnSentFromStageToWaitingRoom")
    require(a["ordinal"] == sum(x.startswith("Auto: ") for x in lines[:index+1])
            and lines[index+1:index+1+len(a["lines"])] == a["lines"], "ability definition")
    for name in chain["revealed"]:
        require(any(re.fullmatch(r"Trait[0-9]+ 芸能界", x) for x in cards[name]), "target trait")
    frame, receipt = trace[a["offset"]-1:a["offset"]+1]
    following = trace[chain["offsets"][-1]+1]
    action = receipt["action"]
    require(frame["event"] == "decision" and frame["p"] == a["seat"] and frame["turn"] == a["turn"]
            and frame["t"] == "main_action" and receipt["decision"] == frame["decision"]
            and all(frame[k] == a[k] for k in ("session", "episode"))
            and action["kind"] == "play_char" and type(receipt["index"]) is int
            and 0 <= receipt["index"] < len(frame["actions"])
            and frame["actions"][receipt["index"]] == action, "source play")
    played = frame["cards"][receipt["index"]]["id"]
    hand, stage = list(frame["me"]["hand"]), list(frame["me"]["stage"])
    slot = action["destination"]
    require(hand.count(played) == 1 and 0 <= slot < len(stage)
            and stage[slot] == a["template"], "trigger source")
    hand.remove(played)
    stage[slot] = played
    state = a["state"]
    require(len(hand) == len(state["hand"]) and state["waiting"][-1] == a["source"]
            and len(state["waiting"]) == frame["me"]["wr"]+1
            and len(state["deck"]) == frame["me"]["dk"], "pre-state")
    objects = dict(zip(state["hand"], hand, strict=True))
    require(len(objects) == len(hand), "ambiguous hand")
    for obj in opened.values():
        if obj["source"] in objects:
            require(obj["template"] == objects[obj["source"]], "hand reference")
    picked = next(m for m in opened.values() if m["parent"] == a["id"] and m["at"] == 5)
    require(picked["source"] == chain["target"] and picked["source"] not in objects, "new hand card")
    objects[picked["source"]] = picked["template"]
    result = ends[a["id"]]["state"]
    require(following["me"]["hand"] == [objects[token] for token in result["hand"]]
            and following["me"]["stage"] == stage and following["me"]["mem"] == frame["me"]["mem"]
            and following["me"]["clx"] == frame["me"]["clx"], "successor order")


COMMON_SHA = "c5930fe96e9afe426cb681fc728d36b21df50b89c699ea77f4e80fd098d36b14"


def played(trace, i, a, kind):
    frame, receipt, event, after = trace[i-2:i+2]
    index = receipt["index"]
    action = receipt["action"]
    require(frame["event"] == after["event"] == "decision" and receipt["event"] == "execution"
            and frame["decision"] == receipt["decision"] and frame["p"] == a["seat"] == after["p"]
            and frame["turn"] == after["turn"] == a["turn"] and event["event"] == "fallback"
            and 0 <= index < len(frame["actions"]) and frame["actions"][index] == action
            and action["kind"] == kind and frame["cards"][index]["id"] == a["template"], "play receipt")
    before = deepcopy(frame["me"])
    require(before["hand"].count(a["template"]) == 1, "ambiguous play")
    before["hand"].remove(a["template"])
    before["hnd"] -= 1
    if kind == "play_char":
        slot = action["destination"]
        require(frame["t"] == after["t"] == "main_action" and 0 <= slot < 5
                and not before["stage"][slot] and a["source"] in a["state"]["stage"], "placement")
        before["stage"][slot] = a["template"]
    else:
        require(frame["t"] == kind and after["t"] == "attack_choice" and before["clx"] == 0, "climax")
        before["clx"] = 1
        # Combo is derived on entering attack, not a card zone.
        before["combo"] = after["me"]["combo"]
    require(before == after["me"] and all(len(a["state"][k]) == before[v] for k,v in
            (("hand","hnd"),("deck","dk"),("waiting","wr"),("stock","stk"),("clock","clk"))),
            "post-play zones")


def returned(a, end, i, item):
    require(a["category"] == "Auto" and a["parent"] == 0 and a["source"] == item["source"]
            and a["ability"] == item["ability"] and end["offset"] == i and end["unchanged"] is True
            and end["line"] == len(a["lines"]) and a["state"] == end["state"], "incomplete auto")


def standby(trace, i, a, end, choice, rows, opened, cards, common):
    raw = common.read_bytes()
    require(sha256(raw).hexdigest() == COMMON_SHA, "untrusted common")
    block = [s.strip() for s in raw.decode("utf-8-sig").split("Define: StandbyClimax",1)[1].splitlines()]
    start = block.index("Auto: OnPlay")+1
    require("*StandbyClimax" in cards[a["template"]] and a["ordinal"] == 1
            and a["lines"] == block[start:start+10] and a["offset"] == i-1
            and choice["at"] == 4 and choice["optional"] is True and choice["amount"] == 1
            and choice["selected"] == [] and choice["options"] ==
            [t for t in a["state"]["waiting"] if t in set(choice["options"])]
            and not any(c["parent"] == a["id"] for c in opened.values()), "standby branch")
    j, = [n for n,x in enumerate(rows) if x.get("effect") == a["id"] and x["kind"] == "effect_entry"]
    begin, entry, done, drain = rows[j-1:j+3]
    require([x["kind"] for x in (begin,done,drain)] == ["resolve","resolved","after_queue"]
            and begin["item"] == entry["item"] == done["item"]
            and begin["pool"] == [entry["item"]["ref"]] and drain["pool"] == []
            and begin["offset"] == entry["offset"] == i-1 and done["offset"] == drain["offset"] == i,
            "standby queue")
    returned(a,end,i,entry["item"])
    played(trace,i,a,"climax_play")


def reveal_order(trace, rows, opened, ends, cards):
    order, first, enter, done, second, resume, check, finish, drain = rows
    i = order["offset"]
    require([x["kind"] for x in rows] == ["order","resolve","effect_entry","resolved","resolve",
            "effect_entry","check","resolved","after_queue"] and all(x["offset"] == i for x in rows),
            "queue sequence")
    a, b = opened[enter["effect"]], opened[resume["effect"]]
    one, two = order["options"]
    require(order["selected"] == one["ref"] != two["ref"]
            and one == first["item"] == enter["item"] == done["item"]
            and two == second["item"] == resume["item"] == finish["item"]
            and order["pool"] == first["pool"] == [one["ref"],two["ref"]]
            and second["pool"] == [two["ref"]] and drain["pool"] == []
            and a["source"] == b["source"] == check["source"] and a["state"] == b["state"]
            and ends[a["id"]]["seq"] < b["seq"] and (a["ordinal"],b["ordinal"]) == (1,2),
            "queue identity")
    lines = cards[a["template"]]
    p,q = [idx+1 for idx,s in enumerate(lines) if s == "Auto: OnPlay"]
    require(a["lines"] == lines[p:p+8] == ["{","TargetTop Deck 1","Reveal",
            "If Compare TargetCardsLevel 2 OrMore","{","MoveCard Stock","}","}"]
            and b["lines"] == lines[q:q+10] and b["lines"][1] == "PayCost 1 Discard 1 Any",
            "on-play definitions")
    for obj,item in ((a,one),(b,two)):
        require(obj["offset"] == i, "wrong cursor")
        returned(obj,ends[obj["id"]],i,item)
    out, back = [x for x in opened.values() if x["parent"] in (a["id"],b["id"])]
    mid = deepcopy(a["state"])
    top = mid["deck"].pop()
    mid["scry"].append(top)
    require(out["parent"] == back["parent"] == a["id"] and out["at"] == back["at"] == 2
            and out["source"] == back["source"] == top and "*StandbyClimax" in cards[out["template"]]
            and (out["from"],out["to"],back["from"],back["to"]) == ("deck","scry","scry","deck")
            and out["state"] == ends[back["id"]]["state"] == a["state"]
            and ends[out["id"]]["state"] == back["state"] == mid
            and all(ends[m["id"]]["located"] is True for m in (out,back)), "reveal return")
    stock, discard = check["nodes"]
    require(check["call"] == b["id"] and check["line"] == 1 and check["ok"] is False
            and not b["state"]["stock"] and stock["type"] == "Stock" and discard["type"] == "Discard"
            and stock["amount"] == discard["amount"] == 1 and stock["and"] == discard["ref"]
            and not discard["and"] and stock["or"] == discard["or"] == [], "unproved cost rejection")
    played(trace,i,a,"play_char")
    return a["id"]


# Exact R21 captured programs (including inherited encore); the ledger recomputes
# each digest over the ordered command list. Never authorize by unchanged zones.
PASSIVE = {
    ("OSK/S133-061", 1, "5eca35f3d5f37f24fc39de0dfed08af15577976de7adbdb310cc7a12ad4ad4cd"): "alone",
    ("OSK/S121-065", 1, "27782b8c92d99abdc671dbb6ec20db84aa6e75aee9c19feb371a3d55585e145d"): "search",
    ("OSK/S121-065", 2, "10dcdfb5f29b1c0d072c4f69f1490d9864c6ef5b265269162a134839d110d3c8"): "encore",
    ("OSK/S133-003", 1, "d25d9720ccd86b8d1c2abfa8a7aa02f5c1b5a9da2d2cac3b65ed46da2c8a4a77"): "reveal",
    ("OSK/S133-003", 2, "73b3e6387b6fa0c5b5f10d7b32ad1ece9335f4849dd5eb32661512aa9a1b02db"): "second",
}
for _template in ("OSK/S133-059", "OSK/S133-060"):
    PASSIVE[_template, 1, "226a45ce4180b740b4c323a8a69f1698e7026d83548196f4327eccb2e2fff85a"] = "standby"


def passive_branch(trace, a, opened, checks, proofs):
    branch = PASSIVE.get((a["template"], a["ordinal"], a["hash"]))
    require(branch is not None, "unknown passive program")
    i, token, state = a["offset"], a["source"], a["state"]
    required = {"search": (1,1), "encore": (2,3), "second": (1,1)}
    require(checks == ([required[branch]] if branch in required else []), "passive check sequence")
    if branch in ("reveal","second","standby"):
        proof = proofs.get(i + int(branch == "standby"))
        require(proof and proof["kind"] == ("target" if branch == "standby" else "effect_order"),
                "missing parent proof")
        parent = opened[proof["parent"]]
        require(parent["source"] == token and (parent["id"] == a["id"] if branch != "second"
                else parent["ordinal"] == 1 and parent["offset"] == i), "wrong parent proof")
        return
    require(not any(c["parent"] == a["id"] for c in opened.values()), "unexpected child")
    frame, receipt, after = trace[i-1:i+2]
    require(frame["p"] == a["seat"] and receipt["event"] == "execution"
            and frame["decision"] == receipt["decision"], "passive trigger")
    if branch == "encore":
        require(state["waiting"][-1:] == [token] and token not in state["stage"]
                and frame["t"] == "attack_choice" and receipt["action"]["kind"] == "skip"
                and frame["me"]["stage"].count(a["template"]) == 1
                and a["template"] not in after["me"]["stage"], "encore location")
    else:
        slot = receipt["action"]["destination"]
        require(frame["t"] == "main_action" and receipt["action"]["kind"] == "play_char"
                and 0 <= slot < 5 and frame["me"]["stage"][slot] != a["template"]
                and len(state["waiting"]) == after["me"]["wr"] ==
                    frame["me"]["wr"] + int(bool(frame["me"]["stage"][slot]))
                and all(x == y for j,(x,y) in enumerate(zip(frame["me"]["stage"],after["me"]["stage"],strict=True))
                        if j != slot)
                and frame["cards"][receipt["index"]]["id"] == after["me"]["stage"][slot] == a["template"]
                and token in state["stage"], "on-play location")
        if branch == "alone":
            require(state["stage"] == [token] and not any(frame["me"]["stage"]), "other character")


def passive_queue(trace, log, seat, verified=()):
    """R21 candidate scope: resolved autos, no active payment or unproved subcalls."""
    events, windows = read_log(log)
    opened, ends, _ = ledger(trace, events, windows, seat)
    pending = entry = None
    seen = set()
    proofs = {p["offset"]: p for p in verified}
    for line in log.splitlines():
        if " REL " not in line:
            continue
        row = json.loads(line.split(" REL ",1)[1])
        kind = row["kind"]
        if kind == "resolve":
            require(pending is None and row["item"]["ref"] in row["pool"], "queue dispatch")
            pending = row["item"]
        elif kind == "effect_entry":
            i = row["effect"]
            a = opened[i]
            require(entry is None and i not in seen and row["item"] == pending
                    and a["offset"] == row["offset"], "orphan entry")
            returned(a, ends[i], ends[i]["offset"], pending)
            entry = i
            checks = []
            seen.add(i)
        elif kind == "check":
            a = opened[row["call"]]
            node = row["nodes"][0]
            require(entry == a["id"] and row["source"] == a["source"] and row["ok"] is False
                    and node["type"] == "Stock" and node["amount"] > len(a["state"]["stock"])
                    and a["lines"][row["line"]].split()[:2] == ["PayCost",str(node["amount"])],
                    "unverified payment branch")
            checks.append((row["line"], node["amount"]))
        elif kind == "resolved":
            require(entry is not None and row["item"] == pending and row["offset"] == ends[entry]["offset"],
                    "queue completion")
            passive_branch(trace, opened[entry], opened, checks, proofs)
            pending = entry = None
        else:
            require(kind in ("order","after_queue") and pending is None, "outside passive queue scope")
    require(pending is None and seen == {i for i,a in opened.items() if a["kind"] == "effect"},
            "incomplete dispatch")


def scoped_events(trace, log, seat, data, opened, ends, choices, proofs):
    rows = [json.loads(s.split(" REL ",1)[1]) for s in log.splitlines() if " REL " in s]
    cards = definitions(data)
    for j,x in enumerate(rows):
        if x["kind"] not in ("order","effect_entry"):
            continue
        try:
            if x["kind"] == "order":
                i, kind, window = x["offset"], "effect_order", None
                parent = reveal_order(trace,rows[j:j+9],opened,ends,cards)
            else:
                parent = x["effect"]
                a = opened[parent]
                i = ends[parent]["offset"]
                choice = choices[i]
                if choice["id"] != parent or choice["kind"] != "target" or choice["selected"]:
                    continue
                standby(trace,i,a,ends[parent],choice,rows,opened,cards,data.parents[3]/"CommonEffects.txt")
                kind, window = "target", choice["window"]
        except (KeyError,IndexError,ValueError):
            # Unsupported shape: leave its fallback and any reject marker outstanding.
            continue
        require(i not in proofs, "duplicate discharge")
        proofs[i] = dict(session=x["session"],episode=x["episode"],seat=seat,offset=i,
                         kind=kind,window=window,parent=parent)


def coverage(trace, log, seat, card_data, *, relations_enabled=False):
    """Return a one-to-one proof map for this sealed ledger, never a training trajectory."""
    events, windows = read_log(log)
    opened, ends, choices = ledger(trace, events, windows, seat)
    report = audit(trace, log, seat)
    cards = definitions(card_data) if report["chains"] else {}
    proofs = {}
    for chain in report["chains"]:
        verify_reveal_domain(trace, opened, ends, chain, cards)
        for offset, kind in zip(chain["offsets"], ("target", "discard"), strict=True):
            row = choices[offset]
            require(offset not in proofs and row["kind"] == kind and row["offset"] == offset
                    and row["window"] not in {x["window"] for x in proofs.values()}, "reused evidence")
            proofs[offset] = dict(session=row["session"], episode=row["episode"], seat=seat,
                                  offset=offset, kind=kind, window=row["window"], parent=chain["parent"])
    if relations_enabled:
        scoped_events(trace, log, seat, card_data, opened, ends, choices, proofs)
    report["verified_events"] = list(proofs.values())
    return report


def unresolved(log, verified):
    # The native marker immediately follows its window return. A missing,
    # duplicate or detached marker cannot be explained by a different window.
    verified = [p for p in verified if not (p["kind"] == "effect_order" and p["window"] is None)]
    available = {p["window"]: p for p in verified}
    require(len(available) == len(verified) and len({p["offset"] for p in verified}) == len(verified),
            "duplicate explanation")
    remaining = []
    lines = log.splitlines()
    for i, line in enumerate(lines):
        if "MIXED_REJECT" not in line:
            continue
        reason = line.split("MIXED_REJECT", 1)[1].strip()
        if not i or " WINDOW " not in lines[i-1]:
            remaining.append(reason)
            continue
        row = json.loads(lines[i-1].split(" WINDOW ", 1)[1])
        proof = available.get(row["window"])
        if proof and row["phase"] == "return" and row["offset"] == row["cursor"] == proof["offset"] and all(
                row[k] == proof[k] for k in ("session", "episode", "seat")) and (
                (row["kind"], reason, proof["kind"]) in (
                    ("target", "target_effect_unverified", "target"),
                    ("discard_cost", "payment_effect_unverified", "discard"))):
            del available[row["window"]]
        else:
            remaining.append(reason)
    require(not available, "missing rejection marker")
    return remaining


def payment_context(rows, opened, ends):
    check, offer, start = rows[:3]
    parent, pay = opened[start["call"]], opened[start["payment"]]
    key = ("session","episode","seat","turn","phase")
    require(all(all(x[k] == parent[k] for k in key) for x in
                [*rows,pay,ends[pay["id"]],ends[parent["id"]]]), "payment context")
    require(all(x["seq"]+1==y["seq"] for x,y in zip(rows,rows[1:]))
            and parent["offset"]==check["offset"] and parent["seq"]<pay["seq"]
            and all(x["uid"]==parent["uid"] and x["template"]==parent["template"]
                    for x in (check,offer,start,pay)), "payment linkage")
    require(all(x["offset"] == ends[x["id"]]["offset"] == ends[pay["id"]]["offset"]
                for x in opened.values() if x["parent"]==pay["id"]), "payment movement offset")
    require(sum(x["parent"]==parent["id"] and x["kind"]=="pay" for x in opened.values())==1,
            "payment reuse")


def stock_self(rows, opened, ends):
    """Observed payment only. Never discharges the enclosing effect or its target."""
    check, offer, start, debit, returned = rows
    parent, pay = opened[start["call"]], opened[start["payment"]]
    pid, cid = parent["id"], pay["id"]
    stock, send = start["nodes"]
    source = parent["source"]
    require(parent["kind"] == "effect" and pay["kind"] == "pay" and pay["parent"] == pid
            and check["call"] == offer["call"] == pid and offer["ability"] == parent["ability"]
            and check["line"] == offer["line"] == start["line"] == pay["at"]
            and parent["lines"][pay["at"]] == "PayCost 1 SendSelf Memory"
            and all(all(x[k] == parent[k] for k in ("source","uid","template"))
                    for x in (check,offer,start,pay))
            and check["ok"] is True and offer["yes"] is True and check["nodes"] == [send]
            and stock["type"] == pay["cost"] == "Stock" and stock["amount"] == pay["amount"] == 1
            and pay["simple"] is False and stock["and"] == send["ref"] != stock["ref"]
            and send["type"] == "SendSelf" and send["amount"] == 6 and send["and"] == 0
            and stock["or"] == send["or"] == [], "self payment tree")
    payment_context(rows, opened, ends)
    require(all(x["seq"]+1 == y["seq"] for x,y in zip(rows,rows[1:]))
            and debit["call"] == returned["payment"] == cid
            and debit["node"] == returned["node"] == stock["ref"] and debit["amount"] == 1
            and check["offset"]+1 == offer["offset"] == start["offset"] == pay["offset"]
            == debit["offset"] == returned["offset"], "stock order")
    state = deepcopy(pay["state"])
    require(state["stock"] and state["stock"] == debit["stock"] and state["stage"].count(source) == 1,
            "payment resources")
    paid, moved = [x for x in opened.values() if x["parent"] == cid]
    for child, token, origin, dest in ((paid,state["stock"][-1],"stock","waiting"),
                                       (moved,source,"other","memory")):
        end = ends[child["id"]]
        require(child["kind"] == "move" and child["source"] == token and child["from"] == origin
                and child["to"] == dest and child["state"] == state and end["located"] is True
                and child["seq"]+1 == end["seq"], "payment movement")
        if origin == "stock":
            state["waiting"].append(state["stock"].pop())
            require(state["stock"] == returned["stock"], "wrong debit")
        else:
            require(child["uid"] == pay["uid"] and child["template"] == pay["template"], "self identity")
            state["stage"].remove(source)
        require(end["state"] == state, "payment successor")
    end = ends[cid]
    follow, = [x for x in opened.values() if x["parent"] == pid and x["seq"] > end["seq"]]
    require(pay["seq"]+1 == paid["seq"] and paid["seq"]+2 == moved["seq"] == end["seq"]-2
            and end["state"] == state and end["done"] is True and end["paid"] == [source]
            and follow["seq"] == end["seq"]+1 and follow["state"] == state and follow["at"] > pay["at"]
            and follow["kind"] == "move" and ends[follow["id"]]["located"] is True
            and ends[pid]["line"] == len(parent["lines"]) and ends[pid]["unchanged"] is True,
            "partial or repeated payment")
    return dict(parent=pid,payment=cid,stock=paid["source"],source=source,status="payment_only")


def composite(rows, opened, ends):
    """One accepted native branch only: Stock 0 AND exactly one unrestricted discard."""
    check, answer, start, pick = rows
    require([x["kind"] for x in rows] ==
            ["check", "use_effect", "payment", "discard"]
            and all(a["seq"] < b["seq"] for a,b in zip(rows, rows[1:])), "cost order")
    effect = opened[start["call"]]
    payment = opened[start["payment"]]
    parent_end = ends[effect["id"]]
    end = ends[payment["id"]]
    require(effect["kind"] == "effect" and payment["kind"] == "pay" and
            payment["parent"] == effect["id"] == answer["call"] == check["call"]
            and payment["at"] == start["line"] == answer["line"] == check["line"]
            and effect["lines"][payment["at"]] == "PayCost Discard 1 Any"
            and all(x["source"] == effect["source"] for x in (check, answer, start, payment))
            and answer["ability"] == effect["ability"] and answer["yes"] is True and check["ok"] is True,
            "unchecked offer")
    payment_context(rows, opened, ends)
    zero, discard = start["nodes"]
    require(check["nodes"] == [discard] and zero["type"] == payment["cost"] == "Stock"
            and zero["amount"] == payment["amount"] == 0 and not payment["simple"]
            and zero["ref"] != discard["ref"] and zero["and"] == discard["ref"] > 0
            and discard["type"] == "Discard" and discard["amount"] == 1 and discard["and"] == 0
            and zero["or"] == discard["or"] == [], "cost tree")
    # CanPayCost advances its argument to the tail. PayCost preserves the root
    # but skips PayStock for zero. Both the link and the unchanged stock matter.
    require(pick["call"] == payment["id"] and payment["state"]["stock"] == end["state"]["stock"]
            and check["offset"] + 1 == answer["offset"] == start["offset"] == payment["offset"]
            and pick["offset"] == end["offset"] == start["offset"] + 1
            and pick["node"] == discard["ref"] and pick["options"] == payment["state"]["hand"]
            and len(pick["selected"]) == 1 and pick["selected"][0] in pick["options"], "node execution")
    moves = [x for x in opened.values() if x["parent"] == payment["id"]]
    require(len(moves) == 1, "missing or repeated payment")
    move, = moves
    state = deepcopy(payment["state"])
    token, = pick["selected"]
    state["hand"].remove(token)
    state["waiting"].append(token)
    require(move["kind"] == "move" and move["source"] == token and [move["uid"]] == pick["uids"]
            and move["from"] == "hand" and move["to"] == "waiting" and move["state"] == payment["state"]
            and ends[move["id"]]["located"] is True and ends[move["id"]]["state"] == end["state"] == state
            and end["done"] is True and end["paid"] == [token]
            and payment["seq"] < move["seq"] < ends[move["id"]]["seq"] < end["seq"] < parent_end["seq"]
            and parent_end["line"] == len(effect["lines"]) and parent_end["unchanged"] is True
            and any(c["parent"] == effect["id"] and c["at"] > payment["at"]
                    and c["seq"] > end["seq"] and c["state"] == state for c in opened.values()),
            "partial payment or no continuation")
    return dict(parent=effect["id"], payment=payment["id"], token=token,
                nodes=[zero["ref"], discard["ref"]], status="payment_only")


def swap_contract(begin, end):
    a,b = begin["cards"]
    require(begin["kind"] == "swap" and end["kind"] == "swap_return" and begin["legal"] is True
            and begin["seq"] == end["request"] < end["seq"] and a != b
            and begin["slots"] == end["slots"] and len(set(begin["slots"])) == 2
            and set(begin["slots"]) <= {"LB","RB","LC","MC","RC"}
            and end["cards"] == [b,a] and all(begin[k] == end[k] for k in
                ("session","episode","seat","turn","phase","offset")), "illegal or stale swap")
    return "occupied" if a and b else "empty"


def order_contract(order, resolve, entry, done, drain, opened, ends):
    require(order["seq"] < resolve["seq"] < entry["seq"] < done["seq"] < drain["seq"], "queue order")
    selected = order["selected"]
    items = [x for x in order["options"] if x["ref"] == selected]
    require(len(items) == 1 and len({x["ref"] for x in order["options"]}) == len(order["options"])
            and all(item["ref"] in order["pool"] for item in order["options"])
            and items[0] == resolve["item"] == entry["item"] == done["item"]
            and resolve["chosen"] == selected and selected in resolve["pool"]
            and selected not in drain["pool"], "queue identity")
    a = opened[entry["effect"]]
    require(a["kind"] == "effect" and a["source"] == items[0]["source"]
            and a["ability"] == items[0]["ability"] and ends[a["id"]]["unchanged"] is True
            and ends[a["id"]]["line"] == len(a["lines"]), "queue effect")
    return a["id"]


def nested_contract(row, choices, opened, ends):
    choice, = [x for x in choices.values() if x["window"] == row["window"]]
    require(choice["kind"] == "target" and row["call"] == choice["id"] and row["line"] == choice["at"]
            and row["offset"] == choice["offset"] and row["selected"] in row["options"]
            and set(row["options"]) <= set(choice["options"]) and choice["selected"] == [row["selected"]],
            "nested target mismatch")
    moves = [x for x in opened.values() if x["parent"] == choice["id"] and x["kind"] == "move"
             and x["source"] == row["selected"] and x["to"] == "hand" and x["seq"] > choice["seq"]]
    require(len(moves) == 1 and ends[moves[0]["id"]]["located"] is True and
            row["selected"] in ends[choice["id"]]["state"]["hand"], "nested movement")
    return row["selected"]


def relations(trace, log, seat):
    events, windows = read_log(log)
    opened, ends, choices = ledger(trace, events, windows, seat)
    rows = [json.loads(s.split(" REL ", 1)[1]) for s in log.splitlines() if " REL " in s]
    require([s.split("REL_END ", 1)[1] for s in log.splitlines() if "REL_END " in s] ==
            [f"events={len(rows)}"], "relation seal")
    result = defaultdict(list)
    def matching(kind, **keys):
        return [x for x in rows if x["kind"] == kind and all(x[k] == v for k,v in keys.items())]
    def only(items):
        require(len(items) == 1, "missing or duplicate relation")
        return items[0]
    last = -1
    for seq,x in enumerate(rows,1):
        require(x["seq"] == seq and x["session"] == trace[0]["session"] and x["episode"] == trace[0]["episode"]
                and x["seat"] == seat and last <= x["offset"] < len(trace), "relation identity")
        last = x["offset"]
        kind = x["kind"]
        teacher = {"order":"effect_order","use_effect":"use_effect","add_hand":"add_hand","discard":"discard"}
        if kind in teacher:
            f = trace[last]
            require(f.get("kind") == teacher[kind] and f.get("reason") == "teacher_unsupported"
                    and f["seat"] == seat and f["event"] == "fallback", "relation request")
        try:
            if kind == "swap":
                result["swap"].append(swap_contract(x, only(matching("swap_return", request=seq))))
            elif kind == "order":
                selected = x["selected"]
                def same(k):
                    return only([r for r in matching(k) if r["item"]["ref"] == selected])
                done = same("resolved")
                drain = next(r for r in matching("after_queue") if r["seq"] > done["seq"])
                result["order"].append(order_contract(x, same("resolve"), same("effect_entry"), done,
                                                       drain, opened, ends))
            elif kind == "add_hand":
                result["nested"].append(nested_contract(x, choices, opened, ends))
            elif kind == "payment":
                parent, node = x["call"], x["payment"]
                require(x["nodes"] and x["nodes"][0]["type"] == "Stock", "not stock led")
                if len(x["nodes"]) == 2 and x["nodes"][1]["type"] == "SendSelf":
                    part = [only(matching("check", call=parent, line=x["line"])),
                            only(matching("use_effect", call=parent)), only(matching("payment", call=parent)),
                            only(matching("stock", call=node)), only(matching("stock_return", payment=node))]
                    result["stock_self"].append(stock_self(part, opened, ends))
                    continue
                require(not matching("stock", call=node) and not matching("stock_return", payment=node),
                        "unexpected stock operation")
                only(matching("payment", call=parent))
                checks = matching("check", call=parent, line=x["line"])
                part = [only(checks), only(matching("use_effect", call=parent)), x,
                        only(matching("discard", call=node))]
                result["compound"].append(composite(part, opened, ends))
            elif kind == "use_effect":
                calls = matching("payment", call=x["call"])
                parent = opened[x["call"]]
                require(x["source"] == parent["source"] and x["ability"] == parent["ability"]
                        and parent["lines"][x["line"]].startswith("PayCost ")
                        and len(calls) == int(x["yes"]) and any(c["ok"] and c["line"] == x["line"]
                            and c["seq"] < seq for c in matching("check",call=x["call"]))
                        and ends[parent["id"]]["line"] == len(parent["lines"]), "activation")
                result["use"].append([parent["id"],x["yes"]])
        except (ValueError, StopIteration, KeyError, IndexError, TypeError) as exc:
            result["unverified"].append([seq,kind,str(exc)])
    return dict(result)
