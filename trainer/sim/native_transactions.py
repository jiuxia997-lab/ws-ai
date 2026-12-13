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
