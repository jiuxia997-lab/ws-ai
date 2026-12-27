"""Independent native corroboration for isolated R174 decision receipts."""
import json
from r174_ledger import require


def evidence(log):
    lines = log.splitlines()
    def tagged(tag):
        return [l.split(tag, 1)[1] for l in lines if tag in l]
    return ([json.loads(x) for x in tagged(" REL ")],
            [json.loads(x) for x in tagged(" TX ")],
            [json.loads(x) for x in tagged(" WINDOW ")],
            tagged(" BOUND "), tagged(" ORDER_INTERCEPT "), tagged(" COUNTER_DONE "),
            [x for x in map(json.loads, tagged(" MIXED ")) if x["kind"] == "discard"])


def one(items, reason):
    items = list(items)
    require(len(items) == 1, reason)
    return items[0]


def check_counter_menu(frame, current):
    """Bind all native offers before interpreting the selected index."""
    offered = frame.get("option_data")
    actions, cards, me = frame["actions"], frame["cards"], frame["me"]
    require(len(actions) == len(cards) and actions[-1]["skip"] is True and cards[-1] is None
            and all(a["skip"] is False for a in actions[:-1]), "counter skip")
    if current or offered is not None:
        require(isinstance(offered, list) and len(offered) == len(actions)-1
                and len({q["source"] for q in offered}) == len(offered), "counter metadata")
    require(len({a["target"] for a in actions[:-1]}) == len(actions)-1, "duplicate counter")
    result = []
    for i, (a, card) in enumerate(zip(actions[:-1], cards[:-1], strict=True)):
        uid = a["target"]
        require(type(uid) is int and me["hand_uids"].count(uid) == 1
                and me["hand"][me["hand_uids"].index(uid)] == card["id"], "counter card")
        expected = {"H": "UseBackup", "E": "PlayEvent"}.get(card["cat"])
        require(expected, "invalid counter category")
        source = None
        if offered is not None:
            q = offered[i]
            source = q["source"]
            require(type(source) is int and source > 0 and
                    (q["uid"], q["template"], q["action"]) == (uid, card["id"], expected),
                    "counter legal action")
        result.append((expected, source))
    return result


def check_counter_result(i, cid, expected, actual, offset, tx, completed):
    kind, token = expected
    require(actual == kind, "wrong counter invocation")
    category = {"UseBackup": "Act_Backup", "PlayEvent": "Event"}[kind]
    begin = one((x for x in tx if x["event"] == "begin" and x["kind"] == "effect"
                 and x["offset"] == offset and x["template"] == cid and x["category"] == category),
                "counter effect")
    source = begin["source"]
    require(source not in begin["state"]["hand"] and source in begin["state"]["scry"],
            "counter not in resolution")
    end = one((x for x in tx if x["event"] == "return" and x["id"] == begin["id"]), "counter return")
    require(end["seq"] > begin["seq"] and end["unchanged"] is True and end["kind"] == "effect"
            and end["source"] == source and end["template"] == cid and source not in end["state"]["hand"],
            "counter settlement")
    require(kind == "UseBackup", "PlayEvent settlement remains uncertified")
    children = [x for x in tx if x.get("parent") == begin["id"]]
    require(len(children) == 2, "backup move count")
    move, returned = children
    require(move["kind"] == returned["kind"] == "move" and move["id"] == returned["id"]
            and move["event"] == "begin" and returned["event"] == "return"
            and move["at"] == returned["at"] == len(begin["lines"])
            and [x["seq"] for x in (move, returned, end)] == list(range(begin["seq"]+1, begin["seq"]+4))
            and all((x["source"], x["template"], x["uid"], x["offset"]) ==
                    (source, cid, begin["uid"], offset) for x in (move, returned, end)), "backup child")
    require(move["from"] == "scry" and move["to"] == returned["final_zone"] == "waiting"
            and returned["located"] is True and type(returned["final_uid"]) is int
            and returned["final_uid"] > 0, "backup move destination")
    from r174_transition_audit import move as verify_move
    verify_move(begin["state"], children, begin["id"], len(begin["lines"]), "scry", "waiting", source, cid, begin["uid"])
    before = begin["state"]
    require(before == move["state"] and before["scry"].count(source) == 1
            and sum(items.count(source) for items in before.values()) == 1, "backup origin")
    after = dict(before, scry=[t for t in before["scry"] if t != source],
                 waiting=before["waiting"]+[source])
    require(returned["state"] == end["state"] == after, "backup arrival")
    follow = one((x for x in tx if x["seq"] == end["seq"]+1), "missing backup AUTO")
    require(follow["event"] == "begin" and follow["kind"] == "effect" and follow["category"] == "Auto"
            and (follow["source"], follow["template"], follow["uid"], follow["state"]) ==
            (source, cid, returned["final_uid"], after), "backup continuity")
    if token is not None:
        require(token == source and completed.pop(i, None) == (str(source), cid, kind), "counter object")


def verify_queue(frame, order, rel, tx, current):
    data = frame.get("option_data")
    require(isinstance(data, list) and len(data) == len(frame["cards"]) == len(order["options"]),
            "queue details")
    require(frame["sync"]["stage"] == frame["me"]["stage_uids"], "queue stage mirror")
    for q, card, item in zip(data, frame["cards"], order["options"], strict=True):
        require(all(type(q[k]) is int and q[k] > 0 for k in ("ref", "source", "ability", "uid"))
                and {k: q[k] for k in ("ref", "source", "ability")} == item, "queue identity")
        me = frame["me"]
        zone, cid = one(((zone, me[field][j]) for zone, field in (("stage", "stage"), ("wr", "wr_cards"))
                         for j, uid in enumerate(me[zone+"_uids"]) if uid == q["uid"]), "live queue UID")
        require(cid == card["id"] and (not current or (q.get("zone"), q.get("template")) == (zone, cid)),
                "queue location")
        # Validate even the options that the model left for later resolution.
        entry = one((r for r in rel if r["seq"] > order["seq"] and r["kind"] == "effect_entry"
                     and r["item"]["ref"] == q["ref"]), "queue effect entry")
        prior = rel[entry["seq"]-2]
        require(prior["kind"] == "resolve" and prior["item"] == entry["item"] == item,
                "queue resolution")
        begin = one((x for x in tx if x["id"] == entry["effect"] and x["event"] == "begin"), "queued TX")
        require(begin["kind"] == "effect" and begin["category"] == "Auto"
                and begin["offset"] == entry["offset"] >= order["offset"]
                and (begin["source"], begin["ability"], begin["uid"], begin["template"], begin["lines"])
                == (q["source"], q["ability"], q["uid"], cid, q["lines"])
                and q["source"] in begin["state"]["waiting" if zone == "wr" else "stage"],
                "queued program or owner")
        # TX lists omit vacant slots. A changed layout needs additional move evidence.
        uids = [uid for uid in me[zone+"_uids"] if uid is not None]
        tokens = begin["state"]["waiting" if zone == "wr" else "stage"]
        if zone == "stage" and "stage_slots" in begin["state"]:
            tokens = [t for t in begin["state"]["stage_slots"] if t]
        require(len(tokens) == len(uids) and tokens.count(q["source"]) == 1
                and tokens[uids.index(q["uid"])] == q["source"], "queue source position")
        end = one((x for x in tx if x["id"] == entry["effect"] and x["event"] == "return"), "queued return")
        require(end["unchanged"] is True and end["seq"] > begin["seq"] and end["source"] == q["source"],
                "queued effect changed")
        token, uid = q["source"], q["uid"]
        live_zone = "waiting" if zone == "wr" else "stage"
        for move in tx:
            if not (begin["seq"] < move["seq"] < end["seq"] and move["source"] == token
                    and move["kind"] == "move" and move["event"] == "begin"):
                continue
            arrived = one((x for x in tx if x["id"] == move["id"] and x["event"] == "return"),
                          "queued source move")
            require(move["uid"] == uid and move["template"] == cid and move["from"] == live_zone
                    and move["seq"] < arrived["seq"] < end["seq"] and arrived["located"] is True
                    and move["to"] == arrived["final_zone"] and type(arrived["final_uid"]) is int
                    and arrived["final_uid"] > 0, "queued source lifecycle")
            live_zone, uid = arrived["final_zone"], arrived["final_uid"]
        # Slots index the stage; they are not another physical zone.
        if "stage_slots" in end["state"]:
            from r174_transition_audit import unique
            unique(end["state"])
        require(live_zone in (*end["state"], "memory")
                and all(values.count(token) == int(k == live_zone)
                        for k, values in end["state"].items() if k != "stage_slots"), "queued return location")


def verify_objects(rows, facts, *, current=False):
    from r174_program_audit import verify_programs
    rel, tx, windows, calls, intercepts, done, discards = facts
    verify_programs(tx)
    for begin in tx:
        if begin.get("category") != "Auto":
            continue
        entry = one((r for r in rel if r["kind"] == "effect_entry" and r["effect"] == begin["id"]),
                    "AUTO dispatch")
        require(entry["item"]["source"] == begin["source"] and entry["item"]["ability"] == begin["ability"]
                and entry["offset"] == begin["offset"], "AUTO ability binding")
    completed = {}
    for line in done:
        i, source, cid, action = line.split()
        require(int(i) not in completed, "duplicate counter completion")
        completed[int(i)] = (source, cid, action)
    counters = {}
    session = rows[0]["session"]
    for seq in (rel, tx, windows):
        for n, event in enumerate(seq, 1):
            require((event["session"], event["episode"], event["seat"]) == (session, 1, 2),
                    "native object scope")
            if seq is not windows:
                require(event["seq"] == n, "native object gap")
    starts = {x["decision"]: (n, x) for n, x in enumerate(rows) if x["event"] == "decision"}
    choices = [(n, x) for n, x in enumerate(rows) if x["event"] == "execution"]
    seen = set()
    bound = {}
    orders = []
    for offset, receipt in choices:
        i, idx = receipt["decision"], receipt["index"]
        start, f = starts[i]
        kind, a = f["t"], f["actions"][idx]
        card = f["cards"][idx]
        if kind == "counter":
            options = check_counter_menu(f, current)
            if not a["skip"]:
                counters[i] = options[idx], offset
        if kind == "deck_reorder":
            orders.append((start, f, idx))
        if kind == "slot_place" or kind == "counter" and not a["skip"]:
            bound[i] = (kind, a["instance"] if kind == "slot_place" else a["target"],
                        card["id"], a["slot"])
        if kind not in ("effect_order", "discard", "sacrifice"):
            continue
        if kind == "discard" and f["phase"] == "End":
            group = [x for x in discards if x["offset"] == offset]
            require([x["stage"] for x in group] == ["choice", "move", "return"]
                    and all((x["session"], x["episode"], x["seat"], x["request"]) ==
                            (session, 1, 2, group[0]["request"]) for x in group), "end discard scope")
            pick, move, end = group
            hand = list(f["me"]["hand_uids"])
            uid = a["target"]
            require(pick["caller"] == "EndPhase" and pick["amount"] == len(hand)-pick["limit"] == 1
                    and pick["hand"] == pick["options"] == hand == [opt["target"] for opt in f["actions"]]
                    and pick["selected"] == [uid] and f["me"]["hand"][idx] == card["id"]
                    and move["origin_uid"] == hand.pop(idx) == uid and move["from_hand"] is True
                    and move["waiting"] is True and move["located"] is True
                    and move["after"] == f["me"]["wr_uids"]+[move["uid"]]
                    and move["hand"] == end["hand"] == hand and end["pending"] == 0
                    and pick["deck"] == end["deck"] == f["me"]["dk"], "end discard execution")
            continue
        tag = {"effect_order": "order", "discard": "discard", "sacrifice": "send"}[kind]
        r = one((x for x in rel if x["kind"] == tag and x["offset"] == offset), "missing REL "+tag)
        seen.add(r["seq"])
        if tag == "order":
            opts = r["options"]
            require([a["target"] for a in f["actions"]] == list(range(1, len(opts)+1)), "queue tokens")
            require(len(opts) == len(f["actions"]) and len({q["ref"] for q in opts}) == len(opts)
                    and set(r["pool"]) == {q["ref"] for q in opts}
                    and opts[idx]["ref"] == r["selected"], "selected order")
            verify_queue(f, r, rel, tx, current)
            resolved = rel[r["seq"]]
            require(resolved["kind"] == "resolve" and resolved["chosen"] == r["selected"]
                    and resolved["item"] == opts[idx], "resolved order")
            continue
        require(r["uids"] == [a["target"]] and len(r["options"]) == len(f["actions"])
                and r["selected"] == [r["options"][idx]], "selected "+tag)
        pick = one((x for x in tx if x["event"] == "choice" and x["window"] == r["node"]
                    and x["kind"] == tag), "payment choice")
        require(pick["id"] == r["call"] and pick["offset"] == offset and pick["amount"] == 1
                and pick["selected"] == r["selected"] and pick["options"] == r["options"], "TX payment")
        move = one((x for x in tx if x["event"] == "begin" and x["kind"] == "move"
                    and x["parent"] == pick["id"] and x["source"] == r["selected"][0]), "payment move")
        end = one((x for x in tx if x["event"] == "return" and x["id"] == move["id"]), "move return")
        require(pick["seq"] < move["seq"] < end["seq"] and move["to"] == "waiting"
                and move["from"] == ("hand" if tag == "discard" else "other")
                and end["located"] is True and end["final_zone"] == "waiting"
                and move["source"] in end["state"]["waiting"]
                and all((x["template"], x["uid"], x["source"]) ==
                        (card["id"], a["target"], r["selected"][0]) for x in (move, end)), "actual payment")
    require(seen == {x["seq"] for x in rel if x["kind"] in ("order", "discard", "send")},
            "unmatched native choice")
    for call in calls:
        kind, num, uid, cid, arg = call.split()
        require(int(num) in bound, "unexpected call")
        k, u, c, slot = bound.pop(int(num))
        require((kind, int(uid), cid) == (k, u, c), "native call")
        if k == "slot_place":
            require(int(arg) == slot, "wrong slot")
        else:
            expected, offset = counters.pop(int(num))
            check_counter_result(int(num), cid, expected, arg, offset, tx, completed)
    require(not bound and not counters and not completed, "missing or extra native call")
    targets = [(offset, starts[r["decision"]][1], r) for offset, r in choices
               if starts[r["decision"]][1]["t"] == "target"]
    for x in windows:
        if x["kind"] != "target" or x["phase"] != "enter":
            continue
        end = one((y for y in windows if y["window"] == x["window"] and y["phase"] == "return"),
                  "target return")
        pool = list(x["options"])
        selected = []
        require(pool and x["amount"] > 0, "empty target callback")
        for _ in range(min(x["amount"], len(pool))):
            require(targets, "missing target decision")
            offset, frame, receipt = targets.pop(0)
            require([a["target"] for a in frame["actions"] if not a["skip"]] == pool,
                    "native target pool")
            if receipt["action"]["skip"]:
                require(x["optional"], "mandatory target")
                break
            selected.append(pool.pop(receipt["index"]))
        require(end["valid"] is True and offset == end["offset"] == x["offset"]
                and end["selected"] == selected and end["indices"] == [x["options"].index(t) for t in selected],
                "native target selection")
    require(not targets, "missing target window")
    for i, (start, frame) in starts.items():
        effect = frame["sync"]["effect"]
        if effect:
            origin = one((x for x in tx if x["event"] == "begin" and x["id"] == effect["parent"]
                          and x["kind"] == "effect"), "effect origin")
            require((origin["template"], origin["uid"], origin["lines"]) ==
                    (effect["source"], effect["uid"], effect["lines"]) and origin["offset"] < start,
                    "effect frame program")
            if "revealed" in effect:
                moves = [x for x in tx if x.get("parent") == origin["id"] and x["at"] == 4
                         and x["kind"] == "move"]
                require(len(moves) == 4 and [x["event"] for x in moves] == ["begin", "return"]*2
                        and all(x["source"] == effect["reveal_token"] and x["template"] == effect["revealed"]
                                and x["offset"] < start for x in moves), "reveal evidence")
                a, b, u, v = moves
                require(a["from"] == v["final_zone"] == u["to"] == "deck"
                        and a["to"] == b["final_zone"] == u["from"] == "scry"
                        and a["state"]["deck"] == v["state"]["deck"]
                        and a["state"]["deck"][-1] == a["source"]
                        and b["state"] == u["state"] and a["source"] in b["state"]["scry"]
                        and b["final_uid"] == u["uid"] and b["located"] and v["located"], "reveal return")
            if "defender" in effect:
                defenders = [x for x in tx if x.get("parent") == origin["id"] and x["kind"] == "move"
                             and x["at"] == 6 and x["event"] == "begin"]
                pick = one((r for _, r in choices if r["decision"] == i), "battle payment")
                require([x["uid"] for x in defenders] == ([effect["defender"]] if pick["index"] else [])
                        and all(x["from"] == "other" and x["to"] == "hand" for x in defenders),
                        "defender move")
        if frame["t"] != "choose":
            continue
        e = frame["sync"]["effect"]
        pick = one((x for x in tx if x["event"] == "choice" and x["kind"] == "target"
                    and x["id"] == e["parent"] and x["at"] == e["pc"] and x["offset"] == start),
                   "effect choice")
        r = one((x for _, x in choices if x["decision"] == i), "target execution")
        require(len(pick["options"]) == len(e["pool"]) and pick["uid"] == e["uid"]
                and pick["selected"] == ([] if r["action"]["skip"] else [pick["options"][r["index"]]]),
                "target object")
    from r174_transition_audit import audit
    audit(rows, tx, rel)
    verify_reorders(windows, intercepts, session, orders)
    # A paid program also requires a reorder if all window events were omitted together.
    paid = []
    for x in tx:
        if "Reorder" not in x.get("lines", []):
            continue
        require(x["template"] == "OSK/S133-003" and x["lines"][3:5] == ["TargetTop Deck 2", "Reorder"],
                "unknown native reorder program")
        frame = one((f for _, f in starts.values() if f["t"] == "yesno"
                     and f["sync"]["effect"]["parent"] == x["id"]), "reorder payment")
        answer = one((r for r in rows if r["event"] == "sync_return" and r["decision"] == frame["decision"]),
                     "payment result")
        if answer["paid"]:
            paid.append(x)
    require(len(paid) == len(orders), "paid reorder coverage")
    for x, (start, f, idx) in zip(paid, orders, strict=True):
        end = one((y for y in tx if y["id"] == x["id"] and y["event"] == "return"), "reorder TX")
        deck = list(x["state"]["deck"])
        require(x["offset"] < start < end["offset"] and len(deck) == f["me"]["dk"]
                and len(f["actions"]) == min(2, len(deck)), "reorder TX position")
        if idx:
            deck[-2:] = deck[-2:][::-1]
        require(deck == end["state"]["deck"], "reorder TX permutation")
    return len(orders)


def verify_reorders(windows, intercepts, session, orders):
    events = [x for x in windows if x["kind"] == "reorder"]
    require(intercepts == [session]*len(orders), "unaccounted reorder")
    for start, f, idx in orders:
        require(events, "missing reorder")
        enter = events.pop(0)
        uids = [a["target"] for a in f["actions"]]
        ids = [c["id"] for c in f["cards"]]
        n = len(uids)
        require(1 <= n <= 2 and len(set(uids)) == n and enter["phase"] == "enter"
                and enter["size"] == f["me"]["dk"] and enter["count"] == n
                and enter["offset"] == enter["cursor"] == start-1
                and enter["uids"] == uids and enter["ids"] == ids, "reorder menu")
        if idx == 1:
            require(events, "missing swap")
            swap = events.pop(0)
            require(swap["phase"] == "swap" and swap["window"] == enter["window"]
                    and swap["offset"] == start-1 and swap["cursor"] == start
                    and (swap["a"], swap["b"]) == (enter["size"]-1, enter["size"]-2), "swap mismatch")
            uids.reverse()
            ids.reverse()
        require(events, "missing reorder result")
        end = events.pop(0)
        require(end["phase"] == "return" and end["decision"] == f["decision"]
                and end["index"] == idx and end["window"] == enter["window"]
                and end["cursor"] == start and end["offset"] == enter["offset"]
                and end["uids"] == uids and end["ids"] == ids, "actual reorder")
    require(not events, "unmatched native reorder")
