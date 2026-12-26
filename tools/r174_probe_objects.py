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
            tagged(" BOUND "), tagged(" ORDER_INTERCEPT "))


def one(items, reason):
    items = list(items)
    require(len(items) == 1, reason)
    return items[0]


def verify_objects(rows, facts):
    rel, tx, windows, calls, intercepts = facts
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
        if kind == "deck_reorder":
            orders.append((start, f, idx))
        if kind == "slot_place" or kind == "counter" and not a["skip"]:
            bound[i] = (kind, a["instance"] if kind == "slot_place" else a["target"],
                        card["id"], a["slot"])
        if kind not in ("effect_order", "discard", "sacrifice"):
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
            if "option_data" in f:
                require(opts == [{k: q[k] for k in ("ref", "source", "ability")}
                                 for q in f["option_data"]], "queue options")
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
        require((kind, int(uid), cid) == (k, u, c) and
                (int(arg) == slot if k == "slot_place" else arg in ("UseBackup", "PlayEvent")), "native call")
    require(not bound, "missing native call")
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
