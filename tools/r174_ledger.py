"""Evidence checks for the isolated P2 mixed-policy probe. No inferred purity."""
from collections import Counter
import json


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(root, name, prefix=None):
    lines = (root / name).read_text("utf-8-sig").splitlines()
    if prefix:
        lines = [x.split(prefix, 1)[1] for x in lines if prefix + "{" in x]
    return [json.loads(x) for x in lines]


def _identity(value):
    return type(value) is int and value >= 0


def _payment_context(start, record):
    require(all(record.get(k) == start[k] for k in ("session", "episode", "seat", "turn", "phase"))
            and all(_identity(record.get(k)) for k in ("episode", "seat", "turn", "seq", "offset"))
            and all(_identity(record[k]) for k in ("id", "parent", "call", "payment", "source",
                                                   "uid", "node", "window") if k in record)
            and isinstance(record.get("phase"), str) and record["phase"], "payment context mismatch")


def check_payments(tx, relations, sync):
    """Replay supported costs from independently logged object moves."""
    moves, starts, results, selected, stock = {}, {}, {}, {}, {}
    decisions, effects = {}, {}
    plans, returns = {}, {}
    for rel in relations:
        if rel["kind"] in ("payment", "stock_return"):
            index = plans if rel["kind"] == "payment" else returns
            require(rel["payment"] not in index, "duplicate payment evidence")
            index[rel["payment"]] = rel
        if rel["kind"] in ("send", "discard"):
            selected.setdefault(rel["call"], []).append(rel)
        if rel["kind"] == "stock":
            require(rel["call"] not in stock, "duplicate stock payment")
            stock[rel["call"]] = rel
    for item in tx:
        event, call = item["event"], item["id"]
        if item["kind"] == "effect":
            effects.setdefault(call, []).append(item)
        if event == "choice" and item["kind"] in ("send", "discard"):
            key = (call, item["window"])
            require(key not in decisions, "duplicate payment decision")
            decisions[key] = item
        if item["kind"] == "pay":
            (starts if event == "begin" else results)[call] = item
        if item["kind"] == "move":
            moves.setdefault(call, []).append(item)
    require(set(starts) == set(results) and set(stock) <= set(starts), "payment lifecycle")
    accepted = [r["parent"] for r in sync.values() if r.get("paid") is True]
    require(Counter(accepted) == Counter(x["parent"] for x in starts.values()), "payment receipt mismatch")
    for call, start in starts.items():
        end = results[call]
        plan = plans[call]
        parent = effects.get(start["parent"], [])
        require(len(parent) == 2 and parent[0]["seq"] < start["seq"] < end["seq"] < parent[1]["seq"],
                "payment outside parent effect")
        for record in parent:
            _payment_context(start, record)
            require(all(record[k] == start[k] for k in ("source", "template", "uid")),
                    "payment source mismatch")
        for record in (start, end, plan):
            _payment_context(start, record)
            require(_identity(record.get("uid")) and _identity(record.get("source")),
                    "invalid payment identity")
        require(plan["offset"] == start["offset"], "payment plan offset")
        require(end.get("done") is True and all(start[k] == end[k] for k in
                ("parent", "source", "template", "uid", "at", "turn")), "unfinished payment")
        state = {k:list(v) for k,v in start["state"].items()}
        expected, paid = [], []
        require(start["cost"] == "Stock" and type(start["amount"]) is int
                and 0 <= start["amount"] <= len(state["stock"]), "unsupported stock cost")
        nodes = plan["nodes"]
        refs = [node["ref"] for node in nodes]
        require(nodes and plan["source"] == start["source"] and plan["line"] == start["at"]
                and len(set(refs)) == len(nodes)
                and all(type(ref) is int and ref > 0 for ref in refs), "payment plan identity")
        for node, successor in zip(nodes, refs[1:] + [0], strict=True):
            require(type(node["and"]) is int and node["and"] == successor and node["or"] == []
                    and type(node["amount"]) is int, "unsupported payment chain")
        require(nodes[0]["type"] == "Stock" and nodes[0]["amount"] == start["amount"]
                and refs[1:] == [r["node"] for r in selected.get(call, [])], "payment plan mismatch")
        if start["amount"]:
            entry = stock.pop(call, None)
            receipt = returns.pop(call, None)
            require(entry and receipt and type(entry["amount"]) is int
                    and entry["amount"] == start["amount"] and entry["stock"] == state["stock"]
                    and type(entry["node"]) is type(receipt["node"]) is int
                    and entry["node"] == refs[0] == receipt["node"]
                    and plan["seq"] < entry["seq"] < receipt["seq"]
                    and entry["turn"] == receipt["turn"] == start["turn"]
                    and receipt["stock"] == state["stock"][:-start["amount"]],
                    "stock proof mismatch")
            for record in (entry, receipt):
                _payment_context(start, record)
                require(record["offset"] == start["offset"], "stock offset mismatch")
            for _ in range(start["amount"]):
                expected.append((state["stock"].pop(), "stock", None, None))
        last_relation = receipt["seq"] if start["amount"] else plan["seq"]
        for rel in selected.get(call, []):
            require(rel["seq"] > last_relation and rel["turn"] == start["turn"], "payment relation order")
            last_relation = rel["seq"]
            decision = decisions.pop((call, rel["node"]), None)
            require(decision is not None, "missing payment decision")
            for record in (decision, rel):
                _payment_context(start, record)
            require(all(decision[k] == start[k] for k in ("source", "template", "uid"))
                    and all(_identity(v) for v in rel["uids"]), "payment choice identity")
            zone = "stage" if rel["kind"] == "send" else "hand"
            require(set(rel["options"]) <= set(state[zone]), "payment candidates outside source")
            for token, uid in zip(rel["selected"], rel["uids"], strict=True):
                require(token in state[zone], "payment token not present")
                state[zone].remove(token)
                paid.append(token)
                expected.append((token, "other" if zone == "stage" else zone, uid, decision))
                decision = None  # One choice may authorize multiple moves.
        children = [pair for pair in moves.values() if pair[0]["parent"] == call]
        require(end.get("paid") == paid and len(children) == len(expected), "payment result mismatch")
        state = {k:list(v) for k,v in start["state"].items()}
        last, offset = start["seq"], start["offset"]
        for pair, (token, src, uid, decision) in zip(children, expected, strict=True):
            if decision is not None:
                require(decision["seq"] == last + 1 and decision["offset"] >= offset,
                        "out-of-order payment choice")
                last, offset = decision["seq"], decision["offset"]
            require(len(pair) == 2, "missing payment move")
            before, after = pair
            for record in pair:
                _payment_context(start, record)
                require(_identity(record.get("uid")) and record["offset"] == offset,
                        "payment move identity or offset")
            require(_identity(after.get("final_uid")), "invalid payment final UID")
            require(before["seq"] == last + 1 and after["seq"] == last + 2 and after["seq"] < end["seq"]
                    and before["event"] == "begin" and after["event"] == "return"
                    and before["source"] == token and before["from"] == src and before["to"] == "waiting"
                    and (uid is None or before["uid"] == uid)
                    and all(before[k] == after[k] for k in ("parent", "source", "uid", "template"))
                    and after["located"] is True and after["final_zone"] == "waiting", "payment move mismatch")
            require(before["state"] == state, "payment move initial state")
            state["stage" if src == "other" else src].remove(token)
            state["waiting"].append(token)
            require(after["state"] == state, "payment move resulting state")
            last = after["seq"]
        require(end["seq"] == last + 1 and end["offset"] == offset, "payment timeline mismatch")
        require(state == end["state"], "payment state mismatch")
    require(not stock and not returns and not decisions, "unaccounted payment evidence")


def reconcile(root, rows):
    service = read(root, "decisions.jsonl")
    summary = json.loads((root / "summary.json").read_text("utf-8-sig"))
    tx = read(root, "ws_train.log", " TX ")
    require(tx and tx == read(root, "unity-player.log", " TX "), "transaction log mismatch")
    require(rows and rows[0]["event"] == "reset" and rows[-1]["event"] == "terminal"
            and rows[-1]["winner"] in ("p1", "p2") and rows[0]["controlled_seat"] == 2
            and rows[0]["isolated_probe"] is True, "incomplete episode")
    session, episode = rows[0]["session"], rows[0]["episode"]
    require(session and episode == 1 and all((x["session"], x["episode"]) == (session, episode)
            for x in rows + tx), "session mismatch")
    require(summary["frames"] == len(service) > 0 and not summary.get("truncated")
            and summary.get("terminated", 1), "truncated service")
    fallback, frames, receipts, sync = Counter(), {}, {}, {}
    legacy = 0
    for row in rows[1:-1]:
        event, n = row["event"], row["decision"]
        require(type(n) is int and row.get("p" if event == "decision" else "seat") == 2, "seat")
        if event == "fallback":
            require(row["reason"] == "teacher_unsupported", "unknown fallback")
            fallback[row["kind"]] += 1
        elif event == "decision":
            require(n == len(frames)+1 and n <= len(service),
                    "decision order")
            frames[n] = row
            entry = service[n-1]
            require(entry["decision"] == n and entry["t"] == row["t"], "service decision")
            if "session" in entry:
                require((entry["session"], entry["episode"], entry["seat"]) == (session, episode, 2),
                        "service identity")
            else:
                legacy += 1
        elif event == "execution":
            require(n in frames and n == len(receipts)+1, "receipt order")
            actions = frames[n]["actions"]
            i = row["index"]
            require(type(i) is int and 0 <= i < len(actions) and actions[i] == row["action"]
                    and service[n-1]["idx"] == i, "service execution mismatch")
            require(row["source"] == ("forced" if len(actions) == 1 else "model"), "false source")
            receipts[n] = row
        elif event == "sync_return":
            require(n in receipts and n not in sync and row["index"] == receipts[n]["index"]
                    and row["parent"] == frames[n]["sync"]["effect"]["parent"], "settlement")
            sync[n] = row
        else:
            raise ValueError("unexpected lifecycle event")
    require(len(frames) == len(receipts) == len(service), "missing receipt")
    require(set(sync) == {n for n,f in frames.items() if f["sync"]["effect"]}, "missing settlement")
    relations = read(root, "ws_train.log", " REL ")
    require(relations and relations == read(root, "unity-player.log", " REL "), "relation log mismatch")
    plans, choices, paid, bound = {}, {}, set(), set()
    for seq, rel in enumerate(relations, 1):
        require((rel["session"], rel["episode"], rel["seat"], rel["seq"]) == (session, episode, 2, seq),
                "relation continuity")
        if rel["kind"] == "payment":
            require(rel["payment"] not in plans, "duplicate payment plan")
            plans[rel["payment"]] = rel
        elif rel["kind"] in ("send", "discard"):
            key = (rel["call"], rel["node"])
            require(key not in choices, "duplicate payment choice")
            choices[key] = rel
    active, begun, targets, teacher, payments = {}, set(), set(), Counter(), []
    for seq, row in enumerate(tx, 1):
        require(row["seq"] == seq and row["seat"] == 2, "transaction continuity")
        event, call, kind = row["event"], row["id"], row["kind"]
        if event == "begin":
            require(call not in begun, "duplicate transaction")
            if kind == "pay":
                plan = plans.get(call)
                require(plan and row["parent"] == plan["call"] and row["parent"] in active
                        and all(row[k] == plan[k] for k in ("turn", "uid", "template")), "payment parent")
                paid.add(call)
            begun.add(call)
            active[call] = kind
        elif event == "return":
            require(active.pop(call, None) == kind, "unmatched transaction")
        elif event == "choice":
            n = row["window"]
            require(not call or call in active, "orphan choice")
            if kind in ("send", "discard"):
                key = call, n
                rel = choices.pop(key, None)
                require(call in paid and active[call] == "pay" and rel
                        and all(rel[k] == row[k] for k in ("kind", "offset", "turn", "options", "selected")),
                        "payment relation mismatch")
                nodes = [v for v in plans[call]["nodes"] if v["ref"] == n]
                amount, selected, options = row["amount"], row["selected"], row["options"]
                require(len(nodes) == 1 and nodes[0]["type"].lower() == kind
                        and type(amount) is int and amount > 0 and amount == nodes[0]["amount"]
                        and row["optional"] is False and len(selected) == amount == len(rel["uids"])
                        and len(set(selected)) == amount and len(set(options)) == len(options)
                        and set(selected) <= set(options), "illegal payment choice")
                offset = row["offset"]
                label = "sacrifice" if kind == "send" else kind
                if not legacy or kind != "send":
                    require(0 < offset < len(rows) and offset not in bound and rows[offset]["event"] == "fallback"
                            and rows[offset]["kind"] == label, "unbound teacher payment")
                    bound.add(offset)
            if kind == "target" and n in sync and sync[n]["parent"] == call:
                require(n not in targets and frames[n]["t"] == "choose", "wrong choice")
                targets.add(n)
                a, options = receipts[n], row["options"]
                require(len(options) == len(frames[n]["actions"]) - frames[n]["opt"]
                        and row["selected"] == ([] if a["action"]["skip"] else [options[a["index"]]]),
                        "transaction selection mismatch")
            else:
                require(kind in ("discard", "send", "target"), "uncovered choice")
                teacher["sacrifice" if kind == "send" else kind] += 1
                if kind == "send":
                    require(active.get(call) == "pay", "missing payment")
                    payments.append(dict(window=n, turn=row["turn"], call=call, options=len(row["options"]),
                                         relation=rel["seq"], source_offset=offset if offset in bound else None))
        else:
            raise ValueError("unknown transaction")
    check_payments(tx, relations, sync)
    require(set(plans) == paid and not choices, "missing payment evidence")
    if not legacy:
        require(bound == {i for i,x in enumerate(rows) if x["event"] == "fallback"
                          and x["kind"] in ("sacrifice", "discard")}, "unexplained teacher payment")
    require(not active and all(x["parent"] in begun for x in sync.values()), "transaction closure")
    require(targets == {n for n in sync if frames[n]["t"] == "choose"}, "missing choice")
    mirrored = read(root, "ws_train.log", " POLICY_SOURCE ")
    if not legacy and any("trigger_cards" in f["me"] for f in frames.values()):
        require(mirrored, "missing source ledger")
    if mirrored:
        require(mirrored == read(root, "unity-player.log", " POLICY_SOURCE ")
                and mirrored == [x for x in rows if x["event"] in ("execution", "fallback")],
                "source ledger mismatch")
    missing = teacher - fallback
    lower = sum(fallback.values()) + sum(missing.values())
    # This plugin emits transactions for only a subset of all choice windows.
    # A clean subset cannot establish episode-wide zero teacher participation.
    return dict(source_receipts=len(mirrored), teacher_lower_bound=lower, unregistered=missing, payments=payments,
                transactions=len(tx), legacy_service_rows=legacy, zero_teacher=False if lower else None,
                verdict="teacher_observed" if lower else "unverified_window_coverage")
