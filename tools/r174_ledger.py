"""Evidence checks for the isolated P2 mixed-policy probe. No inferred purity."""
from collections import Counter
import hashlib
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


def _tokens(values):
    require(isinstance(values, list) and all(_identity(v) for v in values)
            and len(values) == len(set(values)), "invalid payment object list")


def _payment_stream(root, prefix, size):
    records = read(root, "ws_train.log", prefix)
    mirror = read(root, "unity-player.log", prefix)
    # JSON numbers of different types compare equal in Python containers.
    require(records and json.dumps(records, sort_keys=True) == json.dumps(mirror, sort_keys=True),
            "transaction or relation log mismatch")
    previous = 0
    for record in records:
        offset = record.get("offset")
        require(_identity(offset) and previous <= offset < size, "invalid native event offset")
        previous = offset
        if prefix == " REL " and record["kind"] not in ("stock", "stock_return", "send", "discard"):
            continue  # Other relation types can contain structured options.
        for field in ("options", "selected", "paid", "uids", "stock"):
            if field in record:
                _tokens(record[field])
        if "state" in record:
            state = record["state"]
            require(isinstance(state, dict), "invalid payment state")
            for tokens in state.values():
                _tokens(tokens)
            _tokens([v for tokens in state.values() for v in tokens])
    return records


def _bind_payment(frame, start, end, parent, plan, checks, settled):
    effect = frame["sync"]["effect"]
    pc, lines = effect["pc"], effect["lines"]
    require(frame["t"] == "yesno" and effect["route"] == "payment"
            and effect["command"] == "PayCost" and _identity(pc) and pc < len(lines)
            and lines == parent[0]["lines"] and lines[pc].split()[:1] == ["PayCost"]
            and _identity(start["at"]) and _identity(end["at"]) and _identity(plan["line"])
            and pc == start["at"] == plan["line"], "native payment program mismatch")
    require(_identity(effect["parent"]) and effect["parent"] == start["parent"]
            and _identity(effect["uid"]) and effect["uid"] == start["uid"]
            and effect["source"] == start["template"] and frame["phase"] == start["phase"]
            and _identity(frame["turn"]) and frame["turn"] == frame["sync"]["turn"] == start["turn"],
            "native payment source mismatch")
    # TX/REL offsets name the last native event emitted, including fallbacks.
    # Other decisions may run after payment but before the effect settles.
    decision_offset = start["offset"] - 1
    require(parent[0]["offset"] < decision_offset < start["offset"] <= end["offset"]
            <= parent[1]["offset"] == settled - 1, "native payment window mismatch")
    matching = [r for r in checks if r["call"] == start["parent"] and r["line"] == pc]
    require(len(matching) == 1, "missing or ambiguous cost check")
    check = matching[0]
    _payment_context(start, check)
    require(_identity(check["line"]) and check["ok"] is True and check["seq"] < plan["seq"]
            and parent[0]["offset"] <= check["offset"] < decision_offset
            and all(check[k] == start[k] for k in ("source", "template", "uid"))
            and check["nodes"] == plan["nodes"][1:], "native cost check mismatch")
    # The supported native plans are linear PayCost [stock] Send/Discard.
    parts = lines[pc].split()[1:]
    cost = int(parts.pop(0)) if parts and parts[0].isdigit() else 0
    nodes = plan["nodes"]
    require(len(nodes) == 2 and len(parts) >= 2 and parts[1].isdigit()
            and cost == start["amount"] and nodes[1]["type"] == parts[0]
            and nodes[1]["amount"] == int(parts[1]), "native cost instruction mismatch")
    me, state = frame["me"], start["state"]
    for zone, field in (("stock", "stk"), ("deck", "dk"), ("clock", "clk"),
                        ("hand", "hnd"), ("waiting", "wr")):
        require(_identity(me[field]) and len(state[zone]) == me[field], "native payment zone mismatch")
    require(len(state["stage"]) == sum(bool(c) for c in me["stage"]), "native stage count")
    _tokens(me["hand_uids"])
    require(len(me["hand_uids"]) == len(state["hand"]), "native hand count")
    return parts


def _payment_candidates(frame, start, parts, rel):
    """Map public UID to template for the two supported native cost forms."""
    me = frame["me"]
    stage = frame["sync"]["stage"]
    # The legacy probe supplies only sync.stage.
    mirror = me.get("stage_uids", stage)
    require(isinstance(stage, list) and len(stage) == len(me["stage"]) == 5
            and mirror == stage
            and all(type(a) is type(b) for a, b in zip(stage, mirror))
            and all(bool(cid) == (uid is not None) for uid, cid in zip(stage, me["stage"])),
            "inconsistent payment stage")
    _tokens(me["hand_uids"] + [u for u in stage if u is not None])
    require(len(me["hand"]) == len(me["hand_uids"])
            and all(isinstance(cid, str) and cid for cid in me["hand"]), "invalid native hand")
    if rel["kind"] == "discard":
        require(parts == ["Discard", "1", "Any"], "unsupported discard filter")
        require(rel["options"] == start["state"]["hand"], "incomplete discard options")
        return dict(zip(me["hand_uids"], me["hand"], strict=True))

    require(parts == ["Send", "1", "WaitingRoom", "Other", "&&", "HasTrait", "芸能界"],
            "unsupported stage payment filter")
    from native_arena import _get_native_card_db
    db = _get_native_card_db()
    require(db is not None, "missing payment card database")
    public = {uid: cid for uid, cid in zip(stage, me["stage"]) if uid is not None}
    require(public.get(start["uid"]) == start["template"]
            and start["source"] in start["state"]["stage"], "invalid Other source")
    eligible = {}
    for uid, cid in public.items():
        card = db.get(cid)
        require(card is not None and card.cat == "Character", "unknown stage payment card")
        if uid != start["uid"] and parts[-1] in card.traits:
            eligible[uid] = cid
    require(start["source"] not in rel["options"] and len(rel["options"]) == len(eligible),
            "invalid Other candidates")
    return eligible


_ENCORE_PROGRAM = ["If InLocation WaitingRoom", "{", "PayCost 3", "{",
                   "If IsResolvingInstance", "{", "Revive", "}", "}", "}"]


def _object_ref(value):
    # Native Token(null) is 0. UIDs and numeric counters use different domains.
    return type(value) is int and value > 0


def _check_auto_queues(tx, relations):
    """Validate non-null token classes and the observed serial AUTO protocol."""
    roles = {}

    def register(ref, role):
        require(_object_ref(ref) and roles.setdefault(ref, role) == role,
                "invalid or conflicting native object token")

    def item_ref(item):
        require(isinstance(item, dict), "missing queue item")
        for field, role in (("ref", "queue"), ("ability", "ability"), ("source", "card")):
            register(item.get(field), role)
        return item["ref"]

    effects = {}
    for row in tx:
        for zone in row.get("state", {}).values():
            for token in zone:
                register(token, "card")
        if "source" in row:
            register(row["source"], "card")
        if row["kind"] == "effect" and row["event"] == "begin":
            register(row.get("ability"), "ability")
            # TriggerIcon effects execute outside the AUTO queue.
            if row["category"] == "Auto":
                effects[row["id"]] = row

    pending, used, entered = {}, set(), set()
    active = None
    for i, row in enumerate(relations):
        for node in row.get("nodes", []):
            register(node["ref"], "cost")
        kind = row["kind"]
        if kind not in ("order", "resolve", "effect_entry", "resolved"):
            continue
        if kind in ("order", "resolve"):
            pool = row.get("pool")
            require(isinstance(pool, list) and pool and all(_object_ref(v) for v in pool)
                    and len(pool) == len(set(pool)), "invalid AUTO pool")
            for ref in pool:
                register(ref, "queue")
            require(used.isdisjoint(pool), "reused AUTO queue object")
        if kind == "order":
            options = row["options"]
            require([item_ref(x) for x in options] == pool and _object_ref(row["selected"])
                    and row["selected"] in pool and i+1 < len(relations)
                    and relations[i+1]["kind"] == "resolve", "invalid AUTO order")
            require(not pending and active is None, "overlapping AUTO order")
            pending.update(zip(pool, options))
            continue
        item = row.get("item")
        ref = item_ref(item)
        if kind == "resolve":
            require(active is None and ref in pool and (not pending or pool == list(pending)),
                    "AUTO resolution outside pool")
            if len(pool) > 1 or (i and relations[i-1]["kind"] == "order"):
                order = relations[i-1]
                require(order["kind"] == "order" and order["pool"] == pool
                        and order["selected"] == ref == row["chosen"]
                        and _object_ref(row["chosen"]), "unbound AUTO selection")
            require(pending.pop(ref, item) == item, "AUTO option changed")
            used.add(ref)
            active = item
        elif kind == "effect_entry":
            call = row["effect"]
            require(_object_ref(call) and call in effects and call not in entered and active == item
                    and i and relations[i-1]["kind"] == "resolve"
                    and all(effects[call][k] == item[k] for k in ("source", "ability")),
                    "AUTO entry mismatch")
            entered.add(call)
        else:
            require(active == item and len(entered) == len(used), "AUTO completion mismatch")
            active = None
    require(active is None and not pending and entered == set(effects), "incomplete AUTO resolution")


def _replay_stage_tail(tx, payment, parent_end, frame):
    """Replay the observed reveal, return and draw after the stage cost."""
    state = {k: list(v) for k, v in payment["state"].items()}
    tail = tx[payment["seq"]:parent_end["seq"]-1]
    require(len(tail) == 6 and state["deck"], "unsupported post-payment sequence")
    token = state["deck"][-1]
    program = frame["sync"]["effect"]["lines"]
    last_uid = template = None
    for i, (src, dst, command) in enumerate((("deck", "scry", "Reveal"),
                                             ("scry", "deck", "Reveal"),
                                             ("deck", "hand", "MoveCard Hand"))):
        before, after = tail[2*i:2*i+2]
        for row in (before, after):
            _payment_context(payment, row)
            require(row["kind"] == "move" and row["parent"] == payment["parent"]
                    and row["offset"] == payment["offset"] and row["source"] == token
                    and _identity(row.get("uid")) and _identity(row.get("at"))
                    and row["at"] < len(program) and program[row["at"]] == command,
                    "post-payment move context")
        require(before["event"] == "begin" and after["event"] == "return"
                and all(before[k] == after[k] for k in ("id", "at", "uid", "template"))
                and before["from"] == src and before["to"] == dst and after["located"] is True
                and after["final_zone"] == dst and _identity(after.get("final_uid"))
                and (i == 0 or (before["uid"] == last_uid and before["template"] == template)),
                "post-payment move identity")
        require(before["state"] == state and state[src] and state[src][-1] == token,
                "post-payment source discontinuity")
        state[dst].append(state[src].pop())
        require(after["state"] == state, "post-payment destination discontinuity")
        last_uid, template = after["final_uid"], before["template"]
    require(parent_end["state"] == state, "post-payment parent discontinuity")
    return last_uid, template


def _witness_relations(relations, begin):
    call = begin["id"]
    indices = [i for i, r in enumerate(relations) if r.get("effect") == call
               and r["kind"] == "effect_entry"]
    require(len(indices) == 1 and 0 < indices[0] < len(relations) - 2, "missing AUTO entry")
    i = indices[0]
    resolve, entry, check, resolved = chain = relations[i-1:i+3]
    require([r["kind"] for r in chain] == ["resolve", "effect_entry", "check", "resolved"]
            and [r for r in relations if r.get("call") == call] == [check],
            "ambiguous AUTO relations")
    for r in chain:
        _payment_context(begin, r)
        require(r["offset"] == begin["offset"], "AUTO relation offset")
    for r in (resolve, entry, resolved):
        item = r.get("item")
        require(isinstance(item, dict) and item == entry["item"] and r["call"] == 0
                and all(_identity(item.get(k)) for k in ("source", "ability", "ref"))
                and item["source"] == begin["source"] and item["ability"] == begin["ability"],
                "AUTO queue identity")
    require(_identity(entry["effect"]) and check["call"] == call
            and all(check.get(k) == begin[k] for k in ("source", "template", "uid"))
            and _identity(check.get("line")) and check["line"] == 2
            and check.get("ok") is True and len(begin["state"]["stock"]) >= 3,
            "AUTO cost check mismatch")
    nodes = check.get("nodes")
    require(isinstance(nodes, list) and len(nodes) == 1 and isinstance(nodes[0], dict),
            "missing AUTO cost")
    node = nodes[0]
    require(all(_identity(node.get(k)) for k in ("ref", "and", "amount"))
            and node["ref"] > 0 and node.get("type") == "Stock" and node["amount"] == 3
            and node["and"] == 0 and node.get("or") == [], "invalid AUTO cost")


def _stage_payment_witness(tx, relations, rows, frame, settled, payment, parent_end, move):
    """Certify only the immediate, non-mutating waiting-room AUTO seen in these probes."""
    drawn_uid, drawn_card = _replay_stage_tail(tx, payment, parent_end, frame)
    token, uid, template = move["source"], move["uid"], move["template"]
    # TX sequence numbers are one-based. The next two records must form a pair.
    i = parent_end["seq"]
    require(i + 2 <= len(tx) and settled + 1 < len(rows), "missing stage payment witness")
    begin, end = tx[i:i+2]
    for r in (begin, end):
        _payment_context(move, r)
        require(r["kind"] == "effect" and r["id"] == begin["id"] and r["parent"] == 0
                and r["at"] == -1 and r["offset"] == settled and r["source"] == token
                and r["uid"] == move["final_uid"] and r["template"] == template,
                "stage payment witness mismatch")
    lines = begin.get("lines")
    require(begin["event"] == "begin" and end["event"] == "return"
            and begin.get("category") == "Auto" and _identity(begin.get("ability"))
            and lines == _ENCORE_PROGRAM and _identity(end.get("line")) and end["line"] == len(lines)
            and end.get("unchanged") is True, "unsupported stage witness program")
    serialized = json.dumps(lines, separators=(",", ":"), ensure_ascii=False).encode("utf8")
    require(begin.get("hash") == hashlib.sha256(serialized).hexdigest(), "AUTO program hash")
    # Native unchanged describes the program text. Check zone continuity separately.
    state = begin["state"]
    require(parent_end["state"] == state == end["state"] and token in state["waiting"]
            and state["stage"] == move["state"]["stage"], "AUTO zone discontinuity")
    _witness_relations(relations, begin)

    following = rows[settled + 1]
    require(following["event"] == "decision" and following["turn"] == frame["turn"]
            and following["phase"] == frame["phase"], "missing post-payment decision")
    me = following["me"]
    _tokens(me["hand_uids"])
    require(me["hand_uids"] == frame["me"]["hand_uids"] + [drawn_uid]
            and me["hand"] == frame["me"]["hand"] + [drawn_card],
            "post-payment hand mismatch")
    stage = frame["sync"]["stage"].copy()
    cards = frame["me"]["stage"].copy()
    index = stage.index(uid)
    stage[index], cards[index] = None, ""
    observed = following["sync"]["stage"]
    for vector in (observed, me.get("stage_uids", observed)):
        require(vector == stage and all(v is None or _identity(v) for v in vector),
                "post-payment stage UID conflict")
    waiting = me.get("wr_cards")
    require(me["stage"] == cards and isinstance(waiting, list)
            and len(waiting) == me["wr"] == len(state["waiting"])
            and waiting[state["waiting"].index(token)] == template
            and all(v not in observed and v not in me["hand_uids"] for v in (uid, move["final_uid"])),
            "post-payment public object conflict")


def check_payments(tx, relations, windows, rows):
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
    checks = [r for r in relations if r["kind"] == "check"]
    require(Counter(windows.keys()) == Counter(x["offset"] for x in starts.values()),
            "payment receipt mismatch")
    for call, start in starts.items():
        end = results[call]
        plan = plans[call]
        parent = effects.get(start["parent"], [])
        require(len(parent) == 2 and parent[0]["seq"] < start["seq"] < end["seq"] < parent[1]["seq"],
                "payment outside parent effect")
        frame, settled = windows[start["offset"]]
        parts = _bind_payment(frame, start, end, parent, plan, checks, settled)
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
                expected.append((state["stock"].pop(), "stock", None, None, None))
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
            eligible = _payment_candidates(frame, start, parts, rel)
            zone = "stage" if rel["kind"] == "send" else "hand"
            require(set(rel["options"]) <= set(state[zone]), "payment candidates outside source")
            for token, uid in zip(rel["selected"], rel["uids"], strict=True):
                require(token in state[zone] and uid in eligible, "ineligible payment object")
                if zone == "hand":
                    index = start["state"]["hand"].index(token)
                    require(frame["me"]["hand_uids"][index] == uid, "native discard identity")
                state[zone].remove(token)
                paid.append(token)
                expected.append((token, "other" if zone == "stage" else zone, uid, eligible[uid], decision))
                decision = None  # One choice may authorize multiple moves.
        children = [pair for pair in moves.values() if pair[0]["parent"] == call]
        require(end.get("paid") == paid and len(children) == len(expected), "payment result mismatch")
        state = {k:list(v) for k,v in start["state"].items()}
        last, offset = start["seq"], start["offset"]
        for pair, (token, src, uid, template, decision) in zip(children, expected, strict=True):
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
                    and (uid is None or (before["uid"] == uid and before["template"] == template))
                    and all(before[k] == after[k] for k in ("parent", "source", "uid", "template"))
                    and after["located"] is True and after["final_zone"] == "waiting", "payment move mismatch")
            if src == "other":
                _stage_payment_witness(tx, relations, rows, frame, settled, end, parent[1], after)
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
    tx = _payment_stream(root, " TX ", len(rows))
    require(rows and rows[0]["event"] == "reset" and rows[-1]["event"] == "terminal"
            and rows[-1]["winner"] in ("p1", "p2") and rows[0]["controlled_seat"] == 2
            and rows[0]["isolated_probe"] is True, "incomplete episode")
    session, episode = rows[0]["session"], rows[0]["episode"]
    require(session and episode == 1 and all((x["session"], x["episode"]) == (session, episode)
            for x in rows + tx), "session mismatch")
    require(summary["frames"] == len(service) > 0 and not summary.get("truncated")
            and summary.get("terminated", 1), "truncated service")
    fallback, frames, receipts, sync = Counter(), {}, {}, {}
    windows, executed = {}, {}
    legacy = 0
    for offset, row in enumerate(rows[1:-1], 1):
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
            executed[n] = offset
        elif event == "sync_return":
            require(n in receipts and n not in sync and row["index"] == receipts[n]["index"]
                    and row["parent"] == frames[n]["sync"]["effect"]["parent"], "settlement")
            effect = frames[n]["sync"]["effect"]
            if effect.get("route") == "payment" or row.get("paid") is True:
                action = receipts[n]["action"]
                require(effect.get("route") == "payment" and action["kind"] in ("accept", "decline")
                        and row.get("paid") is (action["kind"] == "accept")
                        and _identity(row["parent"]) and _identity(row["index"])
                        and rows[executed[n]-1] is frames[n], "invalid native payment response")
                if row["paid"]:
                    windows[executed[n]] = (frames[n], offset)
            sync[n] = row
        else:
            raise ValueError("unexpected lifecycle event")
    require(len(frames) == len(receipts) == len(service), "missing receipt")
    require(set(sync) == {n for n,f in frames.items() if f["sync"]["effect"]}, "missing settlement")
    relations = _payment_stream(root, " REL ", len(rows))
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
    _check_auto_queues(tx, relations)
    check_payments(tx, relations, windows, rows)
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
