"""Bounded offline replay. Never pass a TX snapshot into inference."""
from r174_ledger import require
from r174_program_audit import catalog


def unique(state):
    tokens = [v for z, zone in state.items() if z != "stage_slots" for v in zone]
    require(all(type(v) is int and v > 0 for v in tokens)
            and len(set(tokens)) == len(tokens), "T03 duplicate object")
    if "stage_slots" in state:
        slots = state["stage_slots"]
        require(len(slots) == 5 and sorted(filter(bool, slots)) == sorted(state["stage"]), "stage slots")


def move(state, pair, parent, pc, src, dst, token, template, uid):
    a, b = pair
    key = ("session", "episode", "seat", "turn", "phase", "id", "parent", "at", "source", "template", "uid")
    require(a["event"] == "begin" and b["event"] == "return" and a["kind"] == b["kind"] == "move"
            and all(a[k] == b[k] for k in key) and b["seq"] == a["seq"]+1
            and b["offset"] >= a["offset"], "T01 move pair")
    require(a["parent"] == parent and a["at"] == pc, "T08 move parent/pc")
    require(a["state"] == state and a["from"] == ("other" if src == "stage" else src)
            and a["to"] == dst and token in state[src], "T02 move source")
    unique(state)
    require((a["source"], a["template"], a["uid"]) == (token, template, uid)
            and type(uid) is int and uid >= 0 and type(b["final_uid"]) is int and b["final_uid"] > 0,
            "T07 move identity")
    if src in ("deck", "stock"):
        require(state[src][-1] == token, "T04 top")
    expected = {**state, src:[v for v in state[src] if v != token]}
    if src == "stage" and "stage_slots" in state:
        expected["stage_slots"] = [0 if v == token else v for v in state["stage_slots"]]
    if dst in state:
        expected[dst] = [*state[dst], token]
    else:
        require(dst == "memory", "unsupported destination")
    unique(b["state"])
    require(b["located"] is True and b["final_zone"] == dst and b["state"] == expected,
            "T04/T05/T06 destination or unrelated zone")
    return expected, b["final_uid"]


def only(items):
    result, = items
    return result


def payment(f, e, root, body, rel, answer, after):
    s, me, parent = root["state"], f["me"], root["id"]
    require(e["lines"][e["pc"]] == "PayCost 1 SendSelf Memory"
            and e["lines"][5:7] == ["TargetLocation InBattle", "MoveCard Hand"], "unsupported payment")
    ids = me["stage_uids"]
    src, dst = ids.index(e["uid"]), ids.index(e["defender"])
    require(src != dst and dst < 3 and me["stage"][src] == e["source"]
            and root["source"] in s["stage"], "T02 battle")
    check = only(x for x in rel if x["kind"] == "check" and x["call"] == parent)
    require(check["ok"] is True and check["line"] == e["pc"] and check["source"] == root["source"], "cost")
    if not answer["index"]:
        require(not body and after["stage_uids"] == ids and after["hand_uids"] == me["hand_uids"],
                "decline changed")
        return s
    pay, stock, stock_end, own, own_end, done, back, back_end = body
    pid = pay["id"]
    require(pay["kind"] == "pay" and pay["parent"] == parent and pay["at"] == e["pc"]
            and pay["source"] == root["source"] and pay["uid"] == root["uid"]
            and pay["template"] == root["template"] and pay["state"] == s
            and pay["cost"] == "Stock" and pay["amount"] == 1 and pay["simple"] is False, "T08 payment")
    p = only(x for x in rel if x["kind"] == "payment" and x["payment"] == pid)
    a, b = p["nodes"]
    require(p["call"] == parent and p["line"] == e["pc"] and a["type"] == "Stock" and a["amount"] == 1
            and a["and"] == b["ref"] and b["type"] == "SendSelf" and check["nodes"] == [b], "cost nodes")
    start = only(x for x in rel if x["kind"] == "stock" and x["call"] == pid)
    end = only(x for x in rel if x["kind"] == "stock_return" and x["payment"] == pid)
    require(start["node"] == end["node"] == a["ref"] and start["stock"] == s["stock"]
            and start["amount"] == 1 and p["seq"] < start["seq"] < end["seq"], "stock debit")
    cid = me["known_stock"][-1] or stock["template"]
    s, paid_uid = move(s, (stock, stock_end), pid, -1, "stock", "waiting", s["stock"][-1], cid, stock["uid"])
    require(end["stock"] == s["stock"], "stock return")
    if "stage_slots" in s:
        require(s["stage_slots"][src] == root["source"] and s["stage_slots"][dst] == back["source"],
                "battle slots")
    s, _ = move(s, (own, own_end), pid, -1, "stage", "memory", root["source"], e["source"], e["uid"])
    require(done["id"] == pid and done["event"] == "return" and done["state"] == s
            and done["done"] is True and done["paid"] == [root["source"]], "payment return")
    s, uid = move(s, (back, back_end), parent, 6, "stage", "hand", back["source"],
                  me["stage"][dst], e["defender"])
    require(after["hand_uids"] == me["hand_uids"]+[uid] and after["hand"] == me["hand"]+[me["stage"][dst]]
            and after["stage_uids"] == [None if j in (src,dst) else v for j,v in enumerate(ids)]
            and after["mem"] == me["mem"]+1 and after["mem_cards"] == me["mem_cards"]+[e["source"]]
            and after["wr_uids"] == me["wr_uids"]+[paid_uid] and after["wr_cards"] == me["wr_cards"]+[cid]
            and after["known_stock"] == me["known_stock"][:-1], "T10 payment continuity")
    return s


def recover(f, e, root, body, answer, after):
    me, parent, s = f["me"], root["id"], root["state"]
    a,b,c,d,choice,*tail = body
    token, cid = e["reveal_token"], e["revealed"]
    s, uid = move(s, (a,b), parent, 4, "deck", "scry", token, cid, a["uid"])
    s, _ = move(s, (c,d), parent, 4, "scry", "deck", token, cid, uid)
    require(s == root["state"], "reveal order")
    db = catalog()
    def level(card):
        return int(only(l.split()[1] for l in db[card][1] if l.startswith("Level ")))
    clause = e["lines"][e["pc"]].split()
    require(clause[:2] == ["SearchWaitingRoom", "HasTrait"] and
            clause[3:] == ["&&", "Compare", "ThatCardsLevel", "X", "OrLower"], "unsupported filter")
    pool = [(u,k,t) for u,k,t in zip(me["wr_uids"], me["wr_cards"], s["waiting"], strict=True)
            if any(l.startswith("Trait") and l.split()[-1] == clause[2] for l in db[k][1])
            and level(k) <= level(cid)]
    require(choice["event"] == "choice" and choice["window"] == f["decision"] and choice["id"] == parent
            and choice["at"] == e["pc"] and choice["source"] == root["source"]
            and pool == list(zip(e["pool"], e["ids"], choice["options"], strict=True)), "T09 candidate binding")
    if answer["action"]["skip"]:
        require(not tail and not choice["selected"], "unexpected recovery")
        return s
    u,k,t = pool[answer["index"]]
    require(answer["action"]["target"] == u and choice["selected"] == [t], "T09 choice")
    x,y,z,w = tail
    s, uid = move(s, (x,y), parent, e["pc"], "waiting", "scry", t,k,u)
    s, uid = move(s, (z,w), parent, e["pc"], "scry", "hand", t,k,uid)
    require(after["hand_uids"] == me["hand_uids"]+[uid] and after["hand"] == me["hand"]+[k]
            and after["wr_uids"] == [v for v in me["wr_uids"] if v != u]
            and after["known_stock"] == me["known_stock"]+[cid] and after["dk"] == me["dk"]-1,
            "T10 recovery continuity or unsupported intervening trigger")
    return s


def audit(rows, tx, rel):
    frames = {f["decision"]:f for f in rows if f["event"] == "decision"}
    for n,f in frames.items():
        e = f["sync"]["effect"] or {}
        if not ({"defender","revealed"} & e.keys()):
            continue
        root, end = [x for x in tx if x["id"] == e["parent"] and x["event"] != "choice"]
        require(root["event"] == "begin" and end["event"] == "return" and
                (root["turn"],root["phase"],root["uid"],root["template"]) ==
                (f["turn"],f["phase"],e["uid"],e["source"]), "T08 effect")
        body = tx[root["seq"]:end["seq"]-1]
        unique(root["state"])
        me = f["me"]
        require(all(len(root["state"][z]) == me[k] for z,k in
                    zip(("hand","waiting","clock","deck","stock"),("hnd","wr","clk","dk","stk"))),
                "initial zones")
        answer = only(x for x in rows if x["event"] == "execution" and x["decision"] == n)
        ret = only(x for x in rows if x["event"] == "sync_return" and x["decision"] == n)
        require(n+1 in frames, "insufficient subsequent frame")
        after = frames[n+1]["me"]
        if "defender" in e:
            state = payment(f,e,root,body,rel,answer,after)
        else:
            state = recover(f,e,root,body,answer,after)
        require(state == end["state"] and ret["state"] == [me["lv"]]+[
            len(state[z]) for z in ("clock","hand","stock","deck","waiting")], "T10 effect return")
