"""Independent evidence for embedded optional stock + self-send and empty-slot return.
No teacher authorization, rule mutation or training admission.
"""
from effect_contracts import need, pick, transfer
from python_acts import bound_blocks
from state import STAGE_ORDER

PAY = "PayCost 1 SendSelf WaitingRoom"
SEARCH = ("SearchLocationForTargets WaitingRoom 0 1 Compare ThatCardsCost 0 OrLess"
          " &&& Compare ThatCardsLevel MyLevel OrLess &&& IsCharacter &&& HasTrait ")


def verify(tx, rows, cards):
    """cards maps original instance UID to its frozen definition. Base attributes only."""
    a, uid, seat = tx["act"], tx["source"], tx["owner"]
    card = cards[uid]
    block = dict(bound_blocks(card)).get(a["index"])
    body = tx["body"]
    need(block and block is card.blocks[a["ability"]] and card.id == tx["card"]
         and body == [line.strip() for line in block.body]
         and len(body) == 5 and body[0:2] == [PAY, "{"]
         and body[2].startswith(SEARCH) and body[2][len(SEARCH):].isalnum()
         and body[3:] == ["PlaceOnStage False True True False", "}"], "binding")
    need(tx["kind"] == "Act" and tx["stage"] and tx["source_owner"] == seat
         and a["source"] == uid and a["pos"] == "Stand" and not a["markers"]
         and not a["cost"] and not a["limit"] and a["activation"] == "CardPosition Stand"
         and not tx["payment_moves"] and tx["returned"] and not tx["parent"]
         and not tx["children"] and not tx["unsupported"], "parent")
    i, slot = a["offset"], a["slot"]
    qs = tx["requests"]
    j = i + len(qs) + 1
    need(0 <= i < j < len(rows), "bounds")
    r, nxt = rows[i], rows[j]
    for k in range(i, j + 1):
        x = rows[k]
        need(x["seq"] == k and x["episode"] == tx["episode"] and x["seat"] == seat
             and x["turn"] == r["turn"] and x["phase"] == "Main"
             and (k == i or rows[k-1]["after"] == x["before"]), "chain")
    z = {k:v[:] for k,v in tx["before"].items()}
    need(r["source"] in ("model","forced") and not r["receipt"], "already consumed")
    idx = r["index"]
    need(r["t"] == nxt["t"] == "main_action" and nxt["menu"]
         and r["zones"] == a["before"] == z and z[slot] == [uid]
         and type(idx) is int and 0 <= idx < len(r["menu"]) and r["mask"][idx] is True
         and r["menu"][idx] == r["selected"] and r["selected"][:6] ==
         ["use_act", uid, slot, slot, None, a["index"]]
         and r["request"]["acts"][idx] == r["answer"] ==
         dict(kind="use_act", uid=uid, slot=slot, ability=a["index"]), "call")
    for k, q in enumerate(qs, i+1):
        x = rows[k]
        req = x["request"]
        need(q["seq"] == k and q["episode"] == tx["episode"]
             and q["tx"] == x["parent"] == tx["id"] and q["seat"] == req["p"] == seat
             and q["t"] == x["t"] == req["t"] and x["source"] == "fallback"
             and type(q["answer"]) is type(x["answer"]) and q["answer"] == x["answer"]
             and q["uids"] == req.get("uids", []) and q["source"] == req.get("effect_source")
             and all(q[key] == req.get(key) for key in ("meta","opt","amt")), "request")
        if q["t"] in ("yesno", "choose"):
            raw = x["effect_input"]
            need(raw["source_uid"] == uid and raw["parent"] == tx["id"] and
                 all(raw[key] == q[key] for key in ("t","pc","seat","meta","opt","amt","uids","source")),
                 "caller")
    moves = []
    need(not r["moves"] and any(s[:2] == [uid,"Stand"] for s in tx["stats"]), "prepayment")
    if not z["stock"]:
        need(not qs and tx["paid"] == [False] and tx["path"] == [0]
             and not tx["targets"] and tx["stats"] == tx["end_stats"], "unavailable")
        result = "no_stock_no_prompt"
    else:
        need(len(qs) == 3, "unexpected interaction")
        need(qs[0]["pc"] == 0 and qs[0]["answer"] is True
             and rows[i+1]["request"] == dict(t="yesno", p=seat, opt=1,
                 effect_source=uid, meta="Pay 1 SendSelf WaitingRoom?")
             and tx["paid"] == [True] and tx["path"] == [0,2,3], "payment")
        transfer(z,moves,z["stock"][-1],"stock","wr")
        transfer(z,moves,uid,slot,"wr")
        need(rows[i+1]["moves"] == moves and not rows[i+2]["moves"], "payment order")
        options = [u for u in z["wr"] if cards[u].cat == "Character" and cards[u].cost == 0
                   and cards[u].level <= len(z["level"]) and body[2][len(SEARCH):] in cards[u].traits]
        chosen = pick(options,0,[qs[1]],2,"SearchLocationForTargets")
        need(chosen and chosen == tx["targets"] and rows[i+2]["request"]["ids"] ==
             [cards[u].id for u in options], "target")
        target, dest = chosen[0], qs[2]["answer"]
        empty = [s for s in STAGE_ORDER if not z[s]]
        need(qs[2]["pc"] == 3 and dest in empty and rows[i+3]["request"] ==
             dict(t="slot_place",p=seat,uid=target,card=cards[target].id,opt=0,
                  slots=STAGE_ORDER,empty_slots=empty), "placement")
        transfer(z,moves,target,"wr",dest)
        need(rows[i+3]["moves"] == moves[2:] and any(s[:2] == [target,"Stand"]
             for s in tx["end_stats"]), "entry")
        result = "paid_placed"
    need([s[0] for s in tx["end_stats"]] == [z[s][-1] for s in STAGE_ORDER if z[s]], "stage identities")
    need(moves == tx["moves"] and z == tx["after"] == nxt["zones"], "successor")
    return result


def receipts(record, lookup):
    """Side ledger only. Never change a decision, consumed status or training eligibility."""
    result = []
    instances = record["cards"]
    for tx in record["programs"]:
        if not tx["act"] or tx["body"][:1] != [PAY]:
            continue
        item = dict(tx=tx["id"], episode=tx["episode"], offset=tx["act"]["offset"])
        try:
            need(record["job"]["episode"] == tx["episode"] and
                 sum(t["id"] == tx["id"] for t in record["programs"]) == 1 and
                 sum(bool(t["act"]) and t["act"]["offset"] == item["offset"]
                     for t in record["programs"]) == 1, "duplicate or foreign parent")
            need(len({u for u, _, _ in instances}) == len(instances), "duplicate uid")
            pool = {u:lookup(cid) for u,cid,owner in instances if owner+1 == tx["owner"]}
            item["outcome"] = verify(tx, record["rows"], pool)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            item["gap"] = str(exc)
        result.append(item)
    return result
