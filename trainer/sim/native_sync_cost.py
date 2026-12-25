"""Independent R123/R125 payment & empty-target receipts. No full effect semantics or training admission."""
from hashlib import sha256
from native_transactions import require

SUPPORTED_COST_TYPES = frozenset((
    "Stock",
    "Discard",
    "Send",
    "SendToBottom",
    "SendSelf",
    "RestSelf",
    "SendFromWaitingRoomToBottom",
    "Resonate",
    "SendClimax",
))

EMPTY_TARGET_COMMANDS = frozenset((
    "SearchLocationForTargets",
    "SearchDeck",
    "SearchWaitingRoom",
    "ChooseCard",
    "ChooseCardsFromTargets",
    "ChooseCharactersFromTargets",
    "ChooseCharacter",
    "ChooseCharacterOptional",
    "ChooseCharacterFromTargets",
    "ChooseCharacterFromTargets_Optional",
))


def _audit_use_act_dispatch(root, tx, trace, *, pay=None, done=None):
    """Verify a single UseAct dispatch TX, its payment, child Act effect, context, and optional trace receipt."""
    def one(items, why):
        rows = list(items)
        require(len(rows) == 1, why)
        return rows[0]

    def event(i, stage):
        return one((x for x in tx if x["id"] == i and x["event"] == stage), stage)

    pid = root["id"]
    require(root.get("kind") == "dispatch" and root.get("action") == "UseAct", "act dispatch action")
    ab = root.get("ability")
    require(type(ab) is int and ab > 0, "act ability id")
    slot = root.get("slot")
    opts = root.get("options")
    matches = root.get("matches")
    require(root.get("slot_ok") is True
            and type(slot) is int and slot >= 0
            and isinstance(opts, list) and slot < len(opts)
            and isinstance(matches, list) and len(matches) >= 1
            and all(type(m) is int for m in matches) and slot in matches
            and matches == [i for i, opt in enumerate(opts) if opt == f"UseAct:{ab}"]
            and opts[slot] == f"UseAct:{ab}", "act dispatch slot")

    end = event(pid, "return")
    if pay is None:
        pay = one((x for x in tx if x["event"] == "begin" and x["parent"] == pid
                   and x["kind"] == "pay"), "act pay begin")
    if done is None:
        done = event(pay["id"], "return")

    require(pay["kind"] == "pay" and pay["parent"] == pid
            and root["seq"] < pay["seq"] < done["seq"] < end["seq"]
            and done["done"] is True, "parent closure")
    require(all(x[k] == root[k] for x in (pay, end, done)
                for k in ("source", "template", "uid")), "payment source")
    require(pay["at"] == -1, "payment pc")

    act_eff = one((x for x in tx if x["event"] == "begin" and x["parent"] == pid
                   and x["kind"] == "effect" and x.get("category") == "Act"), "act effect begin")
    act_end = event(act_eff["id"], "return")
    require(type(act_eff.get("ability")) is int and act_eff["ability"] == ab
            and type(act_eff.get("ordinal")) is int and act_eff["ordinal"] >= 1
            and act_eff["at"] == -1
            and all(act_eff[k] == root[k] and act_end[k] == root[k] for k in ("source", "template", "uid"))
            and done["seq"] < act_eff["seq"] < act_end["seq"] < end["seq"]
            and act_end["unchanged"] is True, "act effect closure")
    for a, b in ((root, end), (pay, done), (act_eff, act_end)):
        require(all(a[k] == b[k] for k in ("kind", "parent", "at")), "return identity")
    require(all(x[k] == root[k] for x in (root, end, pay, done, act_eff, act_end)
                for k in ("session", "episode", "seat", "turn", "phase")), "act context")

    if trace:
        sr = one((x for x in trace if x.get("event") == "sync_return"
                  and isinstance(x.get("act"), dict) and x["act"].get("dispatch") == pid), "act sync_return")
        proof = sr["act"]
        require(proof.get("payment") == pay["id"] and proof.get("effect") == act_eff["id"]
                and proof.get("done") is True and proof.get("queue") is True
                and sr.get("paid") is True
                and all(sr.get(k) == root[k] for k in ("session", "episode", "seat")), "act sync proof")
        dec = one((x for x in trace if x.get("event") == "decision"
                   and x.get("decision") == sr["decision"]
                   and x.get("session") == root["session"] and x.get("episode") == root["episode"]), "act decision")
        ex = one((x for x in trace if x.get("event") == "execution"
                  and x.get("decision") == sr["decision"]
                  and x.get("session") == root["session"] and x.get("episode") == root["episode"]), "act execution")
        idx = ex.get("index")
        require(type(idx) is int and 0 <= idx < len(dec["actions"]) and idx == sr.get("index")
                and trace.index(dec) < trace.index(ex) < trace.index(sr)
                and dec.get("p") == root["seat"] and ex.get("seat") == root["seat"], "act trace order")
        action = dec["actions"][idx]
        require(ex.get("action") == action and action.get("kind") == "use_act"
                and action.get("instance") == root["uid"]
                and action["ability"]["card"]["template"] == root["template"]
                and action["ability"]["id"] == proof.get("identity")
                and act_eff["ordinal"] == action["ability"].get("ordinal"), "act action binding")
        eff_lines = act_eff.get("lines")
        require(isinstance(eff_lines, list) and all(isinstance(l, str) for l in eff_lines), "act effect lines")
        norm_lines = "\n".join(" ".join(l.split()) for l in eff_lines if l.strip())
        require(sha256(norm_lines.encode()).hexdigest() == action["ability"]["semantic"]["lines_sha256"],
                "act effect lines_sha256 mismatch")
        from native_sync import validate_act_return
        validate_act_return(sr, action, dec["me"]["stk"])

    return end, pay, done, act_eff, act_end


def audit_use_act_closures(tx, rel, trace):
    """Unified audit for ALL UseAct dispatches (regardless of cost type) and 1-to-1 trace binding."""
    dispatches = [x for x in tx if x.get("event") == "begin" and x.get("kind") == "dispatch"
                  and x.get("action") == "UseAct"]
    verified = []
    seen = set()
    for root in dispatches:
        pid = root["id"]
        require(pid not in seen, "duplicate act dispatch")
        seen.add(pid)
        _audit_use_act_dispatch(root, tx, trace)
        verified.append(pid)

    if trace:
        act_execs = [x for x in trace if x.get("event") == "execution"
                     and isinstance(x.get("action"), dict) and x["action"].get("kind") == "use_act"]
        act_srs = [x for x in trace if x.get("event") == "sync_return" and isinstance(x.get("act"), dict)]
        require(len(act_execs) == len(act_srs) == len(verified), "act execution count mismatch")
        sr_dispatches = [x["act"].get("dispatch") for x in act_srs]
        require(len(set(sr_dispatches)) == len(verified) and set(sr_dispatches) == seen,
                "act dispatch bijection mismatch")
    return verified


def audit_discard_payments(tx, rel, trace, *, require_send_choice=False):
    """Verify multi-node compound payments (Stock / Discard / Send / SendSelf / RestSelf / SendFromWaitingRoomToBottom)."""
    def one(items, why):
        rows = list(items)
        require(len(rows) == 1, why)
        return rows[0]

    def event(i, stage):
        return one((x for x in tx if x["id"] == i and x["event"] == stage), stage)

    verified = []
    seen = set()
    for r in rel:
        if r["kind"] != "payment":
            continue
        node_types = [n["type"] for n in r["nodes"]]
        if not any(t in ("Discard", "Send", "SendToBottom", "Resonate", "SendClimax") for t in node_types):
            continue
        pid, cid = r["call"], r["payment"]
        root, pay = event(pid, "begin"), event(cid, "begin")
        end, done = event(pid, "return"), event(cid, "return")
        is_act_dispatch = root["kind"] == "dispatch" and root.get("action") == "UseAct"
        act_extra = []
        if is_act_dispatch:
            require(r["line"] == -1
                    and all(r[k] == root[k] for k in ("source", "template", "uid")), "payment source")
            end, pay, done, act_eff, act_end = _audit_use_act_dispatch(root, tx, trace, pay=pay, done=done)
            act_extra = [act_eff, act_end]
            line_cmd = "UseAct"
        else:
            require(root["kind"] == "effect" and pay["kind"] == "pay" and pay["parent"] == pid
                    and root["seq"] < pay["seq"] < done["seq"] < end["seq"]
                    and done["done"] is True and end["unchanged"] is True, "parent closure")
            require(all(x[k] == root[k] for x in (r, pay, end, done)
                        for k in ("source", "template", "uid")), "payment source")
            require(pay["at"] == r["line"] and 0 <= pay["at"] < len(root["lines"]), "payment pc")
            line_cmd = root["lines"][pay["at"]].split()[0]
            require(line_cmd in ("PayCost", "Discard", "Send"), "payment pc")
            for a, b in ((root, end), (pay, done)):
                require(all(a[k] == b[k] for k in ("kind", "parent", "at")), "return identity")
        if line_cmd == "PayCost":
            decision = one((x for x in trace if x["event"] == "decision" and x["t"] == "yesno"
                            and x["sync"]["effect"]["parent"] == pid
                            and x["sync"]["effect"]["route"] == "payment"), "offer")
            ctx = decision["sync"]["effect"]
            require(ctx["pc"] == r["line"] and ctx["source"] == root["template"]
                    and ctx["uid"] == root["uid"] and ctx["lines"] == root["lines"], "offer context")
            receipt = one((x for x in trace if x["event"] == "sync_return"
                           and x["decision"] == decision["decision"]), "sync_return")
            executed = one((x for x in trace if x["event"] == "execution"
                            and x["decision"] == decision["decision"]), "execution")
            require(receipt["parent"] == pid and receipt["paid"] is True
                    and receipt["index"] == executed["index"] == 1
                    and trace.index(decision) < trace.index(executed) < trace.index(receipt)
                    and decision["p"] == root["seat"] and decision["turn"] == root["turn"]
                    and decision["session"] == root["session"] and decision["episode"] == root["episode"]
                    and all(x[k] == root[k] for x in (receipt, executed)
                            for k in ("session", "episode", "seat")), "sync identity")
        nodes = r["nodes"]
        require(len({n["ref"] for n in nodes}) == len(nodes)
                and all(n["ref"] > 0 and not n["or"] and n["and"] == nxt
                        for n, nxt in zip(nodes, [x["ref"] for x in nodes[1:]] + [0]))
                and nodes[0]["type"] == pay["cost"] and nodes[0]["amount"] == pay["amount"],
                "cost chain")
        require(all(n["type"] in SUPPORTED_COST_TYPES for n in nodes), "other costs")

        moves = [x for x in tx if x["event"] == "begin" and x["parent"] == cid]
        move_idx = 0
        last_tx_seq = pay["seq"]
        last_rel_seq = r["seq"]
        cur_stock = list(pay["state"]["stock"])
        cur_hand = list(pay["state"]["hand"])
        cur_waiting = list(pay["state"]["waiting"])
        has_stage = "stage" in pay["state"]
        cur_stage = list(pay["state"]["stage"]) if has_stage else None
        has_clock = "clock" in pay["state"]
        cur_clock = list(pay["state"]["clock"]) if has_clock else None
        expected_paid = []
        related = [r, root, end, pay, done] + act_extra

        for n in nodes:
            ntype = n["type"]
            amt = n["amount"]
            if ntype == "Stock":
                require(0 <= amt <= len(cur_stock), "stock amount")
                if amt == 0:
                    continue
                rem = cur_stock[:len(cur_stock) - amt]
                debit = one((x for x in rel if x["kind"] == "stock" and x["call"] == cid and x["node"] == n["ref"]), "debit")
                ret = one((x for x in rel if x["kind"] == "stock_return" and x["payment"] == cid and x["node"] == n["ref"]), "stock return")
                require(debit["amount"] == amt and debit["stock"] == cur_stock and ret["stock"] == rem
                        and last_rel_seq < debit["seq"] < ret["seq"], "stock linkage")
                last_rel_seq = ret["seq"]
                related.extend([debit, ret])
                stk_tokens = cur_stock[len(rem):][::-1]
                for tok in stk_tokens:
                    if (move_idx < len(moves) and moves[move_idx]["source"] == tok
                            and moves[move_idx]["from"] == "stock"):
                        m = moves[move_idx]
                        move_idx += 1
                        back = event(m["id"], "return")
                        require(last_tx_seq < m["seq"] < back["seq"] < done["seq"] and m["kind"] == "move"
                                and m["source"] == tok and m["from"] == "stock" and m["to"] == "waiting"
                                and all(m[k] == back[k] for k in ("source", "uid", "template", "parent", "kind"))
                                and back["located"] is True and back["final_zone"] == "waiting"
                                and tok in back["state"]["waiting"], "move")
                        last_tx_seq = back["seq"]
                        related.extend([m, back])
                    else:
                        require(amt >= 2 and tok not in done["state"]["stock"]
                                and tok in done["state"]["waiting"], "move")
                cur_stock = rem
                cur_waiting = cur_waiting + stk_tokens
            elif ntype == "Discard":
                pick = one((x for x in rel if x["kind"] == "discard" and x["call"] == cid and x["node"] == n["ref"]), "discard")
                choice = one((x for x in tx if x["event"] == "choice" and x["id"] == cid and x["kind"] == "discard" and x["window"] == n["ref"]), "choice")
                selected = pick["selected"]
                require(pick["seq"] > last_rel_seq and choice["optional"] is False
                        and choice["options"] == pick["options"] and selected == choice["selected"]
                        and set(selected) <= set(pick["options"]) <= set(cur_hand)
                        and len(set(selected)) == len(selected) == len(set(pick["uids"])) == len(pick["uids"])
                        == choice["amount"] == amt > 0, "selection")
                require(last_tx_seq < choice["seq"], "discard order")
                last_rel_seq = pick["seq"]
                last_tx_seq = choice["seq"]
                related.extend([pick, choice])
                for tok, uid in zip(selected, pick["uids"], strict=True):
                    require(move_idx < len(moves), "missing discard move")
                    m = moves[move_idx]
                    move_idx += 1
                    back = event(m["id"], "return")
                    require(last_tx_seq < m["seq"] < back["seq"] < done["seq"] and m["kind"] == "move"
                            and m["source"] == tok and m["uid"] == uid
                            and m["from"] == "hand" and m["to"] == "waiting"
                            and all(m[k] == back[k] for k in ("source", "uid", "template", "parent", "kind"))
                            and back["located"] is True and back["final_zone"] == "waiting"
                            and tok in back["state"]["waiting"], "move")
                    last_tx_seq = back["seq"]
                    related.extend([m, back])
                cur_hand = [x for x in cur_hand if x not in selected]
                cur_waiting = cur_waiting + list(selected)
                expected_paid.extend(selected)
            elif ntype in ("Send", "SendToBottom"):
                require(amt > 0, "send amount")
                send_rels = [x for x in rel if x["kind"] == "send" and x["call"] == cid and x["node"] == n["ref"]]
                if require_send_choice or send_rels:
                    spick = one(send_rels, "send rel")
                    schoice = one((x for x in tx if x["event"] == "choice" and x["id"] == cid and x["kind"] == "send" and x["window"] == n["ref"]), "send choice")
                    require(spick["seq"] > last_rel_seq and schoice["optional"] is False
                            and schoice["options"] == spick["options"] and spick["selected"] == schoice["selected"]
                            and set(spick["selected"]) <= set(spick["options"])
                            and len(set(spick["selected"])) == len(spick["selected"]) == len(set(spick["uids"])) == len(spick["uids"])
                            == schoice["amount"] == amt, "send selection")
                    require(last_tx_seq < schoice["seq"], "send order")
                    last_rel_seq = spick["seq"]
                    last_tx_seq = schoice["seq"]
                    related.extend([spick, schoice])
                    exp_sel = list(zip(spick["selected"], spick["uids"], strict=True))
                else:
                    exp_sel = [(None, None)] * amt
                for exp_tok, exp_uid in exp_sel:
                    # Consume any marker-to-waiting departure moves preceding a stage Send
                    while move_idx < len(moves) and exp_tok is not None and moves[move_idx]["source"] != exp_tok:
                        mm = moves[move_idx]
                        mback = event(mm["id"], "return")
                        require(last_tx_seq < mm["seq"] < mback["seq"] < done["seq"] and mm["kind"] == "move"
                                and mm["to"] == "waiting" and mback["located"] is True
                                and (cur_stage is None or mm["source"] not in cur_stage), "marker move")
                        cur_waiting = cur_waiting + [mm["source"]]
                        last_tx_seq = mback["seq"]
                        related.extend([mm, mback])
                        move_idx += 1
                    if move_idx < len(moves) and (exp_tok is None or moves[move_idx]["source"] == exp_tok):
                        m = moves[move_idx]
                        move_idx += 1
                        back = event(m["id"], "return")
                        tok = m["source"]
                        if exp_tok is not None:
                            require(tok == exp_tok and m["uid"] == exp_uid, "send identity")
                        require(last_tx_seq < m["seq"] < back["seq"] < done["seq"] and m["kind"] == "move"
                                and m["to"] in ("waiting", "memory", "clock", "deck")
                                and all(m[k] == back[k] for k in ("source", "uid", "template", "parent", "kind"))
                                and back["located"] is True and back["final_zone"] == m["to"], "send move")
                        if cur_stage is not None:
                            require(tok in cur_stage, "send source not on stage")
                            cur_stage = [x for x in cur_stage if x != tok]
                        if m["to"] == "waiting":
                            require(tok in back["state"]["waiting"], "send waiting")
                            cur_waiting = cur_waiting + [tok]
                        elif m["to"] == "clock" and cur_clock is not None:
                            cur_clock = cur_clock + [tok]
                        last_tx_seq = back["seq"]
                        related.extend([m, back])
                        expected_paid.append(tok)
                    else:
                        # Marker-carrying character departed via MoveAllCards: verify departed stage + arrived waiting/memory
                        require(exp_tok is not None and cur_stage is not None and exp_tok in cur_stage
                                and exp_tok not in done["state"].get("stage", []), "send departure")
                        cur_stage = [x for x in cur_stage if x != exp_tok]
                        if exp_tok in done["state"]["waiting"]:
                            cur_waiting = cur_waiting + [exp_tok]
                        expected_paid.append(exp_tok)
            elif ntype == "SendSelf":
                require(move_idx < len(moves), "missing sendself move")
                m = moves[move_idx]
                move_idx += 1
                back = event(m["id"], "return")
                tok = root["source"]
                require(last_tx_seq < m["seq"] < back["seq"] < done["seq"] and m["kind"] == "move"
                        and m["source"] == tok and m["to"] in ("waiting", "memory", "deck", "hand", "clock")
                        and all(m[k] == back[k] for k in ("source", "uid", "template", "parent", "kind"))
                        and back["located"] is True and back["final_zone"] == m["to"], "sendself move")
                if cur_stage is not None:
                    require(tok in cur_stage, "sendself not on stage")
                    cur_stage = [x for x in cur_stage if x != tok]
                if m["to"] == "waiting":
                    cur_waiting = cur_waiting + [tok]
                elif m["to"] == "clock" and cur_clock is not None:
                    cur_clock = cur_clock + [tok]
                last_tx_seq = back["seq"]
                related.extend([m, back])
                expected_paid.append(tok)
            elif ntype == "RestSelf":
                continue
            elif ntype == "SendFromWaitingRoomToBottom":
                require(amt > 0, "wr_clock amount")
                for _ in range(amt):
                    require(move_idx < len(moves), "missing wr_clock move")
                    m = moves[move_idx]
                    move_idx += 1
                    back = event(m["id"], "return")
                    tok = m["source"]
                    require(last_tx_seq < m["seq"] < back["seq"] < done["seq"] and m["kind"] == "move"
                            and m["from"] == "waiting" and m["to"] == "clock"
                            and tok in cur_waiting
                            and all(m[k] == back[k] for k in ("source", "uid", "template", "parent", "kind"))
                            and back["located"] is True and back["final_zone"] == "clock", "wr_clock move")
                    cur_waiting = [x for x in cur_waiting if x != tok]
                    if cur_clock is not None:
                        cur_clock = cur_clock + [tok]
                    last_tx_seq = back["seq"]
                    related.extend([m, back])
                    expected_paid.append(tok)
            elif ntype == "Resonate":
                require(amt > 0, "resonate amount")
                for _ in range(amt):
                    require(move_idx + 1 < len(moves), "missing resonate moves")
                    m_out = moves[move_idx]
                    m_in = moves[move_idx + 1]
                    move_idx += 2
                    b_out, b_in = event(m_out["id"], "return"), event(m_in["id"], "return")
                    tok = m_out["source"]
                    require(last_tx_seq < m_out["seq"] < b_out["seq"] < m_in["seq"] < b_in["seq"] < done["seq"]
                            and m_out["kind"] == "move" and m_in["kind"] == "move"
                            and m_out["from"] == "hand" and m_out["to"] == "flipped"
                            and m_in["from"] == "flipped" and m_in["to"] == "hand"
                            and m_in["source"] == tok and tok in cur_hand
                            and b_out["located"] is True and b_out["final_zone"] == "flipped"
                            and b_in["located"] is True and b_in["final_zone"] == "hand", "resonate move")
                    cur_hand = [x for x in cur_hand if x != tok] + [tok]
                    last_tx_seq = b_in["seq"]
                    related.extend([m_out, b_out, m_in, b_in])
            elif ntype == "SendClimax":
                require(amt > 0, "sendclimax amount")
                for _ in range(amt):
                    require(move_idx < len(moves), "missing sendclimax move")
                    m = moves[move_idx]
                    move_idx += 1
                    back = event(m["id"], "return")
                    tok = m["source"]
                    require(last_tx_seq < m["seq"] < back["seq"] < done["seq"] and m["kind"] == "move"
                            and m["to"] == "waiting" and back["located"] is True and back["final_zone"] == "waiting"
                            and tok in back["state"]["waiting"], "sendclimax move")
                    cur_waiting = cur_waiting + [tok]
                    last_tx_seq = back["seq"]
                    related.extend([m, back])
                    expected_paid.append(tok)

        require(move_idx == len(moves), "extra payment moves")
        require(done["paid"] == expected_paid, "paid list mismatch")
        require(done["state"]["stock"] == cur_stock
                and done["state"]["hand"] == cur_hand
                and done["state"]["waiting"] == cur_waiting, "payment delta")
        if cur_stage is not None and "stage" in done["state"]:
            require(done["state"]["stage"] == cur_stage, "stage delta")
        if cur_clock is not None and "clock" in done["state"]:
            require(done["state"]["clock"] == cur_clock, "clock delta")
        require(all(x[k] == root[k] for x in related
                    for k in ("session", "episode", "seat", "turn", "phase")), "context")
        pay_key = (pid, pay.get("at"))
        require(pay_key not in seen, "duplicate payment")
        seen.add(pay_key)
        verified.append(cid)

    discard_calls = sorted(set(x["call"] for x in rel if x["kind"] == "discard"))
    discard_choices = sorted(set(x["id"] for x in tx if x["event"] == "choice" and x["kind"] == "discard"))
    require(discard_calls == discard_choices and set(discard_calls) <= set(verified), "orphan discard")
    send_calls = sorted(set(x["call"] for x in rel if x["kind"] == "send"))
    send_choices = sorted(set(x["id"] for x in tx if x["event"] == "choice" and x["kind"] == "send"))
    require(send_calls == send_choices and set(send_calls) <= set(verified), "orphan send")
    return verified


def _teacher_choice(tx, rel, windows, ent, ret, tag):
    # Model decision numbers and teacher WINDOW ids are independent counters.
    def unique(rows):
        rows = list(rows)
        require(len(rows) == 1, "ambiguous target namespace")
        return rows[0]

    wid = ent["window"]
    require(windows.index(ent) < windows.index(ret), "window order")
    pool = [x for x in tx if x["event"] == "choice" and x["kind"] == "target" and x["window"] == wid]
    links = [x for x in rel if x["kind"] in (tag, tag + "_return") and x.get("window") == wid]
    # Legacy captures without REL must still be unambiguous.
    link = unique(x for x in links if x["kind"] == tag) if links else None
    require(link is not None or "offset" not in ent, "missing teacher relation")
    c = unique(x for x in pool if link is None or x["id"] == link["call"])
    require(all(x is c or (x["amount"] == 1 and x["id"] != c["id"]) for x in pool)
            and len(pool) <= 2, "unexpected target collision")
    for x in pool:
        begin, end = [unique(t for t in tx if t.get("id") == x["id"] and t["event"] == k)
                      for k in ("begin", "return")]
        require(begin["kind"] == end["kind"] == "effect"
                and begin["seq"] < x["seq"] < end["seq"]
                and tx.index(begin) < tx.index(x) < tx.index(end)
                and all(x[k] == begin[k] == end[k] for k in
                        ("session", "episode", "seat", "source", "template", "uid"))
                and all(x[k] == ent[k] for k in ("session", "episode", "seat"))
                and type(x["at"]) is int and 0 <= x["at"] < len(begin["lines"]), "target parent")
        if x is c:
            cmd = begin["lines"][x["at"]].split()[0]
    indices = ret["indices"]
    require(c["uid"] == ent["source"] and c["amount"] == ent["amount"]
            and c["optional"] is ent["optional"] and len(c["options"]) == len(ent["options"])
            and all(type(i) is int and 0 <= i < len(c["options"]) for i in indices)
            and len(set(indices)) == len(indices)
            and [ent["options"][i] for i in indices] == ret["selected"]
            and [c["options"][i] for i in indices] == c["selected"], "target selection")
    if link:
        close = unique(x for x in links if x["kind"] == tag + "_return")
        require(rel.index(link) < rel.index(close) and link["seq"] < close["seq"]
                and link["call"] == close["call"] and link["command"] == cmd
                and link.get("line", c["at"]) == c["at"]
                and link["optional"] is c["optional"]
                and all(link[k] == close[k] == c[k] for k in
                        ("session", "episode", "seat", "source", "template", "uid", "turn", "phase"))
                and ("offset" not in ent
                     or (link.get("offset") == c.get("offset")
                         and type(ent["offset"]) is int
                         and type(c.get("offset")) is int
                         and type(ret.get("cursor", ent["offset"])) is int
                         and ent["offset"] <= c["offset"] <= ret.get("cursor", ent["offset"])))
                and (tag == "empty_target" or all(link[k] == c[k] for k in
                                                 ("amount", "options", "selected"))), "target relation")
    return c


def audit_empty_targets(tx, rel, windows, trace):
    """Verify legal empty target pools fizzled cleanly with zero unexpected moves or state mutation."""
    def one(items, why):
        rows = list(items)
        require(len(rows) == 1, why)
        return rows[0]

    def event(i, stage):
        return one((x for x in tx if x["id"] == i and x["event"] == stage), stage)

    verified = []
    enters = [w for w in windows if w.get("kind") == "target" and w.get("phase") == "enter" and w.get("options") == []]
    for ent in enters:
        wid = ent["window"]
        ret = one((w for w in windows if w.get("kind") == "target" and w.get("phase") == "return" and w.get("window") == wid), "empty window return")
        require(type(ent["amount"]) is int and ent["amount"] >= 0
                and ret["selected"] == [] and ret["indices"] == [] and ret["valid"] is True
                and ent["session"] == ret["session"] and ent["episode"] == ret["episode"] and ent["seat"] == ret["seat"],
                "empty window contract")
        choice = _teacher_choice(tx, rel, windows, ent, ret, "empty_target")
        require(choice["options"] == [] and choice["selected"] == [] and choice["amount"] == ent["amount"]
                and choice["uid"] == ent["source"], "empty choice mismatch")
        pid = choice["id"]
        root, end = event(pid, "begin"), event(pid, "return")
        require(root["kind"] == "effect" and root["seq"] < choice["seq"] < end["seq"]
                and end["unchanged"] is True and all(root[k] == end[k] for k in ("source", "template", "uid", "session", "episode", "seat")),
                "empty parent closure")
        pc = choice["at"]
        require(0 <= pc < len(root["lines"]), "empty pc")
        cmd = root["lines"][pc].split()[0]
        require(cmd in EMPTY_TARGET_COMMANDS, "empty unsupported command")
        # Require zero child moves or dispatches after the empty target inside the enclosing effect.
        post_txs = [x for x in tx if x.get("parent") == pid and x["seq"] > choice["seq"] and x["seq"] < end["seq"]
                    and x.get("kind") in ("move", "dispatch")]
        require(not post_txs, "empty target unexpected move")
        # State immediately before empty target must equal effect return state (no phantom placement/mutation).
        prior_returns = [x for x in tx if x.get("parent") == pid and x["event"] == "return" and x["seq"] < choice["seq"] and "state" in x]
        ref_state = prior_returns[-1]["state"] if prior_returns else root["state"]
        require(end["state"] == ref_state, "empty target state mutated")
        # If R125 plugin emitted REL empty_target / empty_target_return, verify them too.
        et_rels = [x for x in rel if x["kind"] == "empty_target" and x.get("window") == wid]
        if et_rels:
            et = one(et_rels, "empty_target rel")
            et_ret = one((x for x in rel if x["kind"] == "empty_target_return" and x.get("window") == wid), "empty_target_return rel")
            require(et["call"] == pid and et["command"] == cmd and et["state"] == ref_state
                    and et_ret["call"] == pid and et_ret["clean"] is True and et_ret["level"] == et["level"]
                    and et_ret["state"] == end["state"] and et["seq"] < et_ret["seq"], "empty rel closure")
        verified.append(wid)
    return verified


def audit_teacher_multi_targets(tx, rel, windows):
    """Verify authorized teacher multi-select targets (amount > 1) closed cleanly under parent effect."""
    def one(items, why):
        rows = list(items)
        require(len(rows) == 1, why)
        return rows[0]

    def event(i, stage):
        return one((x for x in tx if x["id"] == i and x["event"] == stage), stage)

    verified = []
    enters = [w for w in windows if w.get("kind") == "target" and w.get("phase") == "enter"
              and w.get("amount", 0) > 1 and w.get("options")]
    for ent in enters:
        wid = ent["window"]
        ret = one((w for w in windows if w.get("kind") == "target" and w.get("phase") == "return" and w.get("window") == wid), "multi window return")
        require(ret["valid"] is True and len(ret["selected"]) <= ent["amount"]
                and (ent["optional"] or len(ret["selected"]) == min(ent["amount"], len(ent["options"])))
                and ent["session"] == ret["session"] and ent["episode"] == ret["episode"] and ent["seat"] == ret["seat"],
                "multi window contract")
        choice = _teacher_choice(tx, rel, windows, ent, ret, "teacher_multi_target")
        pid = choice["id"]
        root, end = event(pid, "begin"), event(pid, "return")
        require(root["kind"] == "effect" and root["seq"] < choice["seq"] < end["seq"]
                and end["unchanged"] is True and all(root[k] == end[k] for k in ("source", "template", "uid", "session", "episode", "seat")),
                "multi parent closure")
        mt_rels = [x for x in rel if x["kind"] == "teacher_multi_target" and x.get("window") == wid]
        if mt_rels:
            mt = one(mt_rels, "multi rel")
            mt_ret = one((x for x in rel if x["kind"] == "teacher_multi_target_return" and x.get("window") == wid), "multi rel return")
            require(mt["call"] == pid and mt_ret["call"] == pid and mt_ret["clean"] is True
                    and mt["seq"] < mt_ret["seq"], "multi rel closure")
        verified.append(wid)
    return verified


def audit_opponent_single_targets(tx, windows, audited_payments=None):
    """Verify opponent-initiated single-target windows (amount=1, id=0, at=-1) closed validly."""
    def one(items, why):
        rows = list(items)
        require(len(rows) == 1, why)
        return rows[0]

    paid_ids = set(audited_payments) if audited_payments is not None else set()
    verified = []
    enters = [w for w in windows if w.get("kind") == "target" and w.get("phase") == "enter"
              and w.get("amount") == 1 and w.get("options")]
    for ent in enters:
        wid = ent["window"]
        choices = [x for x in tx if x.get("event") == "choice" and x.get("kind") == "target"
                   and x.get("window") == wid and x.get("seat") == ent["seat"]
                   and x.get("session") == ent["session"] and x.get("episode") == ent["episode"]]
        c = one(choices, "opponent single target choice")
        if c.get("id") in paid_ids:
            continue
        require(type(c.get("id")) is int and c["id"] >= 0
                and type(c.get("at")) is int and c["at"] == -1,
                "unverified single target choice")
        ret = one((w for w in windows if w.get("kind") == "target" and w.get("phase") == "return"
                   and w.get("window") == wid and w.get("seat") == ent["seat"]
                   and w.get("session") == ent["session"] and w.get("episode") == ent["episode"]),
                  "opponent single target return")
        require(windows.index(ent) < windows.index(ret)
                and ret.get("valid") is True
                and ent["session"] == ret["session"] == c["session"]
                and ent["episode"] == ret["episode"] == c["episode"]
                and ent["seat"] == ret["seat"] == c["seat"]
                and c["uid"] == ent["source"] and c["amount"] == 1
                and c["optional"] is ent["optional"]
                and len(c["options"]) == len(ent["options"])
                and len(ret["selected"]) <= 1
                and (ent["optional"] or len(ret["selected"]) == 1)
                and len(ret["indices"]) == len(ret["selected"])
                and all(type(i) is int and 0 <= i < len(ent["options"]) for i in ret["indices"])
                and [ent["options"][i] for i in ret["indices"]] == ret["selected"]
                and [c["options"][i] for i in ret["indices"]] == c["selected"],
                "opponent single target contract")
        verified.append(wid)
    return verified
