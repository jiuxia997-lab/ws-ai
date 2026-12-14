"""Finite, observational effect contracts for the strict Python driver only."""
import re
from rules import TRIGGER_EFFECTS


def need(ok, message):
    if not ok:
        raise ValueError(message)


def area(p):
    return {z.name:[c.uid for c in z.cards] for z in
            [p.deck,p.hand,p.wr,p.clock,p.stock,p.memory,p.level_zone,p.climax,*p.stage.values()]}


def attributes(p):
    return [[c.uid,c.pos,c.power(),c.level(),c.soul(),c.cost(),len(c.static_grants),
             len(c.timed_grants),c.marker_count] for c in p.all_stage_cards()]


def transfer(zones, moves, uid, src, dst, bottom=False):
    need(uid in zones[src], "missing source")
    zones[src].remove(uid)
    zones[dst].insert(0 if bottom else len(zones[dst]),uid)
    moves.append([uid,src,dst])


def pick(options, minimum, requests, position, label):
    if not options:
        need(minimum == 0, "no mandatory target")
        return []
    if len(options) == minimum == 1:
        return options
    need(requests, "missing choice")
    r = requests.pop(0)
    need(r["pc"] == position and r["t"] == "choose" and r["meta"] == label
         and r["uids"] == options and r["amt"] == 1 and r["opt"] is (minimum == 0), "target domain")
    a = r["answer"]
    need(type(a) is list and minimum <= len(a) <= 1 and
         all(type(i) is int and 0 <= i < len(options) for i in a), "choice index")
    return [options[i] for i in a]


def prove(tx):
    need(tx["returned"] and not tx["children"] and not tx["unsupported"] and not tx["parent"],
         "incomplete parent")
    need(tx["ability"] is not None and tx["owner"] == tx["source_owner"], "ability identity")
    requests = tx["requests"][:]
    need(len(set(r["seq"] for r in requests)) == len(requests) and
         all(r["tx"] == tx["id"] and r["seat"] == tx["owner"] and r["episode"] == tx["episode"]
             for r in requests), "teacher ownership")
    zones = {k:v[:] for k,v in tx["before"].items()}
    moves = []
    body = tx["body"]
    paid = re.fullmatch(r"PayCost SendFromWaitingRoomToBottom 1 Clock HasTrait ([^ &]+)",body[0])
    wr = tx["wr"]
    need(all(c["owner"] == tx["owner"] for c in wr) and [c["uid"] for c in wr] == zones["wr"],
         "waiting room identity")
    if paid and body[1:] == ["{","TargetTop Deck 1","MoveCard Stock","}"]:
        need(tx["kind"]=="Auto" and tx["arg"]=="OnPlay" and tx["from_auto"]
             and tx["played"] and tx["stage"] and tx["act"] is None, "on play")
        traits = set(paid[1].split("|"))
        eligible = [c for c in wr if traits.intersection(c["traits"])]
        need(all(c["cat"]=="Character" for c in eligible), "trait type")
        options = [c["uid"] for c in eligible]
        accepted = False
        if options:
            need(requests,"missing confirmation")
            q = requests.pop(0)
            need(q["opt"]==1 and q["t"]=="yesno" and q["pc"]==0 and type(q["answer"]) is bool and
                 q["source"]==tx["source"] and q["meta"]=="Pay "+body[0][8:]+"?", "confirmation")
            accepted = q["answer"]
        targets = [tx["source"]]
        if accepted:
            need(len(zones["clock"]) < 6 and len(zones["deck"]) > 1, "level or refresh")
            uid, = pick(options,1,requests,0,"Pay: select a card")
            transfer(zones,moves,uid,"wr","clock",True)
            targets = [zones["deck"][-1]]
            transfer(zones,moves,targets[0],"deck","stock")
        need(tx["path"] == ([0,2,3] if accepted else [0]) and tx["paid"] == [accepted],
             "payment branch")
        proof = "optional bottom clock and top stock"
    elif tx["kind"]=="Trigger":
        icon = tx["ability"]
        need(icon in ("Focus","Door","Gate") and tx["trigger_return"]
             and tx["trigger_located"] and body==TRIGGER_EFFECTS[icon] and not tx["paid"]
             and tx["path"]==list(range(len(body))), "trigger identity")
        if icon=="Focus":
            options = [c["uid"] for c in wr if c["cat"]=="Event" or
                       (c["cat"]=="Character" and c["cost"]==0)]
            label = "SearchWaitingRoom"
        else:
            category = "Character" if icon=="Door" else "Climax"
            options = [c["uid"] for c in wr if c["cat"]==category]
            label = "SearchLocationForTargets"
        targets = pick(options,0,requests,0,label)
        for uid in targets:
            transfer(zones,moves,uid,"wr","hand")
        proof = "waiting room to hand"
    elif len(body)==1 and body[0].startswith("SearchWaitingRoom ") and not tx["paid"]:
        clause = body[0].split(" ",1)[1]
        minimum = 0
        if clause.startswith("WaitingRoom 1 1 NameEquals "):
            need(tx["kind"]=="Act" and tx["act"] is not None, "act owner")
            names = clause.split("NameEquals ",1)[1].split("|")
            options = [c["uid"] for c in wr if c["name"] in names]
            minimum = 1
        else:
            raise ValueError("unknown filter")
        targets = pick(options,minimum,requests,0,"SearchWaitingRoom")
        for uid in targets:
            transfer(zones,moves,uid,"wr","hand")
        need(tx["path"]==[0], "search path")
        proof = "waiting room to hand"
    else:
        raise ValueError("unverified program")
    need(not requests and tx["targets"] == targets, "choice consumption")
    need(tx["moves"] == moves and zones == tx["after"] and tx["stats"] == tx["end_stats"],
         "state delta")
    return proof


def check_act(tx, rows):
    a = tx["act"]
    need(a is not None and a["source"] == tx["source"] and a["ability"]==tx["ability"]
         and a["cost"]=="1 SendSelf Memory" and a["activation"]=="CardPosition Stand"
         and not a["limit"] and a["pos"]=="Stand" and not a["markers"], "act identity")
    i = a["offset"]
    row = rows[i]
    need(row["episode"]==tx["episode"] and row["seat"]==tx["owner"] and
         row["answer"]==dict(kind="use_act",slot=a["slot"],uid=a["source"],ability=a["index"])
         and row["selected"][1]==a["source"] and row["selected"][5]==a["index"], "act request")
    z = {k:v[:] for k,v in a["before"].items()}
    moves = []
    need(z["stock"] and z[a["slot"]]==[a["source"]], "act resources")
    transfer(z,moves,z["stock"][-1],"stock","wr")
    transfer(z,moves,a["source"],a["slot"],"memory")
    need(z == tx["before"] and row["moves"][:2]==moves and tx["payment_moves"]==moves, "act payment")
    j = i+1+len(tx["requests"])
    need([q["seq"] for q in tx["requests"]]==list(range(i+1,j)) and j<len(rows)
         and rows[j]["t"]=="main_action" and rows[j]["seat"]==row["seat"]
         and rows[j]["turn"]==row["turn"] and rows[j]["zones"]==tx["after"]
         and rows[j]["menu"] and all(m[1]!=a["source"] for m in rows[j]["menu"])
         and [m for r in rows[i:j] for m in r["moves"]]==moves+tx["moves"], "act successor")
    return i


def settle(eng, rows, reasons):
    consumed = set()
    for tx in eng.programs:
        try:
            proof = prove(tx)
            ids = []
            for q in tx["requests"]:
                i = q["seq"]
                r = rows[i]
                need(i not in consumed and r["source"]=="fallback" and r["t"]==q["t"]
                     and r["answer"]==q["answer"] and r["parent"]==tx["id"], "reuse")
                ids.append(i)
            act = check_act(tx,rows) if tx["act"] is not None else None
            if act is not None:
                need(act not in consumed and not rows[act]["receipt"], "act reuse")
        except ValueError as exc:
            tx["gap"] = str(exc)
            continue
        tx["proof"] = proof
        for i in ids:
            r = rows[i]
            consumed.add(i)
            r.update(source="effect_teacher",receipt=True)
            reasons["unauthorized teacher: "+r["t"]] -= 1
            reasons["unverified successor: "+r["t"]] -= 1
        if act is not None:
            consumed.add(act)
            rows[act].update(receipt=True, parent=tx["id"])
            reasons["unverified successor: main_action"] -= 1
        eng.rule_audit[tx["obligation"]] -= 1
    for ledger in (reasons,eng.rule_audit):
        for key in list(ledger):
            need(ledger[key]>=0,"overconsumption")
            if not ledger[key]:
                del ledger[key]


class Observer:
    def begin(self, body, source, owner, kw, obligation):
        e = self.eng
        if not source or not body or kw.get("mode","active")!="active":
            return None
        matches = [i for i,b in enumerate(source.card.blocks) if b.body is body]
        act = e.pending_act if kw.get("payment") is not None else None
        index = act["ability"] if act else matches[0] if len(matches)==1 else None
        block = source.card.blocks[index] if index is not None else None
        if act and (not block or len(block.body)!=1 or not block.body[0].strip().startswith("SearchWaitingRoom NameEquals ")
                    or body != [block.body[0].strip().replace("SearchWaitingRoom ","SearchWaitingRoom WaitingRoom 1 1 ",1)]):
            index = None
        parent = e.stack[-1] if e.stack else None
        tx = dict(id=len(e.programs)+1,episode=e.episode,owner=owner.idx+1,source=source.uid,
                  source_owner=source.owner+1,card=source.id,ability=index,kind=block.label if block else "",
                  arg=block.arg if block else "",act=act,obligation=obligation,
                  payment_moves=e.gs.moves[act["start"]:] if act else [],from_auto=kw.get("from_auto",False),
                  stage=source.on_stage,played=source.played_from_hand_turn==e.gs.turn_no,
                  parent=parent["id"] if parent else None,children=[],body=[l.strip() for l in body],
                  requests=[],path=[],paid=[],before=area(owner),stats=attributes(owner),returned=False,
                  wr=[dict(uid=c.uid,owner=c.owner+1,cat=c.card.cat,name=c.card.name,
                           cost=c.cost(),traits=list(c.card.traits)) for c in owner.wr.cards])
        trigger = getattr(e,"icon",None)
        if trigger and trigger[0] is source and body is TRIGGER_EFFECTS.get(trigger[1]):
            tx.update(kind="Trigger",ability=trigger[1],trigger_return=False,
                      trigger_located=source.zone is e.gs.trigger_zone and trigger[1] in e.trigger_icons(source))
        if parent:
            parent["children"].append(tx["id"])
        e.programs.append(tx)
        return tx

    def command(self, i):
        if self.eng.stack and self.eng.stack[-1]:
            self.eng.stack[-1]["path"].append(i)

    def _pay_effect_cost(self, spec, ctx, optional, **kw):
        result = yield from super()._pay_effect_cost(spec,ctx,optional,**kw)
        if self.eng.stack and self.eng.stack[-1]:
            self.eng.stack[-1]["paid"].append(result)
        return result


def review_teachers(record):
    """Rebind each delegated decision to its unique originating call and observed return."""
    rows = record["rows"]
    episode = record["job"]["episode"]
    used, parents, pending = set(), set(), {}
    for tx in record.get("programs",()):
        parent = tx["id"]
        need(type(parent) is int and parent not in parents and tx["episode"]==episode, "parent identity")
        parents.add(parent)
        if "proof" not in tx:
            key = tx["obligation"]
            pending[key] = pending.get(key,0)+1
            continue
        need("gap" not in tx and tx["proof"]==prove(tx), "parent proof")
        if tx["act"] is not None:
            i = check_act(tx,rows)
            need(rows[i].get("parent")==parent and rows[i]["receipt"] is True, "act proof")
        indices = [q["seq"] for q in tx["requests"]]
        need(indices==sorted(indices), "request order")
        for q in tx["requests"]:
            i = q["seq"]
            need(type(i) is int and 0<=i<len(rows) and i not in used,"request reuse")
            used.add(i)
            row = rows[i]
            need(row["seq"]==i and row["episode"]==episode and row.get("parent")==parent
                 and row["source"]=="effect_teacher" and row["receipt"] is True, "teacher link")
            raw = row.get("effect_input")
            need(raw and raw["parent"]==parent and raw["source_uid"]==tx["source"]
                 and raw["pc"]==q["pc"] and q["pc"] in tx["path"]
                 and raw["seat"]==row["seat"]==q["seat"] and raw["t"]==row["t"]==q["t"]
                 and all(raw[k]==q[k] for k in ("meta","amt","opt","uids","source"))
                 and type(row["answer"]) is type(q["answer"]) and row["answer"]==q["answer"],
                 "teacher evidence")
        if indices:
            moves = [m for i in indices for m in rows[i]["moves"]]
            need(moves[:len(tx["moves"])]==tx["moves"], "teacher moves")
    need(used=={i for i,r in enumerate(rows) if r["source"]=="effect_teacher"}, "orphan teacher")
    need(all(record["rules"].get(k,0)>=n for k,n in pending.items()),"deleted program rejection")
