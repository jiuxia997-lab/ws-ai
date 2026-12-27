"""R179 public afterstates. No GameState clones, RNG or effect execution."""
from collections import Counter
import re

import numpy as np

VERSION = 1


def public_view(frame, eng, acts):
    """Whitelist only the acting player's visible modifiers. Never serialize eng."""
    player = eng.gs.players[frame["p"]-1]
    def mods(c):
        return dict(level=c.level(),power=c.power(),soul=c.soul(),cost=c.cost(),
                    attack=not c.bonus("cannot_attack"),move=not c.bonus("cannot_move"),
                    ignore=bool(c.bonus("ignore_color")))
    from state import STAGE_ORDER
    return dict(frame,visible_hand=[mods(c) for c in player.hand.cards],
        visible_stage=[mods(player.stage[s].top) if player.stage[s].size else None for s in STAGE_ORDER],
        legal_costs=[(act.card or {}).get("co") for act in acts])


def payment(item,printed,visible,stock):
    """Stock range, exact flag, extra costs and unresolved choices."""
    kind = item["kind"]
    if kind in ("play_char","play_event"):
        return (0,stock,0,0,0,0,1) if visible is None else (visible,visible,1,0,0,0,0)
    if kind not in ("use_act","hand_action"):
        return 0,0,1,0,0,0,0
    cost = ((item.get("ability") or {}).get("semantic") or {}).get("cost")
    if cost is None or any(t in cost for t in ("|||"," OR ","/")):
        return 0,stock,0,0,0,0,1
    first,_,tail = cost.partition(" ")
    n,extra = (int(first),tail) if first.isdecimal() else (0,cost)
    rest = sacrifice = discard = unknown = 0
    for part in extra.split("&&&"):
        part = part.strip()
        if part=="RestSelf":
            rest = 1
        elif part=="SendSelf WaitingRoom":
            sacrifice = 1
        elif re.fullmatch(r"Discard [0-9]+ Any",part):
            discard += int(part.split()[1])
        elif part:
            unknown = 1
    return n,n,1,rest,sacrifice,discard,int(bool(unknown or discard))


def afterstates(frame,db):
    """Return four independently ablatable blocks indexed by the legal menu."""
    me,op = frame["me"],frame["op"]
    typ,actions = frame["t"],frame["actions"]
    hand_ids = list(me.get("hand",[]))
    hand_ids = [x.get("id","") if isinstance(x,dict) else x for x in hand_ids]
    slots = list(me["stage"])
    poses = list(me.get("stage_pos") or [None]*5)
    stats = me.get("stage_stats") or [None]*5
    facing = frame.get("arena",{}).get("facing") or [None]*5
    def card(cid):
        obj = db.get(cid) if cid else None
        return obj if obj and obj.name else None
    def describe(cid,mods=None,stat=None):
        c = card(cid)
        attrs = mods or {}
        return (attrs.get("level",stat[0] if stat else c.level if c else 0),
                attrs.get("power",stat[1] if stat else c.power if c else 0),
                attrs.get("soul",stat[2] if stat else c.soul if c else 0),
                attrs.get("cost",c.cost if c else 0),attrs.get("attack",True),
                attrs.get("move",True),attrs.get("ignore",False),
                c.color[:1] if c else "", c.cat if c else "",
                bool(c and c.combo),sum(b.label=="Cont" for b in c.blocks) if c else 0,
                sum(b.label=="Act" for b in c.blocks) if c else 0,
                bool(c),bool(mods),bool(cid))
    hands = [describe(cid,m) for cid,m in zip(hand_ids,frame.get("visible_hand",[None]*len(hand_ids)),strict=True)]
    board = [describe(cid,m,s) for cid,m,s in zip(slots,frame.get("visible_stage",[None]*5),stats,strict=True)]
    empty = describe("")
    colors = {c.color[:1] for cid in me.get("lv_cards",[])+me.get("clk_cards",[]) if (c:=card(cid))}
    stock = me["stk"]
    def resources(hand,st,lv,cols):
        usable = [v for v in hand if v[12] and v[0]<=lv and v[3]<=st and
                  (v[6] or v[7] in cols or (v[0]<=0 and v[8]!="Climax"))]
        return [len(hand),st,lv,len(cols),len(usable),sum(v[8]=="Character" for v in usable),
                sum(v[8]=="Event" for v in usable),sum(v[8]=="Climax" for v in hand),
                sum(v[9] for v in hand),sum(v[3] for v in hand),sum(not v[12] for v in hand),
                sum(v[8]=="Character" and v[0]==0 for v in hand),
                sum(v[3]<=st for v in hand),sum(v[1] for v in usable)/10000]
    def geometry(b,pos):
        front = sum(x[-1] for x in b[:3])
        free = sum(not x[-1] for x in b)
        ready = [i for i in range(3) if b[i][-1] and pos[i]==0 and b[i][4]]
        movable = sum(x[-1] and x[5] for x in b)
        pairs = [(i,j) for i,j in ((0,3),(1,3),(1,4),(2,4)) if b[i][-1] and b[j][-1]]
        margins = [(b[i][1]-facing[i][1])/10000 for i in ready if facing[i]]
        return [front,5-free-front,free,3-front,len(ready),pos.count(1),pos.count(2),
                sum(b[i][2] for i in ready),sum(b[i][1] for i in ready)/10000,
                movable*max(0,movable+free-1),sum(v[11] for v in b),sum(v[9] for v in b),
                len(margins),sum(margins),sum(m>=0 for m in margins),
                len(pairs),sum(b[j][10] for i,j in pairs),sum(v[10] for v in b),
                sum(b[i][1] for i,j in pairs)/10000]
    before = resources(hands,stock,me["lv"],colors)
    geom = geometry(board,poses)
    def transition(x,y):
        return list(x)+list(y)+[b-a for a,b in zip(x,y)]
    out = dict(resources=[],replacement=[],position=[],support=[])
    for k,(act,raw) in enumerate(zip(actions,frame["cards"],strict=True)):
        kind = act["kind"]
        play = kind=="play_char"
        clock = typ=="clock" and not act.get("skip")
        src = act.get("slot",-1)
        cid = (raw or {}).get("id")
        hand = hands.copy()
        take = play or clock or kind=="play_event" or (typ=="climax_play" and not act.get("skip"))
        index = hand_ids.index(cid) if take and cid in hand_ids else None
        # Instance equality disambiguates copies. Never encode the UID itself.
        uids = frame.get("hand_uids",[])
        uid = act.get("instance") if act.get("instance") is not None else act.get("target")
        if take and uid is not None and uid in uids and uids.index(uid)<len(hand):
            index = uids.index(uid)
        incoming = hand.pop(index) if index is not None else describe(cid)
        charge = frame.get("legal_costs",[None]*len(actions))[k]
        if charge is None and incoming[13]:
            charge = incoming[3]
        lo,hi,exact,rest,sac,discard,unresolved = payment(act,incoming[3],charge,stock)
        b,pos = board.copy(),poses.copy()
        prior = board[src] if isinstance(src,int) and 0<=src<5 else empty
        if play:
            b[src],pos[src] = incoming,0
        elif kind=="move":
            dst = act["destination"]
            b[src],b[dst] = b[dst],b[src]
            pos[src],pos[dst] = pos[dst],pos[src]
        elif kind=="use_act":
            if rest:
                pos[src] = 1
            if sac:
                b[src],pos[src] = empty,None
        cols = colors|{incoming[7]} if clock and incoming[7] else colors
        level_up = clock and me["clk"]==6
        after = resources(hand,stock-lo,me["lv"]+int(level_up),cols)
        post = geometry(b,pos)
        # Snapshot immediately after visible payment or placement, before any triggers.
        out["resources"].append(transition(before,after)+[lo,hi,exact,stock-hi,rest,sac,discard,
            unresolved,me["hnd"]-int(take)-discard,me["clk"],7-me["clk"]-int(clock),level_up,
            clock,2*int(clock),me["dk"]<=2,clock and incoming[7] not in colors,
            hand_ids.count(cid),sum(x[7]==incoming[7] for x in hand),
            incoming[3],incoming[9],incoming[12],take and index is None,
            me["wr"]+lo+int(sac)+int(play and prior[-1]),kind=="pass",
            bool(clock or unresolved or kind in ("play_event","use_act","hand_action") or play),
            "lv_cards" in me and "clk_cards" in me, "visible_hand" in frame])
        out["replacement"].append([play,play and not prior[-1],play and prior[-1],
            prior[0],prior[1]/10000,prior[2],prior[9],prior[10],prior[11],prior[12],
            (incoming[0]-prior[0])*play,(incoming[1]-prior[1])*play/10000,
            (incoming[2]-prior[2])*play,play and prior[-1] and src<3 and poses[src]==0,
            play and prior[9] and not incoming[9],play and incoming[9]])
        attack = typ=="attack_mode"
        foe = facing[src] if attack and isinstance(src,int) and 0<=src<3 else None
        out["position"].append(transition(geom[:15],post[:15])+[
            kind=="move",post==geom,kind=="pass",me.get("stage_pos") is not None,
            "visible_stage" in frame,attack,bool(foe),
            (prior[1]-foe[1])/10000 if foe else 0,foe[0] if foe else 0,
            max(0,prior[2]+int(kind=="direct")-(foe[0] if foe and kind=="side" else 0)),
            op["hnd"],op["stk"],op["lv"],attack and op["hnd"]>0])
        out["support"].append(transition(geom[15:],post[15:])+[
            bool(geom[17] or post[17]),any(v[-1] and not v[12] for v in b),
            sum(v[11] for v in b if v[-1]),sum(a["kind"]=="use_act" for a in actions)])
    for name,values in out.items():
        x = np.asarray(values,dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError("non-finite public feature")
        out[name] = x
    return out
