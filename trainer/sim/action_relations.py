"""R178 v1. Public geometry and immediate resource deltas, never a rollout."""
import numpy as np


def relations(frame, db):
    """Accept either native or simulation wire projections. Unknown effects are masked."""
    me,op = frame["me"],frame["op"]
    stage = list(me["stage"])
    pos = me.get("stage_pos") or [None]*5
    stats = me.get("stage_stats") or [None]*5
    facing = frame.get("arena",{}).get("facing") or [None]*5
    last = (frame.get("sync") or {}).get("last")
    kind = frame["t"]
    acts = frame["actions"]
    def lookup(cid):
        card = db.get(cid) if cid else None
        return card if card and card.name else None
    defs = [lookup(x) for x in stage]
    def tags(card,word):
        return int(bool(card and any(word in (str(b.label)+" "+str(b.arg)).lower() for b in card.blocks)))
    def geometry(board,positions):
        occupied = [bool(x) for x in board]
        front = sum(occupied[:3])
        ready = sum(bool(board[i]) and positions[i]==0 for i in range(3))
        # Adjacent support geometry only, not a claim that a bonus resolves.
        links = sum(occupied[i] and occupied[j] for i,j in ((0,3),(1,3),(1,4),(2,4)))
        return front,sum(occupied[3:]),ready,links
    front,back,ready,links = geometry(stage,pos)
    known = all(not cid or p is not None for cid,p in zip(stage,pos))
    colors = {c.color[:1] for cid in me.get("lv_cards",[])+me.get("clk_cards",[])
              if (c:=lookup(cid))}
    modes = {x["kind"] for x in acts}
    rows = []
    for item,raw in zip(acts,frame["cards"],strict=True):
        raw = raw or {}
        cid = raw.get("id")
        card = lookup(cid)
        typ = item["kind"]
        skip = bool(item.get("skip") or typ=="pass")
        move,play = typ=="move",typ=="play_char"
        cost = card.cost if card else 0
        clock = kind=="clock" and not skip
        climax = kind=="climax_play" and not skip
        attack = kind in ("attack_mode","attack_choice") and not skip
        use = typ in ("play_event","play_char")
        board,positions = stage.copy(),list(pos)
        src = item.get("slot",-1)
        slot = item["destination"] if move else src
        valid_slot = isinstance(slot,int) and 0<=slot<5
        if move:
            board[src],board[slot] = board[slot],board[src]
            positions[src],positions[slot] = positions[slot],positions[src]
        if play:
            board[slot],positions[slot] = cid,0
        after = geometry(board,positions)
        occupant = stats[slot] if valid_slot else None
        foe = facing[slot] if valid_slot else None
        power = raw.get("pw",0) or 0
        margin = power-foe[1] if foe else 0
        soul = stats[src][2] if attack and valid_slot and stats[src] else 0
        frontal = typ in ("front","frontal")
        side,direct = typ=="side",typ=="direct"
        hand = -int(use or clock or climax)
        spend = cost if use else 0
        reverse = bool(move and last and {src,slot}=={last["from"],last["to"]})
        combo = sum(bool(c and c.combo and card and c.combo in (card.id,card.name)) for c in defs)
        # Printed costs and pre-trigger estimates. Do not infer hidden backup cards.
        rows.append([skip,play,move,typ=="use_act",typ=="play_event",clock,climax,
            attack,frontal,side,direct,card is not None,cost/4,power/12000,
            raw.get("lv",0)/4,bool(card and card.is_climax),tags(card,"attack"),
            bool(card and card.backup_power),bool(card and card.trigger),
            hand,(me["hnd"]+hand)/12,spend/4,(me["stk"]-spend)/15,
            not use or card is not None,typ not in ("use_act","hand_action"),
            me["lv"]/4,me["clk"]/7,(7-me["clk"]-int(clock))/7,clock and me["clk"]==6,
            int(clock)*2,me["dk"]<=2, "lv_cards" in me and "clk_cards" in me,
            bool(clock and card and card.color[:1] not in colors),len(colors)/4,
            front,back,ready,links,known,pos[:3].count(1),pos[:3].count(2),
            *[v-u for u,v in zip((front,back,ready,links),after)],
            valid_slot,valid_slot and slot<3,valid_slot and not stage[slot],
            bool(play and stage[slot]),bool(occupant),occupant[1]/12000 if occupant else 0,
            reverse,move and src<3,move and slot<3,move and after==(front,back,ready,links),
            bool(foe),foe[0]/4 if foe else 0,margin/12000,margin>0,margin<0,
            bool(foe and margin==0),climax*ready,climax*combo,any(c and c.combo for c in defs),
            sum(tags(c,"attack") for c in defs[:3]),int(climax)*front,
            max(0,ready-int(attack)),soul,attack and valid_slot and bool(stats[src]),
            max(0,soul+int(direct)-(foe[0] if side and foe else 0)),
            bool(frontal and foe and margin>=0),bool(frontal and foe and margin<=0),
            bool(modes & {"front","frontal"}),"side" in modes,"direct" in modes,
            op["stk"]/15,op["hnd"]/12,op["lv"]/4,(7-op["clk"])/7,
            int(frontal)*int(op["hnd"]>0),int(attack),int(not skip and not move)])
    x = np.asarray(rows,dtype=np.float32)
    stop = x[x[:,0]>0]
    baseline = stop.mean(0) if len(stop) else x.mean(0)
    result = np.concatenate((x,x-x.mean(0),x-baseline),axis=1)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite relation")
    return result
