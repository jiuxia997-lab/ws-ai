"""Visible five-slot before/after interactions. No rollout or trigger execution."""
import re
import numpy as np
from continuous_gate import numeric

MIRROR = (2,1,0,4,3)
ASSIST = {3:(0,1),4:(1,2)}


def support(src,dst,source,target,level):
    """Resolve public static edges. Unsupported conditions stay marked unknown."""
    if not source or not target or src==dst:
        return 0,0,0
    count,power,unknown = 0,0,0
    for block in source.blocks:
        if block.label!="Cont" or block.arg not in ("Assist","GiveAll"):
            continue
        if block.arg=="Assist" and dst not in ASSIST.get(src,()):
            continue
        lines = tuple(s.strip() for s in block.body if s.strip())
        if lines[:4]==("If MyTurn","{","SetXValue ThatCardsLevel","MultiplyXValue 1000") and lines[4:]==("GainPower X","}"):
            count+=1
            power+=level*1000
            continue
        # A following granted effect is not a numerical power modifier.
        if "GainEffect" in lines:
            lines = lines[:lines.index("GainEffect")]
            unknown+=1
        ops = numeric(lines)
        if not ops:
            unknown+=1
            continue
        active = [True]
        hit = False
        for _,depth,key,value in ops:
            if key=="if":
                trait = re.fullmatch(r"(?:Other && )?HasTrait (.+)",value)
                if trait:
                    flag = bool(set(trait[1].split("|")) & set(target.traits))
                elif value.startswith("NameEquals "):
                    flag = target.name==value[11:]
                elif value in ("MyTurn","Other","OpponentsTurn"):
                    flag = value!="OpponentsTurn"
                else:
                    unknown+=1
                    flag = False
                active = active[:depth+1]+[active[depth] and flag]
            elif key=="power" and active[depth]:
                power+=value
                hit=True
        count+=int(hit)
    return count,power/10000,unknown


def spatial(frame,ids,db):
    me = frame["me"]
    board = list(zip(me["stage"],frame["visible_stage"],me["stage_pos"],strict=True))
    def card(cid):
        return db.get(cid) if cid else None
    def view(b):
        result = []
        for i,(cid,m,pos) in enumerate(b):
            j = MIRROR[i]
            enemy = frame["foes"][j]
            foe = enemy or {}
            attrs = m or {}
            ready = bool(cid and i<3 and pos==0 and attrs.get("attack",True))
            power = attrs.get("power",0)/10000
            margin = power-foe.get("power",0)/10000
            edges = [support(k,i,card(other),card(cid),attrs.get("level",0))
                     for k,(other,_,_) in enumerate(b)]
            result.append([int(i==s) for s in range(5)]+[i<3,bool(cid),power,
                attrs.get("level",0),attrs.get("soul",0),ready,pos==1,pos==2,
                bool(enemy),foe.get("power",0)/10000,foe.get("level",0),foe.get("soul",0),
                margin if ready and enemy else 0,ready and not enemy,
                ready and bool(enemy) and margin>=0]+[v for edge in edges for v in edge])
        return np.asarray(result,np.float32)
    before = view(board)
    rows,cards = [],[]
    for idx in ids:
        a = frame["actions"][idx]
        src,dst = a.get("slot"),a.get("destination")
        raw = frame["cards"][idx]
        cid = (raw or {}).get("id","") if isinstance(raw,dict) else raw
        b = board.copy()
        if a["kind"]=="play_char":
            uid = a["instance"]
            uids = frame.get("hand_uids",[])
            if uid is not None and uid in uids:
                m = frame["visible_hand"][uids.index(uid)]
            else:
                c = card(cid)
                m = dict(level=c.level,power=c.power,soul=c.soul) if c else {}
            b[src] = (cid,m,0)
        elif a["kind"]=="move":
            b[src],b[dst] = b[dst],b[src]
            cid = board[src][0]
        after = view(b) if b!=board else before
        marks = np.asarray([[i==src,i==dst] for i in range(5)],np.float32)
        rows.append(np.column_stack((before,after,after-before,marks)))
        cards.append(cid or "")
    return np.stack(rows),cards
