"""R36 frozen offline extraction. python -B tools/main_round36.py . ROOT FRESH_OUT"""
import json
import math
import time
from collections import Counter, defaultdict
from hashlib import sha256

import main_round35 as old
from main_round35 import (r, p, replay, native_arena, torch, base, out, g, need, sha,
                          emit, split, read, stage, PLAY, PASS, MOVE)

root=base/"r36"


def history():
    old.protect()
    path=base/"r35/verified/main.jsonl"
    need(sha(path)=="fd1e0dbded723713d377c67968f82e0befb55173c418776c561b668263328203" and
         sha(base/"r35/R35-audit.zip")=="972015fc939aac2dfcc6373604e76de847f650a8b7b58f06814ef9d7314caa17","R35")
    paired=read(path)
    original=read(r.OLD/"levels.jsonl")+read(old.old/"attacks.jsonl")+paired
    old.identity(original)
    need(len(original)==1191 and sum(x["split"]=="train" for x in original)==880,"history")
    refs={i["game"]:i for i in json.loads((base/"r35/dependencies.json").read_bytes())["historical"]}
    for a,e in zip(paired[::2],paired[1::2],strict=True):
        ref=refs[a["game"]]
        q=(r.repo if ref["prior"] else base)/ref["directory"]/"native_replay.jsonl"
        need(sha(q)==a["tape"]==e["tape"],"tape")
        chain=read(q)[a["seq"]-1:e["seq"]]
        u=a["uid"]
        actions=[x.get("decision") for x in chain[1:-1]]
        ok=(chain[0]["answer"]==a["answer"] and chain[-1]["answer"]==e["answer"] and
            all(x["turn"]==1 and x["seat"]==a["seat"] and x["phase"]=="Main" for x in chain) and
            all(stage(x)["stage"][a["slot"]]["cards"]==[u] for x in chain[1:]))
        if actions==["yesno","choose","choose"]:
            _,ask,discard,select,end=chain
            d=discard["answer"][0]
            ok &= (ask["detail"]["source"]==select["detail"]["source"]==u and ask["answer"] and
                   d in stage(discard)["hand"] and d in stage(select)["wr"] and
                   all(t in stage(end)["hand"] for t in select["answer"]))
        elif actions==["choose","deck_reorder"]:
            _,choose,reorder,end=chain
            ok &= (choose["detail"]["source"]==u and stage(choose)["scry"]==choose["answer"]
                   and reorder["detail"]["deck_after"]==stage(end)["deck"] and not stage(end)["scry"])
        elif actions==["yesno"]:
            ask=chain[1]
            ok &= (ask["detail"].get("scry") in stage(ask)["scry"] and
                   ask["detail"].get("source")==u)
        elif actions:
            ok=False
        emit("old.jsonl",dict(batch=a["batch"],seq=a["seq"],uid=u,events=actions,ok=ok,split=a["split"]))
    return original


def windows(log,job):
    groups=defaultdict(list)
    for i,line in enumerate((t.split(" V6PATH ")[1] for t in log.splitlines() if " V6PATH " in t),1):
        seed,ep,w,ticket,seat,seq,kind,*args=line.split()
        need((int(seed),ep,int(ticket))==(job["seed"],"1",i),"ticket")
        groups[int(w)].append(dict(ticket=i,seat=int(seat),seq=int(seq),kind=kind,args=args))
    need(groups and log.count("TEACHER_SEED ")==1,"seed")
    for w,events in groups.items():
        need(events[0]["kind"]=="begin" and events[0]["args"]==["AIVersion6"] and
             events[-1]["kind"]=="end" and len({t["seat"] for t in events})==1,"window")
        emit("paths.jsonl",dict(batch=job["name"],window=w,events=events))
    return groups


def visibility(events):
    reads=[t["args"] for t in events if t["kind"]=="read"]
    if any(area in {"deck","stock","otherDeck","otherHand","otherStock"} for area,_ in reads):
        return "B"
    callers={"<AIMainPhase>d__60.MoveNext","AIVersion6.GetPossibleAttackers",
             "AIVersion6.GetPotentialPowerSources","AIVersion6.ListEasilyAccessableCards"}
    if not reads or any(area!="hand" or fn not in callers for area,fn in reads) or any(
            t["kind"]=="unknown" for t in events):
        return "C"
    return "public"


def payment(me,new,cost,amount):
    need(cost==amount and 0<=cost<=len(me["stock"]),"amount")
    if cost:
        paid=me["stock"][-cost:][::-1]
        need(new["stock"]==me["stock"][:-cost] and new["wr"][-cost:]==paid,"stock")
        return paid
    return []


def extract(row,after,f,ids,context,events):
    r.check_frame(f)
    seq=row["seq"]
    kind,uid,slot,dest=p.canonical_action(row["answer"])
    need(f["next_state"]==after["seq"]==seq+1 and p.execution(row,after),"receipt")
    need(f["legal_count"]>1,"forced")
    need(kind in (PLAY,PASS),"move attribution")
    wire,uids=p.native_inputs(row,ids)
    s,c,menu=native_arena.project(wire)
    i=f["native_index"]
    need(len(menu)==f["legal_count"] and sorted(f["order"])==list(range(len(menu)))
         and f["order"][i]==f["python_index"] and (menu[i].kind,uids[i],menu[i].slot)==
         (kind,uid,slot) and dest is None,"candidate")
    need(sha256(s.numpy().tobytes()+c.numpy().tobytes()).hexdigest()==f["encoding_sha256"],"tensor")
    vocab=[model.card_lookup.get(ids[u],0) if u is not None else 0 for u in uids]
    need(all(v or a.kind==PASS for v,a in zip(vocab,menu)),"vocabulary")
    paid=[]
    me=stage(row)
    if kind==PLAY:
        place,=[j for j,t in enumerate(events) if t["seq"]==seq and t["kind"]=="place"]
        need(events[place]["args"]==[str(uid),slot] and events[place+1]["kind"]=="return" and
             events[place+1]["args"]==[str(uid)],"placement")
        prev=events[place-1]
        amount=int(prev["args"][0]) if prev["kind"]=="pay" and prev["seq"]==seq-1 else 0
        new=next(x for x in after["state"] if x["seat"]==row["seat"])
        paid=payment(me,new,menu[i].card["co"],amount)
        need(not me["stage"][slot]["cards"],"overplay")
    else:
        need(events[-1]["seq"]==seq and after["phase"] in ("Climax","Attack") and
             after["turn"]==row["turn"],"transition")
    return dict(context,session=wire["session"],episode=row["game"],seq=seq,turn=row["turn"],
        seat=row["seat"],source="AIVersion6.AIMainPhase",kind=kind,decision="main_action",
        answer=row["answer"],uid=uid,slot=slot,source_zone=menu[i].source,paid=paid,
        menu=wire["actions"],cards=wire["cards"],uids=uids,order=f["order"],index=i,ids=vocab,
        mask=[True]*len(menu),state=s.tolist(),candidates=c.tolist(),training_eligible=False,
        receipt=dict(seq=after["seq"],phase=after["phase"],state_hash=g.digest(after["state"])))


def collect(job):
    start=time.perf_counter()
    folder=base/job["name"]
    path=folder/"native_replay.jsonl"
    log=(folder/"ws_train.log").read_text(encoding="utf-8-sig")
    cfg=folder/"com.ws.train.cfg"
    fp=json.loads((folder/"fingerprints.json").read_text(encoding="utf-8-sig"))
    need(sha(cfg)==job["config"]==fp["config"].lower() and fp["plugin"].lower()==plan["plugin"]
         and fp["assembly"].lower()==plan["assembly"] and not fp["weights"],"frozen")
    r.source(log,cfg.read_text(encoding="utf-8-sig"))
    runs=replay.read_tape(path)
    rows=runs[1]
    gid=p.game_id(rows)
    names=[job["one"],job["two"]]
    for i,k in enumerate(names,1):
        need(fp["p"+str(i)].lower()==plan["decks"][k] and Counter(decks[k])==
             Counter(t["id"] for t in rows[0]["cards"] if t["owner"]==i),"deck")
    need(rows[0]["first"]==job["first"] and gid not in seen,"game")
    seen.add(gid)
    ctx=dict(batch=job["name"],game=gid,tape=sha(path),decks=names,first=job["first"],split=split(gid),
             plugin=plan["plugin"],engine=meta["engine"],encoding=2,vocab=meta["vocab"])
    audit=replay.run_evidence(path,runs,"natural")
    result=replay.compare_game(db,1,rows,tape_type=p.CardParityTape)
    emit("replays.jsonl",dict(batch=job["name"],audit=audit,replay=result))
    diff=result["first_difference"]
    frames={f["seq"]:f for f in result["frames"]+result["card_frames"]}
    strict=strict_run(diff,audit["errors"],rows[-1]["type"])
    groups=windows(log,job)
    # Any seat's counter fault invalidates the process, including its earlier frames.
    damaged="COUNTER_NULL" in log
    boundary=max((int(t.split(" V6PATH ")[1].split()[5]) for t in
                  log.split("COUNTER_NULL")[0].splitlines() if " V6PATH " in t),default=0)
    ids={t["uid"]:t["id"] for t in rows[0]["cards"]}
    blocked=False
    decisions=Counter()
    for j,row in enumerate(rows):
        seq=row["seq"]
        f=frames.get(seq,{})
        if f.get("inferred") or f.get("execution") is False or (
                "native_index" in f and not f.get("execution")) or (
                diff and seq>=(diff.get("native_location") or {}).get("seq",0)):
            blocked=True
        if row["type"]!="decision":
            continue
        decisions[row["decision"]]+=1
        if row["decision"]!="main_action":
            continue
        rec=dict(batch=job["name"],seq=seq,turn=row["turn"],seat=row["seat"],kind=row["answer"]["kind"],
                 choices=f.get("kinds"),strict=strict,blocked=blocked,designated=row["seat"]==job["seat"])
        try:
            w,=[k for k,t in groups.items() if t[0]["seq"]<seq<=t[-1]["seq"]]
            events=groups[w]
            tag=visibility(events)
            rec.update(window=w,visibility=tag)
            need(events[0]["seat"]==row["seat"] and w==row["turn"],"window")
            need(not damaged or seq<=boundary,"after fault")
            need(not blocked,"prefix")
            need(tag=="public","hidden" if tag=="B" else "unknown")
            need(not any(x.get("decision") not in (None,"main_action") for x in
                         rows[events[0]["seq"]:j]),"nested path")
            counts=Counter(t["kind"] for t in events)
            need(w==1 or counts["GetPossibleAttackers"]==counts["ListEasilyAccessableCards"]>0,"planner")
            sample=extract(row,rows[j+1],f,ids,dict(ctx,window=w,designated=rec["designated"]),events)
        except (ValueError,KeyError) as e:
            rec["reason"]=str(e)
        else:
            rec["reason"]="accepted" if strict else "local only"
            emit("main.jsonl" if strict else "isolated.jsonl",dict(sample,seal=g.digest(sample)))
        emit("ledger.jsonl",rec)
    emit("games.jsonl",dict(ctx,decisions=decisions,strict=strict,first_diff=diff,errors=audit["errors"],
         winner=rows[-1].get("winner"),windows=len(groups),seconds=time.perf_counter()-start))


def strict_run(diff,errors,winner):
    return not diff and not errors and winner=="winner"


def verify_controls():
    def reject(fn,*args):
        try:
            fn(*args)
        except ValueError:
            return
        raise AssertionError(fn)
    need(not strict_run(None,["counter_exception"],"winner") and
         not strict_run(None,[],"decision") and not strict_run({"kind":"swap"},[],"winner"),"isolation")
    for zone in ("otherHand","deck","stock","otherDeck"):
        need(visibility([dict(kind="read",args=[zone,"AIVersion6.GetPossibleAttackers"])])=="B","restricted")
    need(visibility([dict(kind="read",args=["hand","unknown"])])=="C","unknown")
    reject(r.check_frame,dict(inferred=True))
    reject(r.check_frame,dict(execution=False))
    reject(r.check_frame,dict(execution=True,mask_checked=False))
    reject(payment,dict(stock=[1,2]),dict(stock=[2],wr=[1]),1,1)
    reject(payment,dict(stock=[1,2]),dict(stock=[1],wr=[2]),1,2)
    need(payment(dict(stock=[1,2]),dict(stock=[],wr=[2,1]),2,2)==[2,1],"order")
    normalized=[]
    for name in ["r36probeA","r36probeB"]:
        data=read(base/name/"native_replay.jsonl")
        need(data[0]["directed"] and data[-1]["type"]=="winner","control")
        sid=next(x["menu"]["wire"]["session"] for x in data if x.get("decision")=="main_action")
        normalized.append(json.dumps(data,sort_keys=True).replace(sid,"SESSION"))
    need(normalized[0]==normalized[1],"observer drift")


@torch.inference_mode()
def evaluate():
    samples=read(out/"main.jsonl") if (out/"main.jsonl").exists() else []
    old.identity(original+samples)
    if not samples:
        return
    for name,path,digest in [
        ("R19",None,"001cd99c274aa7e61a43ffd156e3e11728362429de58eb03ac7223f88df6b2bf"),
        ("R32","r32/isolated/step1.pt","d554226964ad6da904b3d1c3188ac7606b1c2d2fcf3ca01f9e9484812d5b2eed"),
        ("R34","r34/best.pt","4a8e52f41135a13e1b68a64120a75d55bf0c0f77da3bd968a81d99aa53f97e27")]:
        net=model
        if path:
            payload=torch.load(base/path,map_location="cpu",weights_only=True)
            need(payload["encoding"]==2 and payload["vocab"]==model.card_vocab,"model")
            net=r.arena.ArenaNet(payload["vocab"]).eval()
            net.load_state_dict(payload["model"])
        need(g.weights(net)==digest,"weights")
        groups=defaultdict(list)
        for x,z,ref,error in old.scores(net,samples):
            j=z.index(max(z))
            n=len(z)
            y=dict(game=x["game"],seq=x["seq"],split=x["split"],model=name,kind=x["kind"],
                   prediction=x["menu"][j]["kind"],scores=z,nll=ref,hit=int(j==x["index"]),
                   prob=math.exp(-ref),uniform=math.log(n),chance=1/n,error=error,
                   move_share=sum(k["kind"]==MOVE for k in x["menu"])/n)
            axes=dict(all="*",kind=x["kind"],deck=x["decks"][x["seat"]-1],seat=x["seat"],
                      first=x["first"]==x["seat"],stage=min(3,x["turn"]),turn=x["turn"],paid=bool(x["paid"]),
                      ordinary=x["turn"]>1,designated=x["designated"],batch=x["batch"])
            for part in ("all",x["split"]):
                for k,v in axes.items():
                    groups[part,k,v].append(y)
            emit("scores.jsonl",y)
        for key,ys in groups.items():
            emit("metrics.jsonl",dict(model=name,group=key,predictions=dict(Counter(t["prediction"] for t in ys)),
                 sizes=dict(Counter(len(t["scores"]) for t in ys)),**old.rates(ys)))
        need(g.weights(net)==digest,"drift")
    old.protect()
    emit("checks.jsonl",dict(source=sha(r.Path(__file__)),meta=meta,dataset=sha(out/"main.jsonl"),
                             original=len(original),new=len(samples),training_eligible=False))


if __name__=="__main__":
    out.mkdir()
    need(sha(root/"plan.json")=="c2883d45d9ea17958ee8bded253135aa19c811fa0fe6774498f52701137276ec","plan")
    plan=json.loads((root/"plan.json").read_bytes())
    verify_controls()
    original=history()
    seen={x["game"] for x in original}
    db,decks,model,meta=r.inputs()
    for job in plan["jobs"]:
        collect(job)
    evaluate()
