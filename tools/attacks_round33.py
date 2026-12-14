"""R33 offline only. python -B tools/attacks_round33.py REPO RUN_ROOT NEW_OUT"""
import csv
import json
import math
import re
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import levels_round31 as bc
from audit_round27 import repo,base,out,inputs,g,torch,arena
from levels_round31 import parity,replay,need,sha,split

MODE,CHOICE="attack_mode","attack_choice"
OLD=base/"r31/final"
EXTRA={f"r12run{i}" for i in (2,3,6,7,8,9)}|{"r15run7","r15run8"}


def emit(file,x):
    with (out/file).open("ab") as stream:
        stream.write(g.canonical(x)+b"\n")


def source(log,cfg):
    roles=re.findall(r"AI_INITIALIZED game=1 player=(\d) policy=(\w+)",log)
    need(sorted(roles)==[("1","AIVersion6"),("2","AIVersion6")] and
         all(log.count("OFFLINE_DECK_V6 player="+s)==1 for s in "12")
         and "ArenaSeat = 0" in cfg and "OfflineDeckV6 = true" in cfg,"source")


def check_frame(f):
    need(not f.get("inferred"),"prefix")
    need(f.get("execution") is True,"receipt")
    need(f.get("mask_checked") and not f.get("fallback_required") and
         f["portable_count"]==f["legal_count"] and "native_index" in f,"menu")


def declaration(choice,mode,rest):
    need(len(choice["answer"])==1 and choice["options"].count(choice["answer"][0])==1,"actor")
    actor=choice["answer"][0]
    need(rest.get("name")=="attack_rest" and rest.get("actor")==actor and
         rest["seq"]==choice["seq"]+1+bool(mode) and
         all(choice[k]==rest[k] for k in ("turn","seat","phase","game")),"receipt")
    need(rest["mode"]==(mode["answer"] if mode else "direct"),"mode receipt")
    return actor


def projection(row,ids,mode):
    contract={"t":CHOICE}
    keys,tensors=parity.project_cards(row,ids,contract,mode_row=mode)
    # Discard all hidden identities and future information, then reproject.
    copies=deepcopy([row,mode])
    exposed=set(row["options"])
    for event in filter(None,copies):
        for p in event["state"]:
            for zone in ("deck","stock","hand"):
                p[zone]=[None]*len(p[zone])
            for slot in p["stage"].values():
                exposed.update(slot["cards"][-1:])
    k2,other=parity.project_cards(copies[0],{i:ids[i] for i in exposed},contract,mode_row=copies[1])
    need(keys==k2 and all(torch.equal(a,b) for a,b in zip(tensors,other)),"hidden")
    return keys,tensors


def sample(rows,idx,frames,ids,model,context,*,continuation=False):
    event=rows[idx]
    mode=event if event["decision"]==MODE else None
    start=idx-int(bool(mode))
    row=rows[start]
    need(row["decision"]==CHOICE and row["phase"]=="Attack","declaration")
    pair=rows[start+1] if rows[start+1].get("decision")==MODE else None
    rest=rows[start+1+int(bool(pair))]
    actor=declaration(row,pair,rest)
    for ev in filter(None,(row,pair)):
        f=frames.get(ev["seq"],{})
        check_frame(f)
        need(f.get("next_state")==rest["seq"],"receipt link")
    f=frames[event["seq"]]
    keys,(state,candidates)=projection(row,ids,mode)
    need(sha256(state.numpy().tobytes()+candidates.numpy().tobytes()).hexdigest()==f["encoding_sha256"],
         "encoding")
    index=f["native_index"]
    need(len(keys)==f["legal_count"] and sorted(f["order"])==list(range(len(keys)))
         and f["order"][index]==f["python_index"] and keys[index][0]==actor,"identity")
    pick=row["options"].index(actor)
    own,opp=[next(p for p in row["state"] if p["seat"]==s) for s in (row["seat"],3-row["seat"])]
    menu=row["menu"]
    ranks=[]
    defenders=[]
    for card,pos in zip(menu["cards"],menu["arena"]["slots"],strict=True):
        need(pos in (0,1,2),"front")
        # Mirror mapping is valid only for this screened no-GreatPerformance pool.
        zone=arena.STAGE_ORDER[2-pos]
        targets=opp["stage"][zone]["cards"][-1:]
        face=menu["arena"]["facing"][pos]
        need(bool(targets)==(face is not None),"facing")
        defenders.append([zone,targets[0] if targets else None])
        zero=not face or face[1]==0
        ranks.append(((2 if zero else 1) if card["lv"]>own["lv"] else 0,
                      int(opp["lv"]==3 and 7-len(opp["clock"])==card["so"]+int(zero))))
    zone,defender=defenders[pick]
    need((defender is None)==(rest["mode"]=="direct"),"target")
    if mode:
        need(set(mode["options"])=={"frontal","side"} and keys[index][-1]==mode["answer"],"modes")
        ties=None
    else:
        if continuation:
            need(len(row["options"])==1 and len(keys)==2 and index==0 and
                 tuple(keys[-1])==(None,None) and actor==row["options"][0],"continue versus stop")
        else:
            need(len(row["options"])>1,"single attacker")
        ties=[i for i,v in enumerate(ranks) if v==max(ranks)]
        need(index in ties,"priority")
    card_ids=[model.card_lookup.get(ids[k[0]],0) if k[0] is not None else 0 for k in keys]
    need(all(cid or k[0] is None for k,cid in zip(keys,card_ids)),"vocabulary")
    item=dict(context,seq=event["seq"],seat=row["seat"],turn=row["turn"],phase=row["phase"],
        decision=event["decision"],source="AIVersion6.AIAttackPhase",declaration=row["seq"],
        actor=actor,slot=keys[index][1],opposing_slot=zone,defender=defender,mode=rest["mode"],
        receipt=rest["seq"],answer=event["answer"],menu=keys,order=f["order"],ties=ties,
        index=index,mask=[True]*len(keys),state=state.tolist(),candidates=candidates.tolist(),
        ids=card_ids,training_eligible=False)
    return dict(item,seal=g.digest(item))


def scan(db,decks,model,meta):
    m=bc.handoff/"manifest-filtered.csv"
    need(sha(m)=="070da163f3a9d7cd7a121b69e8d095c6e3604d2fac6c634f032521b9ccadaaf0","archive")
    manifest={r["RelativePath"]:r["SHA256"].lower() for r in csv.DictReader(m.open(encoding="utf-8-sig"))}
    old={x["game"]:x for x in map(json.loads,(OLD/"screen.jsonl").read_bytes().splitlines())}
    inventory={}
    for x in map(json.loads,(OLD/"inventory.jsonl").read_bytes().splitlines()):
        p=Path(x["path"])
        if p.is_absolute() and p.parent.name in EXTRA:
            p=base/p.parent.name/p.name
        if not p.is_absolute():
            p=repo/p
        gid=x["games"][0][1]
        if gid not in inventory or p.parent.name in EXTRA or (
            gid in old and p.is_relative_to(bc.handoff) and (p.parent/"fingerprints.json").exists()):
            inventory[gid]=(p,x)
    need(len(inventory)==125,"inventory")
    for gid,(p,x) in inventory.items():
        label=old[gid]["batch"] if gid in old else p.parent.name
        info=dict(game=gid,batch=label,prior=gid in old,category=x["games"][0][3],roles=x["roles"],
                  tape=x["sha"])
        try:
            if not p.exists() or sha(p)!=x["sha"]:
                info["excluded"]="missing or changed"
                continue
            runs=replay.read_tape(p)
            rows=runs[1]
            need(len(runs)==1 and parity.game_id(rows)==gid,"game")
            info.update(menus=sum(bool(r.get("menu")) and r.get("decision")==CHOICE for r in rows),
                modes=sum(r.get("decision")==MODE and bool(r.get("answer")) for r in rows),
                rests=sum(r.get("name")=="attack_rest" for r in rows),
                main=sum(r.get("decision")=="main_action" for r in rows))
            folder=p.parent
            fp=folder/"fingerprints.json"
            stamp=json.loads(fp.read_text(encoding="utf-8-sig")) if fp.exists() else {}
            info.update(assembly=stamp.get("assembly"),plugin=stamp.get("plugin"),
                missing=[s for s in ("ws_train.log","LogOutput.log","unity-player.log","summary.json",
                    "com.ws.train.cfg","fingerprints.json") if not (folder/s).exists()])
            if gid not in old and label not in EXTRA:
                info["excluded"]="outside natural cohort"
                continue
            if gid in old and old[gid]["errors"]:
                info["excluded"]="quarantine"
                continue
            if gid not in old:
                report=repo/f"reports/native-parity-issue30/round{label[1:3]}.json"
                need(x["sha"] in report.read_text(encoding="utf8"),"unanchored")
            cfg=folder/"com.ws.train.cfg"
            if not cfg.exists() and label.startswith("r13-"):
                cfg=base/("r13run"+label[4:])/"com.ws.train.cfg"
            need(stamp["assembly"].lower()==bc.assembly and stamp["plugin"] and
                 sha(cfg)==stamp["config"].lower(),"version")
            files=[p,cfg,fp]+[folder/z for z in ("ws_train.log","unity-player.log","LogOutput.log","summary.json")]
            info["hashes"]={q.name:sha(q) for q in files}
            for q in files:
                if q.is_relative_to(bc.handoff):
                    need(info["hashes"][q.name]==manifest[q.relative_to(bc.handoff).as_posix()],"archive")
            need(replay.sample_class(runs)=="natural","source")
            source((folder/"ws_train.log").read_text(encoding="utf-8-sig"),cfg.read_text(encoding="utf-8-sig"))
            audit=replay.run_evidence(p,runs,"natural")
            if audit["errors"]:
                info.update(excluded="quarantine",errors=audit["errors"])
                continue
            names=[next(name for name,deck in decks.items() if Counter(deck)==
                   Counter(c["id"] for c in rows[0]["cards"] if c["owner"]==s)) for s in (1,2)]
            result=replay.compare_game(db,1,rows,tape_type=parity.CardParityTape)
            frames={f["seq"]:f for f in result["card_frames"]+result["frames"]}
            ids={c["uid"]:c["id"] for c in rows[0]["cards"]}
            info.update(first=result["first_difference"],decks=names,split=split(gid),
                main_compared=sum("native_index" in f for f in result["frames"]),
                formal_gap=sum(bool(f.get("formal_only") or f.get("offline_only")) for f in result["frames"]))
            context=dict(game=gid,batch=label,tape=x["sha"],decks=names,first=rows[0]["first"],split=split(gid),
                         engine=meta["engine"],encoding=2,vocab=meta["vocab"],plugin=stamp["plugin"])
            blocked=False
            for idx,row in enumerate(rows):
                seq=row["seq"]
                f=frames.get(seq,{})
                if f.get("inferred") or f.get("execution") is False or ("native_index" in f and not f.get("execution")) or (
                        info["first"] and seq>=(info["first"].get("seq") or 0)):
                    blocked=True
                if row.get("decision")=="level" and row.get("menu"):
                    rank=[(c["cat"]=="C",c["lv"]) for c in row["menu"]["cards"]]
                    emit("level_rank.jsonl",[gid,seq,[i for i,r in enumerate(rank) if r==min(rank)]])
                if row.get("decision")=="main_action":
                    emit("main.jsonl",dict(game=gid,seq=seq,answer=row.get("answer"),aligned="native_index" in f,
                         execution=f.get("execution"),fallback=f.get("fallback_required"),blocked=blocked))
                if row.get("decision") not in (MODE,CHOICE):
                    continue
                record=dict(batch=label,seq=seq,kind=row["decision"],seat=row["seat"],
                            compared="native_index" in f,answer=row["answer"])
                try:
                    need(not blocked,"prefix")
                    need(not info["first"] and rows[-1]["type"]=="winner","incomplete replay")
                    need(bool(row["answer"]),"end")
                    item=sample(rows,idx,frames,ids,model,context)
                except ValueError as exc:
                    record["reason"]=str(exc)
                else:
                    record["reason"]="accepted"
                    emit("attacks.jsonl",item)
                emit("ledger.jsonl",record)
        finally:
            emit("inventory.jsonl",info)


def read(name):
    return list(map(json.loads,(out/(name+".jsonl")).read_bytes().splitlines()))


def validate(items):
    seen=set()
    for r in items:
        key=r["game"],r["seq"]
        need(key not in seen,"duplicate")
        seen.add(key)
        need(r["split"]==split(key[0]),"split")
        need(r["source"]=="AIVersion6.AIAttackPhase","source")
        need(r["decision"] in (MODE,CHOICE) and r["phase"]=="Attack","hidden")
        need(0<=r["index"]<len(r["menu"]) and r["mask"]==[True]*len(r["menu"]),"menu")
        need(r["menu"][r["index"]][0]==r["actor"],"actor")
        need(r["receipt"] and r["receipt"]>key[1],"receipt")
        need(r["seal"]==g.digest({k:v for k,v in r.items() if k!="seal"}),"seal")


def rejects(reason,fn,*args):
    try:
        fn(*args)
    except ValueError as e:
        need(str(e)==reason,"wrong rejection")
        return
    raise AssertionError(reason)


@torch.inference_mode()
def evaluate(model,meta):
    inventory=read("inventory")
    need(len({r["game"] for r in inventory})==len(inventory)==125,"duplicate")
    need(g.digest({r["game"]:r["hashes"] for r in inventory if "hashes" in r})==
         "22902dbe642f13915bd6b404e4110ebb424fd54fadc7072345113a94f8749a5f","teacher cohort")
    raw=OLD/"levels.jsonl"
    need(sha(raw)=="d003264cbb7e6bc59e0276ae6094a4e19d98fd95ecfe5d4dabb08f586363e78e","levels")
    lines=raw.read_bytes().splitlines(keepends=True)
    old=list(map(json.loads,lines))
    for part,pin in zip(("train","validation"),(
        "a196e6c549902657afbd9fbaaa410621f934e8dab758d92911e7b4da18ef3f5d",
        "218fb7bc5f5a3ecb5849534d467502281c0b26a1cf194a15b7b2516bde8bce4a")):
        need(sha256(b"".join(l for l,x in zip(lines,old) if x["split"]==part)).hexdigest()==pin,"order")
    ranks={(gid,i):rank for gid,i,rank in read("level_rank")}
    attacks=read("attacks")
    validate(attacks)
    x=attacks[0]
    changes=dict(source=dict(source="RemoteAI"),hidden=dict(phase="Main"),actor=dict(actor=None),
                 receipt=dict(receipt=None),menu=dict(index=-1),seal=dict(ids=[]),
                 split=dict(split="validation" if x["split"]=="train" else "train"))
    for reason,change in changes.items():
        rejects(reason,validate,[dict(x,**change)])
    rejects("duplicate",validate,[x,x])
    rejects("prefix",check_frame,dict(inferred=True))
    rejects("receipt",check_frame,dict(execution=False))
    rejects("menu",check_frame,dict(execution=True,mask_checked=False))
    rejects("source",source,"","")
    samples=[dict(y,decision="level",ties=ranks[y["game"],y["seq"]]) for y in old]+attacks
    need(len({(r["game"],r["seq"]) for r in samples})==len(samples),"duplicate")
    need(all(not r["training_eligible"] and r["split"]==split(r["game"]) and
             r["engine"]==meta["engine"] and r["encoding"]==2 and r["vocab"]==meta["vocab"] and
             (r["ties"] is None or r["index"] in r["ties"]) for r in samples),"version")
    ck=base/"r32/isolated/step1.pt"
    frozen=sha(ck)
    need(frozen=="b3f6056ba42f469f8ef904b02c0655cd0cce711061a273d5365b8c80f1e8ca6b","R32")
    p=torch.load(ck,map_location="cpu",weights_only=True)
    need(p["encoding"]==2 and p["vocab"]==model.card_vocab,"R32 vocab")
    net=arena.ArenaNet(p["vocab"]).eval()
    net.load_state_dict(p["model"])
    def weights():
        return [g.weights(m) for m in (model,net)]
    before=weights()
    need(before==["001cd99c274aa7e61a43ffd156e3e11728362429de58eb03ac7223f88df6b2bf",
                  "d554226964ad6da904b3d1c3188ac7606b1c2d2fcf3ca01f9e9484812d5b2eed"],"weights")
    def pad(key):
        return torch.nn.utils.rnn.pad_sequence([torch.tensor(r[key]) for r in samples],batch_first=True)
    state=torch.tensor([r["state"] for r in samples])
    c,ids,mask=map(pad,("candidates","ids","mask"))
    count=torch.tensor([len(r["menu"]) for r in samples])
    target=torch.tensor([r["index"] for r in samples])
    need(torch.equal(arena.batch_mask(count,c.size(1)),mask) and mask.shape==ids.shape and
         mask[torch.arange(len(samples)),target].all() and torch.isfinite(state).all()
         and torch.isfinite(c).all(),"batch")
    groups=defaultdict(list)
    worst=0
    for name,m in zip(("R19","R32"),(model,net)):
        scores=m.score_actions(m.state_encoder(state),c,ids).masked_fill(~mask,-torch.inf)
        ce=torch.nn.functional.cross_entropy(scores,target,reduction="none")
        need(not ce.requires_grad and torch.isfinite(ce).all(),"loss")
        for r,z,n,loss in zip(samples,scores.tolist(),count.tolist(),ce.tolist()):
            z=z[:n]
            top=z.index(max(z))
            ref=max(z)-z[r["index"]]+math.log(math.fsum(math.exp(v-max(z)) for v in z))
            worst=max(worst,abs(loss-ref))
            stats=dict(nll=ref,correct=int(top==r["index"]),prob=math.exp(-ref),
                       uniform_nll=math.log(n),chance=1/n)
            if r["ties"]:
                stats.update(reasonable=int(top in r["ties"]),tie_chance=len(r["ties"])/n)
            axes=dict(all="*",seat=r["seat"],deck=r["decks"][r["seat"]-1],
                      first=r["seat"]==r["first"],count=n)
            for axis,value in axes.items():
                groups[name,r["decision"],r["split"],axis,value].append(stats)
            emit("scores.jsonl",dict(model=name,game=r["game"],seq=r["seq"],scores=z,top=top,**stats))
    for group,rows in groups.items():
        emit("metrics.jsonl",dict(group=group,n=len(rows),
             **{k:math.fsum(y[k] for y in rows)/len(rows) for k in rows[0]}))
    need(worst<1e-6 and weights()==before and sha(ck)==frozen and
         sha(base/"r19/r19-test-v2.pt")==meta["policy"],"drift")
    emit("checks.jsonl",dict(meta=meta,checkpoint=frozen,weights=before,n=len(samples),max_error=worst,
        negatives=list(changes)+["duplicate","prefix","missing execution","mask","teacher log"],
        levels=sha(raw),attacks=sha(out/"attacks.jsonl"),training_eligible=False))
    print(len(samples),worst)


if __name__=="__main__":
    out.mkdir()
    db,decks,model,meta=inputs()
    need(sha(OLD/"screen.jsonl")=="e3761734ffcb13a162299a2ee85fc2d23a26cd2f2a7d031280d469e1f7082ca8" and
         sha(OLD/"inventory.jsonl")=="14d8653a42785fb518ccc6445650791097dab648ff9a498500b2f18842794a90","inputs")
    for cid in set().union(*decks.values()):
        need("GreatPerformance" not in repr(db.get(cid)),"redirect "+cid)
    pins=base/"r27/input-hashes.json"
    need(sha(pins)=="10ef427c72743863e914180e0d29b5e1a16020365b8cb38803ca0fdfb47d3cbf","inputs")
    for name,expected in json.loads(pins.read_bytes()).items():
        need(sha(base/name if "/" in name else repo/"decks/ch07"/name)==expected,"input hash")
    need(sha(base/"client/Weiss Schwarz_Data/Managed/Assembly-CSharp.dll")==bc.assembly,"assembly")
    need(meta["engine"]=="4003497b8450b9a85c58358f686666fd875d2bd8bcb4876ca8a619d65163a72c","engine")
    need(meta["encoding"]==2 and not model.training and not g.APPROVED_PLANS,"model")
    scan(db,decks,model,meta)

    evaluate(model,meta)
