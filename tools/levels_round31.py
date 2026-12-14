"""R31 closed historical V6 level demonstration preview, no update path.
python -B tools/levels_round31.py REPO RUN_ROOT FRESH_OUTPUT
"""
import csv
import json
import math
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import re

from audit_round27 import repo, base, out, inputs, g, arena, torch
import native_parity as parity
import native_replay as replay

need=g.require
handoff=repo/"data/local-handoff/receive-20261213-170801"
assembly="ad39bf8ea8c4c05fae8708b22f35247b1c741e77076945f9fa0db7a1276f6bd7"
seed=31001


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def split(game):
    return "validation" if int(g.digest([seed,game]),16)%4==0 else "train"


def inventory():
    files=[*sorted(handoff.glob("runs/*/native_replay.jsonl")),
           *sorted(base.glob("*/native_replay.jsonl"))]
    found={}
    for p in files:
        entry=dict(path=str(p),sha=sha(p),games=[])
        try:
            for no,rows in replay.read_tape(p).items():
                entry["games"].append([no,parity.game_id(rows),len(rows),replay.sample_class({no:rows})])
        except (ValueError,KeyError,TypeError) as err:
            entry["error"]=type(err).__name__
        log=p.parent/"ws_train.log"
        entry["roles"]=re.findall(r"AI_INITIALIZED game=(\d+) player=(\d) policy=(\w+)",
            log.read_text(encoding="utf-8-sig",errors="replace")) if log.exists() else []
        if entry["sha"] not in found or (p.is_relative_to(handoff) and
                (p.parent/"fingerprints.json").exists()):
            found[entry["sha"]]=p
        with (out/"inventory.jsonl").open("ab") as f:
            f.write(g.canonical(entry)+b"\n")
    return found


def level(row,frame,ids):
    keys,(state,options)=parity.project_cards(row,ids,parity.card_contract(row))
    seat=row["seat"]
    own=next(x for x in row["state"] if x["seat"]==seat)
    need(len(keys)==7 and row["options"]==own["clock"][:7],"clock domain")
    need(len(row["answer"])==1 and row["options"].count(row["answer"][0])==1,"label")
    # V6 also inspects the resolving damage zone. Restrict to empty.
    need(not own["damage"],"damage context")
    blind=deepcopy(row)
    for p in blind["state"]:
        p["deck"]=[None]*len(p["deck"])
        if p["seat"]!=seat:
            p["hand"]=[None]*len(p["hand"])
    public={k:ids[k] for k in row["options"]}
    for p in row["state"]:
        for slot in p["stage"].values():
            if slot["cards"]:
                uid=slot["cards"][-1]
                public[uid]=ids[uid]
    _,again=parity.project_cards(blind,public,parity.card_contract(row))
    need(all(torch.equal(x,y) for x,y in zip(again,(state,options))),"hidden")
    need(frame.get("execution") and frame["next_state"]>row["seq"],"receipt")
    need(frame["mask_checked"] and frame["portable_count"]==7 and
         frame["native_index"]==row["options"].index(row["answer"][0]),"mapping")
    need(sha256(b"".join(t.numpy().tobytes() for t in (state,options))).hexdigest()
         ==frame["encoding_sha256"],"encoded")
    need(frame["order"]==list(range(7)),"ordering")
    # Generic offline header has neither LevelValue, colors nor experience.
    # The real return must be a minimum; RNG may break ties, never infer it.
    rank=[(c["cat"]=="C",c["lv"]) for c in row["menu"]["cards"]]
    need(rank[frame["native_index"]]==min(rank),"priority")
    return state,options


def audit(p,old,model,meta,db,decks,manifest):
    files=["native_replay.jsonl","ws_train.log","fingerprints.json","com.ws.train.cfg",
           "summary.json","unity-player.log","LogOutput.log"]
    config=p.parent/"com.ws.train.cfg"
    if not config.exists() and old["id"].startswith("r13-"):
        config=base/("r13run"+old["id"].split("-")[1])/"com.ws.train.cfg"
        files.remove(config.name)
        need(sha(config.parent/p.name)==sha(p),"supplement")
    for name in files:
        q=p.parent/name
        need(sha(q)==manifest[q.relative_to(handoff).as_posix()],"archive")
    runs=replay.read_tape(p)
    need(len(runs)==1,"one game")
    no,rows=next(iter(runs.items()))
    gid=parity.game_id(rows)
    need(gid==old["game_id"],"game")
    log=(p.parent/"ws_train.log").read_text(encoding="utf-8-sig")
    cfg=config.read_text(encoding="utf-8-sig")
    stamp=json.loads((p.parent/"fingerprints.json").read_text(encoding="utf-8-sig"))
    roles=re.findall(r"AI_INITIALIZED game=1 player=(\d) policy=(\w+)",log)
    v6=(sorted(roles)==[("1","AIVersion6"),("2","AIVersion6")] and
        all(log.count("OFFLINE_DECK_V6 player="+s)==1 for s in "12")
        and "ArenaSeat = 0" in cfg and "OfflineDeckV6 = true" in cfg
        and replay.sample_class(runs)=="natural")
    observed=Counter(f'{x["seat"]}/{x["decision"]}' for x in rows if x["type"]=="decision")
    result=dict(game=gid,batch=old["id"],tape=sha(p),decks=old["decks"],first_turn=rows[0]["first"],
                roles=roles,v6=v6,observed=observed,plugin=stamp.get("plugin"),frames=[])
    evidence=replay.run_evidence(p,runs,"natural")
    errors=sorted(set(old["errors"]+evidence["errors"]))
    if not v6:
        errors.append("source")
    if stamp["assembly"].lower()!=assembly or stamp["config"].lower()!=sha(config):
        errors.append("version")
    for seat,name in enumerate(old["decks"],1):
        if Counter(c["id"] for c in rows[0]["cards"] if c["owner"]==seat)!=Counter(decks[name]):
            errors.append("deck")
    result["errors"]=errors
    if errors:
        return result,[]
    replayed=replay.compare_game(db,no,rows,tape_type=parity.CardParityTape)
    diff=replayed["first_difference"]
    result["first"]=diff
    frames={x["seq"]:x for x in replayed["frames"]+replayed["card_frames"]}
    result["compared"]=sum("native_index" in f for f in frames.values())
    result["fallback"]=sum(bool(f.get("fallback_required")) and "native_index" in f for f in frames.values())
    result["executed"]=sum(x.get("execution") is True for x in frames.values())
    ids={x["uid"]:x["id"] for x in rows[0]["cards"]}
    samples=[]
    bad=False
    for row in rows:
        if row["type"]!="decision":
            continue
        seq=row["seq"]
        kind=row["decision"]
        f=frames.get(seq,{})
        rec=dict(seq=seq,seat=row["seat"],kind=kind,compared="native_index" in f,receipt=f.get("execution"))
        result["frames"].append(rec)
        if f.get("inferred") or f.get("execution") is False or diff and seq>=(diff.get("seq") or 0):
            bad=True
        if f and "native_index" in f and not f.get("execution"):
            bad=True
        if bad:
            rec["reason"]="prefix"
        elif replay.forced_choice(row) or f.get("legal_count")==1:
            rec["reason"]="forced"
        elif not f or not f.get("mask_checked"):
            rec["reason"]="no aligned menu"
        elif not f.get("execution"):
            rec["reason"]="receipt"
        elif f.get("fallback_required"):
            rec["reason"]="adapter"
        elif kind not in arena.LIVE_DECISIONS:
            rec["reason"]="outside six"
        elif kind!="level":
            rec["reason"]="label visibility pending"
        elif diff or not old.get("strict") or not old.get("checked"):
            rec["reason"]="incomplete cross-check"
        else:
            try:
                state,options=level(row,f,ids)
            except ValueError as exc:
                rec["reason"]=str(exc)
                continue
            cards=[model.card_lookup.get(ids[u],0) for u in row["options"]]
            if not all(cards):
                rec["reason"]="vocabulary"
                continue
            rec["reason"]="accepted"
            item=dict(game=gid,seq=seq,tape=result["tape"],batch=old["id"],split=split(gid),
                      source="AIVersion6.ChooseCardToLevel",seat=row["seat"],first=result["first_turn"],
                      turn=row["turn"],phase=row["phase"],decks=old["decks"],state=state.tolist(),
                      candidates=options.tolist(),mask=[True]*7,ids=cards,menu=row["options"],
                      action=["level",row["answer"][0]],index=f["native_index"],order=f["order"],
                      receipt=f["next_state"],prefix="strict",visibility="public-level",
                      encoding=meta["encoding"],engine=meta["engine"],vocab=meta["vocab"],
                      training_eligible=False)
            samples.append(dict(item,seal=g.digest(item)))
    return result,samples


def extract():
    db,decks,model,meta=inputs()
    pins=base/"r27/input-hashes.json"
    need(sha(pins)=="10ef427c72743863e914180e0d29b5e1a16020365b8cb38803ca0fdfb47d3cbf","inputs")
    for name,expected in json.loads(pins.read_bytes()).items():
        need(sha(base/name if "/" in name else repo/"decks/ch07"/name)==expected,"input hash")
    need(sha(base/"client/Weiss Schwarz_Data/Managed/Assembly-CSharp.dll")==assembly,"assembly")
    need(meta["engine"]=="4003497b8450b9a85c58358f686666fd875d2bd8bcb4876ca8a619d65163a72c","engine")
    need(meta["encoding"]==2 and not model.training,"model")
    report=repo/"reports/native-parity-issue30/round14.json"
    m=handoff/"manifest-filtered.csv"
    need(sha(report)=="13c57a280a17dd2b9da18d85083db810e2609b63e7102e2baa5e79a5d8035f14" and
         sha(m)=="070da163f3a9d7cd7a121b69e8d095c6e3604d2fac6c634f032521b9ccadaaf0","inputs")
    manifest={r["RelativePath"]:r["SHA256"].lower() for r in csv.DictReader(m.open(encoding="utf-8-sig"))}
    history=json.loads(report.read_bytes())
    games={**history["history_rechecked"],**history["known_input_retest"],**history["revision_holdout"]}
    paths=inventory()
    trusted=[]
    seen=set()
    for old in games.values():
        result,samples=audit(paths[old["sha256"]],old,model,meta,db,decks,manifest)
        need(result["game"] not in seen,"duplicate game")
        seen.add(result["game"])
        print(old["id"],result["errors"],result.get("compared"),len(samples),flush=True)
        with (out/"screen.jsonl").open("ab") as f:
            f.write(g.canonical(result)+b"\n")
        trusted.extend(samples)
    return trusted,meta,model

def check(rows,expected):
    """Expected is regenerated from pinned raw evidence, never from the sample file."""
    seen=set()
    for x in rows:
        key=x["game"],x["seq"]
        need(key not in seen,"duplicate")
        seen.add(key)
        need(x["source"]=="AIVersion6.ChooseCardToLevel","source")
        need(x["prefix"]=="strict","prefix")
        need(x["visibility"]=="public-level","hidden")
        need(x["encoding"]==2,"version")
        need(x["training_eligible"] is False and not {"reward","advantage","log_prob"}&x.keys(),"RL")
        need(x["split"]==split(x["game"]),"split")
        need(x["receipt"] and x["receipt"]>x["seq"],"receipt")
        need(sum(x["mask"])>1,"forced")
        need(len(set(x["menu"]))==len(x["menu"])==7 and x["mask"]==[True]*7,"domain")
        need(type(x["index"]) is int and 0<=x["index"]<7,"illegal")
        need(x["action"]==["level",x["menu"][x["index"]]],"instance")
        need(x["seal"]==g.digest({k:v for k,v in x.items() if k!="seal"}),"seal")
    need(g.canonical(rows)==g.canonical(expected),"raw replay")


def negatives(rows):
    rows=sorted(rows,key=lambda x:x["ids"].count(x["ids"][x["index"]]),reverse=True)
    twin=next(uid for uid,c in zip(rows[0]["menu"],rows[0]["ids"])
              if c==rows[0]["ids"][rows[0]["index"]] and uid!=rows[0]["action"][1])
    cases={
        "source":dict(source="RemoteAI"),"illegal":dict(index=-1),
        "domain":dict(menu=rows[0]["menu"][:-1]),
        "instance":dict(action=["level",twin]),
        "hidden":dict(visibility="oracle"),"prefix":dict(prefix="invalid"),
        "version":dict(encoding=1),"forced":dict(mask=[True]+[False]*6),
        "receipt":dict(receipt=None),"split":dict(split="validation" if rows[0]["split"]=="train" else "train"),
        "duplicate":{},"RL":dict(reward=1),"raw replay":dict(state=[0]*arena.STATE_DIM)}
    for reason,change in cases.items():
        x=dict(rows[0],**change)
        del x["seal"]
        x["seal"]=g.digest(x)
        try:
            check([x,x] if reason=="duplicate" else [x],rows[:1])
        except ValueError as err:
            need(str(err)==reason,"unexpected rejection")
        else:
            raise AssertionError(reason)
    # Refuse to even call a changed optimizer entry.
    import inspect
    need('raise PermissionError("parameter updates disabled")' in inspect.getsource(arena.update),"lock")
    try:
        arena.update(None,None,[],True,0)
    except PermissionError as err:
        need(str(err)=="parameter updates disabled","lock")
    else:
        raise AssertionError("lock")
    return list(cases)+["lock"]


@torch.inference_mode()
def preview(rows,model):
    state=torch.tensor([x["state"] for x in rows],dtype=torch.float32)
    candidates=torch.tensor([x["candidates"] for x in rows],dtype=torch.float32)
    ids=torch.tensor([x["ids"] for x in rows])
    mask=torch.tensor([x["mask"] for x in rows])
    target=torch.tensor([x["index"] for x in rows])
    n=len(rows)
    need(state.shape==(n,arena.STATE_DIM) and candidates.shape==(n,7,arena.ACTION_DIM)
         and ids.shape==mask.shape==(n,7) and ids.min()>0 and ids.max()<=len(model.card_vocab),"shape")
    need(torch.isfinite(state).all() and torch.isfinite(candidates).all() and
         mask[torch.arange(n),target].all(),"inputs")
    logits=model.score_actions(model.state_encoder(state),candidates,ids)
    need(logits.shape==mask.shape and torch.isfinite(logits).all(),"scores")
    scores=logits.masked_fill(~mask,-torch.inf)
    losses=torch.nn.functional.cross_entropy(scores,target,reduction="none")
    # Independent scalar log-sum-exp with only legal scores.
    results=[]
    for x,y,z,loss in zip(rows,target.tolist(),scores.tolist(),losses.tolist()):
        hi=max(z)
        ref=hi-z[y]+math.log(math.fsum(math.exp(v-hi) for v in z))
        need(math.isfinite(loss) and abs(ref-loss)<1e-6,"NLL")
        results.append(dict(game=x["game"],seq=x["seq"],seat=x["seat"],split=x["split"],
                            deck=x["decks"][x["seat"]-1],decision="level",prob=math.exp(-ref),
                            loss=loss,independent=ref,correct=z.index(hi)==y))
    return results


if __name__=="__main__":
    out.mkdir()
    expected,meta,model=extract()
    path=out/"levels.jsonl"
    path.write_bytes(b"".join(g.canonical(x)+b"\n" for x in expected))
    rows=[json.loads(l) for l in path.read_bytes().splitlines()]
    check(rows,expected)
    need(sha(path)=="d003264cbb7e6bc59e0276ae6094a4e19d98fd95ecfe5d4dabb08f586363e78e","changed corpus")
    report=dict(meta=meta,seed=seed,dataset=sha(path),training_eligible=False)
    if rows:
        report.update(negative=negatives(rows),metrics=preview(rows,model))
    report["after"]=g.weights(model)
    need(report["after"]==meta["weights"],"parameter drift")
    (out/"preview.json").write_bytes(g.canonical(report))
    print("samples",len(rows),report["dataset"],report["after"])
