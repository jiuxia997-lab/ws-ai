"""R35. python -B tools/main_round35.py REPO RUN_ROOT FRESH_OUTPUT"""
import json
import math
import zipfile
from collections import Counter
from hashlib import sha256

import attacks_round33 as r
from attacks_round33 import parity as p, replay, arena, torch, base, out, g, need, sha, emit, split
import native_arena

old=base/"r33/final"
pins={
    "r31/final/levels.jsonl":"d003264cbb7e6bc59e0276ae6094a4e19d98fd95ecfe5d4dabb08f586363e78e",
    "r33/final/attacks.jsonl":"4ddc3fb8fbbe5a95250b99ee151ce10061b81440b47dffdf8477aa7f0d0318e2",
    "r33/R33-audit.zip":"de94a3b99799896fde5c3a8e43559c8422a5a0c70d00c074a9df19107fdf74d2",
    "r34/R34-audit.zip":"551d28588f7c456142f38c8ef25d7fece19611ce462c75d30e3759139b241b18",
    "r19/r19-test-v2.pt":"fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e",
    "r32/isolated/step1.pt":"b3f6056ba42f469f8ef904b02c0655cd0cce711061a273d5365b8c80f1e8ca6b",
    **{"r34/"+f+".pt":"5f548981166fdc830a9ec7a9afeea355934b522a5f660102898c908c7debdcf9"
       for f in ("final","best")}}
PLAY,PASS,MOVE="play_char","pass","move"


def read(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def protect():
    for name,h in pins.items():
        need(sha(base/name)==h,"source")
    with zipfile.ZipFile(base/"r33/R33-audit.zip") as z:
        for f in ("inventory","main","checks","ledger"):
            need(z.read("r33/final/"+f+".jsonl")== (old/(f+".jsonl")).read_bytes(),"archive")
    need(sha(base/"client/Weiss Schwarz_Data/Managed/Assembly-CSharp.dll")==r.bc.assembly,"client")


def identity(items):
    seen=set()
    for x in items:
        k=x["game"],x["seq"]
        need(k not in seen,"duplicate")
        seen.add(k)
        need(x["split"]==split(k[0]) and not x["training_eligible"],"group")


def stage(row):
    return next(s for s in row["state"] if s["seat"]==row["seat"])


def opening(row,uid,slot,card,legal):
    me=stage(row)
    need(not any(z["cards"] for s in row["state"] for z in s["stage"].values()),"occupied")
    need(uid in me["hand"] and uid==next((u for u in me["hand"] if u in legal),None),"instance")
    need(slot in ("left","mid","right"),"slot")
    need(card["cat"]=="H" and card["co"]==card["lv"]==me["lv"]==0 and not me["stock"],"cost")


def contract(kind,turn,n,prior):
    need(kind!=MOVE,"move strategy")
    need(n>1,"forced")
    need(turn==1,"normal strategy")
    need((kind==PLAY and not prior) or (kind==PASS and prior),"opening chain")


def extract(row,after,f,ids,info,prior):
    kind,uid,slot,dest=p.canonical_action(row["answer"])
    contract(kind,row["turn"],f["legal_count"],prior)
    r.check_frame(f)
    need(row["phase"]=="Main" and row["seat"]==info["first_turn"] and not f["formal_only"]
         and not f["offline_only"] and row["game"]==after["game"],"context")
    wire,uids=p.native_inputs(row,ids)
    s,c,menu=native_arena.project(wire)
    i=f["native_index"]
    need(len(menu)==f["legal_count"] and sorted(f["order"])==list(range(len(menu)))
         and f["order"][i]==f["python_index"] and (menu[i].kind,uids[i],menu[i].slot)==
         (kind,uid,slot) and dest is None,"candidate")
    need(sha256(s.numpy().tobytes()+c.numpy().tobytes()).hexdigest()==f["encoding_sha256"],"tensor")
    need(f["next_state"]==after["seq"] and p.execution(row,after),"successor")
    if kind==PLAY:
        opening(row,uid,slot,menu[i].card,{u for u,a in zip(uids,menu) if a.kind==PLAY})
        need(not next(t for t in after["state"] if t["seat"]==row["seat"])["stock"],"payment")
    else:
        need(after["phase"] in ("Climax","Attack") and after["turn"]==1,"transition")
        need([z["cards"][-1] for z in stage(row)["stage"].values() if z["cards"]]==[prior],"board")
    vocab=[model.card_lookup.get(ids[u],0) if u is not None else 0 for u in uids]
    need(all(v or a.kind==PASS for v,a in zip(vocab,menu)),"vocabulary")
    item=dict(game=info["game"],batch=info["batch"],tape=info["tape"],plugin=info["plugin"],
              assembly=info["assembly"],engine=meta["engine"],encoding=2,vocab=meta["vocab"],
              decks=info["decks"],first=info["first_turn"],seat=row["seat"],turn=row["turn"],
              seq=row["seq"],source="AIVersion6.AIMainPhase.firstTurn",decision="main_action",
              kind=kind,answer=row["answer"],source_zone=menu[i].source,uid=uid,slot=slot,
              menu=wire["actions"],uids=uids,order=f["order"],index=i,ids=vocab,
              mask=[True]*len(menu),state=s.tolist(),candidates=c.tolist(),split=split(info["game"]),
              receipt=dict(seq=after["seq"],phase=after["phase"],state_hash=g.digest(after["state"]),
                           witness="PlaceCardOnStage" if kind==PLAY else "FinishMain"),
              training_eligible=False)
    return dict(item,seal=g.digest(item))


def collect():
    tapes={x["sha"]:r.repo/x["path"] for x in read(r.OLD/"inventory.jsonl")
           if not r.Path(x["path"]).is_absolute()}
    records=read(old/"main.jsonl")
    result=[]
    for info in read(old/"inventory.jsonl"):
        if info.get("excluded"):
            continue
        gid=info["game"]
        folder=tapes[info["tape"]].parent if info["prior"] else base/info["batch"]
        paths={k:folder/k for k in info["hashes"]}
        if not paths["com.ws.train.cfg"].exists():
            paths["com.ws.train.cfg"]=base/("r13run"+info["batch"][4:])/"com.ws.train.cfg"
        need(all(sha(v)==info["hashes"][k] for k,v in paths.items()),"evidence")
        cfg=paths["com.ws.train.cfg"].read_text(encoding="utf-8-sig")
        r.source(paths["ws_train.log"].read_text(encoding="utf-8-sig"),cfg)
        rows=replay.read_tape(paths["native_replay.jsonl"])[1]
        need(p.game_id(rows)==gid and info["category"]=="natural" and "ReplayHandProbe = true" not in cfg,"game")
        info["first_turn"]=rows[0]["first"]
        events={x["seq"]:x for x in rows}
        ids={x["uid"]:x["id"] for x in rows[0]["cards"]}
        if not info["first"]:
            replayed=replay.compare_game(db,1,rows,tape_type=p.CardParityTape)
            need(not replayed["first_difference"] and rows[-1]["type"]=="winner","replay")
            frames={x["seq"]:x for x in replayed["frames"]}
        prior=None
        for rec in (x for x in records if x["game"]==gid):
            row=events[rec["seq"]]
            need(row["answer"]==rec["answer"],"raw")
            kind=row["answer"]["kind"]
            pool=bool(rec["aligned"] and rec["execution"] and not rec["fallback"] and not rec["blocked"])
            rec.update(kind=kind,pool=pool,turn=row["turn"],batch=info["batch"])
            try:
                need(pool,"outside")
                need(not info["first"],"conflict game")
                f=frames[row["seq"]]
                rec.update(n=f["legal_count"],kinds=f["kinds"])
                r.check_frame(f)
                after=events[f["next_state"]]
                need(p.execution(row,after),"successor")
                if kind==MOVE:
                    rec["swap"]=bool(stage(row)["stage"][row["answer"]["destination"]]["cards"])
                item=extract(row,after,f,ids,info,prior)
            except ValueError as exc:
                rec["reason"]=str(exc)
            else:
                rec["reason"]="accepted"
                prior=item["uid"]
                result.append(item)
            emit("review.jsonl",rec)
    need(len(records)==1374 and sum(x["pool"] for x in records)==993,"scope")
    return result


def tests(samples):
    def reject(fn,*args):
        try:
            fn(*args)
        except ValueError:
            return
        raise AssertionError(fn)
    x=samples[0]
    reject(identity,[x,x])
    reject(identity,[dict(x,split="bad")])
    reject(r.source,"RemoteAI","")
    reject(contract,PLAY,2,3,None)
    reject(contract,MOVE,1,2,None)
    reject(contract,PASS,1,1,5)
    reject(r.check_frame,dict(inferred=True))
    reject(r.check_frame,dict(execution=False))
    reject(r.check_frame,dict(execution=True,mask_checked=False))
    row=dict(seat=1,state=[dict(seat=1,hand=[1],stock=[],lv=0,stage={})])
    for uid,slot,cost,lv,legal in [(2,"left",0,0,{1}),(1,"leftback",0,0,{1}),
                                   (1,"left",1,0,{1}),(1,"left",0,1,{1}),(1,"left",0,0,set())]:
        reject(opening,row,uid,slot,dict(co=cost,lv=lv,cat="H"),legal)
    need(not p.execution(dict(answer=dict(kind=PLAY,card=1,slot="left",destination=None),
                            seat=1,state=row["state"]),dict(state=[dict(seat=1,hand=[],stage={"left":{"cards":[2]}})])),"wrong successor")


def avg(items):
    return math.fsum(items)/len(items)


def rates(values):
    return dict(n=len(values),**{k:avg([x[k] for x in values]) for k in
                ("nll","hit","prob","uniform","chance","move_share")},
                confusion=dict(Counter(x["kind"]+"->"+x["prediction"] for x in values)))


def scores(net,data):
    def pad(key):
        return torch.nn.utils.rnn.pad_sequence([torch.tensor(x[key]) for x in data],batch_first=True)
    states=torch.tensor([x["state"] for x in data])
    actions=pad("candidates")
    mask=pad("mask")
    target=torch.tensor([x["index"] for x in data])
    need(torch.equal(mask,arena.batch_mask(torch.tensor([len(x["menu"]) for x in data]),actions.size(1)))
         and mask[torch.arange(len(data)),target].all(),"mask")
    z=net.score_actions(net.state_encoder(states),actions,pad("ids")).masked_fill(~mask,-torch.inf)
    losses=torch.nn.functional.cross_entropy(z,target,reduction="none")
    need(not z.requires_grad and torch.isfinite(losses).all(),"finite")
    for row,vec,loss in zip(data,z.tolist(),losses.tolist(),strict=True):
        vec=vec[:len(row["menu"])]
        ref=max(vec)-vec[row["index"]]+math.log(math.fsum(math.exp(v-max(vec)) for v in vec))
        need(abs(ref-loss)<1e-6,"scalar")
        yield row,vec,ref,abs(ref-loss)


def diagnose(net,attacks):
    modes=[x for x in attacks if x["decision"]==r.MODE]
    train=[x for x in modes if x["split"]=="train"]
    q=sum(x["mode"]=="frontal" for x in train)/len(train)
    data=[x for x in modes if x["split"]=="validation"]
    values=[]
    for x,z,loss,_ in scores(net,data):
        front=next(i for i,u in enumerate(x["menu"]) if u[-1]=="frontal")
        a,b=x["candidates"]
        i=arena.features.CARD_DIM
        val=dict(game=x["game"],seq=x["seq"],mode=x["mode"],loss=loss,margin=z[front]-z[1-front],
                 changed=[j for j,(u,v) in enumerate(zip(a,b)) if u!=v],level=a[0]*4,power=a[2]*12000,
                 soul=a[3]*6,facing=a[i+7],opp_level=a[i+8]*4,opp_power=a[i+9]*16000)
        values.append(val)
        emit("modes.jsonl",val)
    emit("diagnosis.jsonl",dict(q=q,uniform=math.log(2),fixed=avg([
        -math.log(q if x["mode"]=="frontal" else 1-q) for x in values]),R34=avg([x["loss"] for x in values]),
        min_margin=min(x["margin"] for x in values),max_margin=max(x["margin"] for x in values)))


@torch.inference_mode()
def evaluate():
    attacks=read(old/"attacks.jsonl")
    original=read(base/"r31/final/levels.jsonl")+attacks
    identity(original+samples)
    need(len(original)==1143 and sum(x["split"]=="train" for x in original)==846,"history")
    for name,path,digest in [
        ("R19",None,"001cd99c274aa7e61a43ffd156e3e11728362429de58eb03ac7223f88df6b2bf"),
        ("R32","r32/isolated/step1.pt","d554226964ad6da904b3d1c3188ac7606b1c2d2fcf3ca01f9e9484812d5b2eed"),
        ("R34","r34/best.pt","4a8e52f41135a13e1b68a64120a75d55bf0c0f77da3bd968a81d99aa53f97e27")]:
        net=model
        if path:
            payload=torch.load(base/path,map_location="cpu",weights_only=True)
            need(payload["encoding"]==2 and payload["vocab"]==model.card_vocab,"model")
            net=arena.ArenaNet(payload["vocab"]).eval()
            net.load_state_dict(payload["model"])
        need(g.weights(net)==digest,"weights")
        values=[]
        for x,z,ref,error in scores(net,samples):
            j=z.index(max(z))
            n=len(z)
            y=dict(game=x["game"],seq=x["seq"],split=x["split"],model=name,kind=x["kind"],
                   prediction=x["menu"][j]["kind"],scores=z,nll=ref,hit=int(j==x["index"]),
                   prob=math.exp(-ref),uniform=math.log(n),chance=1/n,error=error,
                   move_share=sum(k["kind"]==MOVE for k in x["menu"])/n)
            values.append(y)
            emit("scores.jsonl",y)
        for part in ("train","validation","all"):
            emit("metrics.jsonl",dict(model=name,split=part,**rates(
                [x for x in values if part=="all" or x["split"]==part])))
        if name=="R34":
            diagnose(net,attacks)
        need(g.weights(net)==digest,"drift")
    protect()
    emit("checks.jsonl",dict(meta=meta,files=pins,samples=len(samples),source=sha(r.Path(__file__)),
         negatives="identity split teacher path move forced prefix receipt mask UID slot cost level legality successor",
         training_eligible=False))


if __name__=="__main__":
    out.mkdir()
    protect()
    db,decks,model,meta=r.inputs()
    need(meta["engine"]==read(old/"checks.jsonl")[0]["meta"]["engine"],"engine")
    samples=collect()
    for item in samples:
        emit("main.jsonl",item)
    tests(samples)
    evaluate()
    print(len(samples))
