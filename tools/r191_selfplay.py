"""Explicit separate stages. Default action is a schedule preview only."""
import argparse
import json
import os
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"trainer/sim"))
import r191_policy as p
import r191_losses as losses
import r191_train as train
import r191_replay as replay
import r191_rollout as rollout


def load(spec,contract):
    kind = spec["kind"]
    if kind=="parent":
        return p.parent(),dict(mode="H_yn_all3"),None,0
    path = spec["path"]
    if kind=="research":
        net,cfg,index = p.research(path,spec["sha"],spec.get("index"))
        return net,cfg,index,spec["generation"]
    p.require(kind=="candidate","unknown checkpoint type")
    index = p.sem.load_semantic_index(spec["index"]) if spec.get("index") else None
    net,h,_ = train.restore(path,spec["sha"],contract,index)
    return net,h["config"],index,h["generation"]


def run(cfg,stage):
    pool = replay.registry(cfg["decks"],cfg.get("approvals"))
    contract = replay.pins(pool)
    models = [load(spec,contract) for spec in [cfg["current"],{"kind":"parent"},*cfg["history"]]]
    actors = [p.Snapshot.freeze(net,g,c["mode"],index) for net,c,index,g in models]
    current,parent,*history = actors
    snapshots = {a.version:a for a in actors}
    catalog = {v:replay.manifest(a) for v,a in snapshots.items()}
    split = cfg["split"]
    seed = int(p.digest([cfg["seed"],split])[:8],16)
    torch.manual_seed(seed)
    plan = list(replay.schedule(pool,current,parent,history,cfg["mix"],seed,split,
                                mirror=cfg["mirror"],cross=cfg["cross"]))
    if stage=="plan":
        return dict(pairs=len(plan),pins=contract,models=catalog,plan_sha=p.digest(plan))
    store = replay.Replay(cfg["root"],pool,catalog,split,cfg["capacity"])
    net,config,index,generation = models[0]
    if stage=="collect":
        import cards
        root = Path(cfg["game_root"])
        os.environ["WS_GAME_ROOT"] = str(root)
        db = cards.CardDB(root/"Weiss Schwarz_Data/StreamingAssets/Cards",engine_v2=True)
        decks = {d:db.load_deck(p.ROOT/"decks/ch07"/(d+".txt")) for d in pool}
        p.require(all(len(ids)==50 and all(db.get(cid).name for cid in ids) for ids in decks.values()),
                  "deck contents")
        for pair in plan:
            if pair[0]["pair_id"] in store.seen:
                continue
            games = [rollout.play(spec,db,decks,snapshots,contract,search=cfg["search"],
                                  branch_mode=cfg["branch_mode"],returns=cfg["returns"])
                     for spec in pair]
            store.add(games)
        return store.stats()
    if stage=="eval":
        p.require(split in ("dev","diagnostic","independent"),"evaluation split")
        truth,pred = [],[]
        with torch.inference_mode():
            for entry in store.entries:
                for game in store.read(entry):
                    for r in game["rows"]:
                        pred.append(current.infer(r["x"])[1])
                        truth.append(r["outcome"])
        return dict(behavior=store.stats(),candidate=current.version,
                    calibration=losses.calibration(pred,truth))
    p.require(stage=="train" and split=="train" and cfg["steps"]>0,"training split")
    device = cfg["device"]
    net.to(device)
    anchor = models[1][0].eval().requires_grad_(False).to(device)
    opt = losses.optimizer(net,**cfg["optimizer"])
    weights = cfg["weights"]
    active = {k for k,v in weights.items() if v}
    require_actor = bool(active-{"value"})
    groups = cfg["optimizer"]["rates"]
    p.require(("actor" in groups)==require_actor and ("critic" in groups)==("value" in active),
              "match losses to enabled heads")
    pg = weights.get("pg",0)
    p.require(not pg or cfg["steps"]==1,"on-policy requires renewed snapshot")
    for i in range(cfg["steps"]):
        rows = store.sample(cfg["batch"],current,seed+i,fresh=cfg["fresh"],max_age=cfg["max_age"],
                            objective="pg" if pg else cfg.get("objective","joint"))
        metrics = train.update(net,index,anchor,rows,opt,cfg["weights"],current.version)
    key = train.save(cfg["output"],net,config,index,generation+1,contract,opt,cfg["steps"],
                     cfg["optimizer"],engineering=False)
    return dict(candidate_sha=key,last=metrics)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config",type=Path)
    parser.add_argument("--stage",choices=["plan","collect","train","eval"],default="plan")
    parser.add_argument("--config-sha")
    args = parser.parse_args()
    if args.stage!="plan":
        p.require(p.sha(args.config)==args.config_sha,"pin explicit run configuration")
    torch.set_num_threads(1)
    print(json.dumps(run(json.loads(args.config.read_bytes()),args.stage),indent=2))
