"""Replay archived trajectories only, without branch search or new games."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
from r180_data import OUT as LAST, PREV, old, r, read, write, verify
from r178_roots import replay
from action_afterstate import public_view

OUT = LAST.parent/"r181"
PLAN = dict(seed=181,train_games=64,epochs=5,width=32,folds=[["tuizi","xingta"],["airen_v2","hyj"],
    ["mxd","8yfc"],["8ytjll","gay"]],methods=["static","space","A","B"],dropout=[0,.30],
    dev="choose within/cross cutoffs by R180 C grid, net+.5 absorbed subject to 96% retention",
    gate="Main >=12 games, >=50 agree, >=10 high, >=4 changes, keep >=95%, positive net, shift<=5pp, "
         "positive in >=2 control folds, net >= static and >= frozen R180, positive same-instance position net",
    diagnostic="R180 g1 for screen; R180 g2 historical 77 positions for descriptive follow-up only, no fresh G2",
    reserved="no model selection using isolated decks")


def project(frame,eng,acts):
    f = public_view(frame,eng,acts)
    from state import STAGE_ORDER
    op = eng.gs.players[2-frame["p"]]
    def visible(c):
        return dict(level=c.level(),power=c.power(),soul=c.soul(),attack=not c.bonus("cannot_attack"))
    f["foes"] = [visible(op.stage[s].top) if op.stage[s].size else None for s in STAGE_ORDER]
    return f


def cache(job):
    tag,spec = job
    path = OUT/f"{spec[0]}.pt"
    src = LAST if tag in ("g1","g2") else None
    labels = torch.load(src/tag/path.name,weights_only=False)["rows"] if src else None
    rows = {}
    def visit(z,f,search):
        if z["kind"]!="main_action":
            return
        rows[z["decision"]] = dict(me={k:f["me"].get(k) for k in ("stage","stage_pos","hand")},
            op=dict(stage=f["op"]["stage"]),foes=f["foes"],visible_hand=f["visible_hand"],
            visible_stage=f["visible_stage"],hand_uids=f.get("hand_uids",[]),
            actions=z["order"],cards=[(c or {}).get("id","") for c in f["cards"]])
    replay(spec,visit,records=labels,project_view=project)
    with path.open("xb") as file:
        torch.save(rows,file)
    return len(rows)


def decks(paths=()):
    """Only explicit owner-provided lists may enter the isolated pool."""
    seen = {cid for k in old.SEEN for cid in r._DECK_IDS[k]}
    pool = {}
    for path in paths:
        file = Path(path).resolve(strict=True)
        if any(part.lower()=="defaultdecks" for part in file.parts):
            raise ValueError("bundled deck excluded")
        r.a.load_decks(r._DB,file.parent,[str(file)])
        ids = r._DB.load_deck(file)
        digest = r.digest(file)
        if file.stem in pool or any(v["sha"]==digest for v in pool.values()):
            raise ValueError("duplicate deck")
        pool[file.stem] = dict(sha=digest,cards=len(set(ids)),shared=len(set(ids)&seen),
            unknown=sum(not r._MODEL.card_lookup.get(cid,0) for cid in ids))
    return dict(existing=list(old.NEW),owner_supplied=pool,reserved=list(pool))


if __name__=="__main__":
    old.init()
    assert verify()["protected"]==85
    parts = read(LAST/"plan.json")["parts"]
    parts = {k:parts[k] for k in ("train","dev","g1","g2")}
    parts["train"] = parts["train"][:PLAN["train_games"]]
    assert len(set(s[0] for specs in parts.values() for s in specs))==sum(map(len,parts.values()))
    OUT.mkdir()
    write(OUT/"plan.json",dict(parts=parts,config=PLAN,decks=decks(),parent=r.digest(r.CHAMP_CKPT)))
    with ProcessPoolExecutor(6,initializer=old.init) as pool:
        for tag,specs in parts.items():
            print(tag,sum(pool.map(cache,[(tag,s) for s in specs])),flush=True)
