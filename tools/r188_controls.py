"""Controlled probes use only copies from each declared deck. Never train on them."""
from collections import Counter
import traceback
import numpy as np
import torch
from rules import Engine
from r184_search import simulate
from r188 import r, pa, init, OUT, read, write


def drive(gen,req=None,choose=None):
    for _ in range(100):
        if req is None:
            req = next(gen,None)
        if not req or req["t"]=="main_action":
            return req
        a = choose(req) if choose else None
        if a is None:
            a = {"encore":False,"yesno":True,"choose":[0],"slot_place":"mid"}.get(req["t"])
        if a is None:
            raise ValueError(req)
        try:
            req = gen.send(a)
        except StopIteration as done:
            return done.value
    raise RuntimeError("unbounded continuation")


@torch.inference_mode()
def probe(dk,cid,index):
    gs = r.ls.TrackedState(r._DB,[r._DECKS[dk]]*2,seed=188)
    gs.moves = []
    gs.turn_no,gs.phase = 3,"Main"
    eng = Engine(gs,None,stage_moves=True,deck_reorder=True)
    eng.rule_audit = Counter()
    eng.ability_trace = []
    p,o = gs.players
    def take(zone,match=lambda c:True):
        c = next(c for c in (o if zone in o.stage.values() else p).deck.cards if match(c))
        gs.move(c,zone)
        return c
    source = take(p.stage["mid"],lambda c:c.id==cid)
    # Supply the actual named / keyword payment object for legacy fixtures.
    cost = dict(pa.bound_blocks(source.card))[index].arg
    if "Other && With RECALL" in cost:
        take(p.stage["left"],lambda c:c.id=="STS/W140-024")
    elif "Other && NameEquals " in cost:
        name = cost.split("Other && NameEquals ")[1].split(" &&&")[0]
        take(p.stage["left"],lambda c:c.card.name==name)
    else:
        take(p.stage["left"],lambda c:c.is_character and c.id!=cid)
    take(o.stage["mid"],lambda c:c.is_character)
    take(p.wr,lambda c:c.is_character)
    take(p.wr,lambda c:c.is_climax)
    take(p.clock,lambda c:c.is_character)
    take(p.hand,lambda c:c.is_character)
    for _ in range(3):
        take(p.stock)
    # This fixture starts at the Main menu, after start-of-phase alarms.
    main = eng.main_phase(p,resume=True)
    req = next(main)
    actions = r.a.enumerate_actions(eng,req)
    j = next(j for j,a in enumerate(actions) if a.kind=="use_act" and a.instance==source.uid and a.ability_index==index)
    args = r._MODEL,r._DB,r._DECK_IDS[dk],r._DECK_IDS[dk]
    search = r.WorldChecked(*args)
    frame,prior = r.project(eng,req,actions,1,search)
    assert prior["mask"][j] and np.isfinite(prior["probabilities"]).all()
    before = r.snapshot(gs)
    values = simulate(search,frame,[j],188)[0]
    serial = r.CheckedSearch(*args,k_det=6,max_cands=5)
    serial.branches = []
    expected = [serial._rollout_candidate(frame,j,189+t) for t in range(6)]
    assert np.allclose(values,expected,atol=1e-5) and before==r.snapshot(gs)
    req = drive(main,main.send(actions[j].answer))
    assert req and eng.main_act_uses[0,cid]==1 and any(x.get("paid") for x in eng.ability_trace)
    assert not any("command:" in k or "partial payment" in k or "unknown" in k for k in eng.rule_audit),eng.rule_audit
    return dict(index=index,probability=prior["probabilities"][j],values=values.tolist(),
                serial=expected,trace=eng.ability_trace,audit=eng.rule_audit)


if __name__=="__main__":
    init()
    results = {}
    for dk,deck in read(OUT/"inventory.json").items():
        results[dk] = {}
        for cid,c in deck["cards"].items():
            for act in c["acts"]:
                i = act["index"]
                if i is None:
                    continue
                name = cid+"#"+str(i)
                try:
                    results[dk][name] = probe(dk,cid,i)
                except Exception:
                    results[dk][name] = dict(error=traceback.format_exc())
                    print(dk,name,results[dk][name]["error"][-170:],flush=True)
        print(dk,len(results[dk]),flush=True)
    write(OUT/"controls.json",results)
