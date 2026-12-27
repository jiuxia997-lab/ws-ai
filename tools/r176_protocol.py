"""Common projected raw policy and R176 experiment plan."""
from collections import Counter
import random
import sys

import torch
import r175_generalist as old
from r175_generalist import a, r, BASE, read, write, verify, route
from r175_fit import load, PLAN

OUT = old.OUT.parent/"r176"
WINDOWS = old.POL["windows"]


class Moves:
    """Track permutations only within an uninterrupted run of movement."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.current = tuple(range(len(a.STAGE_ORDER)))
        self.visited = {self.current}

    def after(self, item):
        i,j = item["slot"],item["destination"]
        state = list(self.current)
        assert 0 <= i < len(state) and 0 <= j < len(state) and i!=j
        state[i],state[j] = state[j],state[i]
        return tuple(state)

    def mask(self, order):
        return [x["kind"]!="move" or self.after(x) not in self.visited for x in order]

    def commit(self,item):
        if item["kind"]!="move":
            self.reset()
        else:
            self.current = self.after(item)
            self.visited.add(self.current)


class Projected(a.ArenaDriver):
    audit = None
    probes = None

    def answer_steps(self,req):
        # Keep effect features and multi-pick protocol of the original driver.
        steps = super().answer_steps(req)
        reply = None
        while True:
            try:
                data = steps.send(reply)
            except StopIteration as end:
                return end.value
            if self.probes is not None and req["t"] in ("choose","yesno"):
                self.probes.append((req["t"],dict(data)))
            reply = yield data

    def answer(self,req):
        eng = self.eng
        if req["t"] not in WINDOWS or eng.gs.turn != req["p"]-1:
            return super().answer(req)
        acts = a.enumerate_actions(eng,req)
        assert acts
        if len(acts)==1:
            self.decision_sources[req["t"],"forced"] += 1
            if req["t"]=="main_action":
                self.moves = Moves()
            return acts[0].answer
        frame = r.r172._synth_lossy_ch07_frame(eng,req,acts,len(eng.rows),include_public_zones=True)
        r.r174_wire.project(frame,eng,acts)
        deck = self.decks[req["p"]-1]
        prior = r.wire.infer(self.model,frame,own_deck_ids=r._DECK_IDS[deck])
        assert prior["categories"]==a.action_categories(req["t"],acts)
        assert prior["mask"]==[True]*len(acts)
        for act,item in zip(acts,prior["order"],strict=True):
            if act.instance is not None:
                assert item["instance"]==act.instance
            if act.target is not None:
                assert item["target"]==act.target
        probs = torch.tensor(prior["probabilities"])
        if self.audit is not None:
            st,ca = a.observe(eng,req,acts,feature_schema_version=3)
            ids = [self.model.card_lookup.get((x.card or {}).get("id"),0) for x in acts]
            assert ids==prior["card_ids"]
            lp = self.model.policy_distribution(st[None],ca[None],torch.tensor([ids]),
                categories=torch.tensor([prior["categories"]]),mask=torch.tensor([prior["mask"]]),
                yesno_v1=a.yn.batch([a.yn.live(self.model,eng,req)]))[0][0]
            self.audit.update(dict(menus=1,state=int(not torch.equal(st,torch.tensor(prior["state"]))),
                candidates=int(not torch.equal(ca,torch.tensor(prior["candidates"]))),
                probability=int(not torch.allclose(lp.exp(),probs,atol=2e-5,rtol=2e-5)),
                top=int(lp.argmax()!=probs.argmax())))
        if req["t"]=="main_action":
            if getattr(self,"move_turn",None)!=eng.gs.turn_no:
                self.move_turn,self.moves = eng.gs.turn_no,Moves()
            allowed = torch.tensor(self.moves.mask(prior["order"]))
            assert allowed.any()
            if self.audit is not None:
                self.audit["blocked"] += int(not allowed[probs.argmax()])
            probs = probs.masked_fill(~allowed,-1)
            self.moves.commit(prior["order"][int(probs.argmax())])
        self.decision_sources[req["t"],"model"] += 1
        return acts[int(probs.argmax())].answer


def raw(spec,model,seat,audit=None,probes=None):
    class Driver(Projected):
        decks = spec[1:3]
    Driver.audit,Driver.probes = audit,probes
    row,_ = old.game(spec,model,seat,driver_cls=Driver)
    return row


def freeze():
    assert r.digest(BASE)==PLAN["parent"]
    valid = [g["spec"] for g in read(old.OUT/"sample/stats.json")["games"] if g["valid"]]
    assert len(valid)==255
    random.Random(176).shuffle(valid)
    splits = dict(train=valid[64:],A=valid[:32],B=valid[32:64],dev=PLAN["schedule"]["smoke"])
    assert len(set(x[0] for v in splits.values() for x in v))==sum(map(len,splits.values()))
    write(OUT/"plan.json",dict(splits=splits,parent=r.digest(BASE),before=verify()["protected"],
          seed=176,lr=.001,epochs=6,batch=96,margin=.7,rank=3.,kl=2.,soft=.25,
          criterion="dev agreement + absorption - 4*max(0,.96-retention); include parent",
          gate="absorption >= .20; retention >= .95; agreement >= parent; each group retention >= .90",
          branch="below .20 -> one joint fuse B at 0.1x, double KL; >=.20 low retention -> one adapter-only double KL; otherwise stop",
          non_target="B yesno/choose top preservation >= .95 each",
          historical=r.digest(old.OUT/"merged.pt")))


def smoke():
    old.init()
    audit,probes = Counter(),[]
    test = raw([1759240048,"hyj","airen",1],load(old.OUT/"merged.pt"),2,Counter())
    print(test["valid"],test.get("error","")[-450:],flush=True)
    assert test["valid"]
    rows = []
    for i,x in enumerate(old.SEEN):
        spec = [1761000000+i,x,old.SEEN[(i+3)%len(old.SEEN)],1+i%2]
        row = raw(spec,r._MODEL,1+i%2,audit,probes)
        assert row["valid"],row.get("error")
        rows.append(row)
    print(audit,Counter(x for x,_ in probes))
    write(OUT/"smoke.json",dict(replay=test,games=rows,audit=audit))
    with (OUT/"effects.pt").open("xb") as f:
        torch.save(probes,f)


if __name__=="__main__":
    {"freeze":freeze,"smoke":smoke}[sys.argv[1]]()
