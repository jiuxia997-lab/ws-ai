"""Opt-in simulator research adapter. Does not change default v4 dispatch."""
from collections import Counter
import numpy as np
import torch
from r185_roots import OUT,r,read,init,Candidate
from r179_raw import decision_inputs,decode
from r177_gate import menu
from r183_value import predict
from action_afterstate import afterstates
from action_relations import relations
from stage_relations import spatial
from r184_search import kind


def prepare():
    global ranker,prior180
    init()
    assert r.digest(OUT/"ranker.pt")==read(OUT/"ranker.json")["sha"]
    ranker = torch.load(OUT/"ranker.pt",weights_only=False)
    prior180 = Candidate()


def inputs(view,prior,ids,raw,db):
    p = np.asarray(prior["probabilities"],np.float32)
    base = np.column_stack([np.asarray(prior["candidates"],np.float32),
        np.eye(len(r.a.ACTION_CATEGORIES),dtype=np.float32)[prior["categories"]],
        p,np.log(p.clip(1e-30)),p==p.max()])
    space,_ = spatial(view,ids,db)
    return dict(kind=view["t"],context=menu(prior),raw=ids.index(raw),valid=[True]*len(ids),
        base=base[ids],extra=relations(view,db)[ids],space=space,
        blocks={k:v[ids] for k,v in afterstates(view,db).items()})


def coarse(view,prior,allowed,anchor,structure,db):
    z = inputs(view,prior,allowed,anchor,db)
    # Stage deltas: ready attackers, direct lanes, matched power, support and options.
    space = z["space"][:,:,70:105]
    ready = space[:,:,10].sum(1)
    direct = space[:,:,18].sum(1)
    power = space[:,:,17].sum(1)
    support = space[:,:,21:35:3].sum((1,2))
    resource = z["blocks"]["resources"]
    pressure = ready+.5*direct+.5*power+.5*support+.15*resource[:,32]
    scores = np.tanh(pressure)*.45
    if structure=="C":
        q,u = predict(ranker,[z])
        i = z["raw"]
        scores = scores+np.tanh((q[0,:,i]-.35*u[0,:,i])/.08)
    if not np.isfinite(scores).all():
        raise ValueError("invalid ranking")
    return dict(zip(allowed,scores.tolist()))


def shortlist(base,allowed,kinds,p,utility):
    # Preserve the comparison action and stopping alternative. Then rank by
    # discounted prior rank, public utility and diminishing mechanism coverage.
    order = sorted(allowed,key=lambda i:(-p[i],i))
    rank = {i:1/np.sqrt(1+j) for j,i in enumerate(order)}
    selected = [base[0]]
    stop = next((i for i in allowed if kinds[i]=="pass"),None)
    if stop is not None and stop not in selected:
        selected.append(stop)
    limit = min(len(allowed),len(base)+1)
    counts = Counter(kinds[i] for i in selected)
    while len(selected)<limit:
        nxt = max((i for i in order if i not in selected),
            key=lambda i:rank[i]+utility[i]+.30/(1+counts[kinds[i]]))
        selected.append(nxt)
        counts[kinds[nxt]]+=1
    return selected[:limit]


class V5(r.WorldChecked):
    def __init__(self,model,db,own,opponent,name,structure):
        super().__init__(model,db,own,opponent)
        self.name,self.structure = name,structure

    def choose(self,frame,prior,view):
        self.view,self.prior = view,prior
        self.prior_changed = False
        try:
            return self.select_action(frame,prior)
        finally:
            self.view = self.prior = None

    def _propose_candidates(self,frame,probs):
        base = super()._propose_candidates(frame,probs)
        self.width = len(base)
        if frame["t"]!="main_action" or not base:
            return base
        def legal(a):
            return a["kind"]!="move" or (self._moves_this_turn<2 and
                (not self._last_move_pair or set(self._last_move_pair)!={a["slot"],a["destination"]}))
        mask = [legal(a) for a in frame["actions"]]
        ids = [i for i,b in enumerate(mask) if b]
        assert set(base)<=set(ids)
        anchor = int(np.argmax(probs))
        if anchor not in ids:
            anchor = base[0]
        assert anchor==base[0]
        kinds = [kind(a,frame["me"]["stage"]) for a in frame["actions"]]
        utility = coarse(self.view,self.prior,ids,anchor,self.structure,self.db)
        if self.name=="D":
            z = decision_inputs(self.view,self.prior,mask,"D",self.db)
            index,_ = prior180.decide(z)
            pick,adjusted = decode(probs,mask,z["ids"],index)
            self.prior_changed = pick!=anchor
            probs = adjusted
        self.proposed = shortlist(base,ids,kinds,probs,utility)
        assert anchor in self.proposed
        return self.proposed


def create(spec,p,name,structure):
    args = r._MODEL,r._DB,r._DECK_IDS[spec[p]],r._DECK_IDS[spec[3-p]]
    return r.WorldChecked(*args) if name=="A" else V5(*args,name,structure)


def checked(search,frame,prior,view):
    index,info = (search.choose(frame,prior,view) if isinstance(search,V5)
                  else search.select_action(frame,prior))
    ids = search.proposed
    assert type(index) is int and index in ids and prior["mask"][index]
    assert len(ids)==len(set(ids)) and not info.get("reason")
    assert info["searched"]==(len(ids)>1)
    assert len(search.branches)==(6*len(ids) if info["searched"] else 0)
    for branch in search.branches:
        assert branch["applied"] and not branch.get("error") and np.isfinite(branch["value"])
        assert all(src in ("model","forced") for _,_,src in branch["answers"])
    return index,info
