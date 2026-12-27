"""Search-free R179 inference. The parent handles all effects and non-target windows."""
from collections import Counter
from types import SimpleNamespace
from time import perf_counter_ns
import numpy as np
from r179_value import Policy
from r179_plan import old,OUT,r,a,read,write
from r176_protocol import Projected,Moves
from r177_gate import menu
from action_relations import relations
from action_afterstate import afterstates,public_view


def propose(frame,p):
    sync = frame["sync"]
    last = sync["last"]
    counters = SimpleNamespace(_moves_this_turn=sync["moves"],max_cands=5,
        _last_move_pair=None if not last else (last["from"],last["to"]))
    # Only a deterministic subset of the legal menu. No world/branch evaluation.
    return r.ls.LiveWithinTurnSearcher._propose_candidates(counters,frame,p)


def decision_inputs(frame,prior,allow,method,db):
    ids = propose(frame,prior["probabilities"])
    p = np.asarray(prior["probabilities"],np.float32)
    i = int(p.argmax())
    base = np.column_stack([np.asarray(prior["candidates"],np.float32),
         np.eye(len(a.ACTION_CATEGORIES),dtype=np.float32)[prior["categories"]],
         p,np.log(p.clip(1e-30)),p==p.max()])
    return dict(kind=prior["kind"],context=menu(prior),ids=ids,base=base[ids],extra=relations(frame,db)[ids],
        blocks={k:v[ids] for k,v in afterstates(frame,db).items()} if method=="D" else {},
        valid=[allow[j] for j in ids],raw=ids.index(i) if i in ids else -1)


def decode(p,allow,ids,index):
    # The execution mask is shared with the parent. A correction exchanges only
    # two probabilities, leaving the prior mass of every other legal action intact.
    prob = np.where(allow,np.asarray(p,float),0.)
    assert prob.sum()>0
    prob /= prob.sum()
    raw = int(prob.argmax())
    choice = ids[index] if index>=0 and allow[int(np.argmax(p))] else raw
    assert allow[choice]
    if choice!=raw:
        prob[raw],prob[choice] = prob[choice],prob[raw]
    return choice,prob


def play(spec,seat,policy,meter):
    class Driver(Projected):
        decks = spec[1:3]
        def answer(self,req):
            k,p = req["t"],req["p"]
            eng = self.eng
            if k not in policy.ck["selected"] or eng.gs.turn!=p-1:
                meter["untouched"]+=1
                return super().answer(req)
            start = perf_counter_ns()
            acts = a.enumerate_actions(eng,req)
            if len(acts)==1:
                return super().answer(req)
            frame = r.r172._synth_lossy_ch07_frame(eng,req,acts,len(eng.rows),include_public_zones=True)
            r.r174_wire.project(frame,eng,acts)
            prior = r.wire.infer(self.model,frame,own_deck_ids=r._DECK_IDS[spec[p]])
            assert prior["categories"]==a.action_categories(k,acts) and all(prior["mask"])
            if getattr(self,"move_turn",None)!=eng.gs.turn_no:
                self.move_turn,self.moves = eng.gs.turn_no,Moves()
            allow = self.moves.mask(prior["order"]) if k=="main_action" else [True]*len(acts)
            mid = perf_counter_ns()
            if p==seat:
                method = policy.ck["selected"][k]
                view = public_view(frame,eng,acts) if method=="D" else frame
                z = decision_inputs(view,prior,allow,method,r._DB)
                idx,_ = policy.decide(z)
                pick,_ = decode(prior["probabilities"],allow,z["ids"],idx)
                if hasattr(meter,"by_kind"):
                    stats = meter.by_kind[k]
                    stats["calls"] += 1
                    stats["trigger"] += int(idx!=z["raw"])
                    stats["changed"] += int(pick!=np.where(allow,prior["probabilities"],-1).argmax())
                    stats["preserved"] += int(pick==np.where(allow,prior["probabilities"],-1).argmax())
                    assert allow[pick]
                meter["target"]+=1
                meter["change"]+=int(pick!=np.where(allow,prior["probabilities"],-1).argmax())
                meter["extra_ns"]+=perf_counter_ns()-mid
                meter["base_ns"]+=mid-start
            else:
                pick = int(np.where(allow,prior["probabilities"],-1).argmax())
            if k=="main_action":
                self.moves.commit(prior["order"][pick])
            self.decision_sources[k,"model"]+=1
            return acts[pick].answer
    return old.game(spec,r._MODEL,seat,driver_cls=Driver)[0]


def smoke():
    old.init()
    policy = Policy(OUT/"candidate.pt")
    meter = Counter()
    games = []
    for i,x in enumerate(old.SEEN):
        spec = [1792000000+i,x,old.SEEN[(i+3)%8],1+i%2]
        game = play(spec,1+(i//2)%2,policy,meter)
        games.append(game)
        if not game["valid"]:
            print(game.get("error"))
            break
    write(OUT/"smoke.json",dict(games=games,meter=meter))
    print(len(games),meter)


if __name__=="__main__":
    smoke()
