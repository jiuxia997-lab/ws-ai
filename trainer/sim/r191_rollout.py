"""Single-process rules adapter. Importing this module never starts a game."""
from collections import Counter
import os

import torch
import arena
import live_search
import training_gate
import training_cert
import world_batch
from r191_policy import base, choose, project, require, state_hash
from r191_replay import manifest, seal
from r191_losses import targets


def proof(eng):
    t = eng.terminal
    return dict(t,conserved=conserve(eng.gs),post_answers=len(eng.rows)-t["answers"],
                tail=[[a,b] for _,a,b in eng.gs.moves[t["move"]:]])


def verify_engine(eng):
    require(conserve(eng.gs), "conservation")
    if eng.gs.game_over:
        require(training_cert.terminal_valid(proof(eng),eng.gs.winner),"terminal boundary")
    else:
        require(not eng.gs.effect_zone.size,"unresolved effect")
    for key in eng.rule_audit:
        require(key.startswith(("unverified program: ","unverified grants: ","unverified cost: ")),key)
    for tx in eng.programs:
        require(not any(tx.get(k) for k in ("unsupported","unknown_conditions","unknown_control_flows")),
                "incomplete program")


class GuardEffects(training_gate.StrictEffects):
    def command(self,i):
        require(not self.gs.game_over,"post-terminal effect")
        return super().command(i)


class Search(world_batch.SixWorldSearcher):
    """B/C require explicit base-only branch policy. Root always uses full model."""
    def _eval_end_of_turn_value(self, eng, me_idx, *, defer=False):
        verify_engine(eng)
        self.active["terminal"] = eng.gs.winner is not None
        return super()._eval_end_of_turn_value(eng,me_idx,defer=defer)

    def _branch_steps(self,frame,cand_idx,det_seed,audit,batch=None):
        steps = super()._branch_steps(frame,cand_idx,det_seed,audit,batch)
        response = None
        while True:
            self.active = audit
            try:
                request = steps.send(response)
            except StopIteration as done:
                return done.value
            response = yield request


def frame_for(eng,req,actions,seq):
    import r172_validate_live_search_ab as live
    import r174_wire
    frame = live._synth_lossy_ch07_frame(eng,req,actions,seq,include_public_zones=True)
    return r174_wire.project(frame,eng,actions)


def conserve(gs):
    zones = [gs.trigger_zone,gs.damage_zone,gs.effect_zone]
    for p in gs.players:
        zones.extend(p.zones.values())
        zones.extend(p.stage.values())
        zones.extend(c.markers for c in p.all_stage_cards() if c.markers)
    ids = [(c.owner,c.uid) for z in zones for c in z.cards]
    return len(ids)==len(set(ids))==100 and Counter(o for o,_ in ids)=={0:50,1:50}


def check_visible(gs,req):
    """Reject hidden handles before encoding. Only a disclosed choice can pin deck cards."""
    seat = req["p"]-1
    requested = set(req.get("uids") or ())
    if req.get("uid") is not None:
        requested.add(req["uid"])
    offered = {}
    if req["t"]=="choose" and req.get("ids") is not None:
        offered = dict(zip(req["uids"],req["ids"],strict=True))
    for player in gs.players:
        hidden = [c for c in player.memory.cards if not c.face_up]
        for zone in player.stage.values():
            if zone.top and zone.top.markers:
                hidden.extend(c for c in zone.top.markers.cards if not c.face_up)
        if player.idx != seat:
            hidden.extend(player.hand.cards)
        stock = gs.trackers[player.idx].snapshot(player.stock.size)
        hidden.extend(c for c,k in zip(player.stock.cards,stock) if k is None)
        require(requested.isdisjoint(c.uid for c in hidden),"hidden candidate")
        for card,known in zip(player.deck.cards,gs.known_decks[seat][player.idx],strict=True):
            if card.uid in requested:
                require(known==(card.uid,card.id) or offered.get(card.uid)==card.id,
                        "undisclosed deck candidate")


class Driver(arena.ArenaDriver):
    def __init__(self, eng, snapshot, rng, rows, search):
        super().__init__(eng,base(snapshot._net),rng,model_decisions=arena.ZERO_TEACHER_SCOPE)
        self.snapshot,self.rows,self.search = snapshot,rows,search
        self.heuristic = None

    def decide(self,kind,req,actions):
        from r174_observer_pairs import perturb
        eng,gs = self.eng,self.eng.gs
        seq = len(self.rows)
        seat = req["p"]-1
        backend = self.search if (gs.turn==seat and kind in live_search.PHASE_FOR_DECISION
                                  and len(actions)>1) else None
        def view():
            return (project(eng,req,actions,self.model,kind),
                    frame_for(eng,req,actions,seq+1) if backend else None)
        x,frame = view()
        with perturb(eng,req,Counter(),include_faces=True):
            require(view()==(x,frame),"hidden information")
        result = choose(self.snapshot,x,self.rng,backend,frame)
        if backend:
            result.update(branch_version=self.snapshot.version, branch_weights=backend.weights)
            result["leaf"] = [dict(candidate=b["index"],seed=b["seed"],value=b["value"],
                                   terminal=b["terminal"]) for b in backend.branches]
        j = result["pick"]
        # The executor consumes the same action object that generated x.
        require(x==project(eng,req,actions,self.model,kind),"projection changed")
        row = dict(x=x,seq=seq,turn=gs.turn_no,phase=str(gs.phase),decision=kind,
                   actor=self.snapshot.version,player=seat,observed=True,executed=x["actions"][j],
                   **result)
        row["receipt"] = seal(row)
        self.rows.append(row)
        return j

    def _score_and_pick(self,dec_type,sub_req,actions):
        # Composite ArenaDriver requests use a generator per subdecision.
        yield from ()
        return self.decide(dec_type,sub_req,actions),None,None,None

    def answer(self,req):
        check_visible(self.eng.gs,req)
        kind = req["t"]
        require(kind in arena.ZERO_TEACHER_SCOPE,"unauthorized decision")
        if kind in ("mulligan","counter","encore","deck_reorder","multi","number") or (
                kind in ("choose","end_discard") and req.get("amt",1)>1):
            before = self.decision_sources.copy()
            answer = super().answer(req)
            delta = self.decision_sources-before
            require(sum(delta.values())==1 and all(k[1] in ("model","forced") for k in delta),
                    "fallback")
            return answer
        actions = arena.enumerate_actions(self.eng,req)
        require(actions,"empty menu")
        return actions[self.decide(kind,req,actions)].answer


def play(spec,db,decks,snapshots,contract,*,search=True,branch_mode=None,returns=None,limit=2048):
    policies = [snapshots[v] for v in spec["versions"]]
    game = dict(spec=spec,models=list(map(manifest,policies)),pins=contract,rows=[],errors=[],
                ended=False,truncated=True,terminal=None,winner=None,returns=returns or {})
    try:
        for actor in policies:
            actor.check()
        ids = [decks[d] for d in spec["names"]]
        gs = live_search.TrackedState(db,ids,seed=spec["seed"])
        gs.moves = []
        eng = training_gate.StrictEngine(gs,spec["seed"],deck_reorder=True)
        eng.fx = GuardEffects(eng)
        eng.fx.program_digests = {}
        eng.clock_audit = eng.slot_enabled = True
        eng.protected_seats = {1,2}
        eng.episode,eng.rows = spec["game_id"],[{"seq":0}]
        eng.attack_observer = lambda *_: None
        drivers = []
        for i,actor in enumerate(policies):
            backend = None
            if search:
                require(os.environ.get("WS_GAME_ROOT") and branch_mode=="snapshot_base",
                        "explicit v4 branch policy required")
                model = base(actor._net)
                require(world_batch.supports_v4(model),"v4 CPU contract")
                backend = Search(model,db,ids[i],ids[1-i])
                backend.weights = state_hash(model)
            drivers.append(Driver(eng,actor,torch.Generator().manual_seed(spec["seed"]+i+1),
                                  game["rows"],backend))
        gen = eng.play_game(first_player=spec["first"])
        req = next(gen,None)
        while req is not None:
            require(not gs.game_over and len(eng.rows)<=limit and gs.turn_no<=200,"truncated or post-end")
            require(not gs.effect_zone.size and conserve(gs),"zone integrity")
            answer = drivers[req["p"]-1].answer(req)
            eng.rows.append({"seq":len(eng.rows)-1})
            try:
                req = gen.send(answer)
            except StopIteration:
                break
        require(gs.game_over and eng.terminal,"unfinished")
        verify_engine(eng)
        game.update(ended=True,truncated=False,winner=gs.winner,terminal=proof(eng))
        targets(game["rows"],gs.winner,**game["returns"])
        for actor in policies:
            actor.check()
    except Exception as exc:
        game["errors"].append(f"{type(exc).__name__}: {exc}")
    return game
