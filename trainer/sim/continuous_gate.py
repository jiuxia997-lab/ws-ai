"""Bounded numeric CONT evidence. No change to the production evaluator."""
from collections import Counter
from functools import lru_cache
import re

from state import STAGE_ORDER


def check(ok, reason):
    if not ok:
        raise ValueError("continuous: " + reason)


def stage(p):
    return [p.stage[s].top for s in STAGE_ORDER if p.stage[s].top is not None]


def eligible(clause, p, src, dst, turn):
    if clause == "MyTurn":
        return turn == p.idx
    if clause == "OpponentsTurn":
        return turn != p.idx
    if clause == "Compare ClimaxInWaitingRoom 2 OrLess || If Compare ClimaxInWaitingRoom 6 OrMore":
        count = sum(c.card.cat == "Climax" for c in p.wr.cards)
        return count <= 2 or count >= 6
    pair = re.fullmatch(r"Not CardNamePlayedThisTurn (.+?) && NameEquals (.+)",clause)
    if pair:
        return pair[1] not in p.played_names and dst.card.name == pair[2]
    trait = re.fullmatch(r"(Other && )?HasTrait ([^ &]+)",clause)
    if trait:
        return (not trait[1] or dst is not src) and bool(set(trait[2].split("|")) & set(dst.card.traits))
    count = re.fullmatch(r"StageContains ([12]) Other && HasTrait ([^ &]+)",clause)
    if count:
        return sum(c is not src and bool(set(count[2].split("|")) & set(c.card.traits))
                   for c in stage(p)) >= int(count[1])
    every = re.fullmatch(r"Not StageContains 1 Not HasTrait ([^ &]+)",clause)
    if every:
        return all(set(every[1].split("|")) & set(c.card.traits) for c in stage(p))
    return None


@lru_cache(maxsize=128)
def numeric(body):
    """Only flat integer additions under up to two positive If blocks."""
    depth = 0
    ops = []
    for i,line in enumerate(body):
        text = line.strip()
        if text.startswith("If "):
            if depth >= 2 or i+1 == len(body) or body[i+1].strip() != "{":
                return None
            ops.append((i,depth,"if",text[3:]))
            depth += 1
        elif text == "{":
            if not i or not body[i-1].strip().startswith("If "):
                return None
        elif text == "}":
            depth -= 1
            if depth < 0:
                return None
        else:
            m = re.fullmatch(r"(GainPower|GainSoul|LoseLevel|ChangeCost) (-?[0-9]+)",text)
            if not m:
                return None
            attr = {"GainPower":"power","GainSoul":"soul","LoseLevel":"level","ChangeCost":"cost"}[m[1]]
            amount = int(m[2]) * (-1 if attr=="level" else 1)
            ops.append((i,depth,attr,amount))
    if depth or not any(op[2]!="if" for op in ops):
        return None
    return ops


def vector(c):
    return [c.power(),c.soul(),c.level(),c.cost()]


FIELDS = ("power","soul","level","cost")


def components(c):
    base = [getattr(c.card,k) for k in FIELDS]
    extra = [sum(v for name,v,_ in c.timed_bonuses if name==k) for k in FIELDS]
    extra[0] += c.counter_power
    return base,extra


def total(base, extra, bonus):
    raw = [x+y+bonus.get(k,0) for k,x,y in zip(FIELDS,base,extra)]
    raw[-1] = max(0,raw[-1])
    return raw


def grant(b):
    return (id(b),b.label,b.arg,tuple(b.body),b.uses_per_turn,b.activation_requirement,
            tuple((k,tuple(grant(x) for x in children)) for k,children in b.grants.items()))


def guard(c):
    return (tuple(c.timed_bonuses),tuple((grant(b),exp) for b,exp in c.timed_grants),c.counter_power,c.pos,c.zone,c.owner)


def dependencies(gs):
    # Never substitute this fingerprint for the game's stamp. Reject a stale hit.
    def identity(c):
        return (c,c.uid,c.id,c.owner,c.zone,c.card.traits,c.card.name,c.card.cat,
                tuple(grant(b) for b in c.card.blocks if b.label=="Cont"),
                tuple((grant(b),expiry) for b,expiry in c.timed_grants if b.label=="Cont"))
    return (gs.turn,gs.turn_no,gs.stage_revision,
            tuple(tuple(identity(c) for c in stage(p)+p.climax.cards) for p in gs.players),
            tuple(tuple(c.uid for c in p.memory.cards if c.face_up) for p in gs.players))


def cached_result(gs):
    return [(c,dict(c.static_bonus),tuple(map(grant,c.static_grants)),tuple(c.extra_triggers))
            for p in gs.players for c in stage(p)+p.climax.cards]


class Sweep:
    """One actual rebuild. Validate each recipient and reset before discharging obligations."""
    def __init__(self, engine, hand=None):
        self.e = engine
        self.hand = hand
        self.expected = {}
        self.seen = Counter()
        self.proofs = []
        self.sweep_id = engine.sweep_count
        engine.sweep_count += 1
        self.group = None
        self.members = []
        self.reset = set()
        for p in ([hand] if hand else engine.gs.players):
            board = stage(p)
            if hand:
                self.members.extend(p.hand.cards)
                for c in p.hand.cards:
                    self.add(c,p,"InHand",[c])
                for c in p.memory.cards:
                    if c.face_up:
                        self.add(c,p,"MemoryGiveHand",p.hand.cards)
            else:
                self.members.extend(board+p.climax.cards)
                for c in board+p.climax.cards:
                    self.add(c,p,"GiveSelf",[c])
                    self.add(c,p,"GiveAll",board)
                    if c.markers:
                        for m in c.markers.cards:
                            if m.face_up and m.owner==p.idx and m.zone is c.markers and c.markers.host is c:
                                self.add(m,p,"MarkerGiveOwner",[c])
        self.temp = {c:guard(c) for c in self.members}
        self.bonuses = {c:{} for c in self.members}

    def add(self, c, p, scope, targets):
        for i,b in enumerate(c.card.blocks):
            if b.label!="Cont" or b.granted or b.arg!=scope:
                continue
            ops = numeric(tuple(b.body))
            if not ops or b.grants:
                continue
            if any(key=="if" and eligible(value,p,c,c,self.e.gs.turn) is None
                   for _,_,key,value in ops):
                continue
            key = (c,id(b.body))
            check(key not in self.expected,"ambiguous block")
            check(c.owner==p.idx and self.e.gs.cards_by_uid[c.uid] is c,"source")
            check(c.zone is not None and c in c.zone.cards and
                  (scope not in ("GiveSelf","GiveAll") or
                   (c.zone is p.climax or (c.on_stage and p.stage.get(c.zone.name) is c.zone))),"source zone")
            self.expected[key] = (p,i,scope,tuple(targets),ops)

    def cleared(self,c):
        check(c in self.members and c not in self.reset and not c.static_bonus,"reset")
        self.reset.add(c)

    def start(self, body, src, p, targets, obligation):
        self.group = None
        key = (src,id(body))
        if key not in self.expected:
            return
        owner,i,scope,domain,ops = self.expected[key]
        check(p is owner and src.card.blocks[i].arg==scope,"scope")
        check(targets or not domain,"empty targets")
        if any(k=="if" for _,_,k,_ in ops) or scope=="MemoryGiveHand":
            check(len(targets)==1 or not domain,"recipient grouping")
        else:
            check(tuple(targets)==domain,"target set")
        check(all(t in domain and t in self.reset and t.owner==p.idx
                  and self.e.gs.cards_by_uid[t.uid] is t for t in targets),"target")
        for t in targets:
            self.seen[key,t] += 1
            check(self.seen[key,t]==1,"duplicate recipient")
        conditions, path, delta = [], [], Counter()
        enabled = [True]
        for pc,depth,kind,value in ops:
            enabled = enabled[:depth+1]
            if enabled[-1]:
                path.append(pc)
            if kind=="if":
                active = enabled[-1] and bool(targets)
                answer = active and eligible(value,p,src,targets[0],self.e.gs.turn)
                if active:
                    conditions.append([value,answer])
                enabled.append(answer)
            elif enabled[-1]:
                delta[kind]+=value
        before = {c:dict(c.static_bonus) for c in self.members}
        for t in targets:
            check(before[t]==self.bonuses[t],"prior contribution")
        self.group = dict(obligation=obligation,sweep=self.sweep_id,source=src.uid,card=src.id,seat=p.idx+1,
                          slot=src.zone.name,pos=src.pos,block=i,scope=scope,dynamic=False,
                          turn=self.e.gs.turn_no,phase=self.e.gs.phase,conditions=conditions,path=path,
                          delta=dict(delta),actual_path=[],actual_conditions=[],targets=[])
        self.before,self.targets,self.source = before,tuple(targets),src
        self.special = [(tuple(map(grant,c.static_grants)),list(c.extra_triggers)) for c in self.members]

    def finish(self,ctx):
        r = self.group
        if r is not None:
            check(ctx.source is self.source and ctx.owner.idx+1==r["seat"],"returned source")
            check(not ctx.unsupported and r["path"]==r["actual_path"]
                  and r["conditions"]==r["actual_conditions"],"condition or path")
            check(tuple(ctx.continuous_recipients)==self.targets,"effective recipients")
            check(self.special==[(tuple(map(grant,c.static_grants)),list(c.extra_triggers)) for c in self.members],
                  "grant mutation")
            for c in self.members:
                old = self.before[c]
                expected = old.copy()
                if c in self.targets:
                    for k,v in r["delta"].items():
                        expected[k]=expected.get(k,0)+v
                    base,extra = components(c)
                    final = vector(c)
                    check(final==total(base,extra,expected),"numeric total")
                    r["targets"].append(dict(uid=c.uid,base=base,temporary=extra,prior=old,
                                             actual={k:c.static_bonus.get(k,0)-old.get(k,0)
                                                     for k in r["delta"]},final=final))
                check(c.static_bonus==expected,"attribute delta")
            self.proofs.append(r)
        # Unverified calls stay charged. Their results are only the next baseline.
        for c in self.reset:
            self.bonuses[c] = dict(c.static_bonus)
        self.group = None

    def close(self):
        check(self.reset==set(self.members),"missing reset")
        for key,(_,_,_,targets,_) in self.expected.items():
            check(all(self.seen[key,c]==1 for c in targets),"missing contribution")
        for c in self.members:
            check(self.temp[c]==guard(c),"temporary effect changed")
            check(c.static_bonus==self.bonuses[c],"unobserved change")
        for r in self.proofs:
            check(self.e.rule_audit[r["obligation"]] > 0,"missing obligation")
            self.e.rule_audit[r["obligation"]] -= 1
        self.e.continuous.extend(self.proofs)
