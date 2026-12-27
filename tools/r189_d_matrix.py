"""Bounded DSL inventory. A static candidate is not an observed successful execution."""
import ast
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
import textwrap

import python_acts
import rules
from effects import Ctx, CostStatus, EffectRuntime, STATIC_FLAGS
from state import GameState
from test_r189d import database

BASE = Path("D:/temp/ws-d11-native-9bfda18")
DECKS = "tuizi xingta airen_v2 hyj mxd 8yfc 8ytjll gay jukufll wuyue tdc dct".split()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def dispatch():
    ops = set()
    for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(EffectRuntime._exec)))):
        if isinstance(node,ast.Compare) and getattr(node.left,"id",None)=="cmd":
            ops.update(x.value for x in ast.walk(node.comparators[0])
                       if isinstance(x,ast.Constant) and isinstance(x.value,str))
    return ops


def inventory():
    db = database()
    ops = dispatch()
    rows = {}
    old = json.loads((BASE/"r189-ac2/frozen/dictionary.json").read_text("utf8"))
    timings = inspect.getsource(rules.Engine) + inspect.getsource(EffectRuntime)
    for dk in DECKS:
        path = Path("decks/ch07")/(dk+".txt")
        assert digest(path)==old[dk]["copy"]
        ids = list(dict.fromkeys(db.load_deck(path)))
        assert set(ids)==set(old[dk]["cards"])
        gs = GameState(db,[[],[]])
        p = gs.players[0]
        eng = rules.Engine(gs,None)
        counts,missing,policy = Counter(),{},[]
        stage = []
        for cid in ids:
            card = db.get(cid)
            inst = gs.spawn(card,0)
            gs.move(inst,p.hand)
            bound = dict(python_acts.bound_blocks(card))
            for i,b in enumerate(card.blocks):
                key = f"{cid}#{i}"
                counts["parsed"]+=1
                counts[b.label]+=1
                counts["granted"]+=int(b.granted)
                why = set()
                if b.label=="Act" and not b.granted and i not in bound:
                    why.add(python_acts.unsupported(b) or "unsupported_target")
                if b.label=="Auto":
                    for t in ([b.arg] if b.arg.startswith("PlacedByIf ") else b.arg.split("|")):
                        if (t not in rules.AUTO_TIMING_ALIASES and t not in timings
                                and not t.startswith(("OnSpecificClimaxPlay ","PlacedByIf ","Encore "))):
                            why.add("unsupported_timing "+t)
                if b.label=="Cont" and not b.granted and b.arg=="GiveSelf" and b.body:
                    stage.append((len(b.body),cid))
                if b.label=="HandAction":
                    policy.append(key+" unrepresented_action hand")
                if b.label=="Act" and b.granted and i not in bound and python_acts.unsupported(b):
                    why.add("unsupported_grant")
                specs = [b.arg] if b.label=="Act" and i not in bound else []
                for raw in b.body:
                    line = raw.strip()
                    if not line or line in ("{","}") or line.startswith("//"):
                        continue
                    op,_,arg = line.partition(" ")
                    if op=="PayCost":
                        specs.append(arg)
                    if op=="GainSpecialEffect":
                        if arg=="CanAttackBackstage":
                            counts["rear"]+=1
                            policy.append(key+" unrepresented_action rear")
                        elif arg not in STATIC_FLAGS and arg!="DoubleTrigger":
                            why.add("unsupported_opcode "+line)
                    if op=="TargetLocation" and arg.lower() not in (
                            "revealed","scryarea","marker","anystage","inbattle") and eng.fx.zone_of(p,arg) is None:
                        why.add("unsupported_target "+arg)
                    if op=="GainEffect" and not b.grants:
                        why.add("unsupported_grant")
                    if op in ("RememberSlot","PlaceOnRememberedSlot") and b.granted and b.body and (
                            any("ScheduleEffectWithTargets StartEncorePhase" in [x.strip() for x in parent.body] and
                                any(b is child for group in parent.grants.values() for child in group)
                                for parent in card.blocks)):
                        continue
                    if op not in ops and op not in ("Tag","InWaitingRoom","TriggerCheck"):
                        why.add("unsupported_opcode "+op)
                for spec in specs:
                    for cost in spec.split(" OR "):
                        if eng.fx.cost_plan(cost,Ctx(inst,p)).status is CostStatus.UNSUPPORTED:
                            why.add("unsupported_cost "+cost)
                if why:
                    missing[key]=sorted(why)
                else:
                    counts["executable"]+=1
        # Exactly one controlled stage per deck. No shuffled games or rollouts.
        cid = min(stage)[1]
        unit = gs.spawn(db.get(cid),0)
        gs.move(unit,p.stage["mid"])
        eng.rule_audit = Counter()
        eng.recompute_static()
        menu = eng.legal_main_actions(p)
        assert menu[-1]["kind"]=="pass" and not gs.effect_zone.size
        gaps = [key for key in eng.rule_audit if not key.startswith("unverified ")]
        state = "READY_FOR_SMOKE" if dk=="8yfc" else "READY_EXISTING"
        if missing or gaps:
            state = "CONDITIONAL"
        if policy:
            state = "POLICY_UNREPRESENTED"
        rows[dk]=dict(counts=counts,missing=missing,policy=policy,status=state,
                      static_probe=cid,menu=len(menu),gaps=gaps,
                      frozen_blocks=sum(len(c["programs"]) for c in old[dk]["cards"].values()))
    return rows


if __name__=="__main__":
    rows = inventory()
    before = json.loads((BASE/"r133/before.json").read_text("utf8"))
    assert len(before)==85 and all(digest(BASE/k)==v for k,v in before.items())
    sha = digest(BASE/"r189-ac3/manifest.json")
    assert sha=="cf092a25c2f2cde38b61cfd007f178befd2dc3cab0e7a926c27bcff9de6f436f"
    (BASE/"r189-d/matrix.json").write_text(json.dumps(dict(decks=rows,protected=85,
        c2_manifest=sha),ensure_ascii=False,indent=2),encoding="utf8")
    print(Counter(row["status"] for row in rows.values()))
