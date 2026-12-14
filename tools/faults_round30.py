"""Isolated negative controls for layered_round30.py. Same three CLI paths.
Compile one changed method at a time from a temporary source copy. Never
touch installed code, game data, previous records or optimizer state.
"""
from contextlib import nullcontext
from copy import deepcopy
import inspect
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from textwrap import dedent
from unittest.mock import patch
import zlib

import layered_round30 as a
from layered_round30 import arena, cg, g, repo, out, require
import effects
from cards import Block
from test_continuous_gate import fixture


def adulterate(record,ref,job,mode):
    def alter(r,field,value):
        r["continuous"][0][field]=value
    row = next(i for i,x in enumerate(record["rows"]) if x["source"]=="effect_teacher")
    failed = next(i for i,x in enumerate(record["rows"]) if not x["receipt"])
    target = next(i for i,x in enumerate(record["continuous"]) if x["targets"])

    def wrong_target(r):
        t=r["continuous"][target]["targets"][0]
        if mode=="light":
            t[0]=-10
        else:
            t["uid"]=-10

    proof="witness" if mode=="light" else "strict"
    for name,reason,change in (
            ("version","worker identity",lambda r:r["job"].update(engine="old")),
            ("qualification",proof,lambda r:alter(r,"obligation","trusted")),
            ("source",proof,lambda r:alter(r,"source",-8)),
            ("recipient",proof,wrong_target),
            ("scope",proof,lambda r:alter(r,"scope","forged")),
            ("teacher","rows",lambda r:r["rows"][row].update(parent=-8)),
            ("rejection","obligations",lambda r:r["rules"].clear()),
            ("receipt","rows",lambda r:r["rows"][failed].update(receipt=True)),
            ("plan","worker identity",lambda r:r["job"].update(seed=0)),
            ("input","worker identity",lambda r:r["job"].update(decks_sha="bad")),
            ("eligibility","missing verdict",lambda r:r.update(training_eligible=True))):
        r=deepcopy(record)
        change(r)
        del r["seal"]
        r["seal"]=g.digest(r)
        try:
            a.compare(r,ref,job,mode)
        except ValueError as err:
            require(str(err)==reason, name+" unexpected rejection "+str(err))
            yield name,reason
        else:
            raise AssertionError(name)


FX=effects.EffectRuntime
INC="c.static_bonus[kind] = c.static_bonus.get(kind, 0) + val"
MUTANTS={
    "wrong value":(FX,"_numeric",INC,INC+" + 1"),
    "inversion":(FX,"cond","clause = clause.strip()",
                 'if clause=="Other && HasTrait 芸能界": return not original(self,clause,ctx,target)\n        clause = clause.strip()'),
    "missing":(FX,"_numeric",INC,"pass"),
    "double":(FX,"_numeric",INC,INC+" * 2"),
    "wrong recipient":(FX,"_numeric",INC,'ctx.source.static_bonus[kind] = val'),
    "stale":(arena.Engine,"recompute_static","c.static_bonus.clear()","pass"),
    "cache":(arena.GameState,"move","self.stage_revision += 1","pass"),
    "timed":(FX,"_numeric",INC,INC+"; c.timed_bonuses.clear()"),
    "unknown":(arena.Engine,"recompute_static","for group in groups:",
               'b.body.append("UncertifiedR30")\n                    for group in groups:'),
    "side effect":(FX,"_numeric",INC,INC+'; ctx.owner.played_names.add("spurious")'),
    "grant":(FX,"_numeric",INC,INC+'; c.timed_grants and c.timed_grants[0][0].body.__setitem__(0,"GainSoul 9")'),
}


def exercise(mode,leave):
    # Actual R29 filter and numeric body, synthetic board, no training qualification.
    e,p,s,c,t,opp=fixture(["If Other && HasTrait 芸能界","{","GainPower 500","}"])
    for x in (s,c,t):
        x.card.traits=("芸能界",)
    t.timed_bonuses.append(("power",100,2))
    t.timed_grants.append((Block("Auto","OnPlay",["GainSoul 1"]),3))
    body=s.card.blocks[0].body
    h=g.digest(body)
    require(h.startswith("75e3b705db79d9ca"),"fixture")
    e.registry={id(body):(s.card,0,"GiveAll",h)}
    if mode=="oracle":
        e.recompute_static=arena.Engine.recompute_static.__get__(e)
    with patch.object(cg,"Sweep",a.Light) if mode=="light" else nullcontext():
        e.recompute_static()
        first=([x.power() for x in (s,c,t,opp)],tuple(t.timed_grants[0][0].body),
               set(p.played_names),g.digest(body))
        if leave:
            e.gs.move(s,p.wr)
            e.recompute_static()
        if mode=="oracle":
            if first!=([0,1000,1100,500],("GainSoul 1",),set(),h):
                return "board or definition"
            if leave and (t.power()!=600 or c.power()!=500):
                return "revocation"
        elif any(v for k,v in e.rule_audit.items() if " static " in k):
            return "unresolved"
    return "miss"


def inject(folder,job,args):
    engine=job["engine"]
    sim=folder/"sim"
    sim.mkdir()
    for file in arena.ENGINE_FILES:
        (sim/file).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(arena.SIM/file,sim/file)
    with patch.object(arena,"SIM",sim):
        require(arena.engine_fingerprint()==engine,"source copy")
        for mode in ("oracle","strict","light"):
            require(exercise(mode,True)=="miss","clean control")
        for name,(cls,method,old,new) in MUTANTS.items():
            original=getattr(cls,method)
            path=sim/Path(inspect.getfile(cls)).name
            original_file=path.read_text(encoding="utf8")
            part=inspect.getsource(original)
            require(part.count(old)==1 and part in original_file,"patch "+name)
            altered=part.replace(old,new)
            path.write_text(original_file.replace(part,altered),encoding="utf8")
            changed=arena.engine_fingerprint()
            require(changed!=engine,"stale certification")
            veto=g.collect(job,*args)
            require(veto.get("exception")==["ValueError","engine identity"] and not veto["rows"]
                    and not veto["training_eligible"],"version veto")
            scope=dict(original.__globals__,original=original)
            exec(compile(dedent(altered),str(path),"exec"),scope)
            result=dict(engine=changed,version="invalid")
            # Bypass the version veto ONLY in this isolated test to measure each other layer.
            with patch.object(cls,method,scope[method]):
                for mode in ("oracle","strict","light"):
                    try:
                        result[mode]=exercise(mode,name in ("stale","cache"))
                    except ValueError as err:
                        require(str(err) in ("continuous: numeric total","continuous: attribute delta",
                            "continuous: condition or path","continuous: reset","continuous: cache",
                            "continuous: temporary effect changed","nonrecipient","definition",
                            "continuous: missing contribution","continuous: prior contribution"),str(err))
                        result[mode]=str(err)
            path.write_text(original_file,encoding="utf8")
            require(result["oracle"]!="miss","undetected by development control "+name)
            print(name,result,flush=True)
            yield name,result


if __name__=="__main__":
    bench=out
    plan=json.loads((bench/"plan.json").read_bytes())
    job=plan["jobs"][0]
    ref=a.reference(0)
    require(dict(job,version=ref["job"]["version"])==ref["job"],"baseline")
    d1={}
    for mode in ("light","strict"):
        data=json.loads(zlib.decompress((bench/f"1-{mode}/0.z").read_bytes()))
        a.compare(data,ref,job,mode)
        d1[mode]=dict(adulterate(data,ref,job,mode))
    with TemporaryDirectory() as tmp:
        d2=dict(inject(Path(tmp),job,a.inputs()[:3]))
    with (bench.parent/"faults.json").open("xb") as output:
        output.write(g.canonical(dict(records=d1,implementation=d2,training_eligible=False)))
