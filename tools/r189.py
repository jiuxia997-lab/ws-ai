"""Frozen CPU simulation, one file per game, no training or client changes."""
import gzip
import json
import math
import statistics
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cards
import r188
import training_cert as cert
from r188 import r, DECKS, PARENT, init
from r189_repro import OUT


def put(path, obj):
    with path.open("x", encoding="utf8") as file:
        json.dump(obj, file, ensure_ascii=False, allow_nan=False, default=str)


def read(path):
    return json.loads(path.read_text("utf8"))


def schedule(keys, start, count, acceptance=False):
    games = []
    for i in range(count):
        a = keys[i % len(keys)]
        b = keys[(i+1+(i//len(keys)) % (len(keys)-1)) % len(keys)]
        for left, right in ((a,b),(b,a)):
            games.append([start+i, left, right, 1, 0, "raw" if acceptance and i >= 12 else "v4"])
    return games


def coverage():
    import r188_controls
    init()
    decks = r188.inventory()
    controls, blocked = {}, {}
    for dk, data in decks.items():
        results, missing = {}, []
        for cid, item in data["cards"].items():
            c = r._DB.cards[cid]
            for kw in c.kws:
                name = kw.split("(")[0]
                if (name in r._DB.macros and name not in cards.MACROS_BY_CATEGORY.get(c.cat, ())
                        and name not in cards.APPENDED_MACROS):
                    missing.append(cid+" macro "+kw)
            for block in c.blocks:
                if block.label == "Auto" and block.arg in (
                        "OnLevelUp","StartDrawPhase","StartMainPhase","OnDirectAttack",
                        "OnOtherPlacedOnStageFromHand","OnPlayedNormally","OnDamageCancel"):
                    missing.append(cid+" timing "+block.arg)
            for a in item["acts"]:
                if a["granted"]:
                    continue
                if a["index"] is None:
                    missing.append(cid+" "+a["reason"])
                    continue
                name = cid+"#"+str(a["index"])
                try:
                    results[name] = r188_controls.probe(dk,cid,a["index"])
                except Exception:
                    results[name] = dict(error=traceback.format_exc())
                    missing.append(name+" control")
        controls[dk], blocked[dk] = results, sorted(set(missing))
        print(dk,len(results),blocked[dk][:3],flush=True)
    put(OUT/"controls.json", controls)
    put(OUT/"dictionary.json", decks)
    put(OUT/"blocked.json", blocked)


def freeze(stage, eligible=None):
    import subprocess
    assert r.digest(r.CHAMP_CKPT) == PARENT
    blocked = read(OUT/"blocked.json")
    keys = DECKS if stage == "A" else eligible
    assert len(keys) >= 2 and set(keys) <= set(DECKS)
    games = schedule(keys, 1891000000 if stage=="A" else 1893000000,
                     24 if stage=="A" else 256, stage=="A")
    plan = dict(stage=stage, games=games, parent=PARENT, policy=r.POLICIES["v4"],
                rules=cert.RULES, version=cert.VERSION, blocked=blocked,
                eligible=[k for k in keys if not blocked[k]],
                freeze=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                dictionary=cert.digest(OUT/"dictionary.json"),
                controls=cert.digest(OUT/"controls.json"), workers=6)
    put(OUT/(stage+"-plan.json"),plan)
    return plan


def conserve(gs):
    zones = [gs.trigger_zone, gs.damage_zone, gs.effect_zone]
    for p in gs.players:
        zones.extend(p.zones.values())
        zones.extend(p.stage.values())
        zones.extend(c.markers for c in p.all_stage_cards() if c.markers)
    ids = [(c.owner,c.uid) for z in zones for c in z.cards]
    return len(set(ids)) == len(ids) == 100 and sum(i==0 for i,_ in ids)==50


def sample(prior, actions, event):
    x = {k:prior[k] for k in ("state","mask","candidates","card_ids")}
    # Physical UIDs reflect deck construction. Keep only menu-local identities.
    local = {}
    def token(uid):
        return None if uid is None else local.setdefault(uid,len(local))
    x["actions"] = [dict(kind=a.kind, card=(a.card or {}).get("id"), slot=a.slot,
                          ability=a.ability_index, destination=a.destination, skip=a.skip,
                          source=a.source, target=token(a.target), instance=token(a.instance), amount=a.amount) for a in actions]
    n = len(actions)
    worlds = [None]*n
    seeds = []
    for i in event["proposed"]:
        branches = [b for b in event["branches"] if b["index"]==i]
        current = [b["seed"] for b in branches]
        if seeds and seeds != current:
            raise ValueError("world alignment")
        seeds = current
        worlds[i] = [b["value"] for b in branches]
    means = [event["info"]["scores"].get(i) for i in range(n)]
    p = prior["probabilities"]
    ordered = sorted((i for i in range(n) if worlds[i]),key=lambda i:-means[i])
    best, second = ordered[:2]
    differences = [a-b for a,b in zip(worlds[best],worlds[second])]
    gap = means[best]-means[second]
    se = statistics.stdev(differences)/math.sqrt(6)
    y = dict(turn=event["turn"],seat=event["seat"],window=event["kind"],
             decision=event["decision"],prior=p,ranking=sorted(range(n),key=lambda i:-p[i]),
             worlds=worlds,mean=means,seeds=seeds,gap=gap,se=se,pick=event["index"],
             tier="tie" if gap < 1e-7 else "reliable" if gap >= max(.015,2*se) else "weak")
    cert.validate(x,y)
    return x,y


def execution(a):
    # Event and trigger traces use different source keys. An unknown shape
    # must stop admission, never synthesize a successful payment.
    if ("event" in a) == ("card" in a):
        raise ValueError("ambiguous execution source")
    return dict(card=a["event"] if "event" in a else a["card"],
                trigger="event" if "event" in a else a.get("trigger"),cost=a.get("cost"),
                ability=a.get("ability"),paid=a.get("paid"),resolved=a.get("resolved"))


def game(job):
    plan, index = job
    try:
        return run_game(job)
    except Exception:
        name = plan["stage"]+f"{index:04d}"
        put(OUT/(name+".failure.json"),dict(spec=plan["games"][index],stack=traceback.format_exc()))
        return name,"REJECT",0,None,["export failure"]


def run_game(job):
    plan, index = job
    spec = plan["games"][index]
    name = plan["stage"]+f"{index:04d}"
    log = OUT/(name+".start")
    put(log, spec)
    xs, ys, events, answers, violations, failures = [], [], [], [], [], []
    branch_rules = set()
    engine, project, step, play = r.g.StrictEngine, r.project, r.search_step, r.play
    cls = r.ls.LiveWithinTurnSearcher
    branch = cls._branch_steps
    root = []
    cache = []

    class Witness(engine):
        def play_game(self, *args, **kwargs):
            root.append(self)
            gen = super().play_game(*args, **kwargs)
            try:
                req = next(gen)
                while True:
                    ans = yield req
                    answers.append([req["t"],ans,len(self.ability_trace),len(self.gs.moves)])
                    req = gen.send(ans)
            except StopIteration as end:
                return end.value

    def record(*args):
        result = project(*args)
        if not cache:
            cache.append(result[1])
        return result

    def watch(self, frame, idx, seed, audit, batch=None):
        it = branch(self, frame, idx, seed, audit, batch)
        f = it.gi_frame
        try:
            value = yield from it
            local = f.f_locals
            eng = local.get("eng")
            if eng:
                if not eng.gs.game_over and eng.gs.effect_zone.size:
                    branch_rules.add("branch command: unresolved effect zone")
                branch_rules.update(k for k in eng.rule_audit if not k.startswith(
                    ("unverified program: ","unverified grants: ","unverified cost: ")))
                for tx in eng.programs:
                    for field in ("unsupported","unknown_conditions","unknown_control_flows"):
                        if tx.get(field):
                            branch_rules.add(str(tx.get("card"))+" command: "+str(tx[field]))
            if value is None:
                failures.append(dict(decision=frame.get("decision"),action=idx,seed=seed,
                                     reason=audit.get("error","unmatched"),line=f.f_lineno))
            return value
        except Exception:
            failures.append(dict(decision=frame.get("decision"),action=idx,seed=seed,
                                 stack=traceback.format_exc()))
            raise

    def trace(eng,req,acts,number,search,event,probe):
        cache.clear()
        before = r.snapshot(eng.gs)
        if eng.gs.effect_zone.size or not conserve(eng.gs):
            violations.append("zone integrity")
        ans = step(eng,req,acts,number,search,event,probe)
        if r.snapshot(eng.gs) != before:
            violations.append("root contamination")
        if not isinstance(search,r.WorldChecked):
            violations.append("backend")
        if event["source"]=="searched":
            x,y = sample(cache[0],acts,event)
            y.update(seq=len(answers),game=name,seed=spec[0])
            xs.append(x)
            ys.append(y)
        return ans

    def capture(*args):
        row = play(*args)
        events.extend(row["events"])
        return row

    r.g.StrictEngine,r.project,r.search_step,r.play,cls._branch_steps = Witness,record,trace,capture,watch
    try:
        row = r188.play(spec)
    finally:
        r.g.StrictEngine,r.project,r.search_step,r.play,cls._branch_steps = engine,project,step,play,branch
    eng = root[0]
    if not conserve(eng.gs) or len(answers)!=row["steps"] or failures:
        violations.append("path integrity")
    # Persist the original evidence before any label conversion.
    if any("event" in a or "card" not in a for a in row["trace_actions"]):
        with gzip.open(OUT/(name+".source.gz"), "xt", encoding="utf8") as file:
            json.dump(dict(row=row,events=events,answers=answers,moves=eng.gs.moves,
                           programs=eng.programs),file,default=str,ensure_ascii=False)
    for i,y in enumerate(ys):
        start = answers[y["seq"]][2]
        end = answers[ys[i+1]["seq"]][2] if i+1<len(ys) else len(row["trace_actions"])
        y["execution"] = [execution(a) for a in row["trace_actions"][start:end]]
        y.update(value=1 if row["winner"]==y["seat"]-1 else -1, trace_span=[start,end])
    if row["fb"] or row["branch_errors"]:
        violations.append("nonmodel response or failed branch")
    if any("safety limit" in k or "partial payment" in k for k in branch_rules):
        violations.append("unsafe branch")
    if not {e["kind"] for e in events if e.get("source")=="searched"} <= row["checks"].keys():
        violations.append("missing isolation probe")
    row.update(verified_steps=len(answers), samples=len(ys), violations=violations,
               branch_rules=sorted(branch_rules), freeze=plan["freeze"], id=name)
    row["cert"] = cert.classify(row,plan)
    row["data_status"] = row["cert"]["status"]
    audit = dict(game=row, answers=answers, events=events, moves=eng.gs.moves,
                 programs=eng.programs, failures=failures)
    paths = []
    for suffix, data in (("audit",audit),("x",xs),("y",ys)):
        path = OUT/(name+"."+suffix+".gz")
        with gzip.open(path,"xt",encoding="utf8",compresslevel=2) as file:
            json.dump(data,file,default=str,ensure_ascii=False,allow_nan=False)
        paths.append(cert.digest(path))
    row["sha"] = paths
    put(OUT/(name+".json"),row)
    return name,row["data_status"],row["samples"],row["seconds"],row["errors"]


def batch(plan,start,stop):
    import subprocess
    assert subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==plan["freeze"]
    assert cert.digest(OUT/"dictionary.json")==plan["dictionary"]
    assert r.digest(r.CHAMP_CKPT)==plan["parent"]
    for dk,d in read(OUT/"dictionary.json").items():
        assert r.digest(r188.ROOT/(dk+".txt"))==d["copy"]
    t = time.monotonic()
    failed = []
    with ProcessPoolExecutor(plan["workers"],initializer=init) as pool:
        for result in pool.map(game,((plan,i) for i in range(start,stop))):
            print(round(time.monotonic()-t,2),result,flush=True)
            if result[1]=="REJECT":
                failed.append(result[0])
    if failed:
        raise RuntimeError(("batch rejected",failed))


if __name__=="__main__":
    if sys.argv[1]=="controls":
        coverage()
    elif sys.argv[1]=="accept":
        batch(freeze("A"),0,48)
