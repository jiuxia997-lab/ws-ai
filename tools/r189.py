"""Frozen CPU simulation, one file per game, no training or client changes."""
import gzip
import json
import math
import statistics
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import tempfile
from pathlib import Path

import cards
import r188
import training_cert as cert
from r188 import r, DECKS, PARENT
from r189_repro import OUT as PREVIOUS

OUT = PREVIOUS.with_name("r189-ac2")
CONTROL = OUT/"frozen"


def init():
    r.DECK_POOL = DECKS
    r._init_worker(str(r.CHAMP_CKPT),engine_v2=True)


def put(path, obj):
    # Publish complete JSON via a no-clobber hard link on the same volume.
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if path.suffix == ".gz":
        data = gzip.compress(data, compresslevel=2, mtime=0)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.link(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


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


def coverage(folder=OUT):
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
                        and not cards.appended_call(kw,r._DB.macros)):
                    missing.append(cid+" macro "+kw)
            for block in c.blocks:
                if any(x.strip()=="GainSpecialEffect CanAttackBackstage" for x in block.body):
                    missing.append(cid+" unrepresented_action attack_schema=2")
                if block.label == "Auto" and (
                        (block.arg == "StartDrawPhase" and "休息室" not in block.rules_text)
                        or (block.arg == "OnLevelUp" and "FlipSelfFaceDown" not in " ".join(block.body))
                        or (block.arg == "StartMainPhase" and not block.alarm)):
                    missing.append(cid+" timing "+block.arg)
            item.update(traits=list(c.traits), color=c.color, macros=list(c.kws))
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
    put(folder/"controls.json", controls)
    put(folder/"dictionary.json", decks)
    put(folder/"blocked.json", blocked)


def freeze(stage, eligible=None):
    import subprocess
    assert r.digest(r.CHAMP_CKPT) == PARENT
    blocked = read(CONTROL/"blocked.json")
    keys = DECKS if stage == "A" else eligible
    assert len(keys) >= 2 and set(keys) <= set(DECKS)
    games = schedule(keys, 1892100000 if stage=="A" else 1893100000,
                     24 if stage=="A" else 256, stage=="A")
    plan = dict(schema=2,block_games=32,stage=stage, games=games, parent=PARENT, policy=r.POLICIES["v4"],
                rules=cert.RULES, version=cert.VERSION, blocked=blocked,
                eligible=[k for k in keys if not blocked[k]],
                freeze=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                dictionary=cert.digest(CONTROL/"dictionary.json"),
                controls=cert.digest(CONTROL/"controls.json"), workers=6)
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


def terminal_proof(eng, answers=None):
    t = eng.terminal
    if t is None:
        return None
    return dict(t,post_answers=len(eng.rows if answers is None else answers)-t["answers"],conserved=conserve(eng.gs),
                tail=[[src,dst] for _,src,dst in eng.gs.moves[t["move"] :]])


def sample(prior, actions, event):
    x = {k:prior[k] for k in ("state","mask","candidates","card_ids")}
    # Physical UIDs reflect deck construction. Keep only menu-local identities.
    local = {}
    def token(uid):
        return None if uid is None else local.setdefault(uid,len(local))
    x["categories"] = prior["categories"]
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
    y.update(evaluated=[v is not None for v in worlds],
             changed=y["pick"] != prior["index"] if "index" in prior else y["pick"] != y["ranking"][0],
             advantage=[None if v is None else v-means[best] for v in means],
             uncertainty=[None if not v else statistics.stdev(v) for v in worlds])
    cert.validate(x,y)
    return x,y


def execution(a):
    common = {"uid", "player", "turn"}
    shapes = {"event":{"event","paid","cost"}, "auto":{"card","trigger","granted"},
              "grant":{"card","grant","expiry"}, "act":{"card","ability","digest","paid","resolved","cost"}}
    if not isinstance(a,dict):
        raise ValueError("trace type")
    for kind, keys in shapes.items():
        if set(a) == common | keys:
            break
    else:
        raise ValueError("unknown execution schema")
    out = dict(a,kind=kind)
    if kind == "event":
        out["card"] = out.pop("event")
    if (not all(type(a[k]) is int for k in common) or a["player"] not in (0,1)
            or not isinstance(out["card"],str) or not out["card"]
            or any(type(a[k]) is not bool for k in ("paid","resolved","granted") if k in a)
            or any(type(a[k]) is not int for k in ("ability","expiry") if k in a)
            or any(not isinstance(a[k],str) for k in ("trigger","grant","digest") if k in a)
            or (kind == "event" and type(a["cost"]) is not int)
            or (kind == "act" and not isinstance(a["cost"],str))):
        raise ValueError("invalid execution fields")
    return out


def game(job):
    plan, index = job
    phase = ["game"]
    try:
        return run_game(job,phase)
    except Exception:
        name = plan["stage"]+f"{index:04d}"
        return dict(id=name,status="REJECT",category=phase[0],stack=traceback.format_exc())


def run_game(job,phase):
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
    root, payments = [], []
    cache = []

    class Witness(engine):
        def end_game(self, winner):
            first = not self.gs.game_over
            super().end_game(winner)
            if first and root and self is root[0]:
                # Count actual submitted answers, excluding initial engine metadata.
                self.terminal["answers"] = len(answers)

        def play_game(self, *args, **kwargs):
            root.append(self)
            pay = self.fx._pay_effect_cost
            def payment(spec,ctx,optional,**kw):
                start, seq = len(self.gs.moves),len(answers)
                tx = self.stack[-1] if self.stack else None
                result = yield from pay(spec,ctx,optional,**kw)
                payments.append(dict(cost=spec,source=ctx.source.uid if ctx.source else None,
                    tx=tx["id"] if tx else None,paid=result,optional=optional,seq=[seq,len(answers)],
                    moves=self.gs.moves[start:]))
                return result
            self.fx._pay_effect_cost = payment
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
            frame,prior = result
            # Only the checked, perturbation-invariant public projection.
            view = {}
            for side in ("me","op"):
                allow = {"lv","clk","wr","dk","stk","hnd","mem","clx","stage","lv_cards",
                         "clk_cards","wr_cards","mem_cards","clx_cards","stage_markers",
                         "known_deck","known_stock","stage_pos"}
                if side=="me":
                    allow.add("hand")
                view[side] = {k:v for k,v in frame[side].items() if k in allow}
            cache.append((prior,view))
        return result

    def watch(self, frame, idx, seed, audit, batch=None):
        it = branch(self, frame, idx, seed, audit, batch)
        f = it.gi_frame
        try:
            value = yield from it
            local = f.f_locals
            eng = local.get("eng")
            if eng:
                if eng.gs.game_over:
                    proof = terminal_proof(eng)
                    if not cert.terminal_valid(proof,eng.gs.winner):
                        raise ValueError("terminal branch boundary")
                    proof["observer"] = local["me_idx"]
                    audit["terminal"] = proof
                    if value != (1.0 if proof["winner"]==proof["observer"] else -1.0):
                        raise ValueError("terminal branch value")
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
            try:
                x,y = sample(cache[0][0],acts,event)
            except Exception:
                violations.append("search evidence export")
                raise
            x["public"] = cache[0][1]
            x["occupied"] = [bool(c) for c in x["public"]["me"]["stage"]]
            event["answer"] = ans
            event["menu"] = [a.answer for a in acts]
            event["projected"] = x["actions"]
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
    phase[0] = "export"
    eng = root[0]
    if not conserve(eng.gs) or len(answers)!=row["steps"] or failures:
        violations.append("path integrity")
    # Persist the original evidence before any label conversion.
    put(OUT/(name+".source.gz"),dict(row=row,events=events,answers=answers,moves=eng.gs.moves,
                                     programs=eng.programs,failures=failures))
    normalized = [execution(a) for a in row["trace_actions"]]
    for i,y in enumerate(ys):
        start = answers[y["seq"]][2]
        end = answers[ys[i+1]["seq"]][2] if i+1<len(ys) else len(row["trace_actions"])
        y["execution"] = normalized[start:end]
        y.update(value=1 if row["winner"]==y["seat"]-1 else -1, trace_span=[start,end])
    if row["fb"] or row["branch_errors"]:
        violations.append("nonmodel response or failed branch")
    if any("safety limit" in k or "partial payment" in k for k in branch_rules):
        violations.append("unsafe branch")
    if not {e["kind"] for e in events if e.get("source")=="searched"} <= row["checks"].keys():
        violations.append("missing isolation probe")
    if spec[-1]=="v4" and not ys:
        violations.append("missing v4 coverage")
    if len(ys)!=row["sources"].get("searched",0):
        violations.append("missing searched decision")
    row.update(terminal=terminal_proof(eng,answers),verified_steps=len(answers), samples=len(ys), violations=violations,
               branch_rules=sorted(branch_rules), freeze=plan["freeze"], id=name)
    row["cert"] = cert.classify(row,plan)
    row["data_status"] = row["cert"]["status"]
    audit = dict(game=row,execution=normalized,payments=payments, answers=answers, events=events, moves=eng.gs.moves,
                 programs=eng.programs, failures=failures)
    paths = []
    for suffix, data in (("audit",audit),("x",xs),("y",ys)):
        path = OUT/(name+"."+suffix+".gz")
        put(path,data)
        paths.append(cert.digest(path))
    row["sha"] = paths
    put(OUT/(name+".json"),row)
    return dict(id=name,status=row["data_status"],samples=row["samples"],seconds=row["seconds"],
                category=("search" if failures or row["branch_errors"] or row["failed_searches"]
                          else "game" if not row["valid"] else "complete"),
                errors=row["errors"],sha=cert.digest(OUT/(name+".json")))


def batch(plan,start,stop):
    import subprocess
    assert subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==plan["freeze"]
    assert cert.digest(CONTROL/"dictionary.json")==plan["dictionary"]
    assert r.digest(r.CHAMP_CKPT)==plan["parent"]
    for dk,d in read(CONTROL/"dictionary.json").items():
        assert r.digest(r188.ROOT/(dk+".txt"))==d["copy"]
    t = time.monotonic()
    assert cert.digest(CONTROL/"controls.json")==plan["controls"]
    return collect(plan,start,stop,OUT,game,init,t)


def collect(plan,start,stop,folder,worker,initializer=None,t=None):
    t = time.monotonic() if t is None else t
    futures, results = {}, {}
    def save(i, record):
        name = plan["stage"]+f"{i:04d}"
        record.update(id=name,spec=plan["games"][i],elapsed=time.monotonic()-t)
        put(folder/(name+".terminal.json"), record)
        results[i] = record
        print(name,round(record["elapsed"],2),record["category"],record["status"],
              record.get("samples"),flush=True)

    with ProcessPoolExecutor(plan["workers"],initializer=initializer) as pool:
        for i in range(start,stop):
            try:
                futures[pool.submit(worker,(plan,i))] = i
            except Exception:
                save(i,dict(status="REJECT",category="not_started",stack=traceback.format_exc()))
        for future in as_completed(futures):
            i = futures[future]
            try:
                result = future.result()
                if not isinstance(result,dict) or not {"category","status"} <= result.keys():
                    raise ValueError("invalid worker result")
            except Exception:
                result = dict(status="REJECT",category="process",stack=traceback.format_exc())
            save(i,result)
    if len(results)!=stop-start:
        raise RuntimeError("missing terminal")
    return results


if __name__=="__main__":
    if sys.argv[1]=="controls":
        CONTROL.mkdir(exist_ok=True)
        coverage(CONTROL)
    elif sys.argv[1]=="accept":
        batch(freeze("A"),0,48)
