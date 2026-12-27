"""R188 offline coverage and paired simulator checks, no training or native writes."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import time
import torch
import python_acts as pa
from r186_data import r, verify, read, write, OUT as BASE

OUT = BASE.parent/"r188"
DECKS = "tuizi xingta airen_v2 hyj mxd 8yfc 8ytjll gay jukufll wuyue tdc dct".split()
ROOT = r.REPO/"decks/ch07"
SOURCE = Path("D:/Desktop/cards")
PARENT = "c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86"


def init():
    r.DECK_POOL = DECKS
    r._init_worker(str(r.CHAMP_CKPT))


def inventory():
    db = r._DB
    info = {}
    for dk in DECKS:
        copy = ROOT/(dk+".txt")
        source = SOURCE/copy.name if dk in DECKS[-4:] else copy
        ids = db.load_deck(copy)
        original = db.load_deck(source)
        assert len(ids)==50 and all(i in db.cards for i in ids)
        counts = Counter(ids)
        cats = Counter(db.cards[i].cat for i in ids)
        assert cats["Climax"]==8
        if dk in DECKS[-4:]:
            assert max(counts.values())<=4
        mapping = {}
        for old,new in zip(original,ids,strict=True):
            if old==new:
                continue
            jp = read(OUT/(old.replace("/","_")+".json"))
            c = db.cards[new]
            assert dk=="wuyue" and old not in db.cards and jp["card_number"]==old
            assert {"2":"Character","4":"Climax"}[jp["card_kind"]]==c.cat
            if c.cat=="Character":
                assert [int(jp[k]) for k in ("level","cost","power")]==[c.level,c.cost,c.power]
            mapping[old]=dict(new=new,qty=counts[new],jp=jp["card_name"],client=c.name,
                url="https://ws-tcg.com/cardlist/?cardno="+old)
        cards = {}
        for cid,n in counts.items():
            c = db.cards[cid]
            legacy = dict(pa.legacy_blocks(c))
            bound = dict(pa.bound_blocks(c))
            assert all(bound[j] is a for j,a in legacy.items())
            acts = []
            for i,a in enumerate(c.blocks):
                if a.label!="Act":
                    continue
                idx = next((j for j,t in bound.items() if t is a),None)
                reason = None if idx is not None else pa.unsupported(a) or "unsupported_identity"
                acts.append(dict(pa.describe(c,a),index=idx,legacy=idx in legacy,
                                 granted=a.granted,reason=reason))
            cards[cid] = dict(n=n,cat=c.cat,name=c.name,level=c.level,cost=c.cost,
                trigger=c.trigger,counter=c.event_counter,backup=c.backup_power,acts=acts,
                programs=[pa._block_signature(a) for a in c.blocks])
        info[dk]=dict(original=r.digest(source),copy=r.digest(copy),categories=cats,
            mapping=mapping,cards=cards,excess={i:n for i,n in counts.items() if n>4})
    assert all(set(info["dct"]["cards"]).isdisjoint(info[k]["cards"]) for k in DECKS[:-1])
    return info


def freeze():
    init()
    decks = inventory()
    games = []
    for j,mode in enumerate(("v4","raw")):
        for i,a in enumerate(DECKS):
            b = DECKS[(i+1+j*4)%12]
            pair = i+12*j
            for seat in (0,1):
                games.append([1881000000+pair,*((a,b) if seat==0 else (b,a)),1,0,mode])
    assert Counter(x for s in games for x in s[1:3])==Counter({d:8 for d in DECKS})
    assert r.digest(r.CHAMP_CKPT)==PARENT
    write(OUT/"inventory.json",decks)
    write(OUT/"plan.json",dict(games=games,parent=PARENT,workers=6,torch=torch.__version__,
          python=sys.version,hashes={k:v["copy"] for k,v in decks.items()}))


def key(action):
    return action.card["id"]+"#"+str(action.ability_index)


def play(spec):
    engines = []
    stats = [Counter(),Counter()]
    offers, searched = [Counter(),Counter()], [Counter(),Counter()]
    engine,step = r.g.StrictEngine,r.search_step

    class Audit(engine):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            if not engines:
                self.ability_trace = []
                engines.append(self)

        def legal_main_actions(self,p):
            acts = super().legal_main_actions(p)
            if self is not engines[0]:
                return acts
            for a in acts:
                if a["kind"]=="use_act":
                    offers[p.idx][p.stage[a["slot"]].top.id+"#"+str(a["ability"])]+=1
                if a["kind"]=="play_event":
                    stats[p.idx]["event_offers"]+=1
            return acts

        def play_event(self,p,card):
            ok = yield from super().play_event(p,card)
            if self is engines[0]:
                stats[p.idx]["event_returns"]+=int(bool(ok))
            return ok

    def log(eng,req,acts,number,search,event,probe):
        ans = step(eng,req,acts,number,search,event,probe)
        k = req["p"]-1
        if event["info"]["searched"]:
            for j in search.proposed:
                if acts[j].kind=="use_act":
                    searched[k][key(acts[j])]+=1
            stats[k]["branches"]+=len(search.branches)
        return ans

    r.g.StrictEngine,r.search_step = Audit,log
    try:
        row = r.play(spec)
    finally:
        r.g.StrictEngine,r.search_step = engine,step
    eng = engines[0]
    events = row.pop("events")
    row["failed_searches"] = [e for e in events if e.get("source")=="search_failure"]
    sources = Counter(e.get("source","unknown") for e in events)
    checks = Counter(e["kind"] for e in events if "isolation" in e)
    branches = [b for e in events for b in e.get("branches",[])]
    fb = sum(n for k,n in sources.items() if k not in ("model","forced","searched","prior"))
    branch_errors = sum(not b["applied"] or bool(b.get("error")) for b in branches)
    fb += sum(src not in ("forced","model") for b in branches for _,_,src in b["answers"])
    for x in eng.ability_trace:
        c = stats[x["player"]]
        if "ability" in x:
            c["act"]+=1
            c["paid"]+=int(x["paid"])
            c["resolved"]+=int(x["resolved"])
        elif "grant" in x:
            c["grants"]+=1
        elif "trigger" in x:
            c[x["trigger"]]+=1
            c["granted_auto"]+=int(x["granted"])
        else:
            c["event"]+=1
    for i in range(2):
        stats[i].update(offers=sum(offers[i].values()),searched=sum(searched[i].values()))
    issues = Counter()
    for tx in eng.programs:
        for field in ("unsupported","unknown_conditions","unknown_control_flows"):
            for reason in tx.get(field,[]):
                issues[field+" "+str(tx.get("card"))+" "+str(reason)]+=1
    bad = [k for k in row["rules"] if "partial payment" in k or "safety limit" in k]
    valid = (row["ended"] and not row["truncated"] and row["winner"] in (0,1)
             and not (row["errors"] or fb or branch_errors or bad))
    uncertain = issues or any(not k.startswith("unverified ") for k in row["rules"])
    status = "REJECT" if not valid else "REVIEW" if uncertain else "UNCERTIFIED"
    return dict(row,stats=stats,offers=offers,searched=searched,trace_actions=eng.ability_trace,
                sources=sources,checks=checks,fb=fb,branch_errors=branch_errors,valid=valid,
                data_status=status,issues=issues,bad=bad)


def smoke():
    plan = read(OUT/"plan.json")
    assert all(r.digest(ROOT/(dk+".txt"))==sha for dk,sha in plan["hashes"].items())
    t = time.monotonic()
    with (OUT/"games.jsonl").open("x",encoding="utf8") as f, ProcessPoolExecutor(
            plan["workers"],initializer=init) as pool:
        for i,g in enumerate(pool.map(play,plan["games"]),1):
            print(json.dumps(g,ensure_ascii=False),file=f,flush=True)
            print(i,g["valid"],g["errors"],g["fb"],round(time.monotonic()-t),g.get("trace","")[-180:],flush=True)


if __name__=="__main__":
    {"freeze":freeze,"smoke":smoke}[sys.argv[1]]()
