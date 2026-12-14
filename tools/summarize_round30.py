"""Summarize the restricted R30 output without loading a policy. Argument: probe directory."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys
import zlib

root=Path(sys.argv[1])
runs=[json.loads(line) for line in (root/"times.jsonl").read_bytes().splitlines()]
assert len(runs)==21 and {r["rep"] for r in runs}==set(range(7))
output={}
for mode in ("strict","light","base"):
    rows=[r for r in runs if r["mode"]==mode and r["rep"]]
    assert len(rows)==6 and all(r["calls"]==(0 if mode=="base" else 5698) for r in rows)
    stats={}
    for key in ("seconds","games_s","actor_s","continuous","collect","transport","cpu","max_rss_sample","bytes"):
        xs=[r[key] for r in rows]
        stats[key]=[median(xs),min(xs),max(xs)]
    output[mode]=stats
    for rep in range(7):
        for i in range(4):
            payload=(root/f"{rep}-{mode}/{i}.z").read_bytes()
            assert payload==(root/f"1-{mode}/{i}.z").read_bytes()

bodies={}
calls=Counter()
teachers=Counter()
proofs=Counter()
for i in range(4):
    r=json.loads(zlib.decompress((root/f"1-strict/{i}.z").read_bytes()))
    assert r["training_eligible"] is False and r["status"]=="rejected"
    tx={x["id"]:x for x in r["programs"]}
    for x in r["continuous"]:
        proofs[x["obligation"].split()[-1]]+=1
    for k,v in r["rules"].items():
        if " active " in k:
            calls[k.split()[-1]]+=v
    for x in tx.values():
        if "proof" not in x:
            bodies[x["obligation"].split()[-1]]=x["body"]
    for x in r["rows"]:
        if x["source"]=="fallback":
            req=x.get("effect_input",{})
            parent=tx.get(req.get("parent"))
            pc=req.get("pc",-1)
            cmd=parent["body"][pc].strip().split()[0] if parent and pc in range(len(parent["body"])) else "unbound"
            teachers[x["t"]+"/"+cmd]+=1

assert len(calls)==75 and set(calls)==set(bodies) and sum(calls.values())==255
assert sum(teachers.values())==320 and len(proofs)==14 and sum(proofs.values())==5698
groups={
    "pay":"PayCost",
    "ask":"Question Question_Obvious",
    "search":"SearchLocationForTargets SearchDeck SearchWaitingRoom",
    "choice":"ChooseCardsFromTargets ChooseCharacterFromTargets ChooseCharacterFromTargets_Optional ChooseCard",
    "peek":"Peek Reveal RevealTargets RevealUpTo",
    "move":"MoveCard PlaceOnStage Discard PutTheRestIntoTheWaitingRoom",
    "branch":"If IfOther Else",
    "dynamic":"SetXValue AddToXValue",
    "attributes":"GainPower GainSoul",
    "grant":"GainEffect GainSpecialEffect",
    "order":"Reorder",
}
features={h:[k for k,words in groups.items() if set(words.split()) &
             {l.strip().split()[0] for l in body if l.strip()}] for h,body in bodies.items()}
output.update(training_eligible=False,teachers=teachers,proofs=proofs,features=features,calls=calls,
              families=Counter(k for ks in features.values() for k in ks),
              uncategorized=sum(not v for v in features.values()))
print(output["families"],output["uncategorized"])
(root.parent/"summary.json").write_text(json.dumps(output,indent=2),encoding="utf8")
