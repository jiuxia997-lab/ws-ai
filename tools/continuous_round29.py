"""Resolve exactly the static obligations actually charged on the four saved runs."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

repo, root, out = map(Path,sys.argv[1:])
sys.path.insert(0,str(repo/"trainer/sim"))
from cards import CardDB
from training_gate import digest, require


def group(body):
    text = " ".join(body)
    if not text.strip():
        return "empty"
    if "GainEffect" in text:
        return "grant"
    if "GainSpecialEffect" in text or "GainTriggerIcon" in text:
        return "restriction/icon"
    if "TargetMarkers" in text:
        return "marker/memory count"
    if "ChangeCost" in text or "LoseLevel" in text:
        return "hand cost/level"
    if "StageContains" in text:
        return "stage count"
    if "HasTrait" in text:
        return "recipient trait"
    if "MyTurn" in text:
        return "turn"
    return "fixed numeric"


def main():
    db = CardDB(root/"client/Weiss Schwarz_Data/StreamingAssets/Cards")
    decks = {name:db.load_deck(repo/f"decks/ch07/{name}.txt") for name in ("bd2","xingta","tuizi","airen")}
    calls = defaultdict(list)
    bodies = {}
    definitions = defaultdict(list)
    proofs = Counter()
    # R28 clusters.json observed active calls; use its companion per-game rule counters for static.
    clusters = json.loads((root/"r28/clusters.json").read_bytes())
    require(not any(k[0]=="static" for k,_ in clusters),"unexpected cluster layout")
    for i in range(4):
        before = json.loads((root/f"r28/after/w1-{i}.json").read_bytes())
        after = json.loads((out/f"after/w1-{i}.json").read_bytes())
        require([{k:v for k,v in row.items() if k!="effect_input"} for row in after["rows"]]
                ==before["rows"],"trajectory drift")
        require(after==json.loads((out/f"after/w2-{i}.json").read_bytes()),"worker mismatch")
        by_key = Counter(x["obligation"] for x in after["continuous"])
        for key,count in before["rules"].items():
            if " static " in key:
                _,_,cid,_,h = key.split()
                calls[h].append([before["job"]["seed"],before["job"]["decks"],cid,count,by_key[key]])
                proofs[h] += by_key[key]
            require(count == after["rules"].get(key,0)+by_key[key],"unbalanced proof")
        require(set(by_key) <= before["rules"].keys() and set(after["rules"]) <= before["rules"].keys(),"unexpected charge")
    def find(cid,blocks,path=()):
        for i,block in enumerate(blocks):
            h = digest(block.body)
            if h in calls and block.label=="Cont":
                bodies[h] = block.body
                definitions[h].append([cid,path+(i,),block.arg,block.granted])
            for pos,children in block.grants.items():
                find(cid,children,path+(i,pos))
    for cid in sorted(set().union(*decks.values())):
        find(cid,db.get(cid).blocks)
    require(len(bodies)==len(calls)==30,"unresolved program")
    rows=[]
    for h,body in sorted(bodies.items()):
        scopes=sorted({x[2] for x in definitions[h]})
        rows.append(dict(hash=h,body=body,group=group(body),definitions=definitions[h],scope=scopes,
                         calls=calls[h],count=sum(x[3] for x in calls[h]),verified=proofs[h],
                         conditions=[x.strip() for x in body if x.strip().startswith("If")],
                         operations=[x.strip() for x in body if x.strip().startswith(("Gain","Lose","Change","Set","Add"))],
                         provenance="definition matches only; dynamic origin not proved"))
    print(len(rows),sum(x["count"] for x in rows),sum(x["verified"] for x in rows))
    for k in sorted(set(x["group"] for x in rows)):
        items=[x for x in rows if x["group"]==k]
        print(k,len(items),sum(x["count"] for x in items),sum(x["verified"] for x in items))
    (out/"matrix.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
