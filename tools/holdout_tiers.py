"""Separate evaluation-only deck tiers. No training or model selection."""
import json
from collections import Counter
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1]/"decks/ch07/holdout.json"


def tiers():
    manifest = json.loads(MANIFEST.read_text("utf-8-sig"))
    groups = manifest["evaluation_tiers"]
    reserved = set(manifest["existing"]+list(manifest["owner_supplied"]))
    names = sum(groups.values(),[])
    if set(names)!=reserved or len(names)!=len(reserved):
        raise ValueError("holdout tiers must partition the registry")
    return groups


def grouped(rows):
    """Step 0 game schema. Keep core vs auxiliary pairings out of core acceptance."""
    groups = tiers()
    lookup = {name:key for key,names in groups.items() for name in names}
    result = {k:Counter() for k in (*groups,"mixed_tiers","development_only")}
    for row in rows:
        s = row["spec"]
        classes = {lookup[d] for d in s[1:3] if d in lookup}
        key = "development_only" if not classes else next(iter(classes)) if len(classes)==1 else "mixed_tiers"
        bucket = result[key]
        bucket["games"]+=1
        if not row["valid"] or row["winner"] not in (0,1):
            bucket["invalid"]+=1
            continue
        seat = row["seat"]
        win = row["winner"]+1==seat
        bucket.update(valid=1,candidate_wins=int(win),parent_wins=int(not win))
        for role,i,w in (("candidate",seat,win),("parent",3-seat,not win)):
            if s[i] in lookup:
                bucket[f"{role}_controls_held"]+=1
                bucket[f"{role}_wins_controlling_held"]+=int(w)
    return result
