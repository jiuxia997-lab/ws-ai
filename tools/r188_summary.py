"""Summarize the frozen batch separately from post-repair controlled evidence."""
import json
import re
from collections import Counter
from r188 import DECKS, ROOT, OUT, PARENT, init, inventory, read, write, r, verify


def classify(game):
    """An audit obligation alone is neither a defect nor a certificate."""
    if not game["valid"] or game["bad"]:
        return "REJECT"
    if game["issues"] or any((" command:" in k or "unsupported cost:" in k or
                            "unknown control flow:" in k) for k in game["rules"]):
        return "EXCLUDE_INCOMPLETE"
    if any(k.startswith(("unverified menu:", "unrepresented ")) or not k.startswith("unverified ")
           for k in game["rules"]):
        return "REVIEW"
    return "UNCERTIFIED"


def main():
    init()
    decks = inventory()
    old = read(OUT/"inventory.json")
    before = read(OUT/"before.json")
    config = read(ROOT/"development.json")
    assert list(config["decks"])==DECKS and not config["training_enabled"]
    assert all(d[s]==old[k][s] for k,d in decks.items() for s in ("original","copy"))
    plan = read(OUT/"plan.json")
    games = [json.loads(l) for l in (OUT/"games.jsonl").read_text("utf8").splitlines()]
    assert len(games)==48 and [g["spec"] for g in games]==plan["games"]
    pairs = list(zip(games[::2],games[1::2]))
    for a,b in pairs:
        seed,d1,d2,*tail = a["spec"]
        assert b["spec"]==[seed,d2,d1,*tail]
    controls = read(OUT/"controls.json")
    matrix = {}
    for dk,d in decks.items():
        stats,offers,searched,used = Counter(),Counter(),Counter(),Counter()
        for game in games:
            if dk not in game["spec"][1:3]:
                continue
            j = game["spec"][1:3].index(dk)
            stats["played"]+=1
            stats["valid"]+=int(game["valid"])
            stats.update({k:v for k,v in game["stats"][j].items()
                          if k not in ("event_offers","event_returns","offers")})
            if game["spec"][-1]=="raw":
                offers.update(game["offers"][j])
            searched.update(game["searched"][j])
            used.update(x["card"]+"#"+str(x["ability"]) for x in game["trace_actions"]
                        if "ability" in x and x["player"]==j)
        assert stats["played"]==8 and sum(used.values())==stats["act"]
        abilities = []
        for cid,c in d["cards"].items():
            for a in c["acts"]:
                name = cid+"#"+str(a["index"])
                probe = controls[dk].get(name,{})
                if a["reason"]:
                    status = "UNSUPPORTED"
                elif not probe or "error" in probe:
                    status = "PARTIAL"
                elif not used[name]:
                    status = "NOT OBSERVED"
                else:
                    status = "PASS"
                abilities.append(dict(card=cid,index=a["index"],status=status,reason=a["reason"],
                    printed=not a["granted"],slots=c["n"],raw_offers=offers[name],
                    searched=searched[name],used=used[name],controlled=bool(probe and "error" not in probe)))
        supported = [x for x in abilities if x["controlled"]]
        cards = {x["card"] for x in supported}
        matrix[dk]=dict(config["decks"][dk],before=dict(zip(("printed","bound","slots","cards"),before[dk])),
            printed=sum(x["printed"] for x in abilities),weighted=sum(x["slots"] for x in abilities if x["printed"]),
            controlled=len(supported),represented=len(supported),bound_cards=len(cards),
            slots=sum(d["cards"][i]["n"] for i in cards),raw_offers=sum(offers.values()),stats=stats,
            abilities=abilities,hand_action="NOT APPLICABLE",training_labels=0)
    comp = read(OUT/"compat.json")
    protected = verify()["protected"]
    assert protected==85 and r.digest(r.CHAMP_CKPT)==PARENT
    logs = {}
    for file in ("engine","engine-final","core","core-final","payment","archive","special"):
        text = (OUT/(file+".log")).read_text("utf8",errors="replace")
        logs[file] = [l for l in text.splitlines() if re.match(
            r"^(Ran [0-9]|FAIL:|ERROR:|FAILED|OK$|111 tests passed)",l)]
    summary = dict(baseline="0b0c1c11caeabbef1795e967a66fccd5cd6ffb7d",plan=plan,
        protected_before=85,protected_after=protected,tests=logs,coverage=matrix,
        frozen_roots=len(comp),unchanged_picks=sum(x["current"]["pick"]==x["old"] for x in comp),
        new_rule_branch_changes=[x for x in comp if x["current"]["changed"]],
        evidence="Frozen games precede payment and archive fixes. No replacements. Root offers only for raw games. "
                 "Pre-fix v4 offers and event_returns include rollouts and must not be used. "
                 "compat.json precedes final archival TotalLevel guard; see archive.log.",
        games=len(games),completed=sum(g["ended"] for g in games),valid=sum(g["valid"] for g in games),
        pairs=len(pairs),valid_pairs=sum(a["valid"] and b["valid"] for a,b in pairs),
        sources=sum((Counter(g["sources"]) for g in games),Counter()),
        isolation=sum((Counter(g["checks"]) for g in games),Counter()),
        errors=sum((Counter(g["errors"]) for g in games),Counter()),
        branch_errors=sum(g["branch_errors"] for g in games),truncated=sum(g["truncated"] for g in games),
        unknown_winner=sum(g["winner"] not in (0,1) for g in games),
        invalid=[dict(spec=g["spec"],sources=g["sources"],errors=g["errors"]) for g in games if not g["valid"]],
        data=Counter(map(classify,games)),eligibility=[classify(g) for g in games],
        findings=sum((Counter({k:v for k,v in g["rules"].items() if not k.startswith("unverified ")})
                      for g in games),Counter()),training_allowed=False,
        imports={k:{f:decks[k][f] for f in ("original","copy","categories","mapping")} for k in DECKS[-4:]})
    write(OUT/"capabilities.json",decks)
    write(OUT/"summary.json",summary)
    print(summary["data"],summary["findings"])
    for k,v in matrix.items():
        print(k,v["stats"]["valid"],Counter(x["status"] for x in v["abilities"]))


if __name__=="__main__":
    main()
