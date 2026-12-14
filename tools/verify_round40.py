"""Pinned regression, no game or model execution. Argument is the private evidence root."""
import copy
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"trainer/sim"))
import cards
from return_contract import verify, PAY, receipts

HASHES = [
    "4154c1238d6380f7c50c3b57552c086a184a669232f2ba5bba639a54e161987a",
    "255b63f039d94df33a7525b215bef3a8d0c4cde0e5afbee473c8cd4e132bf3cd",
    "f8f166dbc6c7a11b2ce90b668d8a9184a7e023295ab2a411e20b324afd8c67e0",
    "90714b5b703bba4a7674b8a70c3798bbb7b14e443d1b6d46157f6d770c36c78f",
]


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(path.name)
    return data


def main(base):
    assets = base/"client/Weiss Schwarz_Data/StreamingAssets"
    macro = assets/"CommonEffects.txt"
    box = assets/"Cards/Brown Dust 2/W139/CardData.txt"
    checked(macro, "c5930fe96e9afe426cb681fc728d36b21df50b89c699ea77f4e80fd098d36b14")
    checked(box, "39c3b5f8cce86e622e32564a0d385b5d18d5733a95d0e2c32afd1a73e44fe2a1")
    macros = cards.parse_macros(macro)
    db = {}
    for c in cards.parse_carddata(box):
        cards.expand_card(c, macros)
        cards.extract_nested_blocks(c)
        cards.link_detached_grants(c)
        db.setdefault(c.id,c)
    result = []
    for i, sha in enumerate(HASHES):
        d = json.loads(checked(base/f"r39/natural/{i}.json", sha))
        rows = d["rows"]
        ledger = {x["tx"]:x for x in receipts(d, db.__getitem__)}
        for t in d["programs"]:
            if t["body"][0] != PAY:
                continue
            pool = {u:db[c] for u,c,owner in d["cards"] if owner+1 == t["owner"]}
            if any(q["t"] == "encore" for q in t["requests"]):
                try:
                    verify(t,rows,pool)
                except ValueError as exc:
                    if ledger[t["id"]].get("gap") != "unexpected interaction":
                        raise AssertionError(ledger)
                    result.append([i,t["id"],t["act"]["offset"],"rejected encore: "+str(exc)])
                    continue
                raise AssertionError("unverified encore")
            outcome = verify(t,rows,pool)
            if ledger[t["id"]].get("outcome") != outcome:
                raise AssertionError(ledger)
            result.append([i,t["id"],t["act"]["offset"],outcome])
            if outcome == "paid_placed":
                j = t["act"]["offset"]
                for mutate in (
                    lambda x,r:x.update(returned=False),
                    lambda x,r:x.update(paid=[False]),
                    lambda x,r:x["requests"][0].update(answer=False),
                    lambda x,r:r[j+1]["moves"].reverse(),
                    lambda x,r:r[j+2]["effect_input"].update(source_uid=-1),
                    lambda x,r:x["requests"][1]["uids"].clear(),
                    lambda x,r:r[j+3]["request"].update(slots=[]),
                    lambda x,r:r[j+4]["zones"].update(wr=[]),
                    lambda x,r:r[j+4].update(episode="foreign"),
                    lambda x,r:x["moves"].append(x["moves"][0]),
                ):
                    x, r = copy.deepcopy(t), rows[:]
                    r[j:j+5] = copy.deepcopy(rows[j:j+5])
                    mutate(x,r)
                    try:
                        verify(x,r,pool)
                    except ValueError:
                        continue
                    raise AssertionError("accepted corruption")
    if len(result) != 12 or sum(x[-1]=="paid_placed" for x in result) != 6 or sum(x[-1]=="no_stock_no_prompt" for x in result) != 3:
        raise AssertionError(result)
    print(json.dumps(dict(historical=result, rejected_mutations=60, admitted=0)))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
