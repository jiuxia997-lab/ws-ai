"""Offline only. Inspect one payment prefix on frozen R30 records. Never grant a verdict."""
import json
import sys
import zlib
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

COST = "PayCost 1 Discard 1 Any"
MANIFEST = "0287286b89709ed95ef2a8ed7609fd19a01b110600d13eb91c2ca11c1369ea3a"


def require(ok):
    if not ok:
        raise ValueError("payment mismatch")


def prefix(tx, rows):
    require(tx["kind"] == "Auto" and tx["body"][0] == COST and tx["returned"]
            and tx["owner"] == tx["source_owner"] and not tx["parent"] and not tx["children"])
    stock, hand = (tx["before"][k] for k in ("stock", "hand"))
    require(len(set(stock + hand)) == len(stock + hand))
    if not stock or not hand:
        require(not tx["requests"] and tx["paid"] == [False] and tx["path"] == [0]
                and not tx["moves"] and tx["before"] == tx["after"])
        return "insufficient"
    yes, pick = tx["requests"][:2]
    require(yes["answer"] is True and yes["source"] == tx["source"] and yes["opt"] == 1
            and yes["meta"] == "Pay 1 Discard 1 Any?" and not yes["uids"] and yes["t"] == "yesno")
    require(pick["uids"] == hand and pick["seq"] == yes["seq"] + 1 and pick["t"] == "choose"
            and pick["amt"] == 1 and not pick["opt"] and pick["meta"] == "Pay: select a card")
    index, = pick["answer"]
    require(type(index) is int and 0 <= index < len(hand))
    moves = [[stock[-1], "stock", "wr"], [hand[index], "hand", "wr"]]
    for req, move in zip((yes, pick), moves):
        row = rows[req["seq"]]
        raw = row["effect_input"]
        require(row["seq"] == req["seq"] and row["source"] == "fallback"
                and row["parent"] == req["tx"] == tx["id"] == raw["parent"]
                and row["episode"] == req["episode"] == tx["episode"]
                and row["seat"] == req["seat"] == tx["owner"]
                and raw["source_uid"] == tx["source"] and req["pc"] == 0
                and all(req[k] == raw[k] for k in ("meta","pc","seat","source","t","opt","amt","uids"))
                and row["t"] == req["t"] and row["answer"] == req["answer"] and row["moves"] == [move])
    require(rows[yes["seq"]]["after"] == rows[pick["seq"]]["before"]
            and tx["paid"] == [True] and tx["path"][:2] == [0,2] and tx["moves"][:2] == moves)
    return "observed payment only"


def negatives(tx, rows):
    for field, bad in (("moves", tx["moves"][::-1]), ("paid", [False]), ("returned", False),
                       ("owner", 0), ("id", -1)):
        try:
            prefix(dict(tx, **{field:bad}), rows)
        except ValueError:
            continue
        raise AssertionError(field)
    for field, bad in (("answer", [-1]), ("uids", []), ("seq", tx["requests"][0]["seq"])):
        copy = deepcopy(tx)
        copy["requests"][1][field] = bad
        try:
            prefix(copy, rows)
        except ValueError:
            continue
        raise AssertionError(field)


def inspect(base):
    data = (base/"r30/R30-audit.manifest.json").read_bytes()
    require(sha256(data).hexdigest() == MANIFEST)
    hashes = {x["path"]:x["sha256"] for x in json.loads(data)}
    for i in range(4):
        path = f"r30/probe/0-strict/{i}.z"
        raw = (base/path).read_bytes()
        require(sha256(raw).hexdigest() == hashes[path])
        game = json.loads(zlib.decompress(raw))
        require(not game["training_eligible"] and game["status"] == "rejected")
        found = []
        for tx in game["programs"]:
            if tx["body"][0] != COST:
                continue
            result = prefix(tx, game["rows"])
            if tx["paid"] == [True]:
                negatives(tx, game["rows"])
            found.append(dict(tx=tx["id"], result=result, unsupported=tx["unsupported"]))
        print(json.dumps(dict(path=path, sha256=hashes[path], payments=found,
                              rejection=game["reasons"], training_eligible=False)))


if __name__ == "__main__":
    inspect(Path(sys.argv[1]))
