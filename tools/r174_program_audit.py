"""Bounded CH-0.7 program and settlement checks for the OSK native probes."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re

from r174_ledger import require, _ENCORE_PROGRAM

SETS = {
    "S107": "5273051917c711e717261cdd39e667a3058e5e889fa44459a527754db1b5680f",
    "S121": "5ca622e5a49f57810a004480599a7e066886e81039411c84bff32df06e21d016",
    "S133": "f54a77f2b56a130717977b12a277d53f1aa1137f0a2cc9c47d738e0cbebaf79e",
}
# Native expansions, accepted only for their pinned source declarations.
STANDBY = "226a45ce4180b740b4c323a8a69f1698e7026d83548196f4327eccb2e2fff85a"
TRIGGER = "498a891e0d898fe7d393bcb745af7937aedc79148bd850e57bdd44e39c79d397"
BOMB = "7f594fb451e81f269e69cbd0e1ab2f8c6321879dda4c3aa04a6733054ebb9513"
SCRY = ["PeekTop Deck", "AIChoice Scry", "Question 是否将此卡放到卡组底? (选择 否 此卡将放在卡组顶)",
        "If Yes", "{", "MoveCardToBottom Deck", "}", "If No", "{", "EndPeek Deck", "}"]


def digest(lines):
    raw = json.dumps(lines, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def block(lines, start):
    require(lines[start] == "{", "expected program block")
    depth = 0
    for i in range(start, len(lines)):
        depth += (lines[i] == "{") - (lines[i] == "}")
        if depth == 0:
            return lines[start:i+1]
    raise ValueError("unterminated native program")


def catalog():
    root = Path(os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
    db = {}
    for series, expected in SETS.items():
        path = root/"Weiss Schwarz_Data/StreamingAssets/Cards/Oshi No Ko"/series/"CardData.txt"
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected, "changed static card definitions")
        for match in re.finditer(r"^(Character|Climax): (OSK/\S+)[^\n]*\n(.*?)^EndCard\b",
                                 raw.decode("utf-8-sig"), re.I | re.M | re.S):
            kind, cid, text = match.groups()
            lines = [s.strip().replace("《", "«").replace("》", "»") for s in text.splitlines() if s.strip()]
            db[cid] = (kind, lines)
    return db


def programs(db, cid):
    require(cid in db, "unknown effect source")
    kind, lines = db[cid]
    result = defaultdict(list)
    i = 0
    while i < len(lines):
        header = lines[i]
        i += 1
        if header in ("*RedLevel0Bomb", "*StandbyClimax"):
            result["Auto"].append(BOMB if header == "*RedLevel0Bomb" else STANDBY)
            if header == "*StandbyClimax":
                result["TriggerIcon"].append(TRIGGER)
        elif cid == "OSK/S133-082" and header == "*OnPlayGainPowerForEach(1500, 芸能界)":
            result["Auto"].append(None)  # Reserve ordinal one, expansion not certified.
        elif header.startswith("Backup "):
            result["Act_Backup"].append(digest(["{", "TargetMyCharacterInBattle",
                                                 "GainPower "+header.split()[1], "}"]))
        elif header.startswith(("Auto:", "Act:")):
            body = block(lines, i)
            i += len(body)
            expanded = [cmd for line in body for cmd in (SCRY if line == "*ScryToBottom" else [line])]
            result[header.split(":")[0]].append(digest(expanded))
        elif header == "{":
            i += len(block(lines, i-1))-1
    if kind == "Character":
        result["Auto"].append(digest(_ENCORE_PROGRAM))
    return result


def verify_programs(tx):
    db = catalog()
    grants = {}
    counts = defaultdict(int)
    active = {}
    starts = {}
    returned = set()
    for x in tx:
        if x["event"] == "begin":
            require(x["id"] not in starts, "duplicate TX")
            starts[x["id"]] = x
        if x["event"] == "return":
            start = starts.get(x["id"])
            # Native call.Key is captured at entry. final_uid is the post-move identity.
            require(x["id"] not in returned, "duplicate TX return")
            returned.add(x["id"])
            active.pop(x["id"], None)
            require(start and all(start[k] == x[k] for k in
                    ("kind", "source", "uid", "template", "parent", "at")), "TX return identity")
            if start["kind"] == "effect":
                require(x["unchanged"] is True, "effect changed")
            continue
        if x["event"] != "begin" or x["kind"] != "effect":
            continue
        cid, cat, n, lines = x["template"], x["category"], x["ordinal"], x["lines"]
        require(type(n) is int and type(lines) is list and lines and all(type(l) is str for l in lines)
                and x["hash"] == digest(lines), "native program digest")
        table = programs(db, cid)
        index = n if cat in ("Act_Backup", "TriggerIcon") else n-1
        key = (cid, x["source"], x["uid"], cat, n, x["turn"], x["phase"])
        if key in grants:
            expected, parent = grants.pop(key)
            require(expected == x["hash"] and parent["ability"] != x["ability"]
                    and parent["offset"] == x["offset"] and
                    ((n == 3 and parent["id"] in returned) or (n == 4 and parent["id"] in active)),
                    "unproven dynamic grant")
            counts["derived"] += 1
        else:
            require(0 <= index < len(table.get(cat, [])) and table[cat][index] == x["hash"],
                    f"unknown or changed program {cid} {cat} {n}")
            counts["fixed"] += 1
        # Narrow nested grant chain. No free-standing dynamic program is accepted.
        if cid == "OSK/S107-035" and cat == "Auto" and n in (1, 3) and lines[1] == "GainEffect":
            require(lines[2:4] == ["{", "Auto: OnThisTriggerCheck"], "grant header")
            require(x["phase"] == "Attack" and lines.count("TriggerCheck") == 1,
                    "unsupported grant timing")
            grant = (cid, x["source"], x["uid"], "Auto", 3 if n == 1 else 4, x["turn"], x["phase"])
            require(grant not in grants, "ambiguous grant")
            grants[grant] = digest(block(lines, 4)), x
        active[x["id"]] = x
    require(returned == starts.keys() and not grants, "unreturned TX or unresolved grant")
    return dict(counts)
