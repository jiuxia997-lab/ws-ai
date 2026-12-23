"""Fail closed after isolated CH-0.7 execution, before counting any result."""
from pathlib import Path
import re


def runtime_faults(folder):
    faults = []
    for name in ("unity-player.log", "ws_train.log", "LogOutput.log"):
        path = Path(folder) / name
        if not path.is_file() or not path.stat().st_size:
            faults.append((name, 0, "missing log"))
            continue
        with path.open(encoding="utf-8-sig", errors="replace") as stream:
            for line_no, line in enumerate(stream, 1):
                match = re.search(r"\b(?:[A-Za-z0-9_.]*Exception:|Crash!!!|SYNC_ABORT|MIXED_REJECT|COUNTER_NULL)", line)
                if match:
                    faults.append((name, line_no, match.group()))
    return faults


def audit_search_tokens(trace, tx):
    """Join the serialized menu to the reference-token TX receipt, including skips."""
    count = 0
    for f in trace:
        if f.get("event") != "decision" or f["t"] != "choose":
            continue
        e = f["sync"]["effect"]
        lines = e.get("lines") or []
        pc = e.get("pc")
        parts = lines[pc].split() if isinstance(pc, int) and 0 <= pc < len(lines) else []
        deck_search = (e["command"] == "SearchDeck"
                       or (e["command"] == "SearchLocationForTargets" and len(parts) > 1 and parts[1] == "Deck"))
        if not deck_search:
            continue
        from native_sync import effect
        effect(f)
        if e.get("identity") != "tx_token_v1":
            raise ValueError("missing search object identity")
        key = (f["session"], f["episode"], f["decision"])
        ex, = [x for x in trace if x["event"] == "execution" and
               (x["session"], x["episode"], x["decision"]) == key]
        row, = [x for x in tx if x["event"] == "choice" and x["kind"] == "target"
                and (x["session"], x["episode"], x["window"]) == key
                and x["id"] == e["parent"] and x["at"] == e["pc"]]
        i = ex["index"]
        if type(i) is not int or not 0 <= i < len(f["actions"]):
            raise ValueError("search index")
        action = f["actions"][i]
        expected = [] if action["skip"] else [action["target"]]
        if (row["seat"] != f["p"] or ex["seat"] != f["p"] or row["template"] != e["source"]
                or row["uid"] != e["uid"] or row["amount"] != 1 or row["optional"] is not bool(f["opt"])
                or ex["action"] != action or row["options"] != e["tokens"] or row["selected"] != expected
                or any(type(v) is not int for v in row["options"] + row["selected"])):
            raise ValueError("search TX mismatch")
        count += 1
    return count
