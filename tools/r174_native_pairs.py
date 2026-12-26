"""Recount historical mixed-policy native games on common valid slots."""
import json
from collections import Counter
from math import comb

from r174_verify import BASE, digest


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def paired():
    schedules, outcomes, details = [], [], {}
    for family, label in (("sp5", "SP5"), ("yn_all3", "H_yn_all3")):
        root = BASE / f"r171/eval_ch07_{family}_128"
        schedule = read(root / "schedule_128.json")
        if [x["slot_id"] for x in schedule] != list(range(1, 129)):
            raise ValueError("invalid slots")
        schedules.append(schedule)
        valid, sources, hashes = {}, Counter(), {}
        for spec in schedule:
            slot = spec["slot_id"]
            folder = root / f"{label}_8deck_128/g{slot:03}"
            record = folder.parent / f"r{slot:03}.json"
            row = read(record)
            hashes[record.name] = digest(record)
            if (row["name"] != folder.name or row["deck"] != spec["model_deck"]
                    or any(row[k] != spec[k] for k in ("seat", "game_seed", "sample_seed"))):
                raise ValueError((label, slot, "spec"))
            if not row["ok"]:
                continue
            summary = read(folder / "summary.json")
            trace = folder / "native_policy.jsonl"
            hashes[folder.name] = digest(trace)
            if summary["status"] != "requested_terminals" or summary["terminal_count"] != 1:
                raise ValueError((label, slot, "terminal"))
            winners = []
            for line in trace.read_text("utf-8-sig").splitlines():
                item = json.loads(line)
                if item["event"] == "terminal":
                    winners.append(item["winner"])
                if item["event"] in ("execution", "fallback"):
                    if item["seat"] != spec["seat"]:
                        raise ValueError((label, slot, "seat"))
                    sources[item.get("source", "fallback")] += 1
            if winners not in (["p1"], ["p2"]):
                raise ValueError((label, slot, winners))
            valid[slot] = winners[0] == f"p{spec['seat']}"
            if valid[slot] != row["a2_won"]:
                raise ValueError((label, slot, "winner"))
        outcomes.append(valid)
        details[label] = dict(wins=sum(valid.values()), valid=len(valid), sources=sources,
                              schedule=digest(root / "schedule_128.json"), traces=hashes)
    if schedules[0] != schedules[1]:
        raise ValueError("schedule mismatch")
    a, b = outcomes
    common = sorted(a.keys() & b.keys())
    table = Counter(("W" if a[i] else "L") + ("W" if b[i] else "L") for i in common)
    n = table["WL"] + table["LW"]
    tail = min(table["WL"], table["LW"])
    p = min(1., 2 * sum(comb(n, i) for i in range(tail + 1)) / 2**n)
    return dict(common=len(common), table=table, exact_p=p, details=details)


if __name__ == "__main__":
    print(json.dumps(paired(), indent=2))
