"""Merge dual-density records (both me.dkclimax and op.dkclimax) from
decisions_inst*.jsonl (flat) and eval_inst*.jsonl ({"req","ans"}) into one
BC dataset. Deduplicates identical requests.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import CARD_TYPES  # noqa: E402


def flat(path):
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and "req" in r:
            q = dict(r["req"])
            q["teacher"] = r.get("ans")
            yield q
        elif isinstance(r, dict):
            yield r


def has_dual(r):
    me = r.get("me") or {}
    op = r.get("op") or {}
    return "dkclimax" in me and "dkclimax" in op


def main():
    data = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    files = sorted(glob.glob(os.path.join(data, "decisions_inst*.jsonl"))) + \
            sorted(glob.glob(os.path.join(data, "eval_inst*.jsonl")))
    seen = set()
    kept = 0
    types = {}
    out_path = os.path.join(data, "decisions_dual.jsonl")
    with open(out_path, "w", encoding="utf-8") as out:
        for path in files:
            for r in flat(path):
                if r.get("t") not in CARD_TYPES or r.get("p") not in (1, 2):
                    continue
                if not has_dual(r):
                    continue
                key = hash((r.get("t"), r.get("p"), json.dumps(r.get("teacher"), sort_keys=True),
                            json.dumps(r.get("me"), sort_keys=True), json.dumps(r.get("op"), sort_keys=True),
                            json.dumps(r.get("cards"), sort_keys=True), r.get("amt"), r.get("meta")))
                if key in seen:
                    continue
                seen.add(key)
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                kept += 1
                types[r["t"]] = types.get(r["t"], 0) + 1
    print(f"kept={kept} out={out_path}")
    print("by type:", dict(sorted(types.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
