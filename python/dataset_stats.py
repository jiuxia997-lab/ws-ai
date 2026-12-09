"""Print dataset statistics for the collected decision logs."""
import glob
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
import features


def main():
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "data", "decisions*.jsonl")))
    rows = []
    per_file = []
    for p in paths:
        n = 0
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            n += 1
            r["_f"] = os.path.basename(p)
            rows.append(r)
        per_file.append((os.path.basename(p), n))
    usable = [
        r
        for r in rows
        if r.get("t") in features.CARD_TYPES
        and len(r.get("cards") or []) >= 2
        and [i for i in (r.get("teacher") or []) if 0 <= i < len(r["cards"])]
    ]
    print("files:", per_file)
    print("all records:", len(rows))
    print("usable card decisions:", len(usable))
    print("games:", len({(r["_f"], r.get("g")) for r in rows}))
    print("types:", Counter(r["t"] for r in rows).most_common())
    print("usable types:", Counter(r["t"] for r in usable).most_common())
    print("unique option cards:", len({c["id"] for r in usable for c in r["cards"]}))
    print("players p1/p2:", Counter(r.get("p") for r in rows))


if __name__ == "__main__":
    main()
