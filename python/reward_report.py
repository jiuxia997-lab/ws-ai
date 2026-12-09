"""Summarize per-game reward records written by bridge_server --reward-log."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--details", action="store_true", help="print one line per game")
    args = ap.parse_args()

    rows = []
    for path in args.data:
        p = Path(path)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    if not rows:
        print("no reward records")
        return

    comps = defaultdict(list)
    by_result = defaultdict(lambda: defaultdict(float))
    counts = defaultdict(int)
    for r in rows:
        won = r.get("result") == "p1"
        counts["p1" if won else "p2"] += 1
        for k, v in r.items():
            if k in ("game", "result"):
                continue
            comps[k].append(float(v))
            by_result[r["result"]][k] += float(v)

    print(f"games={len(rows)} p1_wins={counts['p1']} p2_wins={counts['p2']}")
    header = f"{'component':<14}{'mean':>10}{'min':>10}{'max':>10}"
    print(header)
    for k in comps:
        vals = comps[k]
        print(f"{k:<14}{sum(vals)/len(vals):>10.3f}{min(vals):>10.3f}{max(vals):>10.3f}")
    print("\nmean per result:")
    for res in ("p1", "p2"):
        if counts[res]:
            n = counts[res]
            print(f"  {res} (n={n}): " + "  ".join(f"{k}={by_result[res][k]/n:.3f}" for k in comps))

    if args.details:
        print("\nper game:")
        for r in rows:
            extra = " ".join(f"{k}={r[k]:.2f}" for k in r if k not in ("game", "result"))
            print(f"  g{r.get('game')} {r.get('result')} {extra}")


if __name__ == "__main__":
    main()
