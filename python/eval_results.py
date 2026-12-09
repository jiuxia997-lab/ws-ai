"""Summarise game results recorded by bridge_server.py."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--skip", type=int, default=0, help="ignore the first N games")
    args = ap.parse_args()

    games = []
    for path in args.results:
        p = Path(path)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                games.append(json.loads(line))
            except Exception:
                pass
    games.sort(key=lambda g: (g.get("game", 0)))
    games = games[args.skip :]

    c = Counter(g.get("result") for g in games)
    n = sum(c.values())
    p1, lo, hi = wilson(c.get("p1", 0), n)
    print(f"games={n} results={dict(c)}")
    print(f"p1 winrate={p1:.3f} 95%CI=[{lo:.3f},{hi:.3f}]")


if __name__ == "__main__":
    main()
