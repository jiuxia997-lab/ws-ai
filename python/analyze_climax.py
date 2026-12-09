"""Inspect climax-choice decisions captured by the bridge (- -log-model files).

usage: python analyze_climax.py trainer/data/eval_inst1.jsonl ...
"""
import json
import sys

tot = 0
hit = 0
rows = 0
for path in sys.argv[1:]:
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        req = rec.get("req") or rec
        if req.get("t") != "climax":
            continue
        tot += 1
        rows += 1
        teacher = [int(x) for x in (req.get("teacher") or [])]
        ans = [int(x) for x in (rec.get("ans") or [])]
        if teacher and ans and teacher[0] == ans[0]:
            hit += 1
        cards = req.get("cards") or []
        ids = [(c.get("id"), c.get("so"), c.get("cb")) for c in cards]
        print(f"p{req.get('p')} teacher={teacher} ans={ans} cards={ids}")
    print(f"{path}: 0 climax decisions" if not tot else f"{path}: cumulative {rows} climax decisions", flush=True)
print(f"total climax decisions={tot} agreement={hit}/{tot} ({hit / max(tot, 1):.1%})")
