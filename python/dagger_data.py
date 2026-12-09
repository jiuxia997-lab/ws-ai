"""Convert model-play logs (bridge_server --mode model --log-model) into
behaviour-cloning records for DAgger: keep the observation the model saw and
the teacher's label for it, discarding the model's own answer.

Usage:
    python dagger_data.py --in ../data/eval_inst1.jsonl ../data/eval_inst2.jsonl \
                          --out ../data/dagger_p1.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SELECT_TYPES = {"mulligan", "discard", "level", "clock", "rest", "sacrifice", "add_hand", "target", "attack", "climax"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    kept = 0
    skipped = 0
    per_type: dict[str, int] = {}
    with open(args.out, "w", encoding="utf-8", buffering=1) as out:
        for path in args.inputs:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        skipped += 1
                        continue
                    req = obj.get("req") or {}
                    teacher = [int(x) for x in (req.get("teacher") or [])]
                    cards = req.get("cards") or []
                    t = req.get("t")
                    amt = int(req.get("amt") or 0)
                    if not teacher or not cards or t not in SELECT_TYPES or amt < 1:
                        skipped += 1
                        continue
                    out.write(json.dumps({"req": req, "teacher": teacher}, ensure_ascii=False) + "\n")
                    kept += 1
                    per_type[t] = per_type.get(t, 0) + 1

    print(f"kept={kept} skipped={skipped} types={per_type}")


if __name__ == "__main__":
    main()

