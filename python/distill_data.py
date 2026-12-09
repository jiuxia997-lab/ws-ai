"""Merge heuristic-policy answers (V6 + density rules) with existing teacher data for distillation."""
import argparse
import glob
import json


def flatten_record(req, teacher=None):
    if not isinstance(req, dict):
        return None
    row = dict(req)
    ans = teacher if teacher is not None else row.get("teacher")
    row["teacher"] = ans
    row.pop("ans", None)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heur", nargs="*", default=[])
    ap.add_argument("--data", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    for path in args.heur:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                row = flatten_record(obj.get("req") or {}, obj.get("ans"))
                if row and row.get("t") not in (None, ""):
                    rows.append(row)
    for path in args.data:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj.get("req"), dict):
                    row = flatten_record(obj["req"], obj.get("ans") or obj.get("teacher"))
                else:
                    row = flatten_record(obj)
                if row and row.get("t") not in (None, ""):
                    rows.append(row)

    with open(args.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    from collections import Counter
    print("wrote", len(rows), "records ->", args.out)
    print("types:", dict(Counter(r.get("t") for r in rows).most_common(12)))


if __name__ == "__main__":
    main()
