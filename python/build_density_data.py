"""Build a BC dataset that contains deck-climax-density fields.

Sources:
  * trainer/data/decisions_inst*.jsonl      (flat records, current plugin)
  * trainer/data/eval_inst*.jsonl           ({"req","ans"}, current plugin)
  * trainer/data/rl_traj_inst*.jsonl        ({"g","req","ans"}, current plugin)
  * trainer/data/scratch_eval_inst*.jsonl   ({"req","ans"})
  * optionally decisions_all.jsonl / emilia_*.jsonl (older, no density)

Only records whose `me` contains `dkclimax` (and `op` too) are kept when
--require-density is set.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import CARD_TYPES  # noqa: E402


def load_flat(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict) and "req" in r:
                q = r["req"] if isinstance(r["req"], dict) else {}
                q = dict(q)
                q["teacher"] = r.get("ans")
                yield q
            elif isinstance(r, dict):
                yield r


def has_density(r):
    me = r.get("me") or {}
    return "dkclimax" in me and me.get("dkclimax") is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "data", "decisions_density.jsonl"))
    ap.add_argument("--require-density", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    patterns = [
        "decisions_inst*.jsonl",
        "eval_inst*.jsonl",
        "rl_traj_inst*.jsonl",
        "scratch_eval_inst*.jsonl",
    ]
    files = []
    for pat in patterns:
        files.extend(sorted(glob.glob(os.path.join(data_dir, pat))))

    total = kept = 0
    by_type = {}
    seen = set()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out:
        for path in files:
            for r in load_flat(path):
                total += 1
                t = r.get("t")
                if t not in CARD_TYPES:
                    continue
                if args.require_density and not has_density(r):
                    continue
                if r.get("p") not in (1, 2):
                    continue
                # 去重：同一请求内容只保留一次（跨文件重复较多）
                key = (t, r.get("p"), json.dumps(r.get("teacher"), sort_keys=True),
                       json.dumps(r.get("me"), sort_keys=True), json.dumps(r.get("op"), sort_keys=True),
                       json.dumps(r.get("cards"), sort_keys=True), r.get("amt"), r.get("meta"))
                key = hash(key)
                if key in seen:
                    continue
                seen.add(key)
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                kept += 1
                by_type[t] = by_type.get(t, 0) + 1
                if args.limit and kept >= args.limit:
                    break
            if args.limit and kept >= args.limit:
                break
    print(f"files={len(files)} total={total} kept={kept}")
    print("by type:", dict(sorted(by_type.items(), key=lambda kv: -kv[1])))
    print("out:", args.out)


if __name__ == "__main__":
    main()
