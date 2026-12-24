"""WS-AI R144 Stage 2: Dual 576-Pair 3x3 Python Holdout (Dev + Confirmation).

Evaluates B3, A2, P1, S1, S2 on:
1. Dev holdout (193950001..193950576)
2. Confirmation holdout (194400001..194400576)
with paired McNemar comparisons against frozen B3, A2, and active benchmark P1,
including 3x3 per-matchup breakdowns (e.g., airen_v2_vs_tuizi, airen_v2_vs_xingta).
"""
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))

import r139_3deck_ppo as r139  # noqa: E402

BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
A2_PATH = BASE / "r140" / "ppo_from_A0" / "r139_v2_A2.pt"
P1_PATH = BASE / "r141" / "ppo_from_C1" / "r139_v2_P1.pt"
S1_PATH = BASE / "r144" / "ppo_from_P1_v2" / "r139_v2_S1.pt"
S2_PATH = BASE / "r144" / "ppo_from_P1_v2" / "r139_v2_S2.pt"


def _paired_vs_base(records_by_tag: dict[str, list[dict]], base_tag: str, cand_tags: list[str]) -> dict:
    base = {r["seed"]: r for r in records_by_tag[base_tag]}
    out = {}
    for ct in cand_tags:
        cand = {r["seed"]: r for r in records_by_tag[ct]}
        common = sorted(set(base) & set(cand))
        b = sum(1 for s in common if cand[s]["won"] and not base[s]["won"])
        c = sum(1 for s in common if base[s]["won"] and not cand[s]["won"])
        n = len(common)
        diff = (sum(cand[s]["won"] for s in common) - sum(base[s]["won"] for s in common)) / max(1, n)
        per_deck = {}
        for d in r139.DECK_POOL:
            ds = [s for s in common if cand[s]["model_deck"] == d]
            db = sum(1 for s in ds if cand[s]["won"] and not base[s]["won"])
            dc = sum(1 for s in ds if base[s]["won"] and not cand[s]["won"])
            dn = len(ds)
            ddiff = (sum(cand[s]["won"] for s in ds) - sum(base[s]["won"] for s in ds)) / max(1, dn)
            per_deck[d] = {
                "n": dn,
                "cand_wins": sum(cand[s]["won"] for s in ds),
                "base_wins": sum(base[s]["won"] for s in ds),
                "delta_pp": round(100.0 * ddiff, 2),
                "b": db, "c": dc,
                "mcnemar_p": r139.exact_mcnemar_p(db, dc),
            }
        per_matchup = {}
        for d1 in r139.DECK_POOL:
            for d2 in r139.DECK_POOL:
                key = f"{d1}_vs_{d2}"
                ms = [s for s in common if cand[s]["model_deck"] == d1 and cand[s]["opp_deck"] == d2]
                mb = sum(1 for s in ms if cand[s]["won"] and not base[s]["won"])
                mc = sum(1 for s in ms if base[s]["won"] and not cand[s]["won"])
                mn = len(ms)
                cw = sum(cand[s]["won"] for s in ms)
                bw = sum(base[s]["won"] for s in ms)
                per_matchup[key] = {
                    "n": mn,
                    "cand_wr": round(cw / max(1, mn), 4),
                    "base_wr": round(bw / max(1, mn), 4),
                    "delta_pp": round(100.0 * (cw - bw) / max(1, mn), 2),
                    "b": mb, "c": mc,
                    "mcnemar_p": r139.exact_mcnemar_p(mb, mc),
                }
        out[f"{ct}_vs_{base_tag}"] = {
            "n": n,
            "cand_wins": sum(cand[s]["won"] for s in common),
            "base_wins": sum(base[s]["won"] for s in common),
            "delta_pp": round(100.0 * diff, 2),
            "b": b, "c": c,
            "mcnemar_p": r139.exact_mcnemar_p(b, c),
            "per_deck": per_deck,
            "per_matchup": per_matchup,
        }
    return out


def _load_records(out_dir: Path, prefix: str, tags: list[str]) -> dict[str, list[dict]]:
    p = out_dir / f"{prefix}.jsonl"
    out: dict[str, list[dict]] = {t: [] for t in tags}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        t = r.get("tag") or r.get("model")
        if t in out:
            out[t].append(r)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = BASE / "r144" / "dual_holdout"
    if not args.summarize_only:
        out_dir.mkdir(parents=True, exist_ok=False)

    specs = [
        ("B3", r139.B3_PATH, r139.sha(r139.B3_PATH)),
        ("A2", A2_PATH, r139.sha(A2_PATH)),
        ("P1", P1_PATH, r139.sha(P1_PATH)),
        ("S1", S1_PATH, r139.sha(S1_PATH)),
        ("S2", S2_PATH, r139.sha(S2_PATH)),
    ]
    tags = [t for t, _, _ in specs]
    if args.summarize_only:
        ho_dev = json.loads((out_dir / "holdout576_dev_summary.json").read_text(encoding="utf-8"))
        ho_confirm = json.loads((out_dir / "holdout576_confirm_summary.json").read_text(encoding="utf-8"))
    else:
        ho_dev = r139.run_holdout_3x3_576(specs, out_dir, 193950000, file_prefix="holdout576_dev")
        ho_confirm = r139.run_holdout_3x3_576(specs, out_dir, 194400000, file_prefix="holdout576_confirm")

    dev_recs = _load_records(out_dir, "holdout576_dev", tags)
    conf_recs = _load_records(out_dir, "holdout576_confirm", tags)

    paired_vs_p1 = {
        "dev": _paired_vs_base(dev_recs, "P1", ["S1", "S2"]),
        "confirm": _paired_vs_base(conf_recs, "P1", ["S1", "S2"]),
    }

    final = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "models": {tag: {"path": str(p), "sha256": s} for tag, p, s in specs},
        "dev_holdout": ho_dev,
        "confirm_holdout": ho_confirm,
        "paired_vs_P1": paired_vs_p1,
    }
    (out_dir / "r144_dual_holdout_summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    for name, ho in (("DEV", ho_dev), ("CONFIRM", ho_confirm)):
        print(f"=== {name} (576 pairs) ===")
        for t in tags:
            m = ho["models"][t]
            ov, tz, xt, ai = m["overall"], m["tuizi_all"], m["xingta_all"], m["airen_v2_all"]
            st = m["strata"]
            print(f"  {t:3s}: overall={ov['wins']}/{ov['n']} ({ov['wr']*100:.2f}%) | tz={tz['wr']*100:.2f}% | xt={xt['wr']*100:.2f}% | ai={ai['wr']*100:.2f}% | act={m['act_used_total']}({m['act_games']}g)")
            print(f"       ai_vs_tz={st['airen_v2_vs_tuizi']} | ai_vs_xt={st['airen_v2_vs_xingta']} | ai_mir={st['airen_v2_mirror']}")
        pv = paired_vs_p1[name.lower()]
        for k, v in pv.items():
            pd = v["per_deck"]
            pm = v["per_matchup"]
            print(f"  PAIRED {k}: overall={v['delta_pp']:+.2f}pp (b={v['b']},c={v['c']},p={v['mcnemar_p']}) | tz={pd['tuizi']['delta_pp']:+.2f}pp | xt={pd['xingta']['delta_pp']:+.2f}pp | ai={pd['airen_v2']['delta_pp']:+.2f}pp (p={pd['airen_v2']['mcnemar_p']})")
            print(f"       ai_vs_tz={pm['airen_v2_vs_tuizi']['delta_pp']:+.2f}pp (p={pm['airen_v2_vs_tuizi']['mcnemar_p']}) | ai_vs_xt={pm['airen_v2_vs_xingta']['delta_pp']:+.2f}pp (p={pm['airen_v2_vs_xingta']['mcnemar_p']})")
    print(f"=== R144 DUAL 576-PAIR HOLDOUT COMPLETE in {final['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
