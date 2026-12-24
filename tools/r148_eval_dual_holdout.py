"""WS-AI R148 Stage 2: Dual 576-Pair Python Holdouts (P1 vs V3_clk vs V3_1)."""
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))

import r139_3deck_ppo as r139  # noqa: E402
import r144_eval_dual_holdout as r144h  # noqa: E402

BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
P1_PATH = BASE / "r141" / "ppo_from_C1" / "r139_v2_P1.pt"
V3_CLK_PATH = BASE / "r147" / "exp_a_v3_clock_adapter" / "r147_v3_clk.pt"
V3_1_PATH = BASE / "r148" / "ppo_from_V3clk" / "r139_v2_V3_1.pt"


def main():
    t0 = time.perf_counter()
    out_dir = BASE / "r148" / "dual_holdout"
    out_dir.mkdir(parents=True, exist_ok=False)

    specs = [
        ("P1", P1_PATH, r139.sha(P1_PATH)),
        ("V3_clk", V3_CLK_PATH, r139.sha(V3_CLK_PATH)),
        ("V3_1", V3_1_PATH, r139.sha(V3_1_PATH)),
    ]
    tags = [t for t, _, _ in specs]
    ho_dev = r139.run_holdout_3x3_576(specs, out_dir, 193950000, file_prefix="holdout576_dev")
    ho_conf = r139.run_holdout_3x3_576(specs, out_dir, 194400000, file_prefix="holdout576_confirm")

    dev_recs = r144h._load_records(out_dir, "holdout576_dev", tags)
    conf_recs = r144h._load_records(out_dir, "holdout576_confirm", tags)
    paired_vs_p1 = {
        "dev": r144h._paired_vs_base(dev_recs, "P1", ["V3_clk", "V3_1"]),
        "confirm": r144h._paired_vs_base(conf_recs, "P1", ["V3_clk", "V3_1"]),
    }

    final = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "models": {tag: {"path": str(p), "sha256": s} for tag, p, s in specs},
        "dev_holdout": ho_dev,
        "confirm_holdout": ho_conf,
        "paired_vs_P1": paired_vs_p1,
    }
    (out_dir / "r148_dual_holdout_summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    for name, ho in (("DEV", ho_dev), ("CONFIRM", ho_conf)):
        print(f"=== {name} (576 pairs) ===")
        for t in tags:
            m = ho["models"][t]
            ov, tz, xt, ai = m["overall"], m["tuizi_all"], m["xingta_all"], m["airen_v2_all"]
            print(f"  {t:6s}: overall={ov['wins']}/{ov['n']} ({ov['wr']*100:.2f}%) | tz={tz['wr']*100:.2f}% | xt={xt['wr']*100:.2f}% | ai={ai['wr']*100:.2f}% | act={m['act_used_total']}({m['act_games']}g)")
        pv = paired_vs_p1[name.lower()]
        for k, v in pv.items():
            pd = v["per_deck"]
            print(f"  PAIRED {k}: overall={v['delta_pp']:+.2f}pp (b={v['b']},c={v['c']},p={v['mcnemar_p']}) | tz={pd['tuizi']['delta_pp']:+.2f}pp | xt={pd['xingta']['delta_pp']:+.2f}pp | ai={pd['airen_v2']['delta_pp']:+.2f}pp")
    print(f"=== R148 DUAL 576-PAIR HOLDOUT COMPLETE in {final['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
