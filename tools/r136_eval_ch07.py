"""WS-AI R136: 256-Game CH-0.7 Evaluation of R136-v2-B3 (128 matched R134 slots + 128 brand-new blind seeds).

Uses the hardened repo verifier (trainer/sim/native_verify.py) enforcing R134-Fix2 closure.
"""
import json
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import r134_eval_ch07_384 as e384  # noqa: E402

BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
R134_EVAL = BASE / "r134" / "eval384"
R135_EVAL = BASE / "r135" / "eval128_M3"
R136_EVAL = BASE / "r136" / "eval256_B3"

B3_PATH = BASE / "r136" / "arm_B" / "r136_v2_B3.pt"
B3_SHA = "d21f3090368920874b0e1e8cfc383b4fae5fc132cc767811c726649a75419454"


def build_blind_128_schedule() -> list[dict]:
    """128 brand-new blind slots (seeds 1836124001..1836124128, samples 1836125001..1836125128)."""
    specs = [
        ("tuizi_mirror", "tuizi", "tuizi"),
        ("xingta_mirror", "xingta", "xingta"),
        ("tuizi_vs_xingta", "tuizi", "xingta"),
        ("xingta_vs_tuizi", "xingta", "tuizi"),
    ]
    items = []
    idx = 0
    for stratum, model_deck, opp_deck in specs:
        for k in range(32):
            idx += 1
            seat = 1 if k < 16 else 2
            items.append({
                "slot_id": idx,
                "stratum": stratum,
                "seat": seat,
                "model_deck": model_deck,
                "opp_deck": opp_deck,
                "game_seed": 1836124000 + idx,
                "sample_seed": 1836125000 + idx,
            })
    assert len(items) == 128
    return items


def main():
    R136_EVAL.mkdir(parents=True, exist_ok=False)

    # 1. 128-slot R134 longitudinal matched regression
    sched_matched = e384.build_128_schedule()
    r134_sched = json.loads((R134_EVAL / "schedule128.json").read_text(encoding="utf-8"))
    assert sched_matched == r134_sched
    matched_sum, matched_rows = e384.run_model_batch("R136_v2_B3_matched128", B3_PATH, B3_SHA, sched_matched, R136_EVAL)

    paired = {}
    ref_dirs = {
        "A2_guarded": R134_EVAL / "A2_guarded",
        "R132_v2_P3": R134_EVAL / "R132_v2_P3",
        "R133_v2_P6": R134_EVAL / "R133_v2_P6",
        "R135_v2_M3": R135_EVAL / "R135_v2_M3",
    }
    for ref_tag, ref_dir in ref_dirs.items():
        ref_rows = {sid: json.loads((ref_dir / f"r{sid:03d}.json").read_text(encoding="utf-8")) for sid in range(1, 129)}
        paired[f"R136_v2_B3_vs_{ref_tag}"] = {
            "overall": e384.paired_mcnemar(ref_rows, matched_rows),
            "mirror": e384.paired_mcnemar(ref_rows, matched_rows, lambda r: r["stratum"].endswith("_mirror")),
            "cross": e384.paired_mcnemar(ref_rows, matched_rows, lambda r: "_vs_" in r["stratum"]),
        }

    # 2. 128-game brand-new blind CH-0.7 validation
    sched_blind = build_blind_128_schedule()
    (R136_EVAL / "schedule_blind128.json").write_text(json.dumps(sched_blind, indent=2) + "\n", encoding="utf-8")
    blind_sum, _ = e384.run_model_batch("R136_v2_B3_blind128", B3_PATH, B3_SHA, sched_blind, R136_EVAL)

    # Combined 256-game summary
    all_n = matched_sum["overall_valid"]["n"] + blind_sum["overall_valid"]["n"]
    all_w = matched_sum["overall_valid"]["wins"] + blind_sum["overall_valid"]["wins"]
    out = {
        "matched128": matched_sum,
        "paired_mcnemar_matched128": paired,
        "blind128": blind_sum,
        "combined256": {
            "valid": all_n, "planned": 256, "wins": all_w,
            "wr": round(all_w / all_n, 4) if all_n else 0.0,
            "wilson_ci95": e384.wilson_ci(all_w, all_n),
            "exact_binom_p": e384.exact_binom_p(all_w, all_n),
        },
    }
    (R136_EVAL / "eval256_B3_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("=== R136 B3 256-GAME CH-0.7 SUMMARY ===", flush=True)
    print(json.dumps({"paired_mcnemar_matched128": paired, "blind128_overall": blind_sum["overall_valid"], "combined256": out["combined256"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
