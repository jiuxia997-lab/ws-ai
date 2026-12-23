"""WS-AI R135: 128-Game Matched CH-0.7 Evaluation of R135-v2-M3 on the exact R134 128-slot schedule.

Directly compares R135-v2-M3 against R134's frozen A2_guarded, R132_v2_P3, and R133_v2_P6 via paired McNemar.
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

M3_PATH = BASE / "r135" / "r135_v2_M3.pt"
M3_SHA = "7941cfa022001798de9d795492d800c49dd443ccb1ad3c5f0f0956efce5b953b"


def main():
    R135_EVAL.mkdir(parents=True, exist_ok=False)
    schedule = e384.build_128_schedule()
    r134_sched = json.loads((R134_EVAL / "schedule128.json").read_text(encoding="utf-8"))
    assert schedule == r134_sched, "R135 schedule must match R134 128-slot schedule exactly"

    m3_summary, m3_rows = e384.run_model_batch("R135_v2_M3", M3_PATH, M3_SHA, schedule, R135_EVAL)

    # Load R134's frozen A2, P3, P6 per-slot results read-only for paired McNemar
    paired = {}
    for ref_tag in ("A2_guarded", "R132_v2_P3", "R133_v2_P6"):
        ref_dir = R134_EVAL / ref_tag
        ref_rows = {sid: json.loads((ref_dir / f"r{sid:03d}.json").read_text(encoding="utf-8")) for sid in range(1, 129)}
        paired[f"R135_v2_M3_vs_{ref_tag}"] = {
            "overall": e384.paired_mcnemar(ref_rows, m3_rows),
            "mirror": e384.paired_mcnemar(ref_rows, m3_rows, lambda r: r["stratum"].endswith("_mirror")),
            "cross": e384.paired_mcnemar(ref_rows, m3_rows, lambda r: "_vs_" in r["stratum"]),
        }

    out = {"model": m3_summary, "paired_mcnemar_vs_r134": paired}
    (R135_EVAL / "eval128_M3_comparison.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("=== R135 M3 128-GAME MATCHED CH-0.7 COMPARISON ===", flush=True)
    print(json.dumps(paired, indent=2), flush=True)


if __name__ == "__main__":
    main()
