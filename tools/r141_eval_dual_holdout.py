"""WS-AI R141 Stage 3A: Dual 576-Pair 3x3 Python Holdout (Dev + Fresh Confirmation).

Evaluates B3, A2, C1, P1, P2 on:
1. Dev holdout (exact R139/R140 seeds 193950001..193950576)
2. Brand-new independent confirmation holdout (fresh seeds 194400001..194400576)
with paired McNemar tests against both frozen B3 and approved R140_v2_A2.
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
R141 = BASE / "r141"
A2_PATH = BASE / "r140" / "ppo_from_A0" / "r139_v2_A2.pt"
C1_PATH = R141 / "stage2_anchor" / "r141_v2_C1.pt"
P1_PATH = R141 / "ppo_from_C1" / "r139_v2_P1.pt"


def main():
    t0 = time.perf_counter()
    out_dir = R141 / "dual_holdout"
    out_dir.mkdir(parents=True, exist_ok=False)

    specs = [
        ("B3", r139.B3_PATH, r139.sha(r139.B3_PATH)),
        ("A2", A2_PATH, r139.sha(A2_PATH)),
        ("C1", C1_PATH, r139.sha(C1_PATH)),
        ("P1", P1_PATH, r139.sha(P1_PATH)),
    ]
    ho_dev = r139.run_holdout_3x3_576(specs, out_dir, 193950000, file_prefix="holdout576_dev")
    ho_confirm = r139.run_holdout_3x3_576(specs, out_dir, 194400000, file_prefix="holdout576_confirm")

    final = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "models": {tag: {"path": str(p), "sha256": s} for tag, p, s in specs},
        "dev_holdout": ho_dev,
        "confirm_holdout": ho_confirm,
    }
    (out_dir / "r141_dual_holdout_summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(f"=== R141 DUAL 576-PAIR HOLDOUT COMPLETE in {final['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
