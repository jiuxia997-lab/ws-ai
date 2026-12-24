"""WS-AI R140: Real-Machine CH-0.7 128-Game Verification for R140_v2_A2 vs R136_v2_B3.

Evaluates:
1. airen_v2 mirror (64 matched games: frozen B3 32 vs R140_v2_A2 32, fresh seeds 1840124001..1840124032)
2. tuizi & xingta mirror anti-forgetting check (64 games: R140_v2_A2 32 tuizi + 32 xingta, fresh seeds 1840124101..1840124164)
Uses isolated R138 workers (DLL 235859d7...) and hardened trainer/sim/native_verify.py.
"""
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))

import r139_eval_ch07_128 as ev  # noqa: E402

BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
R140 = BASE / "r140"
A2_PATH = R140 / "ppo_from_A0" / "r139_v2_A2.pt"


def build_airen_v2_32() -> list[dict]:
    return [{
        "slot_id": idx, "stratum": "airen_v2_mirror",
        "seat": 1 if idx <= 16 else 2,
        "model_deck": "airen_v2", "opp_deck": "airen_v2",
        "game_seed": 1840124000 + idx, "sample_seed": 1840125000 + idx,
    } for idx in range(1, 33)]


def build_seen_mirror_64() -> list[dict]:
    items = []
    idx = 0
    for dk in ("tuizi", "xingta"):
        for k in range(32):
            idx += 1
            items.append({
                "slot_id": idx, "stratum": f"{dk}_mirror",
                "seat": 1 if k < 16 else 2,
                "model_deck": dk, "opp_deck": dk,
                "game_seed": 1840124100 + idx, "sample_seed": 1840125100 + idx,
            })
    return items


def main():
    out_root = R140 / "eval_ch07_128"
    out_root.mkdir(parents=True, exist_ok=True)
    a2_sha = ev.sha(A2_PATH)

    sched_av2 = build_airen_v2_32()
    sched_seen = build_seen_mirror_64()
    (out_root / "schedule_airen_v2_32.json").write_text(json.dumps(sched_av2, indent=2) + "\n", encoding="utf-8")
    (out_root / "schedule_seen_mirror_64.json").write_text(json.dumps(sched_seen, indent=2) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    s_b3_av2, r_b3_av2 = ev.run_batch("B3_airen_v2_32", ev.B3_PATH, ev.B3_SHA, sched_av2, out_root)
    s_a2_av2, r_a2_av2 = ev.run_batch("A2_airen_v2_32", A2_PATH, a2_sha, sched_av2, out_root)
    s_a2_seen, _ = ev.run_batch("A2_seen_mirror_64", A2_PATH, a2_sha, sched_seen, out_root)

    comp = ev.paired_mcnemar(r_b3_av2, r_a2_av2)
    final = {
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "plugin_dll_sha256": ev.DLL_SHA,
        "deck_sha256": ev.REF_DECKS,
        "B3_airen_v2_32": s_b3_av2,
        "A2_airen_v2_32": s_a2_av2,
        "paired_mcnemar_A2_vs_B3_airen_v2": comp,
        "A2_seen_mirror_64": s_a2_seen,
    }
    (out_root / "eval_r140_ch07_summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print("=== R140 CH-0.7 128-GAME EVALUATION COMPLETE ===", flush=True)
    print(json.dumps(comp, indent=2), flush=True)


if __name__ == "__main__":
    main()
