"""WS-AI R144 Stage 3: Matched 96-Pair (192-Game) Real-Machine CH-0.7 Evaluation (P1 vs S2).

Tests whether R144_v2_S2 improves over active 3-deck benchmark R141_v2_P1 on:
- airen_v2_vs_tuizi (32 matched pairs, weakest CH-0.7 matchup)
- airen_v2_vs_xingta (32 matched pairs)
- tuizi_mirror (16 matched pairs, seen-deck retention)
- xingta_mirror (16 matched pairs, seen-deck retention)
Fresh seeds: game_seed 1844124001..1844124096, sample_seed 1844125001..1844125096.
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
P1_PATH = BASE / "r141" / "ppo_from_C1" / "r139_v2_P1.pt"
P1_SHA = "255081da0c0770771ca124f0fb6248e9254fe6f5e154dd948085eedf9e7bba61"
S2_PATH = BASE / "r144" / "ppo_from_P1_v2" / "r139_v2_S2.pt"

STRATA_SPEC = [
    ("airen_v2_vs_tuizi", "airen_v2", "tuizi", 32),
    ("airen_v2_vs_xingta", "airen_v2", "xingta", 32),
    ("tuizi_mirror", "tuizi", "tuizi", 16),
    ("xingta_mirror", "xingta", "xingta", 16),
]


def build_schedule_96() -> list[dict]:
    items = []
    idx = 0
    for stratum, m_dk, o_dk, n in STRATA_SPEC:
        for k in range(n):
            idx += 1
            items.append({
                "slot_id": idx,
                "stratum": stratum,
                "seat": 1 if k < n // 2 else 2,
                "model_deck": m_dk,
                "opp_deck": o_dk,
                "game_seed": 1844124000 + idx,
                "sample_seed": 1844125000 + idx,
            })
    assert len(items) == 96
    return items


def main():
    out_root = BASE / "r144" / "eval_ch07_paired_192"
    out_root.mkdir(parents=True, exist_ok=False)
    assert ev.sha(P1_PATH) == P1_SHA
    s2_sha = ev.sha(S2_PATH)

    sched = build_schedule_96()
    (out_root / "schedule_96.json").write_text(json.dumps(sched, indent=2) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    s_p1, r_p1 = ev.run_batch("P1_96", P1_PATH, P1_SHA, sched, out_root)
    s_s2, r_s2 = ev.run_batch("S2_96", S2_PATH, s2_sha, sched, out_root)

    paired_by_stratum = {}
    for stratum, _, _, _ in STRATA_SPEC:
        paired_by_stratum[stratum] = ev.paired_mcnemar(
            {k: r for k, r in r_p1.items() if r["stratum"] == stratum},
            {k: r for k, r in r_s2.items() if r["stratum"] == stratum},
        )
    paired_airen_cross = ev.paired_mcnemar(
        {k: r for k, r in r_p1.items() if r["stratum"] in ("airen_v2_vs_tuizi", "airen_v2_vs_xingta")},
        {k: r for k, r in r_s2.items() if r["stratum"] in ("airen_v2_vs_tuizi", "airen_v2_vs_xingta")},
    )
    paired_seen_mirrors = ev.paired_mcnemar(
        {k: r for k, r in r_p1.items() if r["stratum"] in ("tuizi_mirror", "xingta_mirror")},
        {k: r for k, r in r_s2.items() if r["stratum"] in ("tuizi_mirror", "xingta_mirror")},
    )

    final = {
        "plugin_dll_sha256": ev.DLL_SHA,
        "deck_sha256": ev.REF_DECKS,
        "P1_ckpt": str(P1_PATH),
        "P1_sha256": P1_SHA,
        "S2_ckpt": str(S2_PATH),
        "S2_sha256": s2_sha,
        "P1_96": s_p1,
        "S2_96": s_s2,
        "paired_S2_vs_P1_overall": ev.paired_mcnemar(r_p1, r_s2),
        "paired_S2_vs_P1_airen_cross_64": paired_airen_cross,
        "paired_S2_vs_P1_seen_mirrors_32": paired_seen_mirrors,
        "paired_S2_vs_P1_by_stratum": paired_by_stratum,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_root / "eval_r144_ch07_summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print("=== R144 CH-0.7 192-GAME PAIRED EVALUATION COMPLETE ===", flush=True)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
