"""WS-AI R142 Stage 5: Full 3x3 Real-Machine CH-0.7 Evaluation.

Supports:
1. --run-cross6: All 6 cross-deck matchups x 32 games = 192 real CH-0.7 games for the selected candidate
   (fresh seeds 1842124001..1842124192, sample_seed 1842125001..1842125192).
2. --compare-p1-mirrors: Matched 96-game mirror comparison (32 tuizi + 32 xingta + 32 airen_v2)
   between R141_v2_P1 and the new R142 candidate (fresh seeds 1842124201..1842124296).
Uses isolated R138 workers (DLL 235859d7...) and hardened trainer/sim/native_verify.py.
"""
import argparse
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))

import r139_eval_ch07_128 as ev  # noqa: E402

BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
R142 = BASE / "r142"
P1_PATH = BASE / "r141" / "ppo_from_C1" / "r139_v2_P1.pt"
P1_SHA = "255081da0c0770771ca124f0fb6248e9254fe6f5e154dd948085eedf9e7bba61"
A2_PATH = BASE / "r140" / "ppo_from_A0" / "r139_v2_A2.pt"
A2_SHA = "ac775a99249df59288c0a1477d2d16aaed0093a9ab66842ecc28450fe9999328"

CROSS_PAIRS = [
    ("tuizi", "xingta"),
    ("xingta", "tuizi"),
    ("tuizi", "airen_v2"),
    ("airen_v2", "tuizi"),
    ("xingta", "airen_v2"),
    ("airen_v2", "xingta"),
]


def build_cross6_192() -> list[dict]:
    items = []
    idx = 0
    for m_dk, o_dk in CROSS_PAIRS:
        for k in range(32):
            idx += 1
            items.append({
                "slot_id": idx,
                "stratum": f"{m_dk}_vs_{o_dk}",
                "seat": 1 if k < 16 else 2,
                "model_deck": m_dk,
                "opp_deck": o_dk,
                "game_seed": 1842124000 + idx,
                "sample_seed": 1842125000 + idx,
            })
    assert len(items) == 192
    return items


def build_mirrors_96() -> list[dict]:
    items = []
    idx = 0
    for dk in ("tuizi", "xingta", "airen_v2"):
        for k in range(32):
            idx += 1
            items.append({
                "slot_id": idx,
                "stratum": f"{dk}_mirror",
                "seat": 1 if k < 16 else 2,
                "model_deck": dk,
                "opp_deck": dk,
                "game_seed": 1842124200 + idx,
                "sample_seed": 1842125200 + idx,
            })
    assert len(items) == 96
    return items


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cand-tag", type=str, required=True)
    p.add_argument("--cand-ckpt", type=str, required=True)
    p.add_argument("--out-name", type=str, default="eval_ch07_3x3")
    p.add_argument("--run-cross6", action="store_true")
    p.add_argument("--compare-p1-mirrors", action="store_true")
    p.add_argument("--compare-a2-airen-cross", action="store_true")
    args = p.parse_args()

    out_root = R142 / args.out_name
    out_root.mkdir(parents=True, exist_ok=False)
    assert ev.sha(P1_PATH) == P1_SHA
    cand_path = Path(args.cand_ckpt)
    cand_sha = ev.sha(cand_path)

    t0 = time.perf_counter()
    final = {
        "plugin_dll_sha256": ev.DLL_SHA,
        "deck_sha256": ev.REF_DECKS,
        "cand_tag": args.cand_tag,
        "cand_ckpt": str(cand_path),
        "cand_sha256": cand_sha,
    }

    if args.compare_p1_mirrors:
        sched_m = build_mirrors_96()
        (out_root / "schedule_mirrors_96.json").write_text(json.dumps(sched_m, indent=2) + "\n", encoding="utf-8")
        s_p1_m, r_p1_m = ev.run_batch("P1_mirrors_96", P1_PATH, P1_SHA, sched_m, out_root)
        s_c_m, r_c_m = ev.run_batch(f"{args.cand_tag}_mirrors_96", cand_path, cand_sha, sched_m, out_root)
        final["P1_mirrors_96"] = s_p1_m
        final["cand_mirrors_96"] = s_c_m
        final["paired_cand_vs_P1_mirrors_all"] = ev.paired_mcnemar(r_p1_m, r_c_m)
        final["paired_cand_vs_P1_by_deck"] = {
            dk: ev.paired_mcnemar(
                {k: r for k, r in r_p1_m.items() if r["stratum"] == f"{dk}_mirror"},
                {k: r for k, r in r_c_m.items() if r["stratum"] == f"{dk}_mirror"},
            )
            for dk in ("tuizi", "xingta", "airen_v2")
        }

    if args.run_cross6:
        sched_c = build_cross6_192()
        (out_root / "schedule_cross6_192.json").write_text(json.dumps(sched_c, indent=2) + "\n", encoding="utf-8")
        s_cross, r_cross = ev.run_batch(f"{args.cand_tag}_cross6_192", cand_path, cand_sha, sched_c, out_root)
        final["cand_cross6_192"] = s_cross
        if args.compare_a2_airen_cross:
            assert ev.sha(A2_PATH) == A2_SHA
            sched_a2_ac = [it for it in sched_c if it["model_deck"] == "airen_v2"]
            assert len(sched_a2_ac) == 64
            (out_root / "schedule_a2_airen_cross_64.json").write_text(json.dumps(sched_a2_ac, indent=2) + "\n", encoding="utf-8")
            s_a2_ac, r_a2_ac = ev.run_batch("A2_airen_cross_64", A2_PATH, A2_SHA, sched_a2_ac, out_root)
            r_cand_ac = {k: r for k, r in r_cross.items() if r["stratum"] in ("airen_v2_vs_tuizi", "airen_v2_vs_xingta")}
            final["A2_airen_cross_64"] = s_a2_ac
            final["paired_cand_vs_A2_airen_cross_64"] = ev.paired_mcnemar(r_a2_ac, r_cand_ac)
            final["paired_cand_vs_A2_airen_cross_by_opp"] = {
                st: ev.paired_mcnemar(
                    {k: r for k, r in r_a2_ac.items() if r["stratum"] == st},
                    {k: r for k, r in r_cand_ac.items() if r["stratum"] == st},
                )
                for st in ("airen_v2_vs_tuizi", "airen_v2_vs_xingta")
            }

    final["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    (out_root / "eval_r142_ch07_summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print("=== R142 CH-0.7 3x3 EVALUATION COMPLETE ===", flush=True)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
