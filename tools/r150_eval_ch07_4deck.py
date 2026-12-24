"""WS-AI R150 Stage 4: CH-0.7 Real-Machine 192-Game 4-Deck Mirror Paired Evaluation (P1 vs V3_H_best).

96 matched pairs (192 games) across all 4 deck mirrors:
- hyj_mirror: 32 pairs
- airen_v2_mirror: 32 pairs
- tuizi_mirror: 16 pairs
- xingta_mirror: 16 pairs
Fresh seeds: game_seed 1850124001..1850124096, sample_seed 1850125001..1850125096.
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
P1_PATH = BASE / "r141" / "ppo_from_C1" / "r139_v2_P1.pt"
P1_SHA = "255081da0c0770771ca124f0fb6248e9254fe6f5e154dd948085eedf9e7bba61"
ev.REF_DECKS["hyj"] = ev.sha(ev.DECK_ROOT / "hyj.txt")

STRATA_SPEC = [
    ("hyj_mirror", "hyj", 32),
    ("airen_v2_mirror", "airen_v2", 32),
    ("tuizi_mirror", "tuizi", 16),
    ("xingta_mirror", "xingta", 16),
]


def build_schedule_96_4deck() -> list[dict]:
    items = []
    idx = 0
    for stratum, dk, n in STRATA_SPEC:
        for k in range(n):
            idx += 1
            items.append({
                "slot_id": idx, "stratum": stratum,
                "seat": 1 if k < n // 2 else 2,
                "model_deck": dk, "opp_deck": dk,
                "game_seed": 1850124000 + idx,
                "sample_seed": 1850125000 + idx,
            })
    assert len(items) == 96
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand-tag", type=str, required=True)
    ap.add_argument("--cand-ckpt", type=str, required=True)
    ap.add_argument("--out-name", type=str, default="eval_ch07_4deck_192")
    args = ap.parse_args()

    out_root = BASE / "r150" / args.out_name
    out_root.mkdir(parents=True, exist_ok=False)
    assert ev.sha(P1_PATH) == P1_SHA
    cand_path = Path(args.cand_ckpt)
    cand_sha = ev.sha(cand_path)

    sched = build_schedule_96_4deck()
    (out_root / "schedule_96_4deck.json").write_text(json.dumps(sched, indent=2) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    s_p1, r_p1 = ev.run_batch("P1_4deck_96", P1_PATH, P1_SHA, sched, out_root)
    s_c, r_c = ev.run_batch(f"{args.cand_tag}_4deck_96", cand_path, cand_sha, sched, out_root)

    paired_by_deck = {
        dk: ev.paired_mcnemar(
            {k: r for k, r in r_p1.items() if r["stratum"] == stratum},
            {k: r for k, r in r_c.items() if r["stratum"] == stratum},
        )
        for stratum, dk, _ in STRATA_SPEC
    }
    final = {
        "plugin_dll_sha256": ev.DLL_SHA,
        "deck_sha256": ev.REF_DECKS,
        "P1_sha256": P1_SHA,
        "cand_tag": args.cand_tag,
        "cand_sha256": cand_sha,
        "P1_4deck_96": s_p1,
        "cand_4deck_96": s_c,
        "paired_cand_vs_P1_overall": ev.paired_mcnemar(r_p1, r_c),
        "paired_cand_vs_P1_by_deck": paired_by_deck,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_root / "eval_r150_ch07_summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
