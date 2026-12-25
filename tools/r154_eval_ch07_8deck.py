"""WS-AI R154: CH-0.7 Real-Machine 256-Game 8-Deck Paired Evaluation (R153_v3_E2 vs R141_v2_P1).

Evaluates R153_v3_E2 (176-vocab 8-deck ArenaNetV3) vs R141_v2_P1 (79-vocab 3-deck active benchmark)
on identical 128 mirror slots (8 decks x 16 games: 8 as P1 + 8 as P2) against Guarded V6 using the
isolated R153 plugin DLL (fdf769cf...) and hardened R154 native_sync_cost.py offline audit.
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
E2_PATH = BASE / "r153" / "ppo_8deck_v3" / "r153_v3_E2.pt"
E2_SHA = "15880409929442957b7f694b67210df4db9d05de65127211c1e68d09ead04f3b"
P1_PATH = BASE / "r141" / "ppo_from_C1" / "r139_v2_P1.pt"
P1_SHA = "255081da0c0770771ca124f0fb6248e9254fe6f5e154dd948085eedf9e7bba61"

DECK_POOL_8 = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]
OLD_3 = {"tuizi", "xingta", "airen_v2"}
NEW_5 = {"hyj", "mxd", "8yfc", "8ytjll", "gay"}

for dk in DECK_POOL_8:
    ev.REF_DECKS[dk] = ev.sha(ev.DECK_ROOT / f"{dk}.txt")


def build_8deck_128() -> list[dict]:
    items = []
    idx = 0
    for d_idx, dk in enumerate(DECK_POOL_8):
        sb = 1854100000 + d_idx * 10000
        for k in range(1, 17):
            idx += 1
            items.append({
                "slot_id": idx,
                "stratum": f"{dk}_mirror",
                "seat": 1 if k <= 8 else 2,
                "model_deck": dk,
                "opp_deck": dk,
                "game_seed": sb + k,
                "sample_seed": sb + 1000 + k,
            })
    assert len(items) == 128
    return items


def _subset_paired(rows_a: dict[int, dict], rows_b: dict[int, dict], decks: set[str]) -> dict:
    sub_a = {k: v for k, v in rows_a.items() if v.get("stratum", "").removesuffix("_mirror") in decks}
    sub_b = {k: v for k, v in rows_b.items() if v.get("stratum", "").removesuffix("_mirror") in decks}
    return ev.paired_mcnemar(sub_a, sub_b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-name", type=str, default="eval_ch07_8deck_256")
    ap.add_argument("--workers-root", type=str, default=str(BASE / "r154" / "workers"))
    ap.add_argument("--dll-path", type=str, default=str(BASE / "r153" / "release" / "WsTrainPlugin.dll"))
    args = ap.parse_args()

    ev.WORKERS_BASE = Path(args.workers_root)
    ev.DLL_SHA = ev.sha(Path(args.dll_path))
    assert ev.sha(E2_PATH) == E2_SHA
    assert ev.sha(P1_PATH) == P1_SHA

    out_root = BASE / "r154" / args.out_name
    out_root.mkdir(parents=True, exist_ok=False)

    sched = build_8deck_128()
    (out_root / "schedule_8deck_128.json").write_text(json.dumps(sched, indent=2) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    s_e2, r_e2 = ev.run_batch("E2_8deck_128", E2_PATH, E2_SHA, sched, out_root)
    s_p1, r_p1 = ev.run_batch("P1_8deck_128", P1_PATH, P1_SHA, sched, out_root)

    paired = {
        "all_8_decks": ev.paired_mcnemar(r_p1, r_e2),
        "old_3_decks": _subset_paired(r_p1, r_e2, OLD_3),
        "new_5_decks": _subset_paired(r_p1, r_e2, NEW_5),
        "by_deck": {dk: _subset_paired(r_p1, r_e2, {dk}) for dk in DECK_POOL_8},
    }
    final = {
        "plugin_dll_sha256": ev.DLL_SHA,
        "E2_sha256": E2_SHA,
        "P1_sha256": P1_SHA,
        "deck_sha256": {dk: ev.REF_DECKS[dk] for dk in DECK_POOL_8},
        "E2_8deck_128": s_e2,
        "P1_8deck_128": s_p1,
        "paired_E2_vs_P1": paired,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_root / "eval_r154_ch07_summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print("=== R154 CH-0.7 256-GAME 8-DECK PAIRED EVAL COMPLETE ===", flush=True)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
