"""WS-AI R149 Stage 4: CH-0.7 Real-Machine 32-Game hyj Mirror Probe (Zero-Shot P1 vs Guarded V6).

Tests native sync protocol, ACT closure, search/payment audit, and zero-shot baseline
for the new 4th deck hyj (CPK/WE53, 50 cards, 22 unique) on isolated R138 8-worker setup.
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

# Register hyj deck SHA in ev.REF_DECKS for isolated worker fingerprint validation
ev.REF_DECKS["hyj"] = ev.sha(ev.DECK_ROOT / "hyj.txt")


def build_hyj_32() -> list[dict]:
    items = []
    for idx in range(1, 33):
        items.append({
            "slot_id": idx,
            "stratum": "hyj_mirror",
            "seat": 1 if idx <= 16 else 2,
            "model_deck": "hyj",
            "opp_deck": "hyj",
            "game_seed": 1849124000 + idx,
            "sample_seed": 1849125000 + idx,
        })
    return items


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-name", type=str, default="probe_ch07_hyj_32")
    args = ap.parse_args()
    out_root = BASE / "r149" / args.out_name
    out_root.mkdir(parents=True, exist_ok=False)
    assert ev.sha(P1_PATH) == P1_SHA

    sched = build_hyj_32()
    (out_root / "schedule_hyj_32.json").write_text(json.dumps(sched, indent=2) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    s_p1, r_p1 = ev.run_batch("P1_hyj_mirror_32", P1_PATH, P1_SHA, sched, out_root)
    invalid_details = [
        {"slot": k, "seat": r.get("seat"), "err": r.get("error") or r.get("errors")}
        for k, r in sorted(r_p1.items()) if not r.get("ok")
    ]
    final = {
        "plugin_dll_sha256": ev.DLL_SHA,
        "hyj_deck_sha256": ev.REF_DECKS["hyj"],
        "P1_sha256": P1_SHA,
        "P1_hyj_mirror_32": s_p1,
        "invalid_details": invalid_details,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_root / "probe_r149_hyj_summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print("=== R149 CH-0.7 32-GAME HYJ PROBE COMPLETE ===", flush=True)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
