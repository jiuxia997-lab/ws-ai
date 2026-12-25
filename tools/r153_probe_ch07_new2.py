"""WS-AI R153 Stage 2: CH-0.7 Real-Machine 32-Game Probe for 8ytjll + gay (16 mirror each).

Tests native sync protocol, ACT closure, search/payment audit, and zero-shot baseline
for the 7th & 8th decks (8ytjll, gay) using R152_v3_S2 (141 vocab) on isolated R138 8-worker setup.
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
S2_PATH = BASE / "r152" / "ppo_6deck_v3" / "r152_v3_S2.pt"
S2_SHA = "0b3c13acda7f9b120a5066dea6a2af767e2913feeadc8d857e5f4a00ab4d54f7"

for dk in ("hyj", "mxd", "8yfc", "8ytjll", "gay"):
    ev.REF_DECKS[dk] = ev.sha(ev.DECK_ROOT / f"{dk}.txt")


def build_new2_32() -> list[dict]:
    items = []
    idx = 0
    for dk, sb in (("8ytjll", 1853100000), ("gay", 1853200000)):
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
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-name", type=str, default="probe_ch07_new2_32_r153dll")
    ap.add_argument("--ckpt", type=str, default=str(S2_PATH))
    ap.add_argument("--workers-root", type=str, default=str(BASE / "r153" / "workers"))
    ap.add_argument("--dll-path", type=str, default=str(BASE / "r153" / "release" / "WsTrainPlugin.dll"))
    args = ap.parse_args()
    ev.WORKERS_BASE = Path(args.workers_root)
    ev.DLL_SHA = ev.sha(Path(args.dll_path))
    out_root = BASE / "r153" / args.out_name
    out_root.mkdir(parents=True, exist_ok=False)
    ckpt_p = Path(args.ckpt)
    ckpt_sha = ev.sha(ckpt_p)

    sched = build_new2_32()
    (out_root / "schedule_new2_32.json").write_text(json.dumps(sched, indent=2) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    s_res, r_res = ev.run_batch("S2_new2_mirror_32", ckpt_p, ckpt_sha, sched, out_root)
    invalid_details = [
        {"slot": k, "stratum": r.get("stratum"), "seat": r.get("seat"), "err": r.get("error") or r.get("errors")}
        for k, r in sorted(r_res.items()) if not r.get("ok")
    ]
    final = {
        "plugin_dll_sha256": ev.DLL_SHA,
        "ckpt_sha256": ckpt_sha,
        "deck_sha256": {"8ytjll": ev.REF_DECKS["8ytjll"], "gay": ev.REF_DECKS["gay"]},
        "summary": s_res,
        "invalid_details": invalid_details,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_root / "probe_r153_new2_summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print("=== R153 CH-0.7 32-GAME 8YTJLL+GAY PROBE COMPLETE ===", flush=True)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
