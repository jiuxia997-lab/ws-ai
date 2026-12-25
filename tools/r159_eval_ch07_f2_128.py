"""WS-AI R159: CH-0.7 Real-Machine 128-Game 8-Deck Evaluation of R158_v3_F2 (using verified R155 DLL 26e20a5f...).

Uses exact R154/R155 seed & seat schedule across all 8 decks (16 games/deck = 128 games vs Guarded V6)
for direct paired comparison against R153_v3_E2.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "trainer" / "sim"))
import r139_eval_ch07_128 as ev  # noqa: E402

DECK_POOL_8 = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]
F2_CKPT = Path(r"D:\temp\ws-d11-native-9bfda18\r153\r158_ppo_from_cf1\r153_v3_F2.pt")
R155_DLL = Path(r"D:\temp\ws-d11-native-9bfda18\r155\release\WsTrainPlugin.dll")
R155_WORKERS = Path(r"D:\temp\ws-d11-native-9bfda18\r155\workers")
OUT_ROOT = Path(r"D:\temp\ws-d11-native-9bfda18\r159\eval_ch07_f2_128")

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


def main():
    t0 = time.time()
    dll_sha = ev.sha(R155_DLL)
    f2_sha = ev.sha(F2_CKPT)
    ev.WORKERS_BASE = R155_WORKERS
    ev.DLL_SHA = dll_sha
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    sched = build_8deck_128()
    (OUT_ROOT / "schedule_128.json").write_text(json.dumps(sched, indent=2), encoding="utf-8")

    print(f"[R159-CH07] DLL={dll_sha[:16]}... F2={f2_sha[:16]}... games=128", flush=True)
    res, _rows = ev.run_batch("F2_8deck_128", F2_CKPT, f2_sha, sched, OUT_ROOT)
    summary = {
        "plugin_dll_sha256": dll_sha,
        "F2_sha256": f2_sha,
        "F2_8deck_128": res,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = OUT_ROOT / "eval_r159_ch07_f2_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
