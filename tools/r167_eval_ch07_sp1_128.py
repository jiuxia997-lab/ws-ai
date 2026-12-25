"""WS-AI R167: CH-0.7 Real-Machine 128-Game 8-Deck Evaluation of R166_v3_SP1 (FEATURE_SCHEMA_V3, Elo 1728.9).

Uses exact R154/R155/R159/R161 seed & seat schedule across all 8 decks (16 games/deck = 128 games vs Guarded V6)
with verified R155 DLL (26e20a5f...) for direct paired comparison against R160_v3_ZT2 (65.49%) and R158_v3_F2 (63.72%).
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
SP1_CKPT = Path(r"D:\temp\ws-d11-native-9bfda18\r166\selfplay_ppo\r166_v3_SP1.pt")
R155_DLL = Path(r"D:\temp\ws-d11-native-9bfda18\r155\release\WsTrainPlugin.dll")
R155_WORKERS = Path(r"D:\temp\ws-d11-native-9bfda18\r155\workers")
OUT_ROOT = Path(r"D:\temp\ws-d11-native-9bfda18\r167\eval_ch07_sp1_128_v3")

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
    sp1_sha = ev.sha(SP1_CKPT)
    ev.WORKERS_BASE = R155_WORKERS
    ev.DLL_SHA = dll_sha
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    sched = build_8deck_128()
    (OUT_ROOT / "schedule_128.json").write_text(json.dumps(sched, indent=2), encoding="utf-8")

    print(f"[R167-CH07] DLL={dll_sha[:16]}... SP1={sp1_sha[:16]}... games=128", flush=True)
    res, _rows = ev.run_batch("SP1_8deck_128", SP1_CKPT, sp1_sha, sched, OUT_ROOT)
    summary = {
        "plugin_dll_sha256": dll_sha,
        "SP1_sha256": sp1_sha,
        "SP1_8deck_128": res,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = OUT_ROOT / "eval_r167_ch07_sp1_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
