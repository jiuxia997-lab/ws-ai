"""R155 CH-0.7 64-game verification probe on mxd / 8yfc / 8ytjll / gay with R155 isolated DLL."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "trainer" / "sim"))
import r139_eval_ch07_128 as ev  # noqa: E402

DECKS = ["mxd", "8yfc", "8ytjll", "gay"]
DECK_INDICES = {"mxd": 4, "8yfc": 5, "8ytjll": 6, "gay": 7}
E2_CKPT = Path(r"D:\temp\ws-d11-native-9bfda18\r153\ppo_8deck_v3\r153_v3_E2.pt")
R155_DLL = Path(r"D:\temp\ws-d11-native-9bfda18\r155\release\WsTrainPlugin.dll")
R155_WORKERS = Path(r"D:\temp\ws-d11-native-9bfda18\r155\workers")
OUT_ROOT = Path(r"D:\temp\ws-d11-native-9bfda18\r155\probe_ch07_4deck_64_v2")

for dk in DECKS:
    ev.REF_DECKS[dk] = ev.sha(ev.DECK_ROOT / f"{dk}.txt")


def build_schedule() -> list[dict]:
    # Exact same game_seed, sample_seed & seat as R154 for mxd, 8yfc, 8ytjll, gay
    items = []
    idx = 0
    for dk in DECKS:
        sb = 1854100000 + DECK_INDICES[dk] * 10000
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
    assert len(items) == 64
    return items


def main():
    t0 = time.time()
    dll_sha = ev.sha(R155_DLL)
    ev.WORKERS_BASE = R155_WORKERS
    ev.DLL_SHA = dll_sha
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    sched = build_schedule()
    (OUT_ROOT / "schedule_64.json").write_text(json.dumps(sched, indent=2), encoding="utf-8")

    e2_sha = ev.sha(E2_CKPT)
    print(f"[R155] DLL={dll_sha[:16]}... E2={e2_sha[:16]}... games={len(sched)}", flush=True)
    res, _rows = ev.run_batch("E2_4deck_64", E2_CKPT, e2_sha, sched, OUT_ROOT)
    summary = {
        "plugin_dll_sha256": dll_sha,
        "E2_sha256": e2_sha,
        "E2_4deck_64": res,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = OUT_ROOT / "probe_r155_ch07_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
