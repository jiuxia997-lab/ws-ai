"""WS-AI R171: CH-0.7 Real-Machine 128-Game 8-Deck Evaluation of R168_v3_SP5 (for paired comparison vs H_yn_all3)."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "trainer" / "sim"))
import r139_eval_ch07_128 as ev  # noqa: E402
from r171_eval_ch07_yn_all3_128 import DECK_POOL_8, R155_DLL, R155_WORKERS, build_8deck_128  # noqa: E402

SP5_CKPT = Path(r"D:\temp\ws-d11-native-9bfda18\r168\elo_gated_ppo\r168_v3_SP5.pt")
OUT_ROOT = Path(r"D:\temp\ws-d11-native-9bfda18\r171\eval_ch07_sp5_128")


def main():
    t0 = time.time()
    dll_sha = ev.sha(R155_DLL)
    sp5_sha = ev.sha(SP5_CKPT)
    ev.WORKERS_BASE = R155_WORKERS
    ev.DLL_SHA = dll_sha
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    sched = build_8deck_128()
    (OUT_ROOT / "schedule_128.json").write_text(json.dumps(sched, indent=2), encoding="utf-8")

    print(f"[R171-CH07-SP5] DLL={dll_sha[:16]}... SP5={sp5_sha[:16]}... games=128", flush=True)
    res, _rows = ev.run_batch("SP5_8deck_128", SP5_CKPT, sp5_sha, sched, OUT_ROOT)
    summary = {
        "plugin_dll_sha256": dll_sha,
        "SP5_sha256": sp5_sha,
        "SP5_8deck_128": res,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = OUT_ROOT / "eval_r171_ch07_sp5_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
