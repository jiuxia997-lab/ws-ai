"""WS-AI R148 Stage 3: First Real-Machine CH-0.7 Paired Evaluation of ArenaNetV3 (P1 vs V3_clk, 192 Games).

96 matched pairs (192 games) across all 3 deck mirrors:
- tuizi_mirror: 32 pairs (16 P1-seat + 16 P2-seat)
- xingta_mirror: 32 pairs (16 P1-seat + 16 P2-seat)
- airen_v2_mirror: 32 pairs (16 P1-seat + 16 P2-seat)
Fresh seeds: game_seed 1848124001..1848124096, sample_seed 1848125001..1848125096.
Also measures real CH-0.7 Level 0..3 clock-skip rates for both P1 and V3_clk.
"""
from collections import defaultdict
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
V3_PATH = BASE / "r147" / "exp_a_v3_clock_adapter" / "r147_v3_clk.pt"
V3_SHA = "fb433be2476e94db25f5b26d13fc4143653f4d426062d6ee25999b1518f15a66"


def build_schedule_96() -> list[dict]:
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
                "game_seed": 1848124000 + idx,
                "sample_seed": 1848125000 + idx,
            })
    assert len(items) == 96
    return items


def _clock_skip_telemetry(batch_dir: Path, valid_slots: list[int]) -> dict:
    by_lv = defaultdict(lambda: [0, 0])
    for sid in valid_slots:
        gd = batch_dir / f"g{sid:03d}"
        tp = gd / "native_policy.jsonl"
        pp = gd / "predictions.jsonl"
        if not (tp.exists() and pp.exists()):
            continue
        decs = [json.loads(l) for l in tp.read_text(encoding="utf-8").splitlines() if l.strip()]
        decs = [d for d in decs if d.get("event") == "decision"]
        preds = [json.loads(l) for l in pp.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(decs) != len(preds):
            continue
        for d, p in zip(decs, preds):
            if d.get("t") == "clock":
                lv = int((d.get("me") or {}).get("lv", 0) or 0)
                by_lv[lv][1] += 1
                act = p.get("action") or {}
                if act.get("skip") or act.get("kind") == "skip":
                    by_lv[lv][0] += 1
    return {str(lv): f"{v[0]}/{v[1]} ({100.0*v[0]/max(1,v[1]):.1f}%)" for lv, v in sorted(by_lv.items())}


def main():
    out_root = BASE / "r148" / "eval_ch07_v3_192"
    out_root.mkdir(parents=True, exist_ok=False)
    assert ev.sha(P1_PATH) == P1_SHA
    assert ev.sha(V3_PATH) == V3_SHA

    sched = build_schedule_96()
    (out_root / "schedule_96.json").write_text(json.dumps(sched, indent=2) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    s_p1, r_p1 = ev.run_batch("P1_mirrors_96", P1_PATH, P1_SHA, sched, out_root)
    s_v3, r_v3 = ev.run_batch("V3_clk_mirrors_96", V3_PATH, V3_SHA, sched, out_root)

    p1_valid_slots = [k for k, r in r_p1.items() if r.get("ok")]
    v3_valid_slots = [k for k, r in r_v3.items() if r.get("ok")]

    paired_by_deck = {
        dk: ev.paired_mcnemar(
            {k: r for k, r in r_p1.items() if r["stratum"] == f"{dk}_mirror"},
            {k: r for k, r in r_v3.items() if r["stratum"] == f"{dk}_mirror"},
        )
        for dk in ("tuizi", "xingta", "airen_v2")
    }

    final = {
        "plugin_dll_sha256": ev.DLL_SHA,
        "deck_sha256": ev.REF_DECKS,
        "P1_ckpt": str(P1_PATH),
        "P1_sha256": P1_SHA,
        "V3_ckpt": str(V3_PATH),
        "V3_sha256": V3_SHA,
        "P1_mirrors_96": s_p1,
        "V3_clk_mirrors_96": s_v3,
        "paired_V3_vs_P1_overall": ev.paired_mcnemar(r_p1, r_v3),
        "paired_V3_vs_P1_by_deck": paired_by_deck,
        "clock_skip_by_lv": {
            "P1": _clock_skip_telemetry(out_root / "P1_mirrors_96", p1_valid_slots),
            "V3_clk": _clock_skip_telemetry(out_root / "V3_clk_mirrors_96", v3_valid_slots),
        },
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_root / "eval_r148_ch07_summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print("=== R148 CH-0.7 192-GAME PAIRED EVALUATION (P1 vs V3_clk) COMPLETE ===", flush=True)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
