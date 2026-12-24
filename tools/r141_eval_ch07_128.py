"""WS-AI R141 Stage 3B: Real-Machine CH-0.7 Evaluation for R141 Candidate vs R140_v2_A2.

Evaluates:
1. airen_v2 mirror (matched pairs: R140_v2_A2 vs R141 candidate, fresh seeds 1841124001..1841124000+N)
2. tuizi & xingta mirror anti-forgetting check (64 games: 32 tuizi + 32 xingta, fresh seeds 1841124101..1841124164)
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
R141 = BASE / "r141"
A2_PATH = BASE / "r140" / "ppo_from_A0" / "r139_v2_A2.pt"
A2_SHA = "ac775a99249df59288c0a1477d2d16aaed0093a9ab66842ecc28450fe9999328"


def build_airen_v2_schedule(n_games: int) -> list[dict]:
    half = n_games // 2
    return [{
        "slot_id": idx, "stratum": "airen_v2_mirror",
        "seat": 1 if idx <= half else 2,
        "model_deck": "airen_v2", "opp_deck": "airen_v2",
        "game_seed": 1841124000 + idx, "sample_seed": 1841125000 + idx,
    } for idx in range(1, n_games + 1)]


def build_seen_mirror_64() -> list[dict]:
    items = []
    idx = 0
    for dk in ("tuizi", "xingta"):
        for k in range(32):
            idx += 1
            items.append({
                "slot_id": idx, "stratum": f"{dk}_mirror",
                "seat": 1 if k < 16 else 2,
                "model_deck": dk, "opp_deck": dk,
                "game_seed": 1841124100 + idx, "sample_seed": 1841125100 + idx,
            })
    return items


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cand-tag", type=str, required=True)
    p.add_argument("--cand-ckpt", type=str, required=True)
    p.add_argument("--airen-pairs", type=int, default=32, help="32 (64 games) or 64 (128 games)")
    p.add_argument("--out-name", type=str, default="eval_ch07")
    args = p.parse_args()

    out_root = R141 / args.out_name
    out_root.mkdir(parents=True, exist_ok=False)
    assert ev.sha(A2_PATH) == A2_SHA
    cand_path = Path(args.cand_ckpt)
    cand_sha = ev.sha(cand_path)

    sched_av2 = build_airen_v2_schedule(args.airen_pairs)
    sched_seen = build_seen_mirror_64()
    (out_root / f"schedule_airen_v2_{args.airen_pairs}.json").write_text(json.dumps(sched_av2, indent=2) + "\n", encoding="utf-8")
    (out_root / "schedule_seen_mirror_64.json").write_text(json.dumps(sched_seen, indent=2) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    s_a2_av2, r_a2_av2 = ev.run_batch(f"A2_airen_v2_{args.airen_pairs}", A2_PATH, A2_SHA, sched_av2, out_root)
    s_cand_av2, r_cand_av2 = ev.run_batch(f"{args.cand_tag}_airen_v2_{args.airen_pairs}", cand_path, cand_sha, sched_av2, out_root)
    s_cand_seen, _ = ev.run_batch(f"{args.cand_tag}_seen_mirror_64", cand_path, cand_sha, sched_seen, out_root)

    comp = ev.paired_mcnemar(r_a2_av2, r_cand_av2)
    final = {
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "plugin_dll_sha256": ev.DLL_SHA,
        "deck_sha256": ev.REF_DECKS,
        "cand_tag": args.cand_tag,
        "cand_ckpt": str(cand_path),
        "cand_sha256": cand_sha,
        "A2_airen_v2": s_a2_av2,
        "cand_airen_v2": s_cand_av2,
        "paired_mcnemar_cand_vs_A2_airen_v2": comp,
        "cand_seen_mirror_64": s_cand_seen,
    }
    (out_root / "eval_r141_ch07_summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print("=== R141 CH-0.7 EVALUATION COMPLETE ===", flush=True)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
