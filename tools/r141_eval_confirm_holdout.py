"""WS-AI R141 Stage 3A (Confirmation): Fresh 576-Pair 3x3 Python Holdout (194400001..194400576).

Evaluates B3, A2, C1, P1 on brand-new seeds 194400001..194400576.
Records any Layered-v2 L1 rejection explicitly (replay_ok=False, error=...) without crashing or
silently dropping games; paired McNemar is computed strictly over mutually valid pairs.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
import torch

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONUTF8"] = "1"
os.environ["WS_GAME_ROOT"] = r"D:\CyberWS CH-0.7"
torch.set_num_threads(1)

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))

import arena as a  # noqa: E402
import cards  # noqa: E402
import training_gate as g  # noqa: E402
import r139_3deck_ppo as r139  # noqa: E402

BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
R141 = BASE / "r141"
A2_PATH = BASE / "r140" / "ppo_from_A0" / "r139_v2_A2.pt"
C1_PATH = R141 / "stage2_anchor" / "r141_v2_C1.pt"
P1_PATH = R141 / "ppo_from_C1" / "r139_v2_P1.pt"

_DB = None
_DECKS = None
_MODELS = None
_SHAS = None


def _init_worker(model_items):
    global _DB, _DECKS, _MODELS, _SHAS
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, r139.DECK_POOL)
    _MODELS, _SHAS = {}, {}
    for tag, p_str, exp_sha in model_items:
        p = Path(p_str)
        assert r139.sha(p) == exp_sha
        _SHAS[tag] = exp_sha
        _MODELS[tag] = a.build_model_from_checkpoint(a.load_checkpoint(p)).eval().requires_grad_(False)


@torch.no_grad()
def _eval_one(task):
    tag, idx, stratum, seed, seat, first, pair = task
    m = _MODELS[tag]
    msha = _SHAS[tag]
    job = g.layered_v2_job(
        f"R141-CFM-{tag}-{idx:04d}", _DECKS, pair,
        seed=seed, seat=seat, first=first,
        opponent_mode="heuristic", model=m, db=_DB,
        checkpoint_sha=msha, category_mix_eps=0.0,
        model_yesno=True, model_choose=True,
    )
    rec = g.collect_layered_v2(job, _DB, _DECKS, m)
    err = None
    try:
        audit = g.verify_layered_v2(rec, job, m, _DB, _DECKS, replay=True)
        ok = bool(audit and audit.get("actor_count", 0) > 0)
    except Exception as exc:
        ok = False
        err = str(exc)
    act_used = sum(
        1 for r in rec["rows"]
        if r.get("source") == "model" and r.get("seat") == seat
        and isinstance(r.get("selected"), (list, tuple)) and r["selected"]
        and r["selected"][0] == "use_act"
    )
    return {
        "tag": tag, "idx": idx, "stratum": stratum, "seed": seed, "seat": seat, "first": first,
        "model_deck": pair[seat - 1], "opp_deck": pair[2 - seat],
        "won": rec["reward"] == 1, "replay_ok": ok, "error": err,
        "act_used": act_used,
    }


def main():
    t0 = time.perf_counter()
    out_dir = R141 / "dual_holdout"
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_base = 194400000

    specs = [
        ("B3", r139.B3_PATH, r139.sha(r139.B3_PATH)),
        ("A2", A2_PATH, r139.sha(A2_PATH)),
        ("C1", C1_PATH, r139.sha(C1_PATH)),
        ("P1", P1_PATH, r139.sha(P1_PATH)),
    ]
    strata_defs = [(f"{m_dk}_vs_{o_dk}" if m_dk != o_dk else f"{m_dk}_mirror", m_dk, o_dk)
                   for m_dk in r139.DECK_POOL for o_dk in r139.DECK_POOL]
    tasks = []
    idx = 0
    for stratum, m_dk, o_dk in strata_defs:
        for seat in (1, 2):
            pair = [m_dk, o_dk] if seat == 1 else [o_dk, m_dk]
            for first in (1, 2):
                for _ in range(16):
                    idx += 1
                    seed = seed_base + idx
                    for tag, _, _ in specs:
                        tasks.append((tag, idx, stratum, seed, seat, first, pair))
    assert idx == 576

    model_items = [(tag, str(p), s) for tag, p, s in specs]
    rows_by_tag = {tag: {} for tag, _, _ in specs}
    jsonl_p = out_dir / "holdout576_confirm_v2.jsonl"
    with ProcessPoolExecutor(12, initializer=_init_worker, initargs=(model_items,)) as pool, jsonl_p.open("x", encoding="utf-8") as fh:
        for r in pool.map(_eval_one, tasks):
            rows_by_tag[r["tag"]][r["idx"]] = r
            fh.write(json.dumps(r) + "\n")

    def _agg_sub(rs):
        vr = [r for r in rs if r["replay_ok"]]
        w = sum(1 for r in vr if r["won"])
        return {
            "wins": w, "valid": len(vr), "total": len(rs),
            "rejected": len(rs) - len(vr),
            "wr": round(w / len(vr), 4) if vr else 0.0,
            "ci95": r139.wilson_ci(w, len(vr)),
        }

    summary = {"elapsed_sec": round(time.perf_counter() - t0, 2), "seed_range": [seed_base + 1, seed_base + 576], "models": {}}
    for tag, _, msha in specs:
        rs = [rows_by_tag[tag][i] for i in range(1, 577)]
        rej = [{"idx": r["idx"], "seed": r["seed"], "stratum": r["stratum"], "error": r["error"]} for r in rs if not r["replay_ok"]]
        vr = [r for r in rs if r["replay_ok"]]
        summary["models"][tag] = {
            "sha256": msha,
            "overall": _agg_sub(rs),
            "tuizi_all": _agg_sub([r for r in rs if r["model_deck"] == "tuizi"]),
            "xingta_all": _agg_sub([r for r in rs if r["model_deck"] == "xingta"]),
            "airen_v2_all": _agg_sub([r for r in rs if r["model_deck"] == "airen_v2"]),
            "airen_v2_mirror": _agg_sub([r for r in rs if r["stratum"] == "airen_v2_mirror"]),
            "act_used_total": sum(r["act_used"] for r in vr),
            "act_games": sum(1 for r in vr if r["act_used"] > 0),
            "rejections": rej,
        }
    for base_tag in ("B3", "A2"):
        key = f"paired_vs_{base_tag}"
        summary[key] = {}
        for tag, _, _ in specs:
            if tag == base_tag:
                continue
            def _pair(flt=None, _base=base_tag, _tag=tag):
                ids = [
                    i for i in range(1, 577)
                    if rows_by_tag[_base][i]["replay_ok"] and rows_by_tag[_tag][i]["replay_ok"]
                    and (flt is None or flt(rows_by_tag[_base][i]))
                ]
                b_over_a = sum(1 for i in ids if rows_by_tag[_tag][i]["won"] and not rows_by_tag[_base][i]["won"])
                a_over_b = sum(1 for i in ids if rows_by_tag[_base][i]["won"] and not rows_by_tag[_tag][i]["won"])
                return {
                    "pairs": len(ids),
                    "diff_pp": round(100.0 * (b_over_a - a_over_b) / len(ids), 2) if ids else 0.0,
                    "b_over_a": b_over_a, "a_over_b": a_over_b,
                    "mcnemar_p": r139.exact_mcnemar_p(b_over_a, a_over_b),
                }
            summary[key][tag] = {
                "overall": _pair(),
                "tuizi": _pair(lambda r: r["model_deck"] == "tuizi"),
                "xingta": _pair(lambda r: r["model_deck"] == "xingta"),
                "airen_v2": _pair(lambda r: r["model_deck"] == "airen_v2"),
                "airen_v2_mirror": _pair(lambda r: r["stratum"] == "airen_v2_mirror"),
            }
    (out_dir / "holdout576_confirm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== R141 FRESH 576-PAIR CONFIRMATION HOLDOUT SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
