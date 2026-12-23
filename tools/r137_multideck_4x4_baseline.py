"""WS-AI R137: Zero-Training 4x4 Multi-Deck Generalization Baseline (tuizi, xingta, bd2, airen).

Evaluates frozen A2_guarded (v1), R132_v2_P3 (v2), and R136_v2_B3 (v2) across all 16 ordered
deck matchups (4 decks x 4 opponents x 32 balanced games = 512 games per model = 1,536 games)
against HeuristicDriver with 100% verify_layered_v2(..., replay=True) and fixed ACT telemetry.
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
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
BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
R137 = BASE / "r137"
sys.path.insert(0, str(REPO / "trainer" / "sim"))

import arena as a  # noqa: E402
import cards  # noqa: E402
import training_gate as g  # noqa: E402

DECK_LIST = ["tuizi", "xingta", "bd2", "airen"]
MODELS = [
    ("A2_guarded", BASE / "r113" / "guarded.pt", "cc75b2c3bb790f13db5039518be48cb75371855205a084720a77dfe71cbef525"),
    ("R132_v2_P3", BASE / "r132" / "r132_v2_P3.pt", "9bfeed13c684b2b7caba3718741b57eb0f55b05addec7f5aab85d6835b4360bb"),
    ("R136_v2_B3", BASE / "r136" / "arm_B" / "r136_v2_B3.pt", "d21f3090368920874b0e1e8cfc383b4fae5fc132cc767811c726649a75419454"),
]

_DB = None
_DECKS = None
_MODELS = None
_SHAS = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n <= 0:
        return 1.0
    m = min(b, c)
    return round(min(1.0, float(2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(0, m + 1)))), 6)


def _init_worker(model_items):
    global _DB, _DECKS, _MODELS, _SHAS
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_LIST)
    _MODELS, _SHAS = {}, {}
    for tag, p_str, exp_sha in model_items:
        p = Path(p_str)
        assert sha(p) == exp_sha
        _SHAS[tag] = exp_sha
        _MODELS[tag] = a.build_model_from_checkpoint(a.load_checkpoint(p)).eval().requires_grad_(False)


@torch.no_grad()
def _eval_one(task):
    tag, slot_id, model_deck, opp_deck, seed, seat, first, pair = task
    m = _MODELS[tag]
    msha = _SHAS[tag]
    job = g.layered_v2_job(
        f"R137-4X4-{tag}-{slot_id:04d}", _DECKS, pair,
        seed=seed, seat=seat, first=first,
        opponent_mode="heuristic", model=m, db=_DB,
        checkpoint_sha=msha, category_mix_eps=0.0,
        model_yesno=True, model_choose=True,
    )
    try:
        rec = g.collect_layered_v2(job, _DB, _DECKS, m)
        aud = g.verify_layered_v2(rec, job, m, _DB, _DECKS, replay=True)
        act_used = sum(
            1 for r in rec["rows"]
            if r.get("source") == "model" and r.get("seat") == seat
            and isinstance(r.get("selected"), (list, tuple)) and r["selected"]
            and r["selected"][0] == "use_act"
        )
        return {
            "tag": tag, "slot_id": slot_id, "model_deck": model_deck, "opp_deck": opp_deck,
            "is_mirror": model_deck == opp_deck, "seed": seed, "seat": seat, "first": first,
            "ok": True, "won": rec["reward"] == 1, "act_used": act_used,
            "max_logp_err": float(aud["max_logp_err"]), "error": None,
        }
    except Exception as exc:
        return {
            "tag": tag, "slot_id": slot_id, "model_deck": model_deck, "opp_deck": opp_deck,
            "is_mirror": model_deck == opp_deck, "seed": seed, "seat": seat, "first": first,
            "ok": False, "won": False, "act_used": 0, "max_logp_err": None, "error": f"{type(exc).__name__}: {exc}",
        }


def main():
    out_dir = R137 / "python_4x4_baseline"
    out_dir.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()

    tasks = []
    slot_id = 0
    for m_dk in DECK_LIST:
        for o_dk in DECK_LIST:
            for seat in (1, 2):
                pair = [m_dk, o_dk] if seat == 1 else [o_dk, m_dk]
                for first in (1, 2):
                    for _ in range(8):  # 8 x 4 = 32 games per ordered cell -> 16 x 32 = 512 games per model
                        slot_id += 1
                        seed = 193750000 + slot_id
                        for tag, _, _ in MODELS:
                            tasks.append((tag, slot_id, m_dk, o_dk, seed, seat, first, pair))
    assert slot_id == 512

    model_items = [(tag, str(p), s) for tag, p, s in MODELS]
    rows_by_tag: dict[str, dict[int, dict]] = {tag: {} for tag, _, _ in MODELS}
    jsonl_p = out_dir / "matrix_4x4.jsonl"
    with ProcessPoolExecutor(12, initializer=_init_worker, initargs=(model_items,)) as pool, jsonl_p.open("x", encoding="utf-8") as fh:
        for r in pool.map(_eval_one, tasks):
            rows_by_tag[r["tag"]][r["slot_id"]] = r
            fh.write(json.dumps(r) + "\n")

    def _agg(rs):
        ok_rs = [r for r in rs if r["ok"]]
        n = len(ok_rs)
        w = sum(1 for r in ok_rs if r["won"])
        return {
            "valid": n, "planned": len(rs), "wins": w,
            "wr": round(w / n, 4) if n else 0.0,
            "ci95": wilson_ci(w, n),
            "act_used": sum(r["act_used"] for r in ok_rs),
        }

    summary = {"elapsed_sec": round(time.perf_counter() - t0, 2), "models": {}, "paired_mcnemar": {}}
    for tag, _, msha in MODELS:
        rs = [rows_by_tag[tag][i] for i in range(1, 513)]
        matrix = {}
        for m_dk in DECK_LIST:
            matrix[m_dk] = {}
            for o_dk in DECK_LIST:
                sub = [r for r in rs if r["model_deck"] == m_dk and r["opp_deck"] == o_dk]
                ag = _agg(sub)
                matrix[m_dk][o_dk] = f"{ag['wins']}/{ag['valid']} ({ag['wr']:.4f})"
        summary["models"][tag] = {
            "sha256": msha,
            "overall": _agg(rs),
            "seen_decks_tuizi_xingta": _agg([r for r in rs if r["model_deck"] in ("tuizi", "xingta")]),
            "unseen_decks_bd2_airen": _agg([r for r in rs if r["model_deck"] in ("bd2", "airen")]),
            "bd2_all": _agg([r for r in rs if r["model_deck"] == "bd2"]),
            "airen_all": _agg([r for r in rs if r["model_deck"] == "airen"]),
            "bd2_mirror": _agg([r for r in rs if r["model_deck"] == "bd2" and r["opp_deck"] == "bd2"]),
            "airen_mirror": _agg([r for r in rs if r["model_deck"] == "airen" and r["opp_deck"] == "airen"]),
            "mirrors_all": _agg([r for r in rs if r["is_mirror"]]),
            "crosses_all": _agg([r for r in rs if not r["is_mirror"]]),
            "matrix_4x4": matrix,
            "errors": [r for r in rs if not r["ok"]][:10],
        }

    for a_tag, b_tag in (("A2_guarded", "R136_v2_B3"), ("A2_guarded", "R132_v2_P3"), ("R132_v2_P3", "R136_v2_B3")):
        comp = {}
        for scope_name, pred in (
            ("overall", lambda r: True),
            ("unseen_bd2_airen", lambda r: r["model_deck"] in ("bd2", "airen")),
            ("bd2_only", lambda r: r["model_deck"] == "bd2"),
            ("airen_only", lambda r: r["model_deck"] == "airen"),
        ):
            n = b_over_a = a_over_b = 0
            for i in range(1, 513):
                ra, rb = rows_by_tag[a_tag][i], rows_by_tag[b_tag][i]
                if ra["ok"] and rb["ok"] and pred(ra):
                    n += 1
                    if rb["won"] and not ra["won"]:
                        b_over_a += 1
                    elif ra["won"] and not rb["won"]:
                        a_over_b += 1
            comp[scope_name] = {
                "pairs": n, "b_over_a": b_over_a, "a_over_b": a_over_b,
                "diff_pp": round(100.0 * (b_over_a - a_over_b) / n, 2) if n else 0.0,
                "mcnemar_p": exact_mcnemar_p(b_over_a, a_over_b),
            }
        summary["paired_mcnemar"][f"{b_tag}_vs_{a_tag}"] = comp

    (out_dir / "matrix_4x4_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== R137 4x4 MULTI-DECK GENERALIZATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
