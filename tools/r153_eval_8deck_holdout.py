"""WS-AI R153 Stage 3: Dual 8-Deck Python Matrix Holdout Evaluator (8x8 512-Pair + Old 3x3 Dev 576-Pair).

Evaluates any list of --model TAG=PATH checkpoints on:
1. Brand-new 8x8 512-pair matrix holdout (199400001..199400512: 64 ordered 8x8 matchups x 8 games)
2. Exact old 3x3 Dev 576-pair holdout (193950001..193950576) for anti-forgetting check.
"""
import argparse
from collections import Counter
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
BASE = Path(r"D:\temp\ws-d11-native-9bfda18")

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import players  # noqa: E402
import training_gate as g  # noqa: E402
import r139_3deck_ppo as r139  # noqa: E402
from r153_8deck_bc_kl_anchor import DECK_POOL_8  # noqa: E402

SCOPE = {"level", "clock", "main_action", "climax_play", "attack_choice", "attack_mode", "yesno", "choose"}
_DB = None
_DECKS = None
_MODELS = None


def build_512_specs_8x8(seed_base: int = 199400000) -> list[tuple]:
    """512 balanced 8x8 games = 64 ordered pairs x 8 games (2 seats x 2 first x 2 reps)."""
    pairs = [[d1, d2] for d1 in DECK_POOL_8 for d2 in DECK_POOL_8]
    specs = []
    idx = 0
    for pair in pairs:
        for seat in (1, 2):
            for first in (1, 2):
                for _ in range(2):
                    idx += 1
                    specs.append((seed_base + idx, pair, seat, first))
    assert len(specs) == 512
    return specs


def _init_eval(model_paths: dict[str, str]):
    global _DB, _DECKS, _MODELS
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL_8)
    _MODELS = {
        tag: a.build_model_from_checkpoint(a.load_checkpoint(Path(p))).eval().requires_grad_(False)
        for tag, p in model_paths.items()
    }


@torch.inference_mode()
def _eval_one(spec):
    tag, seed, pair, seat, first = spec
    model = _MODELS[tag]
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = False
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r153-ho8-{tag}-{seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *row: None
    learner = a.ArenaDriver(
        eng, model, torch.Generator().manual_seed(seed),
        record=False, model_decisions=SCOPE, category_mix_eps=0.0,
    )
    opp = players.HeuristicDriver(eng)
    aux = players.HeuristicDriver(eng)
    game = eng.play_game(first_player=first - 1)
    req = next(game)
    step = 0
    winner = None
    try:
        while req is not None and step < 2048:
            p, t = req["p"], req["t"]
            if p != seat:
                ans = opp.answer(req)
            elif t == "choose" and g.choose_teacher_reason(eng, req):
                ans = aux.answer(req)
            elif t in SCOPE:
                ans = learner.answer(req)
            else:
                ans = aux.answer(req)
            eng.rows.append({"seq": step})
            req = game.send(ans)
            step += 1
        winner = gs.winner
    except StopIteration as stop:
        winner = stop.value if stop.value is not None else gs.winner
    except Exception:
        winner = None
    return {
        "tag": tag, "seed": seed, "model_deck": pair[seat - 1], "opp_deck": pair[2 - seat],
        "seat": seat, "first": first, "valid": winner is not None,
        "won": (winner == seat - 1) if winner is not None else False,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="TAG=PATH (repeatable)")
    ap.add_argument("--out-dir", type=str, default=str(BASE / "r153" / "holdout_8deck"))
    ap.add_argument("--skip-old-3x3", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    model_specs = []
    model_paths = {}
    for item in args.model:
        tag, p_str = item.split("=", 1)
        p = Path(p_str)
        model_specs.append((tag, p, r139.sha(p)))
        model_paths[tag] = str(p)

    t0 = time.perf_counter()
    base_specs = build_512_specs_8x8(199400000)
    tasks = [(tag, s, pair, seat, first) for tag, _, _ in model_specs for (s, pair, seat, first) in base_specs]
    recs = {tag: {} for tag, _, _ in model_specs}
    with ProcessPoolExecutor(max_workers=8, initializer=_init_eval, initargs=(model_paths,)) as pool:
        for r in pool.map(_eval_one, tasks, chunksize=4):
            recs[r["tag"]][r["seed"]] = r

    ho8 = {"models": {}, "paired_vs_first": {}}
    first_tag = model_specs[0][0]
    for tag, _, sh in model_specs:
        valid = [r for r in recs[tag].values() if r["valid"]]
        w = sum(r["won"] for r in valid)
        per_dk = {}
        for dk in DECK_POOL_8:
            dv = [r for r in valid if r["model_deck"] == dk]
            dw = sum(r["won"] for r in dv)
            per_dk[dk] = {"wins": dw, "n": len(dv), "wr": round(dw / max(1, len(dv)), 4)}
        ho8["models"][tag] = {
            "sha256": sh, "wins": w, "n": len(valid),
            "wr": round(w / max(1, len(valid)), 4), "per_deck": per_dk,
        }
        if tag != first_tag:
            common = sorted(s for s in recs[first_tag] if recs[first_tag][s]["valid"] and recs[tag][s]["valid"])
            b = sum(1 for s in common if recs[tag][s]["won"] and not recs[first_tag][s]["won"])
            c = sum(1 for s in common if recs[first_tag][s]["won"] and not recs[tag][s]["won"])
            ho8["paired_vs_first"][f"{tag}_vs_{first_tag}"] = {
                "n": len(common), "delta_pp": round(100.0 * (b - c) / max(1, len(common)), 2),
                "b": b, "c": c, "mcnemar_p": r139.exact_mcnemar_p(b, c),
            }

    ho3 = None
    if not args.skip_old_3x3:
        ho3 = r139.run_holdout_3x3_576(model_specs, out_dir, 193950000, file_prefix="holdout576_dev_3x3")

    final = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "holdout512_8x8": ho8,
        "holdout576_dev_3x3": ho3,
    }
    (out_dir / "r153_holdout_summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
