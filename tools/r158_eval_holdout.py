"""WS-AI R158 Stage 2: Dual Holdout Evaluation (R153_v3_E2 vs R156_v3_CF1 vs R158_v3_F1 vs R158_v3_F2)
+ Zero-Teacher Opt-In (mulligan + slot_place + choose_multi) Benchmark on R158_v3_F2."""
from collections import Counter, defaultdict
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
OUT = BASE / "r158" / "eval_holdout"

E2_PATH = BASE / "r153" / "ppo_8deck_v3" / "r153_v3_E2.pt"
CF1_PATH = BASE / "r156" / "distill" / "r156_v3_CF1.pt"
F1_PATH = BASE / "r153" / "r158_ppo_from_cf1" / "r153_v3_F1.pt"
F2_PATH = BASE / "r153" / "r158_ppo_from_cf1" / "r153_v3_F2.pt"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import players  # noqa: E402
import training_gate as g  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]
OLD_3 = ["tuizi", "xingta", "airen_v2"]
BASE_SCOPE = {"level", "clock", "main_action", "climax_play", "attack_choice", "attack_mode", "yesno", "choose"}
EXPANDED_SCOPE = BASE_SCOPE | {"mulligan", "slot_place", "choose_multi"}

_DB = None
_DECKS = None
_MODELS = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def exact_mcnemar(b_over_a: int, a_over_b: int) -> float:
    n = b_over_a + a_over_b
    if n == 0:
        return 1.0
    k = min(b_over_a, a_over_b)
    log_half = math.log(0.5)
    lg_n = math.lgamma(n + 1)
    p = sum(math.exp(lg_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + n * log_half) for i in range(k + 1)) * 2.0
    return min(1.0, p)


def _init_worker(ckpt_map):
    global _DB, _DECKS, _MODELS
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL)
    _MODELS = {
        name: a.build_model_from_checkpoint(a.load_checkpoint(Path(path))).eval().requires_grad_(False)
        for name, path in ckpt_map.items()
    }


@torch.inference_mode()
def _eval_one(args):
    tag, model_key, expanded, seed, pair, seat, first = args
    model = _MODELS[model_key]
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = bool(expanded)
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r158-{tag}-{seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *row: None
    scope = EXPANDED_SCOPE if expanded else BASE_SCOPE
    learner = a.ArenaDriver(eng, model, torch.Generator().manual_seed(seed), record=False, model_decisions=scope)
    opp = players.HeuristicDriver(eng)
    aux = players.HeuristicDriver(eng)
    game = eng.play_game(first_player=first - 1)
    req = next(game)
    step = 0
    t1_chars = 0
    act_used = 0
    try:
        while req is not None and step < 2048:
            p = req["p"]
            t = req["t"]
            if p == seat:
                if not expanded and t == "choose" and g.choose_teacher_reason(eng, req):
                    ans = aux.answer(req)
                elif t in scope:
                    ans = learner.answer(req)
                    if t == "main_action" and isinstance(ans, dict) and ans.get("kind") == "use_act":
                        act_used += 1
                    if t == "main_action" and gs.turn_no == 1 and isinstance(ans, dict) and ans.get("kind") == "play_char":
                        t1_chars += 1
                else:
                    ans = aux.answer(req)
            else:
                ans = opp.answer(req)
            eng.rows.append({"seq": step})
            req = game.send(ans)
            step += 1
    except StopIteration as stop:
        w = stop.value if stop.value is not None else gs.winner
        win = 1 if w == seat - 1 else (0 if w is not None else None)
    except Exception:
        win = None
    model_dec = sum(v for (_, src), v in learner.decision_sources.items() if src == "model")
    fb_dec = sum(v for (_, src), v in learner.decision_sources.items() if src in ("fallback", "heuristic"))
    return (tag, seed, pair[seat - 1], win, act_used, t1_chars, model_dec, fb_dec)


def eval_suite(ckpt_map, runs, specs, label):
    tasks = []
    for tag, model_key, expanded in runs:
        for seed, pair, seat, first in specs:
            tasks.append((tag, model_key, expanded, seed, pair, seat, first))
    by_tag = defaultdict(list)
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(ckpt_map,)) as pool:
        for res in pool.map(_eval_one, tasks, chunksize=8):
            by_tag[res[0]].append(res)
    out = {}
    seed_maps = {}
    for tag, _, _ in runs:
        rows = by_tag[tag]
        valid = [r for r in rows if r[3] is not None]
        wins = sum(r[3] for r in valid)
        by_dk = {}
        for dk in sorted({r[2] for r in valid}):
            dr = [r for r in valid if r[2] == dk]
            by_dk[dk] = {"n": len(dr), "wins": sum(r[3] for r in dr), "wr": round(sum(r[3] for r in dr) / len(dr), 4)}
        m_tot = sum(r[6] for r in valid)
        f_tot = sum(r[7] for r in valid)
        out[tag] = {
            "n": len(valid),
            "wins": wins,
            "wr": round(wins / len(valid), 4) if valid else 0.0,
            "act_used": sum(r[4] for r in valid),
            "t1_overplay_games": sum(1 for r in valid if r[5] >= 2),
            "model_decision_share": round(m_tot / max(1, m_tot + f_tot), 4),
            "by_deck": by_dk,
        }
        seed_maps[tag] = {r[1]: r[3] for r in valid}
        print(
            f"  [{label}] {tag:18s}: {wins}/{len(valid)} ({out[tag]['wr']*100:.2f}%) "
            f"t1_ov={out[tag]['t1_overplay_games']:3d} act={out[tag]['act_used']:3d} "
            f"model_share={out[tag]['model_decision_share']*100:.1f}%",
            flush=True,
        )
    paired = {}
    for base_tag in ("E2", "CF1"):
        for cand_tag in ("F1", "F2", "F2_expanded"):
            if base_tag in seed_maps and cand_tag in seed_maps:
                common = sorted(set(seed_maps[base_tag]) & set(seed_maps[cand_tag]))
                bo = sum(1 for s in common if seed_maps[cand_tag][s] == 1 and seed_maps[base_tag][s] == 0)
                ao = sum(1 for s in common if seed_maps[base_tag][s] == 1 and seed_maps[cand_tag][s] == 0)
                diff = round(100.0 * (sum(seed_maps[cand_tag][s] for s in common) - sum(seed_maps[base_tag][s] for s in common)) / len(common), 2)
                paired[f"{cand_tag}_vs_{base_tag}"] = {
                    "common": len(common), "diff_pp": diff, "cand_over_base": bo, "base_over_cand": ao,
                    "mcnemar_p": round(exact_mcnemar(bo, ao), 6),
                }
    return {"models": out, "paired": paired}


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    ckpt_map = {"E2": str(E2_PATH), "CF1": str(CF1_PATH), "F1": str(F1_PATH), "F2": str(F2_PATH)}
    runs = [
        ("E2", "E2", False),
        ("CF1", "CF1", False),
        ("F1", "F1", False),
        ("F2", "F2", False),
        ("F2_expanded", "F2", True),
    ]
    specs_8x8 = []
    s_i = 0
    for d1 in DECK_POOL:
        for d2 in DECK_POOL:
            for seat in (1, 2):
                for first in (1, 2):
                    for rep in range(2):
                        s_i += 1
                        specs_8x8.append((195390000 + s_i, [d1, d2], seat, first))
    specs_3x3 = []
    s_i = 0
    for d1 in OLD_3:
        for d2 in OLD_3:
            for seat in (1, 2):
                for first in (1, 2):
                    for rep in range(16):
                        s_i += 1
                        specs_3x3.append((193950000 + s_i, [d1, d2], seat, first))

    res_8x8 = eval_suite(ckpt_map, runs, specs_8x8, "8x8_512")
    res_3x3 = eval_suite(ckpt_map, runs[:4], specs_3x3, "3x3_576")

    summary = {
        "checkpoints": {k: {"path": v, "sha256": sha(Path(v))} for k, v in ckpt_map.items()},
        "holdout_8x8_512": res_8x8,
        "holdout_3x3_576": res_3x3,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT / "r158_holdout_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R158-Eval] DONE in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
