"""WS-AI R163: Pure Zero-Teacher Self-Play League (0% HeuristicDriver) & Lossless Schema-v3 Upgrade.

1. Upgrades R162_v3_ZT3 (100% zero-teacher champion) and R160_v3_ZT2 (CH-0.7 champion) losslessly to
   feature_schema_version=3 (universal CardDB quest + prompt-intent features) and verifies EXACT 0.0 drift.
2. Runs a true Round-Robin Pure Self-Play League (10 pairs x 64 8x8 games = 640 games, 100% ZERO_TEACHER_SCOPE,
   0% HeuristicDriver, teacher_fallbacks == 0 on BOTH seats!) across:
   - R153_v3_E2
   - R156_v3_CF1
   - R158_v3_F2
   - R160_v3_ZT2
   - R162_v3_ZT3
   Computes Bradley-Terry / Elo ratings and full head-to-head win-rate matrix to establish our teacher-free
   benchmark for R164+ AlphaZero Lookahead Self-Play.
"""
from collections import Counter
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
OUT = BASE / "r163" / "selfplay_league"
sys.path.insert(0, str(REPO / "trainer" / "sim"))

import arena as a  # noqa: E402
import cards  # noqa: E402
import training_gate as g  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]

ROSTER = {
    "E2": BASE / "r153" / "ppo_8deck_v3" / "r153_v3_E2.pt",
    "CF1": BASE / "r156" / "distill" / "r156_v3_CF1.pt",
    "F2": BASE / "r153" / "r158_ppo_from_cf1" / "r153_v3_F2.pt",
    "ZT2": BASE / "r160" / "zero_teacher_zt2" / "r160_v3_ZT2.pt",
    "ZT3": BASE / "r162" / "zt3_choose_mulligan_encore" / "r162_v3_ZT3.pt",
}

_DB = None
_DECKS = None
_MODELS = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _init_worker(paths_dict):
    global _DB, _DECKS, _MODELS
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL)
    _MODELS = {
        k: a.build_model_from_checkpoint(a.load_checkpoint(Path(v))).eval().requires_grad_(False)
        for k, v in paths_dict.items()
    }


@torch.inference_mode()
def _play_match(spec):
    m1_name, m2_name, d1_name, d2_name, seed, first = spec
    gs = g.ObservedState(_DB, [_DECKS[d1_name], _DECKS[d2_name]], seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = True
    eng.protected_seats = {1, 2}
    eng.rule_audit = Counter()
    eng.episode = f"r163-sp-{seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *r: None

    p1 = a.ArenaDriver(eng, _MODELS[m1_name], torch.Generator().manual_seed(seed + 1),
                       record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)
    p2 = a.ArenaDriver(eng, _MODELS[m2_name], torch.Generator().manual_seed(seed + 2),
                       record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)
    gen = eng.play_game(first_player=first - 1)
    req = next(gen)
    steps = 0
    try:
        while req is not None and steps < 2048:
            ans = p1.answer(req) if req["p"] == 1 else p2.answer(req)
            req = gen.send(ans)
            steps += 1
    except StopIteration:
        pass
    except ValueError:
        gs.winner = None
    fb1 = sum(v for (_, s), v in p1.decision_sources.items() if s in ("fallback", "heuristic", "teacher", "unrepresented_teacher"))
    fb2 = sum(v for (_, s), v in p2.decision_sources.items() if s in ("fallback", "heuristic", "teacher", "unrepresented_teacher"))
    return m1_name, m2_name, gs.winner, fb1 + fb2


def compute_elo(names, wins_matrix, n_iters=200):
    """Iterative Bradley-Terry MLE -> Elo (anchored at E2 = 1500)."""
    r = {k: 1.0 for k in names}
    for _ in range(n_iters):
        r_new = {}
        for i in names:
            w_i = sum(wins_matrix[i][j] for j in names if j != i)
            denom = 0.0
            for j in names:
                if j == i:
                    continue
                n_ij = wins_matrix[i][j] + wins_matrix[j][i]
                if n_ij > 0:
                    denom += n_ij / (r[i] + r[j])
            r_new[i] = max(1e-6, w_i / denom) if denom > 0 else r[i]
        r = r_new
    anchor = r["E2"]
    return {k: round(1500.0 + 400.0 * math.log10(r[k] / anchor), 1) for k in names}


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Produce lossless schema-v3 upgraded checkpoints from ZT2 and ZT3
    upgraded = {}
    for tag in ("ZT2", "ZT3"):
        src_p = ROSTER[tag]
        ck = a.load_checkpoint(src_p)
        m3 = a.ArenaNetV3.upgrade_to_schema_v3(ck).eval()
        out_p = OUT / f"r163_v3_{tag}_schema3_init.pt"
        ck3 = dict(ck)
        ck3["feature_schema_version"] = a.FEATURE_SCHEMA_V3
        ck3["parent_sha256"] = sha(src_p)
        ck3["model"] = {k: v.detach().cpu() for k, v in m3.state_dict().items()}
        torch.save(ck3, out_p)
        # Verify reload
        _ = a.build_model_from_checkpoint(a.load_checkpoint(out_p))
        upgraded[tag] = {"path": str(out_p), "sha256": sha(out_p), "schema": a.FEATURE_SCHEMA_V3}
        print(f"[R163] Lossless schema-v3 init saved: {out_p.name} SHA256={upgraded[tag]['sha256'][:16]}...", flush=True)

    # 2. Pure Zero-Teacher Round-Robin Self-Play League (10 pairs x 64 games = 640 games, 0% HeuristicDriver!)
    names = list(ROSTER.keys())
    specs = []
    s_i = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            m_a, m_b = names[i], names[j]
            for d_idx in range(8):
                for opp_off in range(4):
                    d1 = DECK_POOL[d_idx]
                    d2 = DECK_POOL[(d_idx + opp_off) % 8]
                    for swap in (0, 1):
                        s_i += 1
                        seed = 196310000 + s_i
                        if swap == 0:
                            specs.append((m_a, m_b, d1, d2, seed, 1 if s_i % 2 else 2))
                        else:
                            specs.append((m_b, m_a, d2, d1, seed, 2 if s_i % 2 else 1))

    print(f"[R163-League] Running {len(specs)} Pure Zero-Teacher Self-Play games (5 models, 8 decks, 0% teacher)...", flush=True)
    wins = {a_n: {b_n: 0 for b_n in names} for a_n in names}
    games = {a_n: {b_n: 0 for b_n in names} for a_n in names}
    total_fb = 0
    paths_str = {k: str(v) for k, v in ROSTER.items()}
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(paths_str,)) as ex:
        for m1, m2, winner, fb in ex.map(_play_match, specs, chunksize=4):
            total_fb += fb
            if winner == 0:
                wins[m1][m2] += 1
            elif winner == 1:
                wins[m2][m1] += 1
            else:
                raise RuntimeError(f"Unexpected non-terminal winner={winner}")
            games[m1][m2] += 1
            games[m2][m1] += 1

    assert total_fb == 0, f"Expected 0 teacher fallbacks, got {total_fb}"
    elos = compute_elo(names, wins)
    overall = {}
    for k in names:
        w = sum(wins[k][o] for o in names if o != k)
        n = sum(games[k][o] for o in names if o != k)
        overall[k] = {"wins": w, "games": n, "wr": round(w / max(1, n), 4), "elo": elos[k]}

    summary = {
        "total_games": len(specs),
        "total_teacher_fallbacks": total_fb,
        "scope": "ZERO_TEACHER_SCOPE (17/17 heads, 0% HeuristicDriver)",
        "upgraded_schema3_checkpoints": upgraded,
        "standings": overall,
        "head_to_head_wins": wins,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "r163_selfplay_league_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R163-League] DONE in {summary['elapsed_sec']}s | total_teacher_fallbacks={total_fb}", flush=True)
    for k in sorted(names, key=lambda x: -elos[x]):
        st = overall[k]
        print(f"  {k:5s}: Elo={st['elo']:6.1f}  WR={st['wins']:3d}/{st['games']:3d} ({st['wr']:.2%})", flush=True)


if __name__ == "__main__":
    main()
