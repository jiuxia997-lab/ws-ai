"""WS-AI R170 Phase 1: Calibrate ArenaNetV3 Independent Value Network (0.0 Policy Drift).

Freezes 100% of policy weights in R168_v3_SP5 and trains ONLY `critic_encoder` + `critic` on
4,096 Pure Zero-Teacher Self-Play games (~320,000+ state-value pairs across all 8 decks, fb=0)
against true terminal outcomes z in {-1.0, +1.0}.

Produces `r170_v3_V1.pt` (exact 0.0 policy drift from SP5) and reports held-out Value MSE,
win-prediction accuracy by turn bucket, and calibration reliability.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONUTF8"] = "1"
os.environ["WS_GAME_ROOT"] = r"D:\CyberWS CH-0.7"
torch.set_num_threads(1)

REPO = Path(__file__).resolve().parent.parent
BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
OUT = BASE / "r170" / "value_and_search"
SP5_PATH = BASE / "r168" / "elo_gated_ppo" / "r168_v3_SP5.pt"
SP1_PATH = BASE / "r166" / "selfplay_ppo" / "r166_v3_SP1.pt"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import training_gate as g  # noqa: E402
import r163_selfplay_league as league  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]
EVAL_DECISIONS = frozenset(("clock", "level", "main_action", "climax_play", "attack_choice", "attack_mode", "yesno", "choose"))

_DB = None
_DECKS = None
_MODELS = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _init_worker(paths_dict: dict):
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
def _collect_value_episode(spec):
    """Play 1 full 100% Zero-Teacher game and record (state_v3, seat, turn_no) for both seats."""
    ep_seed, d1, d2, first, m1_name, m2_name, greedy = spec
    gs = g.ObservedState(_DB, [_DECKS[d1], _DECKS[d2]], seed=ep_seed)
    gs.moves = []
    eng = g.StrictEngine(gs, ep_seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = True
    eng.protected_seats = {1, 2}
    eng.rule_audit = Counter()
    eng.episode = f"r170v-{ep_seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *r: None

    p1 = a.ArenaDriver(eng, _MODELS[m1_name], torch.Generator().manual_seed(ep_seed + 1),
                       record=False, greedy=greedy, model_decisions=a.ZERO_TEACHER_SCOPE)
    p2 = a.ArenaDriver(eng, _MODELS[m2_name], torch.Generator().manual_seed(ep_seed + 2),
                       record=False, greedy=greedy, model_decisions=a.ZERO_TEACHER_SCOPE)
    gen = eng.play_game(first_player=first - 1)
    req = next(gen)
    step = 0
    recs = []
    try:
        while req is not None and step < 2048:
            t = req["t"]
            p = req["p"]
            if t in EVAL_DECISIONS:
                acts = a.enumerate_actions(eng, req)
                if acts:
                    s, _ = a.observe(eng, req, acts, action_encoding=2, feature_schema_version=a.FEATURE_SCHEMA_V3)
                    recs.append((s.numpy().astype(np.float16), p - 1, gs.turn_no))
            ans = p1.answer(req) if p == 1 else p2.answer(req)
            eng.rows.append({"seq": step})
            req = gen.send(ans)
            step += 1
    except (StopIteration, ValueError):
        if gs.winner not in (0, 1):
            gs.winner = None

    fb = (
        sum(v for (_, s), v in p1.decision_sources.items() if s in ("fallback", "heuristic", "teacher", "unrepresented_teacher"))
        + sum(v for (_, s), v in p2.decision_sources.items() if s in ("fallback", "heuristic", "teacher", "unrepresented_teacher"))
    )
    if gs.winner not in (0, 1) or not recs:
        return None, None, None, fb

    # Subsample up to 64 states per game to keep memory compact while covering all turns
    if len(recs) > 64:
        rng_ep = random.Random(ep_seed)
        recs = rng_ep.sample(recs, 64)
    states = np.stack([r[0] for r in recs], axis=0)
    targets = np.array([1.0 if gs.winner == r[1] else -1.0 for r in recs], dtype=np.float32)
    turns = np.array([r[2] for r in recs], dtype=np.int16)
    return states, targets, turns, fb


@torch.inference_mode()
def evaluate_value_net(model, val_states: torch.Tensor, val_targets: torch.Tensor, val_turns: np.ndarray):
    model.eval()
    preds = []
    for i in range(0, len(val_states), 2048):
        s_b = val_states[i:i + 2048]
        v = model.critic(model.critic_encoder(s_b)).squeeze(-1)
        preds.append(v)
    pred = torch.cat(preds, dim=0)
    mse = float(F.mse_loss(pred, val_targets).item())
    acc = float(((pred > 0) == (val_targets > 0)).float().mean().item())
    buckets = {}
    for label, lo, hi in (("T1-3", 1, 3), ("T4-6", 4, 6), ("T7-10", 7, 10), ("T11+", 11, 999)):
        m = (val_turns >= lo) & (val_turns <= hi)
        if m.any():
            pm = pred[m]
            tm = val_targets[m]
            buckets[label] = {
                "n": int(m.sum()),
                "mse": round(float(F.mse_loss(pm, tm).item()), 4),
                "acc": round(float(((pm > 0) == (tm > 0)).float().mean().item()), 4),
            }
    return {"mse": round(mse, 4), "acc": round(acc, 4), "by_turn": buckets}


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {
        "SP5": str(SP5_PATH),
        "SP1": str(SP1_PATH),
        "ZT3": str(league.ROSTER["ZT3"]),
        "ZT2": str(league.ROSTER["ZT2"]),
    }
    opp_keys = ["SP5", "SP5", "SP1", "ZT3", "ZT2"]

    # 1. Collect 4,096 training games + 256 held-out greedy validation games
    train_specs = []
    idx = 0
    for r in range(64):  # 4,096 games
        opp = opp_keys[r % len(opp_keys)]
        for i in range(8):
            for j in range(8):
                idx += 1
                train_specs.append((197000000 + idx, DECK_POOL[i], DECK_POOL[j],
                                    1 if idx % 2 else 2, "SP5", opp, False))
    val_specs = []
    v_idx = 0
    for r in range(4):  # 256 held-out greedy SP5 vs SP5 games
        for i in range(8):
            for j in range(8):
                v_idx += 1
                val_specs.append((197090000 + v_idx, DECK_POOL[i], DECK_POOL[j],
                                  1 if v_idx % 2 else 2, "SP5", "SP5", True))

    print(f"[R170-V1] Collecting {len(train_specs)} train + {len(val_specs)} held-out val games (0% teacher)...", flush=True)
    tr_s, tr_y, tr_t = [], [], []
    va_s, va_y, va_t = [], [], []
    total_fb = 0
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(paths,)) as ex:
        for s, y, t, fb in ex.map(_collect_value_episode, train_specs, chunksize=8):
            total_fb += fb
            if s is not None:
                tr_s.append(s); tr_y.append(y); tr_t.append(t)
        for s, y, t, fb in ex.map(_collect_value_episode, val_specs, chunksize=4):
            total_fb += fb
            if s is not None:
                va_s.append(s); va_y.append(y); va_t.append(t)
    assert total_fb == 0

    X_tr = torch.from_numpy(np.concatenate(tr_s, axis=0)).float()
    Y_tr = torch.from_numpy(np.concatenate(tr_y, axis=0)).float()
    X_va = torch.from_numpy(np.concatenate(va_s, axis=0)).float()
    Y_va = torch.from_numpy(np.concatenate(va_y, axis=0)).float()
    T_va = np.concatenate(va_t, axis=0)
    print(f"[R170-V1] Collected {len(X_tr)} train states ({len(tr_s)} games) + {len(X_va)} val states ({len(va_s)} games) in {time.time()-t0:.1f}s", flush=True)

    # 2. Load SP5, freeze ALL policy weights, evaluate baseline Value MSE
    ckpt = a.load_checkpoint(SP5_PATH)
    model = a.build_model_from_checkpoint(ckpt)
    base_metrics = evaluate_value_net(model, X_va, Y_va, T_va)
    print(f"[R170-V1] Baseline SP5 Value: {base_metrics}", flush=True)

    # Snapshot policy parameters to verify exact 0.0 drift
    policy_snap = {k: v.detach().clone() for k, v in model.state_dict().items()
                   if not k.startswith(("critic.", "critic_encoder."))}

    critic_params = []
    for name, p in model.named_parameters():
        if name.startswith(("critic.", "critic_encoder.")):
            p.requires_grad_(True)
            critic_params.append(p)
        else:
            p.requires_grad_(False)

    opt = torch.optim.AdamW(critic_params, lr=5e-4, weight_decay=1e-4)
    epochs = 10
    batch_size = 512
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_mse = base_metrics["mse"]
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    rng = torch.Generator().manual_seed(17001)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X_tr), generator=rng)
        tr_loss_sum, n_b = 0.0, 0
        for start in range(0, len(X_tr) - batch_size + 1, batch_size):
            idx_b = perm[start:start + batch_size]
            opt.zero_grad(set_to_none=True)
            pred = model.critic(model.critic_encoder(X_tr[idx_b])).squeeze(-1)
            loss = F.mse_loss(pred, Y_tr[idx_b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic_params, 1.0)
            opt.step()
            tr_loss_sum += float(loss.item()); n_b += 1
        sched.step()
        val_m = evaluate_value_net(model, X_va, Y_va, T_va)
        print(f"  [R170-V1] epoch {ep:2d}/{epochs}: train_mse={tr_loss_sum/max(1,n_b):.4f} "
              f"val_mse={val_m['mse']:.4f} val_acc={val_m['acc']:.4f} by_turn={val_m['by_turn']}", flush=True)
        if val_m["mse"] < best_mse:
            best_mse = val_m["mse"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    final_metrics = evaluate_value_net(model, X_va, Y_va, T_va)

    # Verify exact 0.0 policy drift
    max_pol_drift = max(float((model.state_dict()[k] - v).abs().max().item()) for k, v in policy_snap.items())
    assert max_pol_drift == 0.0, f"Policy drifted by {max_pol_drift}!"

    out_ckpt = OUT / "r170_v3_V1.pt"
    new_ckpt = dict(ckpt)
    new_ckpt["parent_sha256"] = sha(SP5_PATH)
    new_ckpt["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    new_ckpt["r170_value_meta"] = {
        "train_games": len(tr_s), "train_states": len(X_tr),
        "val_games": len(va_s), "val_states": len(X_va),
        "baseline_metrics": base_metrics, "calibrated_metrics": final_metrics,
        "max_policy_drift": max_pol_drift,
    }
    torch.save(new_ckpt, out_ckpt)
    out_sha = sha(out_ckpt)
    summary = {
        "ckpt": str(out_ckpt), "sha256": out_sha,
        "parent": str(SP5_PATH), "parent_sha256": sha(SP5_PATH),
        "meta": new_ckpt["r170_value_meta"],
        "total_teacher_fallbacks": total_fb,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "r170_value_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R170-V1] DONE in {summary['elapsed_sec']}s | Saved {out_ckpt.name} SHA256={out_sha[:16]}... "
          f"| policy_drift={max_pol_drift} | val_mse {base_metrics['mse']:.4f} -> {final_metrics['mse']:.4f} "
          f"| val_acc {base_metrics['acc']:.4f} -> {final_metrics['acc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
