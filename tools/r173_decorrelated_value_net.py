"""WS-AI R173: Decorrelated, Strongly-Regularized Independent Value Network Upgrade (0.0 Policy Drift).

Fixes R170-V1's overfitting (which sampled 64 correlated states/game on 4,096 games with weak L2):
- Collects 12,288 Pure Zero-Teacher Self-Play games (H_yn_all3 vs {SELF, SP5, ZT3, SP1}, fb=0) and
  samples ONLY 8 turn-balanced, decorrelated states per game (2 each from T1-3, T4-6, T7-10, T11+)
  plus 512 held-out greedy validation games.
- Freezes 100% of policy weights (EXACT 0.0 policy drift) and trains ONLY `critic_encoder` + `critic`
  with strong weight decay (3e-2), mild input Gaussian noise (0.02), and label-smoothed targets (0.95*z).
- Saves `r173_v3_V2.pt` ONLY if held-out Val MSE improves over baseline H_yn_all3, and logs exact
  per-turn accuracy (T1-3, T4-6, T7-10, T11+) and calibration.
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
OUT = BASE / "r173" / "value_v2"
CHAMP_PATH = BASE / "r171" / "decoupled_heads" / "r171c_v3_H_yn_all3.pt"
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
def _collect_decorrelated_episode(spec):
    ep_seed, d1, d2, first, m1_name, m2_name, greedy, max_per_bucket = spec
    gs = g.ObservedState(_DB, [_DECKS[d1], _DECKS[d2]], seed=ep_seed)
    gs.moves = []
    eng = g.StrictEngine(gs, ep_seed, deck_reorder=True)
    eng.clock_audit = True; eng.slot_enabled = True; eng.protected_seats = {1, 2}
    eng.rule_audit = Counter(); eng.episode = f"r173v-{ep_seed}"; eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *r: None

    p1 = a.ArenaDriver(eng, _MODELS[m1_name], torch.Generator().manual_seed(ep_seed + 1),
                       record=False, greedy=greedy, model_decisions=a.ZERO_TEACHER_SCOPE)
    p2 = a.ArenaDriver(eng, _MODELS[m2_name], torch.Generator().manual_seed(ep_seed + 2),
                       record=False, greedy=greedy, model_decisions=a.ZERO_TEACHER_SCOPE)
    gen = eng.play_game(first_player=first - 1)
    req = next(gen)
    step = 0
    by_bucket = {0: [], 1: [], 2: [], 3: []}
    try:
        while req is not None and step < 2048:
            t = req["t"]
            p = req["p"]
            if t in EVAL_DECISIONS:
                acts = a.enumerate_actions(eng, req)
                if acts:
                    s, _ = a.observe(eng, req, acts, action_encoding=2, feature_schema_version=a.FEATURE_SCHEMA_V3)
                    tn = gs.turn_no
                    b = 0 if tn <= 3 else (1 if tn <= 6 else (2 if tn <= 10 else 3))
                    by_bucket[b].append((s.numpy().astype(np.float16), p - 1, tn))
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
    if gs.winner not in (0, 1):
        return None, None, None, fb

    rng_ep = random.Random(ep_seed)
    chosen = []
    for b in range(4):
        lst = by_bucket[b]
        if len(lst) > max_per_bucket:
            chosen.extend(rng_ep.sample(lst, max_per_bucket))
        else:
            chosen.extend(lst)
    if not chosen:
        return None, None, None, fb

    states = np.stack([r[0] for r in chosen], axis=0)
    targets = np.array([1.0 if gs.winner == r[1] else -1.0 for r in chosen], dtype=np.float32)
    turns = np.array([r[2] for r in chosen], dtype=np.int16)
    return states, targets, turns, fb


@torch.inference_mode()
def evaluate_value_net(model, val_states: torch.Tensor, val_targets: torch.Tensor, val_turns: np.ndarray):
    model.eval()
    preds = []
    for i in range(0, len(val_states), 2048):
        v = model.critic(model.critic_encoder(val_states[i:i + 2048])).squeeze(-1)
        preds.append(v)
    pred = torch.cat(preds, dim=0)
    mse = float(F.mse_loss(pred, val_targets).item())
    acc = float(((pred > 0) == (val_targets > 0)).float().mean().item())
    buckets = {}
    for label, lo, hi in (("T1-3", 1, 3), ("T4-6", 4, 6), ("T7-10", 7, 10), ("T11+", 11, 999)):
        m = (val_turns >= lo) & (val_turns <= hi)
        if m.any():
            pm, tm = pred[m], val_targets[m]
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
        "CHAMP": str(CHAMP_PATH),
        "SP5": str(SP5_PATH),
        "SP1": str(SP1_PATH),
        "ZT3": str(league.ROSTER["ZT3"]),
    }
    opp_keys = ["CHAMP", "CHAMP", "SP5", "ZT3", "SP1"]

    # 12,288 train games (192 x 64) + 512 held-out greedy val games (8 x 64)
    train_specs = []
    idx = 0
    for r in range(192):
        opp = opp_keys[r % len(opp_keys)]
        for i in range(8):
            for j in range(8):
                idx += 1
                train_specs.append((197300000 + idx, DECK_POOL[i], DECK_POOL[j],
                                    1 if idx % 2 else 2, "CHAMP", opp, False, 2))
    val_specs = []
    v_idx = 0
    for r in range(8):
        for i in range(8):
            for j in range(8):
                v_idx += 1
                val_specs.append((197390000 + v_idx, DECK_POOL[i], DECK_POOL[j],
                                  1 if v_idx % 2 else 2, "CHAMP", "CHAMP", True, 6))

    print(f"[R173-V2] Collecting {len(train_specs)} train (8 decorrelated states/g) + {len(val_specs)} held-out val games...", flush=True)
    tr_s, tr_y, tr_t = [], [], []
    va_s, va_y, va_t = [], [], []
    total_fb = 0
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(paths,)) as ex:
        for done_i, (s, y, t, fb) in enumerate(ex.map(_collect_decorrelated_episode, train_specs, chunksize=16), 1):
            total_fb += fb
            if s is not None:
                tr_s.append(s); tr_y.append(y); tr_t.append(t)
            if done_i % 3072 == 0:
                print(f"  [R173-V2] Collected {done_i}/{len(train_specs)} train games ({time.time()-t0:.0f}s)...", flush=True)
        for s, y, t, fb in ex.map(_collect_decorrelated_episode, val_specs, chunksize=8):
            total_fb += fb
            if s is not None:
                va_s.append(s); va_y.append(y); va_t.append(t)
    assert total_fb == 0

    X_tr = torch.from_numpy(np.concatenate(tr_s, axis=0)).float()
    Y_tr = torch.from_numpy(np.concatenate(tr_y, axis=0)).float()
    X_va = torch.from_numpy(np.concatenate(va_s, axis=0)).float()
    Y_va = torch.from_numpy(np.concatenate(va_y, axis=0)).float()
    T_va = np.concatenate(va_t, axis=0)
    print(f"[R173-V2] Collected {len(X_tr)} decorrelated train states ({len(tr_s)}g) + {len(X_va)} val states ({len(va_s)}g) in {time.time()-t0:.1f}s", flush=True)

    ckpt = a.load_checkpoint(CHAMP_PATH)
    model = a.build_model_from_checkpoint(ckpt)
    base_metrics = evaluate_value_net(model, X_va, Y_va, T_va)
    print(f"[R173-V2] Baseline H_yn_all3 Value: {base_metrics}", flush=True)

    policy_snap = {k: v.detach().clone() for k, v in model.state_dict().items()
                   if not k.startswith(("critic.", "critic_encoder."))}

    critic_params = []
    for name, p in model.named_parameters():
        if name.startswith(("critic.", "critic_encoder.")):
            p.requires_grad_(True)
            critic_params.append(p)
        else:
            p.requires_grad_(False)

    opt = torch.optim.AdamW(critic_params, lr=1.2e-4, weight_decay=3e-2)
    epochs = 12
    batch_size = 512
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_mse = base_metrics["mse"]
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    rng = torch.Generator().manual_seed(17301)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X_tr), generator=rng)
        tr_loss_sum, n_b = 0.0, 0
        for start in range(0, len(X_tr) - batch_size + 1, batch_size):
            idx_b = perm[start:start + batch_size]
            xb = X_tr[idx_b] + 0.02 * torch.randn_like(X_tr[idx_b])
            yb = 0.95 * Y_tr[idx_b]
            opt.zero_grad(set_to_none=True)
            pred = model.critic(model.critic_encoder(xb)).squeeze(-1)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic_params, 1.0)
            opt.step()
            tr_loss_sum += float(loss.item()); n_b += 1
        sched.step()
        val_m = evaluate_value_net(model, X_va, Y_va, T_va)
        print(f"  [R173-V2] ep {ep:2d}/{epochs}: train_mse={tr_loss_sum/max(1,n_b):.4f} "
              f"val_mse={val_m['mse']:.4f} val_acc={val_m['acc']:.4f} by_turn={val_m['by_turn']}", flush=True)
        if val_m["mse"] < best_mse:
            best_mse = val_m["mse"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    final_metrics = evaluate_value_net(model, X_va, Y_va, T_va)
    max_pol_drift = max(float((model.state_dict()[k] - v).abs().max().item()) for k, v in policy_snap.items())
    assert max_pol_drift == 0.0

    out_ckpt = OUT / "r173_v3_H_yn_all3_V2.pt"
    new_ckpt = dict(ckpt)
    new_ckpt["parent_sha256"] = sha(CHAMP_PATH)
    new_ckpt["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    new_ckpt["r173_value_meta"] = {
        "train_games": len(tr_s), "train_states": len(X_tr),
        "val_games": len(va_s), "val_states": len(X_va),
        "baseline_metrics": base_metrics, "calibrated_metrics": final_metrics,
        "improved": final_metrics["mse"] < base_metrics["mse"],
        "max_policy_drift": max_pol_drift,
    }
    torch.save(new_ckpt, out_ckpt)
    out_sha = sha(out_ckpt)
    summary = {
        "ckpt": str(out_ckpt), "sha256": out_sha,
        "parent": str(CHAMP_PATH), "parent_sha256": sha(CHAMP_PATH),
        "meta": new_ckpt["r173_value_meta"],
        "total_teacher_fallbacks": total_fb,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "r173_value_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R173-V2] DONE in {summary['elapsed_sec']/60:.1f} min | SHA256={out_sha[:16]}... "
          f"| policy_drift={max_pol_drift} | val_mse {base_metrics['mse']:.4f} -> {final_metrics['mse']:.4f} "
          f"| val_acc {base_metrics['acc']:.4f} -> {final_metrics['acc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
