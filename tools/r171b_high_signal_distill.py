"""WS-AI R171b: High-Signal Filtered & Decoupled AlphaZero Distillation on 200,000+ Saved Search Decisions.

Fixes the two root causes diagnosed from R171's 10-shard overnight collection:
1. Signal-to-Noise Filtering (`q_gap` gate): 50-75% of raw K=3 search decisions have `q_gap < 0.08`
   (Monte Carlo tie noise). On high-signal states (`q_gap >= hi_gap`), distill PURE search target
   with `kl_coef = 0.0` (so KL NEVER fights genuine tactical overrides like `yesno` declines!).
   On low-gap states (`q_gap < lo_gap`), apply pure `KL(p_ref || p_new)` anchor so untouched states
   and `main_action` move-loop prevention stay rock-solid (`nt == 0`).
2. Backbone Stability: Tests adapters-only vs gentle `interact/fuse` unfreezing across 4 clean
   configurations using ALL 10 saved shards (~200,000 pure AlphaZero search decisions, fb=0).

Evaluates all 4 candidates via 256-game paired H2H vs SP5 + yesno decline rate + Final 10-Model Elo League.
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
SHARDS_DIR = BASE / "r171" / "overnight_alphazero" / "shards"
OUT = BASE / "r171" / "high_signal_distill"
SP5_PATH = BASE / "r168" / "elo_gated_ppo" / "r168_v3_SP5.pt"
SP1_PATH = BASE / "r166" / "selfplay_ppo" / "r166_v3_SP1.pt"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import r163_selfplay_league as league  # noqa: E402
import r168_elo_gated_selfplay_ppo as r168  # noqa: E402
import r169_full_backbone_exploration_ppo as r169  # noqa: E402
import r171_overnight_alphazero as r171  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_all_shards():
    shard_files = sorted(SHARDS_DIR.glob("AZS*_search_shard.pt"),
                         key=lambda p: int(p.stem.split("_")[0][3:]))
    all_recs = []
    for sp in shard_files:
        recs = torch.load(sp, weights_only=False)
        all_recs.extend(recs)
    print(f"[R171b] Loaded {len(all_recs)} total search decisions from {len(shard_files)} shards", flush=True)
    return all_recs


def train_high_signal_variant(tag: str, all_recs: list, *,
                              hi_gap: float, lo_gap: float, main_hi_gap: float,
                              unfreeze_mode: str, lr: float, epochs: int, seed: int,
                              anchor_kl_w: float = 0.5, yn_boost: float = 2.0):
    t0 = time.time()
    parent_sha = sha(SP5_PATH)

    # Partition into high-signal search overrides vs low-gap KL anchors
    hi_recs = []
    lo_recs = []
    for x in all_recs:
        thr = main_hi_gap if x["t"] == "main_action" else hi_gap
        if x["q_gap"] >= thr:
            hi_recs.append(x)
        elif x["q_gap"] < lo_gap:
            lo_recs.append(x)

    rng = random.Random(seed)
    # Balance low-gap anchors to ~0.75x of hi_recs so anchors keep policy stable without drowning search signal
    if len(lo_recs) > int(0.75 * len(hi_recs)):
        lo_recs = rng.sample(lo_recs, int(0.75 * len(hi_recs)))

    # Game-level 92/8 split
    all_gids = sorted({x["game_id"] for x in hi_recs})
    rng.shuffle(all_gids)
    val_gset = set(all_gids[:max(1, len(all_gids) // 12)])
    tr_hi = [x for x in hi_recs if x["game_id"] not in val_gset]
    va_hi = [x for x in hi_recs if x["game_id"] in val_gset]
    tr_lo = [x for x in lo_recs if x["game_id"] not in val_gset]

    # Mark mode on lightweight wrapper tuples (rec, is_hi)
    tr_items = [(x, True) for x in tr_hi] + [(x, False) for x in tr_lo]
    print(f"\n[{tag}] hi_train={len(tr_hi)} (val={len(va_hi)}) | lo_anchor={len(tr_lo)} | "
          f"hi_gap={hi_gap} main_hi={main_hi_gap} mode={unfreeze_mode} lr={lr:.1e}", flush=True)

    ckpt = a.load_checkpoint(SP5_PATH)
    model = a.build_model_from_checkpoint(ckpt)

    adapt_params, bb_params = [], []
    for name, p in model.named_parameters():
        if name.startswith(("group_adapters.", "category_head.", "yesno_")):
            p.requires_grad_(True)
            adapt_params.append(p)
        elif unfreeze_mode == "gentle_bb" and name.startswith(("interact.", "fuse.")):
            p.requires_grad_(True)
            bb_params.append(p)
        else:
            p.requires_grad_(False)

    param_groups = [{"params": adapt_params, "lr": lr, "weight_decay": 1e-4}]
    if bb_params:
        param_groups.append({"params": bb_params, "lr": lr * 0.20, "weight_decay": 1e-4})
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def eval_hi(data):
        model.eval()
        ce_s, acc_s, yn_acc, yn_n, n_tot = 0.0, 0.0, 0.0, 0, 0
        with torch.inference_mode():
            for st in range(0, len(data), 256):
                b = data[st:st + 256]
                lp, mask, _, ps, _ = r171._eval_batch_azs(model, b)
                lp_c = lp.clamp_min(-30.0)
                ce = -(ps * lp_c * mask.float()).sum(dim=1)
                match = (lp.argmax(dim=1) == ps.argmax(dim=1)).float()
                ce_s += float(ce.sum().item())
                acc_s += float(match.sum().item())
                for i, x in enumerate(b):
                    if x["t"] == "yesno":
                        yn_acc += float(match[i].item())
                        yn_n += 1
                n_tot += len(b)
        return {
            "val_ce": round(ce_s / max(1, n_tot), 4),
            "val_top1": round(acc_s / max(1, n_tot), 4),
            "yn_top1": round(yn_acc / max(1, yn_n), 4),
        }

    base_m = eval_hi(va_hi)
    best_ce = base_m["val_ce"]
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    print(f"  [{tag}] baseline SP5 on hi-signal val: {base_m}", flush=True)

    batch_size = 256
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(tr_items)
        for st in range(0, len(tr_items) - batch_size + 1, batch_size):
            chunk = tr_items[st:st + batch_size]
            b = [c[0] for c in chunk]
            is_hi = torch.tensor([c[1] for c in chunk], dtype=torch.bool)
            opt.zero_grad(set_to_none=True)
            lp, mask, _, ps, pr = r171._eval_batch_azs(model, b)
            lp_c = lp.clamp_min(-30.0)

            # High-signal: pure search CE (NO KL fighting the override!); boost yesno & high q_gap
            ce_vec = -(ps * lp_c * mask.float()).sum(dim=1)
            w_hi = torch.tensor([
                (yn_boost if x["t"] == "yesno" else 1.0) * (1.0 + min(1.0, x["q_gap"]))
                for x in b
            ], dtype=torch.float32)
            # Low-gap: pure KL(p_ref || p_new) anchor
            kl_vec = (pr * (pr.clamp_min(1e-7).log() - lp_c) * mask.float()).sum(dim=1)

            loss_vec = torch.where(is_hi, w_hi * ce_vec, anchor_kl_w * kl_vec)
            loss = loss_vec.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapt_params + bb_params, 1.0)
            opt.step()
        sched.step()
        vm = eval_hi(va_hi)
        print(f"  [{tag}] ep {ep}/{epochs}: val_ce={vm['val_ce']:.4f} val_top1={vm['val_top1']:.3f} yn_top1={vm['yn_top1']:.3f}", flush=True)
        if vm["val_ce"] < best_ce:
            best_ce = vm["val_ce"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    final_m = eval_hi(va_hi)

    out_ckpt = OUT / f"r171b_v3_{tag}.pt"
    new_ckpt = dict(ckpt)
    new_ckpt["feature_schema_version"] = a.FEATURE_SCHEMA_V3
    new_ckpt["parent_sha256"] = parent_sha
    new_ckpt["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    new_ckpt["r171b_meta"] = {
        "tag": tag, "hi_train": len(tr_hi), "lo_anchor": len(tr_lo),
        "hi_gap": hi_gap, "main_hi_gap": main_hi_gap, "unfreeze_mode": unfreeze_mode,
        "lr": lr, "base_val": base_m, "final_val": final_m, "elapsed_sec": round(time.time() - t0, 1),
    }
    torch.save(new_ckpt, out_ckpt)
    return out_ckpt, sha(out_ckpt), new_ckpt["r171b_meta"]


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    all_recs = load_all_shards()

    variants = [
        ("D1_gap15_adapt",   dict(hi_gap=0.15, lo_gap=0.06, main_hi_gap=0.20, unfreeze_mode="adapt",     lr=1.0e-4, epochs=5, seed=17111, anchor_kl_w=0.6, yn_boost=2.0)),
        ("D2_gap10_adapt",   dict(hi_gap=0.10, lo_gap=0.05, main_hi_gap=0.15, unfreeze_mode="adapt",     lr=8.0e-5, epochs=5, seed=17112, anchor_kl_w=0.6, yn_boost=2.0)),
        ("D3_gap20_tac",     dict(hi_gap=0.20, lo_gap=0.08, main_hi_gap=0.30, unfreeze_mode="adapt",     lr=1.2e-4, epochs=5, seed=17113, anchor_kl_w=0.8, yn_boost=2.5)),
        ("D4_gap15_gentbb",  dict(hi_gap=0.15, lo_gap=0.06, main_hi_gap=0.20, unfreeze_mode="gentle_bb", lr=8.0e-5, epochs=5, seed=17114, anchor_kl_w=0.6, yn_boost=2.0)),
    ]

    results = []
    for idx, (tag, kw) in enumerate(variants, 1):
        cand_p, cand_sha, meta = train_high_signal_variant(tag, all_recs, **kw)
        yn_m = r169.measure_yesno_decline_rate(cand_p, n_games=32)
        cw, hw, nt, wr = r168.run_h2h_gate(tag, cand_p, "SP5", SP5_PATH, seed_base=197160000 + idx * 1000, n_games=256)
        promoted = cw > hw and nt <= 2
        print(f"[{tag}] yesno_decline={yn_m} | H2H vs SP5: {cw}-{hw} ({wr:.2%}, nt={nt}) -> {'PROMOTED!' if promoted else 'REJECTED'}", flush=True)
        results.append({
            "tag": tag, "ckpt": str(cand_p), "sha256": cand_sha, "meta": meta,
            "yesno_decline": yn_m, "h2h_wins": cw, "h2h_losses": hw, "h2h_wr": wr, "non_term": nt, "promoted": promoted,
        })

    # Full 10-Model Pure Zero-Teacher Elo League
    roster = {
        "E2": league.ROSTER["E2"], "CF1": league.ROSTER["CF1"],
        "ZT2": league.ROSTER["ZT2"], "ZT3": league.ROSTER["ZT3"],
        "SP1": SP1_PATH, "SP5": SP5_PATH,
    }
    for r in results:
        roster[r["tag"]] = Path(r["ckpt"])

    names = list(roster.keys())
    specs_lg = []
    s_i = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            m_a, m_b = names[i], names[j]
            for d_idx in range(8):
                for opp_off in range(4):
                    d1, d2 = DECK_POOL[d_idx], DECK_POOL[(d_idx + opp_off) % 8]
                    for swap in (0, 1):
                        s_i += 1
                        seed = 197190000 + s_i
                        specs_lg.append((m_a, m_b, d1, d2, seed, 1 if s_i % 2 else 2) if swap == 0
                                        else (m_b, m_a, d2, d1, seed, 2 if s_i % 2 else 1))

    print(f"\n[R171b] Running {len(specs_lg)}-game {len(names)}-Model Pure Zero-Teacher Elo League (fb=0)...", flush=True)
    wins = {a_n: {b_n: 0 for b_n in names} for a_n in names}
    games = {a_n: {b_n: 0 for b_n in names} for a_n in names}
    total_fb, non_term = 0, 0
    with ProcessPoolExecutor(max_workers=8, initializer=league._init_worker,
                             initargs=({k: str(v) for k, v in roster.items()},)) as ex:
        for m1, m2, winner, fb in ex.map(league._play_match, specs_lg, chunksize=4):
            total_fb += fb
            if winner == 0:
                wins[m1][m2] += 1; games[m1][m2] += 1; games[m2][m1] += 1
            elif winner == 1:
                wins[m2][m1] += 1; games[m1][m2] += 1; games[m2][m1] += 1
            else:
                non_term += 1

    assert total_fb == 0
    elos = league.compute_elo(names, wins)
    standings = {
        k: {
            "wins": sum(wins[k][o] for o in names if o != k),
            "games": sum(games[k][o] for o in names if o != k),
            "wr": round(sum(wins[k][o] for o in names if o != k) / max(1, sum(games[k][o] for o in names if o != k)), 4),
            "elo": elos[k],
        }
        for k in names
    }
    best_name = max(names, key=lambda x: elos[x])
    summary = {
        "total_search_decisions": len(all_recs),
        "variants": results,
        "league_games": len(specs_lg), "non_terminal": non_term, "total_teacher_fallbacks": total_fb,
        "elo_standings": standings, "elo_champion": best_name,
        "elo_champion_path": str(roster[best_name]), "elo_champion_sha256": sha(roster[best_name]),
        "head_to_head_wins": wins, "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "r171b_distill_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[R171b] DONE in {summary['elapsed_sec']/60:.1f} min | elo_champ={best_name} | fb=0", flush=True)
    for k in sorted(names, key=lambda x: -elos[x]):
        st = standings[k]
        print(f"  {k:16s}: Elo={st['elo']:6.1f}  WR={st['wins']:4d}/{st['games']:4d} ({st['wr']:.2%})", flush=True)


if __name__ == "__main__":
    main()
