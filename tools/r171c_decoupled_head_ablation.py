"""R171c adapter ablation. Clock and climax use groups 1 and 2. Level and choose share group 5."""
import hashlib
import json
import os
from pathlib import Path
import random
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
SHARDS_DIR = BASE / "r174" / "observer_sampling_v3" / "shards"
OUT = BASE / "r174" / "observer_sampling_v3" / "decoupled_heads"
SP5_PATH = BASE / "r168" / "elo_gated_ppo" / "r168_v3_SP5.pt"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import r168_elo_gated_selfplay_ppo as r168  # noqa: E402
import r169_full_backbone_exploration_ppo as r169  # noqa: E402
import r171_overnight_alphazero as r171  # noqa: E402
import r171b_high_signal_distill as r171b  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def train_single_head(tag: str, all_recs: list, *,
                      target_types: tuple, param_prefixes: tuple,
                      hi_gap: float, lr: float, epochs: int, seed: int,
                      balance_yesno: bool = False):
    t0 = time.time()
    parent_sha = sha(SP5_PATH)
    recs = [x for x in all_recs if x["t"] in target_types and x["q_gap"] >= hi_gap]
    if not recs:
        raise ValueError(f"{tag}: empty training selection")
    trained_routes = set()
    for row in recs:
        for cat in row["categories"]:
            group = a.DECISION_GROUP_FOR_CATEGORY[int(cat)]
            trained_routes.add(f"group_adapters.{group}.")
            if f"group_adapters.{group}." not in param_prefixes:
                raise ValueError(f"{tag}: frozen target route {group}")
    if trained_routes != {k for k in param_prefixes if k.startswith("group_adapters.")}:
        raise ValueError(f"{tag}: missing training route")
    rng = random.Random(seed)

    if balance_yesno:
        # Balance accept vs decline so saturated accept prior doesn't dominate!
        dec_recs = [x for x in recs if int(x["p_search"].argmax()) == 0]
        acc_recs = [x for x in recs if int(x["p_search"].argmax()) == 1]
        n_bal = min(len(dec_recs), len(acc_recs))
        if n_bal > 0:
            recs = rng.sample(dec_recs, n_bal) + rng.sample(acc_recs, n_bal)
            rng.shuffle(recs)

    gids = sorted({x["game_id"] for x in recs})
    rng.shuffle(gids)
    val_gset = set(gids[:max(1, len(gids) // 10)])
    tr = [x for x in recs if x["game_id"] not in val_gset]
    va = [x for x in recs if x["game_id"] in val_gset]
    if not tr or not va:
        raise ValueError("need distinct training and validation games")
    print(f"\n[{tag}] types={target_types} hi_gap={hi_gap} train={len(tr)} val={len(va)} prefixes={param_prefixes}", flush=True)

    ckpt = a.load_checkpoint(SP5_PATH)
    model = a.build_model_from_checkpoint(ckpt)
    frozen_snap = {k: v.detach().clone() for k, v in model.state_dict().items()
                   if not k.startswith(param_prefixes)}

    train_params = []
    for name, p in model.named_parameters():
        if name.startswith(param_prefixes):
            p.requires_grad_(True)
            train_params.append(p)
        else:
            p.requires_grad_(False)

    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def eval_va():
        model.eval()
        ce_s, acc_s, n = 0.0, 0.0, 0
        with torch.inference_mode():
            for st in range(0, len(va), 256):
                b = va[st:st + 256]
                lp, mask, _, ps, _ = r171._eval_batch_azs(model, b)
                ce = -(ps * lp.clamp_min(-30.0) * mask.float()).sum(dim=1)
                ce_s += float(ce.sum().item())
                acc_s += float((lp.argmax(dim=1) == ps.argmax(dim=1)).float().sum().item())
                n += len(b)
        return round(ce_s / max(1, n), 4), round(acc_s / max(1, n), 4)

    base_ce, base_acc = eval_va()
    best_ce = base_ce
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    print(f"  [{tag}] baseline SP5: val_ce={base_ce:.4f} val_top1={base_acc:.4f}", flush=True)

    bsz = 128
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(tr)
        for st in range(0, len(tr), bsz):
            b = tr[st:st + bsz]
            opt.zero_grad(set_to_none=True)
            lp, mask, _, ps, _ = r171._eval_batch_azs(model, b)
            w = torch.tensor([1.0 + min(1.0, x["q_gap"]) for x in b], dtype=torch.float32)
            loss = (-(ps * lp.clamp_min(-30.0) * mask.float()).sum(dim=1) * w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
        sched.step()
        vce, vacc = eval_va()
        print(f"  [{tag}] ep {ep}/{epochs}: val_ce={vce:.4f} val_top1={vacc:.4f}", flush=True)
        if vce < best_ce:
            best_ce = vce
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    final_ce, final_acc = eval_va()
    # Verify EXACT 0.0 drift on all untouched weights
    max_drift = max(float((model.state_dict()[k] - v).abs().max().item()) for k, v in frozen_snap.items())
    assert max_drift == 0.0, f"Untouched weights drifted by {max_drift}!"

    out_p = OUT / f"r171c_v3_{tag}.pt"
    new_ckpt = dict(ckpt)
    new_ckpt["parent_sha256"] = parent_sha
    new_ckpt["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(new_ckpt, out_p)
    return out_p, sha(out_p), {
        "tag": tag, "n_train": len(tr), "n_val": len(va),
        "base_ce": base_ce, "base_acc": base_acc,
        "final_ce": final_ce, "final_acc": final_acc,
        "max_untouched_drift": max_drift, "elapsed_sec": round(time.time() - t0, 1),
    }


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    all_recs = r171b.load_all_shards()

    heads = [
        ("H_yesno",   dict(target_types=("yesno",), param_prefixes=("group_adapters.4.", "yesno_"),
                           hi_gap=0.10, lr=1.5e-4, epochs=8, seed=17131, balance_yesno=True)),
        ("H_attack",  dict(target_types=("attack_choice",), param_prefixes=("group_adapters.3.",),
                           hi_gap=0.15, lr=1.0e-4, epochs=6, seed=17132, balance_yesno=False)),
        ("H_clockcx", dict(target_types=("clock", "climax_play"), param_prefixes=("group_adapters.1.", "group_adapters.2."),
                           hi_gap=0.15, lr=1.0e-4, epochs=6, seed=17133, balance_yesno=False)),
        ("H_choose",  dict(target_types=("choose", "level"), param_prefixes=("group_adapters.5.",),
                           hi_gap=0.15, lr=1.0e-4, epochs=6, seed=17134, balance_yesno=False)),
    ]

    results = []
    winners = []
    for idx, (tag, kw) in enumerate(heads, 1):
        p, s_hex, meta = train_single_head(tag, all_recs, **kw)
        yn_m = r169.measure_yesno_decline_rate(p, n_games=32)
        cw, hw, nt, wr = r168.run_h2h_gate(tag, p, "SP5", SP5_PATH, seed_base=197170000 + idx * 1000, n_games=256)
        promoted = cw > hw and nt == 0
        print(f"[{tag}] yesno_decline={yn_m} | H2H vs SP5: {cw}-{hw} ({wr:.2%}, nt={nt}) -> {'WIN!' if promoted else 'LOSS'}", flush=True)
        rec = {
            "tag": tag, "ckpt": str(p), "sha256": s_hex, "meta": meta,
            "prefixes": list(kw["param_prefixes"]),
            "yesno_decline": yn_m, "h2h_wins": cw, "h2h_losses": hw, "h2h_wr": wr, "non_term": nt, "promoted": promoted,
        }
        results.append(rec)
        if promoted:
            winners.append(rec)

    combo_rec = None
    if len(winners) >= 2:
        prefixes = [prefix for w in winners for prefix in w["prefixes"]]
        if len(prefixes) != len(set(prefixes)):
            raise ValueError("overlapping winning heads")
        base_ck = a.load_checkpoint(SP5_PATH)
        merged_sd = {k: v.clone() for k, v in base_ck["model"].items()}
        for w in winners:
            w_sd = a.load_checkpoint(Path(w["ckpt"]))["model"]
            prefs = tuple(w["prefixes"])
            for k, v in w_sd.items():
                if k.startswith(prefs):
                    merged_sd[k] = v.clone()
        combo_p = OUT / "r171c_v3_H_combo.pt"
        combo_ck = dict(base_ck)
        combo_ck["parent_sha256"] = sha(SP5_PATH)
        combo_ck["model"] = merged_sd
        torch.save(combo_ck, combo_p)
        yn_c = r169.measure_yesno_decline_rate(combo_p, n_games=32)
        cw, hw, nt, wr = r168.run_h2h_gate("H_combo", combo_p, "SP5", SP5_PATH, seed_base=197179000, n_games=256)
        print(f"[H_combo] merged={[w['tag'] for w in winners]} | yn_dec={yn_c} | H2H vs SP5: {cw}-{hw} ({wr:.2%}, nt={nt})", flush=True)
        combo_rec = {
            "tag": "H_combo", "merged_from": [w["tag"] for w in winners],
            "ckpt": str(combo_p), "sha256": sha(combo_p),
            "yesno_decline": yn_c, "h2h_wins": cw, "h2h_losses": hw, "h2h_wr": wr, "non_term": nt,
            "promoted": cw > hw and nt == 0,
        }

    summary = {
        "heads": results, "combo": combo_rec, "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "r171c_heads_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[R171c] DONE in {summary['elapsed_sec']/60:.1f} min | winners={[w['tag'] for w in winners]}", flush=True)


if __name__ == "__main__":
    main()
