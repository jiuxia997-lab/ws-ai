"""WS-AI R147 Experiment A: ArenaNetV3 Decoupled Clock-Adapter Proof (P1 -> V3_clk).

Warm-starts ArenaNetV3 from R141_v2_P1 (0.0 initial policy diff), freezes ALL parameters
except group_adapters[1] (the clock-only residual adapter, 24,768 params), trains on R146
clock_lv3 counterfactuals + clock_lv0/1/2 KL anchor, verifies EXACT 0.0 drift on all other
5 decision groups (including main_action / use_act), and evaluates P1 vs V3_clk on BOTH
576-pair Python Holdouts (Dev 193950001..193950576 + Confirm 194400001..194400576).
"""
from concurrent.futures import ProcessPoolExecutor
import copy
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
R146_CF = BASE / "r146" / "stage1_universal_cf" / "universal_cf_records.pt"
R147 = BASE / "r147"
P1_PATH = BASE / "r141" / "ppo_from_C1" / "r139_v2_P1.pt"
P1_SHA = "255081da0c0770771ca124f0fb6248e9254fe6f5e154dd948085eedf9e7bba61"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import r139_3deck_ppo as r139  # noqa: E402
import r146_clock_skip_anchor as r146a  # noqa: E402
from r141_tactical_anchor import strict_kl_loss  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    t0 = time.perf_counter()
    assert sha(P1_PATH) == P1_SHA
    out_dir = R147 / "exp_a_v3_clock_adapter"
    out_dir.mkdir(parents=True, exist_ok=False)

    r139.verify_disjoint_seed_sets({
        "dev_holdout": set(range(193950001, 193950577)),
        "confirm_holdout": set(range(194400001, 194400577)),
        "r146_cf_source": set(range(195010001, 195010145)),
        "r146_cf_branches": set(range(195200000, 195800000)),
        "r147_kl_anchor": set(range(195950001, 195950073)),
    })

    # 1. Load R146 Stage 1 clock_lv3 CF windows
    all_cf = torch.load(R146_CF, weights_only=False)
    lv3_train = [r for r in all_cf if r["family"] == "clock_lv3" and r["split"] == "train"]
    lv3_test = [r for r in all_cf if r["family"] == "clock_lv3" and r["split"] == "test"]
    lv2_test = [r for r in all_cf if r["family"] == "clock_lv2" and r["split"] == "test"]

    train_cf = []
    for r in lv3_train:
        if r["label"] == 1:
            tgt, w = 0.85, 2.0
        elif r["label"] == 0:
            tgt, w = 0.10, 1.5
        elif r["me_clk"] >= 3:
            tgt, w = 0.65, 1.0
        else:
            tgt, w = 0.30, 0.6
        train_cf.append((r, tgt, w))

    # 2. Collect 72 fresh anchor episodes (195950001..195950072) for clock_lv0/1/2 KL + non-clock zero-drift verification
    deck_pairs = [[d1, d2] for d1 in DECK_POOL for d2 in DECK_POOL]
    anc_specs = []
    idx = 0
    for rep in range(2):
        for pair in deck_pairs:
            for seat in (1, 2):
                for first in (1, 2):
                    idx += 1
                    anc_specs.append((195950000 + idx, pair, seat, first))
    anchor_frames = []
    with ProcessPoolExecutor(max_workers=8, initializer=r146a._init_anchor_worker) as pool:
        for chunk in pool.map(r146a._collect_anchor_ep, anc_specs, chunksize=3):
            anchor_frames.extend(chunk)
    anchor_clk012 = [fr for fr in anchor_frames if fr["t"] == "clock" and fr["lv"] in (0, 1, 2)]
    anchor_nonclk = [fr for fr in anchor_frames if fr["t"] != "clock"]
    print(f"[R147-A] clk_lv3_train={len(train_cf)}, clk012_anchor={len(anchor_clk012)}, nonclk_check={len(anchor_nonclk)}", flush=True)

    # 3. Warm-start ArenaNetV3 from frozen P1; freeze EVERYTHING except group_adapters[1] (clock)
    torch.manual_seed(147101)
    rng = random.Random(147101)
    ckpt_v2 = a.load_checkpoint(P1_PATH)
    model = a.ArenaNetV3.from_v2_checkpoint(ckpt_v2)
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("group_adapters.1."))
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train_params = sum(p.numel() for p in trainable)
    print(f"[R147-A] Trainable params (group_adapters.1 only): {n_train_params:,} / {sum(p.numel() for p in model.parameters()):,}", flush=True)

    # Record pre-training non-clock logps to prove EXACT 0.0 drift
    check_nonclk = rng.sample(anchor_nonclk, min(300, len(anchor_nonclk)))
    model.eval()
    with torch.inference_mode():
        pre_nonclk_lps = [r146a._forward_one(model, fr).clone() for fr in check_nonclk]
    pre_lv3 = r146a._eval_clock_probe(model, lv3_test)

    opt = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
    n_steps = 200
    cf_batch = 16
    clk_anc_batch = 32
    kl_coef = 6.0
    model.train()
    for step in range(1, n_steps + 1):
        opt.zero_grad()
        cf_losses = []
        for r, tgt, w in rng.sample(train_cf, min(cf_batch, len(train_cf))):
            lp = r146a._forward_one(model, r)
            p_skip = lp[r["tac_idx"]].exp().clamp(1e-6, 1.0 - 1e-6)
            bce = -(tgt * torch.log(p_skip) + (1.0 - tgt) * torch.log(1.0 - p_skip))
            cf_losses.append(w * bce)
        loss_cf = torch.stack(cf_losses).mean()

        kl_losses = []
        for fr in rng.sample(anchor_clk012, min(clk_anc_batch, len(anchor_clk012))):
            lp = r146a._forward_one(model, fr)
            p_ref = torch.as_tensor(fr["ref_probs"], dtype=torch.float32)
            m1 = torch.ones(1, lp.numel(), dtype=torch.bool)
            w1 = torch.ones(1, dtype=torch.float32)
            kl_losses.append(strict_kl_loss(lp.unsqueeze(0), p_ref.unsqueeze(0), m1, w1))
        loss_kl = torch.stack(kl_losses).mean()

        loss = loss_cf + kl_coef * loss_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % 50 == 0 or step == n_steps:
            print(f"  step {step:3d}/{n_steps}: loss_cf={loss_cf.item():.4f} loss_kl={loss_kl.item():.5f}", flush=True)

    model.eval()
    post_lv3 = r146a._eval_clock_probe(model, lv3_test)
    post_lv2 = r146a._eval_clock_probe(model, lv2_test)
    with torch.inference_mode():
        max_nonclk_drift = max(
            float((pre_lp - r146a._forward_one(model, fr)).abs().max().item())
            for pre_lp, fr in zip(pre_nonclk_lps, check_nonclk)
        )
        clk01 = [fr for fr in anchor_clk012 if fr["lv"] in (0, 1)]
        mean_clk01_skip = round(sum(float(r146a._forward_one(model, fr)[-1].exp().item()) for fr in clk01[:200]) / max(1, min(200, len(clk01))), 6)
    print(f"[R147-A] post_lv3={post_lv3} post_lv2={post_lv2} max_nonclk_drift={max_nonclk_drift} clk01_p_skip={mean_clk01_skip}", flush=True)
    assert max_nonclk_drift == 0.0, f"Expected exact 0.0 non-clock drift, got {max_nonclk_drift}"

    # Save ArenaNetV3 checkpoint
    v3_path = out_dir / "r147_v3_clk.pt"
    ckpt_v3 = copy.deepcopy(ckpt_v2)
    ckpt_v3["network_version"] = 3
    ckpt_v3["d_model"] = a.ArenaNetV3.width
    ckpt_v3["parent_sha256"] = P1_SHA
    ckpt_v3["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(ckpt_v3, v3_path)
    v3_sha = sha(v3_path)
    # Verify strict load_checkpoint + build_model_from_checkpoint
    reloaded = a.build_model_from_checkpoint(a.load_checkpoint(v3_path))
    assert isinstance(reloaded, a.ArenaNetV3)
    print(f"[R147-A] Saved & verified {v3_path} sha={v3_sha}", flush=True)

    # 4. Run Dual 576-Pair Holdout Gate (P1 vs V3_clk on Dev + Confirm)
    specs = [("P1", P1_PATH, P1_SHA), ("V3_clk", v3_path, v3_sha)]
    r139.run_holdout_3x3_576(specs, out_dir, 193950000, file_prefix="holdout576_dev")
    r139.run_holdout_3x3_576(specs, out_dir, 194400000, file_prefix="holdout576_confirm")

    def _paired(prefix):
        recs = {"P1": {}, "V3_clk": {}}
        for line in (out_dir / f"{prefix}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            t = r.get("tag") or r.get("model")
            if t in recs:
                recs[t][r["seed"]] = r
        common = sorted(set(recs["P1"]) & set(recs["V3_clk"]))
        b = sum(1 for s in common if recs["V3_clk"][s]["won"] and not recs["P1"][s]["won"])
        c = sum(1 for s in common if recs["P1"][s]["won"] and not recs["V3_clk"][s]["won"])
        n = len(common)
        vw = sum(recs["V3_clk"][s]["won"] for s in common)
        pw = sum(recs["P1"][s]["won"] for s in common)
        per_deck = {}
        for dk in DECK_POOL:
            ds = [s for s in common if recs["V3_clk"][s]["model_deck"] == dk]
            db = sum(1 for s in ds if recs["V3_clk"][s]["won"] and not recs["P1"][s]["won"])
            dc = sum(1 for s in ds if recs["P1"][s]["won"] and not recs["V3_clk"][s]["won"])
            dn = len(ds)
            per_deck[dk] = {
                "n": dn,
                "V3_clk_wr": round(sum(recs["V3_clk"][s]["won"] for s in ds) / max(1, dn), 4),
                "P1_wr": round(sum(recs["P1"][s]["won"] for s in ds) / max(1, dn), 4),
                "delta_pp": round(100.0 * (db - dc) / max(1, dn), 2),
                "b": db, "c": dc, "mcnemar_p": r139.exact_mcnemar_p(db, dc),
            }
        return {
            "n": n, "V3_clk_wins": vw, "P1_wins": pw,
            "V3_clk_wr": round(vw / max(1, n), 4), "P1_wr": round(pw / max(1, n), 4),
            "delta_pp": round(100.0 * (vw - pw) / max(1, n), 2),
            "b": b, "c": c, "mcnemar_p": r139.exact_mcnemar_p(b, c),
            "per_deck": per_deck,
        }

    p_dev = _paired("holdout576_dev")
    p_conf = _paired("holdout576_confirm")
    combined_delta = round(0.5 * (p_dev["delta_pp"] + p_conf["delta_pp"]), 2)
    rej = []
    if combined_delta < -0.5:
        rej.append(f"combined_delta_pp={combined_delta} < -0.5")
    for dk in DECK_POOL:
        dd = round(0.5 * (p_dev["per_deck"][dk]["delta_pp"] + p_conf["per_deck"][dk]["delta_pp"]), 2)
        if dd < -3.0:
            rej.append(f"{dk}_combined_delta_pp={dd} < -3.0")

    gate_dec = {
        "candidate_checkpoint": str(v3_path),
        "candidate_sha256": v3_sha,
        "parent_sha256": P1_SHA,
        "network_version": 3,
        "trainable_params": n_train_params,
        "max_nonclk_drift": max_nonclk_drift,
        "admitted_for_downstream_ppo": len(rej) == 0,
        "rejection_reasons": rej,
        "combined_delta_pp_vs_P1": combined_delta,
        "paired_dev": p_dev,
        "paired_confirm": p_conf,
        "pre_lv3": pre_lv3,
        "post_lv3": post_lv3,
        "post_lv2": post_lv2,
        "mean_clk01_p_skip": mean_clk01_skip,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "gate_decision.json").write_text(json.dumps(gate_dec, indent=2) + "\n", encoding="utf-8")
    print("=== R147 EXP A (V3 DECOUPLED CLOCK ADAPTER) COMPLETE ===", flush=True)
    print(json.dumps(gate_dec, indent=2), flush=True)


if __name__ == "__main__":
    main()
