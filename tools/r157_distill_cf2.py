"""WS-AI R157 Stage 2 & 3: Universal Level-Up (Color + Experience + Named Quests) + Multi-Blunder
Decoupled Distillation (R153_v3_E2 -> R157_v3_CF2) & Dual Holdout Evaluation.

Upgrades R156's color-only level_color target to R157's ZERO-HEURISTIC Universal Best-Candidate
level counterfactual distribution (soft KL/CE towards actual simulated win rates across ALL distinct
clock cards — automatically learning Experience quests on gay/hyj AND color unlocking on mxd/tuizi/etc.),
combined with R156's statistically verified clock_lv3, t1_first_overplay, and low_atk_climax (t1/atk1),
plus explicit turn_no == 2 (going-second Turn 1) KL anchor to prevent any T1 pass leakage!
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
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
R156_CF = BASE / "r156" / "stage1_blunder_cf" / "blunder_cf_records.pt"
R157 = BASE / "r157"
R157_ULV = R157 / "stage1_universal_level_cf" / "universal_level_cf_records.pt"
E2_PATH = BASE / "r153" / "ppo_8deck_v3" / "r153_v3_E2.pt"
E2_SHA = "15880409929442957b7f694b67210df4db9d05de65127211c1e68d09ead04f3b"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import r156_decoupled_distill as r156d  # noqa: E402
from r141_tactical_anchor import strict_kl_loss  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]
OLD_3 = ["tuizi", "xingta", "airen_v2"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _eval_ulv_probe(model, recs):
    if not recs:
        return {"n": 0, "top1_best": 0.0, "lv3_top1_gay_hyj": 0.0}
    top1 = 0
    gh_tot = gh_hit = 0
    with torch.inference_mode():
        for r in recs:
            lp = r156d._forward_one(model, r)
            pred = int(lp.argmax().item())
            if pred == r["best_idx"]:
                top1 += 1
            if r["deck"] in ("gay", "hyj") and r["best_card_lv"] == 3:
                gh_tot += 1
                if pred == r["best_idx"]:
                    gh_hit += 1
    return {
        "n": len(recs),
        "top1_best": round(top1 / len(recs), 4),
        "lv3_top1_gay_hyj": round(gh_hit / gh_tot, 4) if gh_tot else 0.0,
        "gh_lv3_n": gh_tot,
    }


def main():
    t0 = time.perf_counter()
    assert sha(E2_PATH) == E2_SHA
    out_dir = R157 / "distill_cf2"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load R157 Universal Level CF + R156 verified non-level CF (clock_lv3, t1_first_overplay, low_atk_climax t1/atk1)
    ulv_recs = torch.load(R157_ULV, weights_only=False)
    ulv_train = [r for r in ulv_recs if r["split"] == "train" and r["spread"] >= 0.125]
    ulv_test = [r for r in ulv_recs if r["split"] == "test" and r["spread"] >= 0.25]

    r156_recs = torch.load(R156_CF, weights_only=False)
    train_by_fam = defaultdict(list)
    test_by_fam = defaultdict(list)
    for r in r156_recs:
        fam = r["family"]
        if fam not in ("clock_lv3", "t1_first_overplay", "low_atk_climax"):
            continue
        if fam == "low_atk_climax" and r["subtag"] == "atk0":
            continue
        if r["split"] == "train":
            if r["label"] == 1:
                tgt, w = 0.90, 2.0
            elif r["label"] == 0:
                tgt, w = 0.25, 0.6
            else:
                tgt, w = 0.72, 1.0
            train_by_fam[fam].append((r, tgt, w))
        else:
            test_by_fam[fam].append(r)

    print(
        f"[R157-S2] ulv_train={len(ulv_train)} ulv_test={len(ulv_test)} "
        f"other_train={ {k: len(v) for k, v in train_by_fam.items()} }",
        flush=True,
    )

    # 2. Collect 128 fresh KL anchor episodes (195790001..195790128) across all 8 decks
    anc_specs = []
    idx = 0
    for d_i, dk in enumerate(DECK_POOL):
        for j in range(16):
            idx += 1
            opp_dk = DECK_POOL[(d_i + j) % len(DECK_POOL)]
            seat = 1 if (j % 2 == 0) else 2
            first = 1 if ((j // 2) % 2 == 0) else 2
            pair = [dk, opp_dk] if seat == 1 else [opp_dk, dk]
            anc_specs.append((195790000 + idx, pair, seat, first))
    anchor_frames = []
    with ProcessPoolExecutor(max_workers=8, initializer=r156d._init_anchor_worker) as pool:
        for chunk in pool.map(r156d._collect_anchor_ep, anc_specs, chunksize=4):
            anchor_frames.extend(chunk)

    anc_main_t2 = [fr for fr in anchor_frames if fr["t"] == "main_action" and fr["turn_no"] == 2]
    anc_main_rest = [fr for fr in anchor_frames if fr["t"] == "main_action" and fr["turn_no"] >= 3]
    anc_clk = [fr for fr in anchor_frames if fr["t"] == "clock" and fr["lv"] in (0, 1, 2)]
    anc_cx = [fr for fr in anchor_frames if fr["t"] == "climax_play" and fr["turn_no"] >= 2 and fr["stand_front"] >= 2]
    anc_choose = [fr for fr in anchor_frames if fr["t"] == "choose"]
    anc_frozen = [fr for fr in anchor_frames if fr["t"] in ("attack_choice", "attack_mode", "yesno")]
    print(
        f"[R157-S2] Anchors: main_t2={len(anc_main_t2)} main_t3+={len(anc_main_rest)} "
        f"clk012={len(anc_clk)} cx2+={len(anc_cx)} choose={len(anc_choose)} frozen={len(anc_frozen)}",
        flush=True,
    )

    # 3. Load R153_v3_E2 and freeze EVERYTHING except group_adapters.{0,1,2,5}
    torch.manual_seed(157101)
    rng = random.Random(157101)
    ckpt = a.load_checkpoint(E2_PATH)
    model = a.build_model_from_checkpoint(ckpt)
    allowed_prefixes = ("group_adapters.0.", "group_adapters.1.", "group_adapters.2.", "group_adapters.5.")
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(allowed_prefixes))
    trainable = [p for p in model.parameters() if p.requires_grad]

    check_frozen = rng.sample(anc_frozen, min(300, len(anc_frozen)))
    model.eval()
    with torch.inference_mode():
        pre_frozen_lps = [r156d._forward_one(model, fr).clone() for fr in check_frozen]
    pre_ulv = _eval_ulv_probe(model, ulv_test)
    pre_other = {fam: r156d._eval_cf_probe(model, test_by_fam[fam]) for fam in ("clock_lv3", "t1_first_overplay", "low_atk_climax")}

    # 4. Joint decoupled distillation (Universal Level soft-target CE + 3 verified blunder BCE + explicit T2 anchor)
    opt = torch.optim.AdamW(trainable, lr=4e-4, weight_decay=1e-4)
    n_steps = 350
    kl_coef = 6.0
    model.train()
    for step in range(1, n_steps + 1):
        opt.zero_grad()
        cf_losses = []
        # Universal Best-Candidate Level soft-target cross-entropy weighted by spread
        for r in rng.sample(ulv_train, min(12, len(ulv_train))):
            lp = r156d._forward_one(model, r)
            tgt_p = torch.as_tensor(r["target_probs"], dtype=torch.float32)
            w = 1.0 + 3.0 * float(r["spread"])
            ce = -(tgt_p * lp).sum()
            cf_losses.append(w * ce)
        for fam in ("clock_lv3", "t1_first_overplay", "low_atk_climax"):
            pool_f = train_by_fam[fam]
            if not pool_f:
                continue
            for r, tgt, w in rng.sample(pool_f, min(8, len(pool_f))):
                lp = r156d._forward_one(model, r)
                p_tac = lp[r["tac_idx"]].exp().clamp(1e-6, 1.0 - 1e-6)
                bce = -(tgt * torch.log(p_tac) + (1.0 - tgt) * torch.log(1.0 - p_tac))
                cf_losses.append(w * bce)
        loss_cf = torch.stack(cf_losses).mean()

        kl_losses = []
        # Explicitly anchor turn_no == 2 (going-second Turn 1) so t1_first_overplay NEVER leaks onto P2's first turn!
        for pool_a, bsz in ((anc_main_t2, 12), (anc_main_rest, 12), (anc_clk, 16), (anc_cx, 12), (anc_choose, 12)):
            if not pool_a:
                continue
            for fr in rng.sample(pool_a, min(bsz, len(pool_a))):
                lp = r156d._forward_one(model, fr)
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
    post_ulv = _eval_ulv_probe(model, ulv_test)
    post_other = {fam: r156d._eval_cf_probe(model, test_by_fam[fam]) for fam in ("clock_lv3", "t1_first_overplay", "low_atk_climax")}
    with torch.inference_mode():
        max_frozen_drift = max(
            float((pre_lp - r156d._forward_one(model, fr)).abs().max().item())
            for pre_lp, fr in zip(pre_frozen_lps, check_frozen)
        )
    print(f"[R157-S2] max_frozen_drift (attack+yesno) = {max_frozen_drift}", flush=True)
    assert max_frozen_drift == 0.0
    print(f"  probe [universal_level]: pre={pre_ulv} -> post={post_ulv}", flush=True)
    for fam in ("clock_lv3", "t1_first_overplay", "low_atk_climax"):
        print(f"  probe [{fam:18s}]: pre={pre_other[fam]} -> post={post_other[fam]}", flush=True)

    cf2_path = out_dir / "r157_v3_CF2.pt"
    new_ckpt = dict(ckpt)
    new_ckpt["model"] = model.state_dict()
    assert any(not torch.equal(new_ckpt["model"][k], ckpt["model"][k]) for k in ckpt["model"])
    new_ckpt["parent_checkpoint_sha256"] = E2_SHA
    new_ckpt["r157_distill_meta"] = {
        "trainable_adapters": [0, 1, 2, 5],
        "frozen_adapters": [3, 4],
        "max_frozen_drift": max_frozen_drift,
        "pre_ulv": pre_ulv,
        "post_ulv": post_ulv,
        "pre_other": pre_other,
        "post_other": post_other,
    }
    torch.save(new_ckpt, cf2_path)
    cf2_sha = sha(cf2_path)
    print(f"[R157-S2] Saved {cf2_path} SHA256={cf2_sha}", flush=True)

    # 5. Stage 3: Dual Holdout Evaluation (8x8 512-pair + Old 3x3 Dev 576-pair)
    ckpt_map = {"R153_v3_E2": str(E2_PATH), "R156_v3_CF1": str(cf2_path)}  # key reused by r156d.run_holdout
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

    res_8x8 = r156d.run_holdout(ckpt_map, specs_8x8, "8x8_512_CF2")
    res_3x3 = r156d.run_holdout(ckpt_map, specs_3x3, "3x3_576_CF2")

    admitted = (
        max_frozen_drift == 0.0
        and res_8x8["paired_CF1_vs_E2"]["diff_pp"] >= 0.0
        and res_3x3["paired_CF1_vs_E2"]["diff_pp"] >= 0.0
    )
    summary = {
        "parent_ckpt": str(E2_PATH),
        "parent_sha256": E2_SHA,
        "cf2_ckpt": str(cf2_path),
        "cf2_sha256": cf2_sha,
        "max_frozen_drift": max_frozen_drift,
        "pre_ulv": pre_ulv,
        "post_ulv": post_ulv,
        "pre_other": pre_other,
        "post_other": post_other,
        "holdout_8x8_512": res_8x8,
        "holdout_3x3_576": res_3x3,
        "admitted": admitted,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "r157_cf2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "gate_decision.json").write_text(json.dumps({
        "checkpoint": str(cf2_path),
        "checkpoint_sha256": cf2_sha,
        "admitted": admitted,
        "reason": "R157 universal-level + multi-blunder decoupled distillation passed dual-holdout gate" if admitted else "Rejected",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R157-S2+S3] DONE in {summary['elapsed_sec']}s admitted={admitted}", flush=True)


if __name__ == "__main__":
    main()
