"""WS-AI R146 Stage 2: Targeted Level-3 Clock-Skip Counterfactual Anchor (P1 -> U1) + Dual 576-Pair Holdout Gate.

Based strictly on R146 Stage 1 counterfactual diagnosis:
- ADMITTED: clock_lv3 (+5.97 pp overall, positive on all 3 decks, +9.1..+11.9 pp at 3-3..3-5)
  plus clock_lv2 high-confidence pos/neg boundary examples.
- REJECTED: play_event (-2.50 pp) and yesno_decline (-1.89 pp) — NOT supervised.

Preserves frozen P1 behavior on all non-clock_lv23 frames via strict_kl_loss
(using disjoint fresh anchor episodes 195900001..195900096) and freezes Critic weights.
Writes machine-verifiable gate_decision.json and runs Dual 576-pair holdouts (P1 vs U1).
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import torch
import torch.nn.functional as F

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONUTF8"] = "1"
os.environ["WS_GAME_ROOT"] = r"D:\CyberWS CH-0.7"
torch.set_num_threads(1)

REPO = Path(__file__).resolve().parent.parent
BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
R146 = BASE / "r146"
P1_PATH = BASE / "r141" / "ppo_from_C1" / "r139_v2_P1.pt"
P1_SHA = "255081da0c0770771ca124f0fb6248e9254fe6f5e154dd948085eedf9e7bba61"
CF_PATH = R146 / "stage1_universal_cf" / "universal_cf_records.pt"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import players  # noqa: E402
import training_gate as g  # noqa: E402
import r139_3deck_ppo as r139  # noqa: E402
from r141_tactical_anchor import strict_kl_loss  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2"]
SCOPE = {"level", "clock", "main_action", "climax_play", "attack_choice", "attack_mode", "yesno", "choose"}

_DB = None
_DECKS = None
_REF = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _init_anchor_worker():
    global _DB, _DECKS, _REF
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL)
    assert sha(P1_PATH) == P1_SHA
    _REF = a.build_model_from_checkpoint(a.load_checkpoint(P1_PATH)).eval().requires_grad_(False)


@torch.inference_mode()
def _collect_anchor_ep(spec):
    ep_seed, pair, seat, first = spec
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=ep_seed)
    gs.moves = []
    eng = g.StrictEngine(gs, ep_seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = False
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r146-anc-{ep_seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *row: None
    learner = a.ArenaDriver(
        eng, _REF, torch.Generator().manual_seed(ep_seed),
        record=False, model_decisions=SCOPE, category_mix_eps=0.0,
    )
    opp = players.HeuristicDriver(eng)
    aux = players.HeuristicDriver(eng)
    game = eng.play_game(first_player=first - 1)
    req = next(game)
    frames = []
    step = 0
    while req is not None and step < 2048:
        p, t = req["p"], req["t"]
        if p == seat and t in SCOPE and not (t == "choose" and g.choose_teacher_reason(eng, req)):
            me = gs.players[seat - 1]
            me_lv = len(me.level) if hasattr(me.level, "__len__") else int(me.level)
            # Anchor ALL non-clock_lv3 frames (including clock lv0/lv1/lv2 and all other decision types)
            if not (t == "clock" and me_lv == 3):
                actions = a.enumerate_actions(eng, req)
                if len(actions) >= 2:
                    s, c = a.observe(eng, req, actions, action_encoding=2, feature_schema_version=2)
                    ids = torch.tensor([_REF.card_lookup.get((x.card or {}).get("id"), 0) for x in actions], dtype=torch.long)
                    cats = torch.tensor(a.action_categories(t, actions), dtype=torch.long)
                    yn_v1 = a.yn.live(_REF, eng, req)
                    lp, _, _, _ = _REF.policy_distribution(
                        s.unsqueeze(0), c.unsqueeze(0), ids.unsqueeze(0),
                        categories=cats.unsqueeze(0),
                        mask=torch.ones(1, len(actions), dtype=torch.bool),
                        yesno_v1=a.yn.batch([yn_v1]),
                    )
                    probs = lp[0].exp().numpy()
                    frames.append({
                        "t": t, "lv": me_lv, "deck": pair[seat - 1],
                        "s": s.numpy(), "c": c.numpy(), "ids": ids.numpy(),
                        "cats": cats.numpy(), "yn_v1": yn_v1, "ref_probs": probs,
                    })
        if p != seat:
            ans = opp.answer(req)
        elif t == "choose" and g.choose_teacher_reason(eng, req):
            ans = aux.answer(req)
        elif t in SCOPE:
            ans = learner.answer(req)
        else:
            ans = aux.answer(req)
        eng.rows.append({"seq": step})
        try:
            req = game.send(ans)
        except StopIteration:
            req = None
        step += 1
    return frames


def _forward_one(model, rec):
    s = torch.as_tensor(rec["s"], dtype=torch.float32).unsqueeze(0)
    c = torch.as_tensor(rec["c"], dtype=torch.float32).unsqueeze(0)
    ids = torch.as_tensor(rec["ids"], dtype=torch.long).unsqueeze(0)
    cats = torch.as_tensor(rec["cats"], dtype=torch.long).unsqueeze(0)
    mask = torch.ones(1, len(rec["ids"]), dtype=torch.bool)
    lp, _, _, _ = model.policy_distribution(s, c, ids, categories=cats, mask=mask, yesno_v1=a.yn.batch([rec["yn_v1"]]))
    return lp[0]


@torch.inference_mode()
def _eval_clock_probe(model, rows):
    if not rows:
        return {"n": 0}
    probs = []
    pos_p, neg_p, hi_p, lo_p = [], [], [], []
    for r in rows:
        lp = _forward_one(model, r)
        p_skip = float(lp[r["tac_idx"]].exp().item())
        probs.append(p_skip)
        if r["label"] == 1:
            pos_p.append(p_skip)
        elif r["label"] == 0:
            neg_p.append(p_skip)
        if r["family"] == "clock_lv3" and r["me_clk"] >= 3:
            hi_p.append(p_skip)
        elif r["family"] == "clock_lv3" and r["me_clk"] <= 1:
            lo_p.append(p_skip)
    return {
        "n": len(rows),
        "mean_p_skip": round(sum(probs) / len(probs), 4),
        "pos_mean_p_skip": round(sum(pos_p) / max(1, len(pos_p)), 4) if pos_p else None,
        "neg_mean_p_skip": round(sum(neg_p) / max(1, len(neg_p)), 4) if neg_p else None,
        "lv3_clk35_p_skip": round(sum(hi_p) / max(1, len(hi_p)), 4) if hi_p else None,
        "lv3_clk01_p_skip": round(sum(lo_p) / max(1, len(lo_p)), 4) if lo_p else None,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-subdir", type=str, default="stage2_clock_anchor")
    ap.add_argument("--tag", type=str, default="U1")
    ap.add_argument("--lv3-only", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    assert sha(P1_PATH) == P1_SHA
    out_dir = R146 / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=False)

    r139.verify_disjoint_seed_sets({
        "dev_holdout": set(range(193950001, 193950577)),
        "confirm_holdout": set(range(194400001, 194400577)),
        "r146_cf_source": set(range(195010001, 195010145)),
        "r146_cf_branches": set(range(195200000, 195800000)),
        "r146_kl_anchor": set(range(195900001, 195900073)),
    })

    # 1. Load Stage 1 CF records: ONLY clock_lv3 + clock_lv2
    all_cf = torch.load(CF_PATH, weights_only=False)
    lv3_train = [r for r in all_cf if r["family"] == "clock_lv3" and r["split"] == "train"]
    lv3_test = [r for r in all_cf if r["family"] == "clock_lv3" and r["split"] == "test"]
    lv2_train = [r for r in all_cf if r["family"] == "clock_lv2" and r["split"] == "train" and r["label"] in (0, 1)]
    lv2_test = [r for r in all_cf if r["family"] == "clock_lv2" and r["split"] == "test"]

    # Build supervised clock targets:
    # - clock_lv3 pos (delta >= +0.25): target p(skip) = 0.85, weight 2.0
    # - clock_lv3 neg (delta <= -0.25): target p(skip) = 0.10, weight 1.5
    # - clock_lv3 neutral at clk >= 3:  target p(skip) = 0.65, weight 1.0
    # - clock_lv3 neutral at clk <= 2:  target p(skip) = 0.30, weight 0.6
    # - clock_lv2 pos:                  target p(skip) = 0.45, weight 0.8
    # - clock_lv2 neg:                  target p(skip) = 0.03, weight 1.0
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
    if not args.lv3_only:
        for r in lv2_train:
            if r["label"] == 1:
                train_cf.append((r, 0.45, 0.8))
            else:
                train_cf.append((r, 0.03, 1.0))

    print(f"[Stage2] CF clock train={len(train_cf)} (lv3={len(lv3_train)}, lv2_pn={len(lv2_train)}), lv3_test={len(lv3_test)}", flush=True)

    # 2. Collect 72 balanced anchor episodes from frozen P1 (all 9 matchups x 2 seats x 2 first x 2 reps)
    deck_pairs = [[d1, d2] for d1 in DECK_POOL for d2 in DECK_POOL]
    anc_specs = []
    idx = 0
    for rep in range(2):
        for pair in deck_pairs:
            for seat in (1, 2):
                for first in (1, 2):
                    idx += 1
                    anc_specs.append((195900000 + idx, pair, seat, first))
    assert len(anc_specs) == 72

    anchor_frames = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init_anchor_worker) as pool:
        for chunk in pool.map(_collect_anchor_ep, anc_specs, chunksize=3):
            anchor_frames.extend(chunk)
    anchor_clk012 = [fr for fr in anchor_frames if fr["t"] == "clock" and fr["lv"] in (0, 1, 2)]
    anchor_other = [fr for fr in anchor_frames if not (fr["t"] == "clock" and fr["lv"] in (0, 1, 2))]
    print(f"[Stage2] Collected {len(anchor_frames)} KL anchor frames (clk012={len(anchor_clk012)}, other={len(anchor_other)}) in {time.perf_counter()-t0:.1f}s", flush=True)

    # 3. Train P1 -> U1/U1b (Actor only, Critic frozen, strict_kl_loss on anchor frames)
    torch.manual_seed(146001)
    rng = random.Random(146001)
    ckpt = a.load_checkpoint(P1_PATH)
    model = a.build_model_from_checkpoint(ckpt)
    for name, p in model.named_parameters():
        if "critic" in name or "value" in name:
            p.requires_grad_(False)
    actor_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(actor_params, lr=8e-5, weight_decay=1e-4)

    pre_lv3_test = _eval_clock_probe(model, lv3_test)
    pre_lv2_test = _eval_clock_probe(model, lv2_test)
    print(f"[Stage2] Pre-anchor lv3_test={pre_lv3_test} lv2_test={pre_lv2_test}", flush=True)

    n_steps = 160 if args.lv3_only else 120
    cf_batch = 16
    anc_batch = 48
    kl_coef = 8.0 if args.lv3_only else 4.0
    model.train()
    for step in range(1, n_steps + 1):
        opt.zero_grad()
        cf_sample = rng.sample(train_cf, min(cf_batch, len(train_cf)))
        cf_losses = []
        for r, tgt, w in cf_sample:
            lp = _forward_one(model, r)
            p_skip = lp[r["tac_idx"]].exp().clamp(1e-6, 1.0 - 1e-6)
            bce = -(tgt * torch.log(p_skip) + (1.0 - tgt) * torch.log(1.0 - p_skip))
            cf_losses.append(w * bce)
        loss_cf = torch.stack(cf_losses).mean()

        if args.lv3_only:
            # Explicit 50/50 split: prevent skip logit leakage into Level 0/1/2 clock!
            anc_sample = (
                rng.sample(anchor_clk012, min(anc_batch // 2, len(anchor_clk012)))
                + rng.sample(anchor_other, min(anc_batch // 2, len(anchor_other)))
            )
        else:
            anc_sample = rng.sample(anchor_frames, min(anc_batch, len(anchor_frames)))
        kl_losses = []
        for fr in anc_sample:
            lp = _forward_one(model, fr)
            p_ref = torch.as_tensor(fr["ref_probs"], dtype=torch.float32)
            m1 = torch.ones(1, lp.numel(), dtype=torch.bool)
            w1 = torch.ones(1, dtype=torch.float32)
            kl_losses.append(strict_kl_loss(lp.unsqueeze(0), p_ref.unsqueeze(0), m1, w1))
        loss_kl = torch.stack(kl_losses).mean()

        loss = loss_cf + kl_coef * loss_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
        opt.step()
        if step % 30 == 0 or step == n_steps:
            print(f"  step {step:3d}/{n_steps}: loss_cf={loss_cf.item():.4f} loss_kl={loss_kl.item():.5f}", flush=True)

    model.eval()
    post_lv3_test = _eval_clock_probe(model, lv3_test)
    post_lv2_test = _eval_clock_probe(model, lv2_test)
    # Measure final anchor KL on 400 random anchor frames
    with torch.inference_mode():
        kl_eval = []
        for fr in rng.sample(anchor_frames, min(400, len(anchor_frames))):
            lp = _forward_one(model, fr)
            p_ref = torch.as_tensor(fr["ref_probs"], dtype=torch.float32)
            m1 = torch.ones(1, lp.numel(), dtype=torch.bool)
            w1 = torch.ones(1, dtype=torch.float32)
            kl_eval.append(float(strict_kl_loss(lp.unsqueeze(0), p_ref.unsqueeze(0), m1, w1).item()))
        # Also check clock lv0/lv1 skip rate stayed near 0
        clk01 = [fr for fr in anchor_frames if fr["t"] == "clock" and fr["lv"] in (0, 1)]
        clk01_skip = []
        for fr in clk01[:200]:
            lp = _forward_one(model, fr)
            # In clock, skip is always the last action (category skip); verify via ref_probs min or check last
            clk01_skip.append(float(lp[-1].exp().item()))
    mean_anc_kl = round(sum(kl_eval) / max(1, len(kl_eval)), 6)
    mean_clk01_skip = round(sum(clk01_skip) / max(1, len(clk01_skip)), 5)
    print(f"[Stage2] Post-anchor lv3_test={post_lv3_test} lv2_test={post_lv2_test} anc_kl={mean_anc_kl} clk01_p_skip={mean_clk01_skip}", flush=True)

    # Save checkpoint
    u1_path = out_dir / f"r146_v2_{args.tag}.pt"
    new_ckpt = copy.deepcopy(ckpt)
    new_ckpt["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    new_ckpt["parent_sha256"] = P1_SHA
    new_ckpt["r146_meta"] = {
        "stage": "stage2_clock_lv3_cf_anchor",
        "pre_lv3_test": pre_lv3_test,
        "post_lv3_test": post_lv3_test,
        "mean_anchor_kl": mean_anc_kl,
        "mean_clk01_p_skip": mean_clk01_skip,
    }
    torch.save(new_ckpt, u1_path)
    u1_sha = sha(u1_path)
    print(f"[Stage2] Saved {u1_path} sha={u1_sha}", flush=True)

    # 4. Run Dual 576-Pair Holdout Gate (P1 vs U1 on Dev + Confirm)
    specs = [
        ("P1", P1_PATH, P1_SHA),
        ("U1", u1_path, u1_sha),
    ]
    ho_dev = r139.run_holdout_3x3_576(specs, out_dir, 193950000, file_prefix="holdout576_dev")
    ho_conf = r139.run_holdout_3x3_576(specs, out_dir, 194400000, file_prefix="holdout576_confirm")

    # Compute paired U1 vs P1 on both holdouts
    def _paired(prefix):
        recs = {"P1": {}, "U1": {}}
        for line in (out_dir / f"{prefix}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            t = r.get("tag") or r.get("model")
            if t in recs:
                recs[t][r["seed"]] = r
        common = sorted(set(recs["P1"]) & set(recs["U1"]))
        b = sum(1 for s in common if recs["U1"][s]["won"] and not recs["P1"][s]["won"])
        c = sum(1 for s in common if recs["P1"][s]["won"] and not recs["U1"][s]["won"])
        n = len(common)
        u_w = sum(recs["U1"][s]["won"] for s in common)
        p_w = sum(recs["P1"][s]["won"] for s in common)
        per_deck = {}
        for dk in DECK_POOL:
            ds = [s for s in common if recs["U1"][s]["model_deck"] == dk]
            db = sum(1 for s in ds if recs["U1"][s]["won"] and not recs["P1"][s]["won"])
            dc = sum(1 for s in ds if recs["P1"][s]["won"] and not recs["U1"][s]["won"])
            dn = len(ds)
            per_deck[dk] = {
                "n": dn,
                "U1_wr": round(sum(recs["U1"][s]["won"] for s in ds) / max(1, dn), 4),
                "P1_wr": round(sum(recs["P1"][s]["won"] for s in ds) / max(1, dn), 4),
                "delta_pp": round(100.0 * (db - dc) / max(1, dn), 2),
                "b": db, "c": dc, "mcnemar_p": r139.exact_mcnemar_p(db, dc),
            }
        return {
            "n": n, "U1_wins": u_w, "P1_wins": p_w,
            "U1_wr": round(u_w / max(1, n), 4), "P1_wr": round(p_w / max(1, n), 4),
            "delta_pp": round(100.0 * (u_w - p_w) / max(1, n), 2),
            "b": b, "c": c, "mcnemar_p": r139.exact_mcnemar_p(b, c),
            "per_deck": per_deck,
        }

    p_dev = _paired("holdout576_dev")
    p_conf = _paired("holdout576_confirm")
    combined_delta = round(0.5 * (p_dev["delta_pp"] + p_conf["delta_pp"]), 2)
    # Gate rule: no deck drops > 3.0 pp on combined AND combined overall >= -0.5 pp
    rej_reasons = []
    if combined_delta < -0.5:
        rej_reasons.append(f"combined_delta_pp={combined_delta} < -0.5")
    for dk in DECK_POOL:
        dd = round(0.5 * (p_dev["per_deck"][dk]["delta_pp"] + p_conf["per_deck"][dk]["delta_pp"]), 2)
        if dd < -3.0:
            rej_reasons.append(f"{dk}_combined_delta_pp={dd} < -3.0")
    admitted = (len(rej_reasons) == 0)

    gate_dec = {
        "candidate_checkpoint": str(u1_path),
        "candidate_sha256": u1_sha,
        "parent_sha256": P1_SHA,
        "admitted_for_downstream_ppo": admitted,
        "rejection_reasons": rej_reasons,
        "combined_delta_pp_vs_P1": combined_delta,
        "paired_dev": p_dev,
        "paired_confirm": p_conf,
        "pre_lv3_test": pre_lv3_test,
        "post_lv3_test": post_lv3_test,
        "mean_anchor_kl": mean_anc_kl,
        "mean_clk01_p_skip": mean_clk01_skip,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "gate_decision.json").write_text(json.dumps(gate_dec, indent=2) + "\n", encoding="utf-8")
    print("=== R146 STAGE 2 CLOCK-SKIP ANCHOR + DUAL HOLDOUT GATE COMPLETE ===", flush=True)
    print(json.dumps(gate_dec, indent=2), flush=True)


if __name__ == "__main__":
    main()
