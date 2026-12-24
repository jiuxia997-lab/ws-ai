"""WS-AI R141 Stage 2: ACT Counterfactual Tactical Anchor + xingta-Protected KL Anchor (A2 -> C1).

Fine-tunes approved R140_v2_A2 using:
1. Stage 1 paired counterfactual positive/negative ACT signals on airen_v2 (train split only).
2. Disjoint airen_v2 non-ACT A2 soft-KL anchor (seeds 194130001..194130256) to preserve R140 choose/level gains.
3. Disjoint tuizi/xingta frozen B3 soft-KL anchor (seeds 194131001..194131384, 1.5x weight on xingta)
   to recover/protect xingta (Codex P1-01).
4. Explicit finite-logp assertion for all positive-teacher-prob legal actions in KL loss (Codex P1-03).
5. Offline held-out test-split ACT discrimination probe + R113 Critic EV + 576-pair 3x3 Python holdout (B3, A2, C1).
"""
from concurrent.futures import ProcessPoolExecutor
import json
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
TOOLS = REPO / "tools"
BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
R141 = BASE / "r141"
A2_PATH = BASE / "r140" / "ppo_from_A0" / "r139_v2_A2.pt"
A2_SHA = "ac775a99249df59288c0a1477d2d16aaed0093a9ab66842ecc28450fe9999328"

for p in (str(REPO / "trainer" / "sim"), str(TOOLS), str(BASE / "r130")):
    if p not in sys.path:
        sys.path.insert(0, p)

import arena as a  # noqa: E402
import cards  # noqa: E402
import players  # noqa: E402
import ppo_trainer as ppo  # noqa: E402
import training_gate as g  # noqa: E402
import yesno_policy as yn  # noqa: E402
from r139_3deck_ppo import (  # noqa: E402
    DECK_POOL, B3_PATH, B3_SHA, compute_pool_signature, run_holdout_3x3_576, sha,
)
from critic_study_v2 import load_manifests, load_r129_val, eval_critic  # noqa: E402

ALL_DEC = {"clock", "main_action", "attack_choice", "attack_mode", "climax_play", "level", "yesno", "choose"}

_W_DB = None
_W_DECKS = None
_W_B3 = None
_W_A2 = None


def _init_worker():
    global _W_DB, _W_DECKS, _W_B3, _W_A2
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _W_DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _W_DECKS = a.load_decks(_W_DB, root, DECK_POOL)
    _W_B3 = a.build_model_from_checkpoint(a.load_checkpoint(B3_PATH)).eval().requires_grad_(False)
    _W_A2 = a.build_model_from_checkpoint(a.load_checkpoint(A2_PATH)).eval().requires_grad_(False)


@torch.inference_mode()
def _collect_anchor_game(spec):
    """Collect soft-KL anchor frames from either A2 (airen_v2 non-ACT) or B3 (tuizi/xingta)."""
    mode, seed, d1, d2 = spec
    ref_model = _W_A2 if mode == "airen_a2" else _W_B3
    gs = g.ObservedState(_W_DB, (_W_DECKS[d1], _W_DECKS[d2]), seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed)
    eng.rows = [{"seq": 0}]
    eng.episode = f"R141-ANC-{mode}-{seed}"
    rng = torch.Generator().manual_seed(seed + 777)
    h = players.HeuristicDriver(eng)
    samples = []
    game = eng.play_game()
    try:
        req = next(game)
        while True:
            p_idx = req["p"]
            p_deck = d1 if p_idx == 1 else d2
            t = req["t"]
            acts = a.enumerate_actions(eng, req) if t in ALL_DEC else None
            if acts and len(acts) > 1:
                s, c = a.observe(eng, req, acts, action_encoding=2, feature_schema_version=2)
                cid = torch.tensor([ref_model.card_lookup.get((act.card or {}).get("id"), 0) for act in acts], dtype=torch.long)
                cats = torch.tensor(a.action_categories(t, acts), dtype=torch.long)
                mask = torch.ones((1, len(acts)), dtype=torch.bool)
                yv = yn.live(ref_model, eng, req)
                lp, _, _, _ = ref_model.policy_distribution(
                    s.unsqueeze(0), c.unsqueeze(0), cid.unsqueeze(0),
                    categories=cats.unsqueeze(0), mask=mask, yesno_v1=yn.batch([yv]),
                )
                v = float(ref_model.critic(ref_model.encode_critic_state(s.unsqueeze(0))).squeeze().item())
                probs = lp[0].exp()
                idx = int(torch.multinomial(probs, 1, generator=rng).item())
                ans = acts[idx].answer
                keep = False
                weight = 1.0
                if mode == "airen_a2":
                    # Preserve all airen_v2 decisions EXCEPT main_action frames that have a legal use_act
                    has_act = (t == "main_action") and any(act.kind == "use_act" for act in acts)
                    if p_deck == "airen_v2" and not has_act:
                        keep = True
                else:
                    if p_deck in ("tuizi", "xingta"):
                        keep = True
                        weight = 1.5 if p_deck == "xingta" else 1.0
                if keep:
                    samples.append((
                        s.numpy(), c.numpy(), cid.numpy(), cats.numpy(),
                        yv, probs.numpy(), v, weight,
                    ))
            else:
                ans = acts[0].answer if (acts and len(acts) == 1) else h.answer(req)
            eng.rows.append({"seq": len(eng.rows)})
            req = game.send(ans)
    except StopIteration:
        pass
    return samples


def _collate_anchor(batch):
    B = len(batch)
    max_n = max(x[1].shape[0] for x in batch)
    c_dim = batch[0][1].shape[1]
    states = torch.stack([torch.from_numpy(x[0]) for x in batch])
    cands = torch.zeros((B, max_n, c_dim), dtype=torch.float32)
    cids = torch.zeros((B, max_n), dtype=torch.long)
    cats = torch.zeros((B, max_n), dtype=torch.long)
    mask = torch.zeros((B, max_n), dtype=torch.bool)
    p_ref = torch.zeros((B, max_n), dtype=torch.float32)
    yvs = yn.batch([x[4] for x in batch])
    v_ref = torch.tensor([x[6] for x in batch], dtype=torch.float32)
    weights = torch.tensor([x[7] for x in batch], dtype=torch.float32)
    for i, x in enumerate(batch):
        n = x[1].shape[0]
        cands[i, :n] = torch.from_numpy(x[1])
        cids[i, :n] = torch.from_numpy(x[2])
        cats[i, :n] = torch.from_numpy(x[3])
        mask[i, :n] = True
        p_ref[i, :n] = torch.from_numpy(x[5])
    return states, cands, cids, cats, mask, yvs, p_ref, v_ref, weights


def _collate_cf(batch):
    B = len(batch)
    max_n = max(r["c"].shape[0] for r in batch)
    c_dim = batch[0]["c"].shape[1]
    states = torch.stack([torch.from_numpy(r["s"]) for r in batch])
    cands = torch.zeros((B, max_n, c_dim), dtype=torch.float32)
    cids = torch.zeros((B, max_n), dtype=torch.long)
    cats = torch.zeros((B, max_n), dtype=torch.long)
    mask = torch.zeros((B, max_n), dtype=torch.bool)
    yvs = yn.batch([r["yn_v1"] for r in batch])
    tac_idx = torch.tensor([r["tac_idx"] for r in batch], dtype=torch.long)
    base_idx = torch.tensor([r["base_idx"] for r in batch], dtype=torch.long)
    labels = torch.tensor([float(r["label"]) for r in batch], dtype=torch.float32)
    weights = torch.tensor([min(2.0, abs(float(r["delta_wr"])) / 0.25) for r in batch], dtype=torch.float32)
    for i, r in enumerate(batch):
        n = r["c"].shape[0]
        cands[i, :n] = torch.from_numpy(r["c"])
        cids[i, :n] = torch.from_numpy(r["ids"])
        cats[i, :n] = torch.from_numpy(r["cats"])
        mask[i, :n] = True
    return states, cands, cids, cats, mask, yvs, tac_idx, base_idx, labels, weights


def strict_kl_loss(lp_student: torch.Tensor, p_ref: torch.Tensor, mask: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Weighted KL(p_ref || p_student) with independent teacher distribution and student finiteness checks."""
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise FloatingPointError("Invalid non-finite or negative KL row weights")
    legal_p = p_ref[mask]
    if legal_p.numel():
        if not torch.isfinite(legal_p).all() or (legal_p < 0).any():
            raise FloatingPointError("Invalid non-finite or negative legal teacher probability")
        row_sums = torch.where(mask, p_ref, torch.zeros_like(p_ref)).sum(dim=-1)
        if not torch.all((row_sums - 1.0).abs() <= 1e-4):
            raise ValueError(f"Unnormalized legal teacher probabilities: sums={row_sums.tolist()}")
    strictly_pos = mask & (p_ref > 0.0)
    if strictly_pos.any():
        if not torch.isfinite(lp_student[strictly_pos]).all():
            raise FloatingPointError("Non-finite student log-prob on positive-probability legal teacher action")
    calc_mask = mask & (p_ref > 1e-12)
    per_elem = torch.where(
        calc_mask,
        p_ref * (p_ref.clamp_min(1e-12).log() - lp_student.clamp_min(-50.0)),
        torch.zeros_like(p_ref),
    )
    per_row = per_elem.sum(dim=-1)
    return (per_row * weights).sum() / weights.sum().clamp_min(1e-8)


@torch.inference_mode()
def probe_cf_split(model, recs: list[dict]) -> dict:
    pos_recs = [r for r in recs if r["label"] == 1]
    neg_recs = [r for r in recs if r["label"] == 0]
    out = {}
    for name, sub in (("pos", pos_recs), ("neg", neg_recs)):
        if not sub:
            out[name] = {"n": 0}
            continue
        s, c, cid, cat, m, yv, tac_i, base_i, _, _ = _collate_cf(sub)
        lp, _, _, _ = model.policy_distribution(s, c, cid, categories=cat, mask=m, yesno_v1=yv)
        probs = lp.exp()
        row_idx = torch.arange(len(sub))
        p_tac = probs[row_idx, tac_i]
        p_base = probs[row_idx, base_i]
        pref_tac = (lp[row_idx, tac_i] > lp[row_idx, base_i]).float()
        out[name] = {
            "n": len(sub),
            "mean_p_tac": round(float(p_tac.mean().item()), 5),
            "mean_p_base": round(float(p_base.mean().item()), 5),
            "frac_prefer_tac": round(float(pref_tac.mean().item()), 4),
        }
    if out["pos"].get("n", 0) and out["neg"].get("n", 0):
        out["pos_minus_neg_p_tac"] = round(out["pos"]["mean_p_tac"] - out["neg"]["mean_p_tac"], 5)
        out["pos_minus_neg_pref"] = round(out["pos"]["frac_prefer_tac"] - out["neg"]["frac_prefer_tac"], 4)
    return out


def main():
    t0 = time.perf_counter()
    assert sha(B3_PATH) == B3_SHA
    assert sha(A2_PATH) == A2_SHA
    cf_path = R141 / "stage1_cf" / "airen_v2_act_cf.pt"
    assert cf_path.is_file(), f"Missing Stage 1 counterfactuals: {cf_path}"

    out_dir = R141 / "stage2_anchor"
    out_dir.mkdir(parents=True, exist_ok=False)
    pool_sig = compute_pool_signature()

    all_cf = torch.load(cf_path, map_location="cpu", weights_only=False)
    cf_train = [r for r in all_cf if r["split"] == "train" and r["label"] in (0, 1)]
    cf_test = [r for r in all_cf if r["split"] == "test" and r["label"] in (0, 1)]
    n_pos_tr = sum(1 for r in cf_train if r["label"] == 1)
    n_neg_tr = sum(1 for r in cf_train if r["label"] == 0)
    print(f"[R141-Stage2] Loaded CF train={len(cf_train)} (pos={n_pos_tr}, neg={n_neg_tr}), test={len(cf_test)}", flush=True)
    assert n_pos_tr >= 20 and n_neg_tr >= 20, "Insufficient positive/negative CF samples"

    # 1. Collect disjoint anchor games
    # airen_v2 non-ACT A2 anchor: 256 games (seeds 194130001..194130256)
    airen_specs = []
    s_i = 0
    for _ in range(128):
        s_i += 1
        airen_specs.append(("airen_a2", 194130000 + s_i, "airen_v2", "airen_v2"))
    for d1, d2 in (("airen_v2", "tuizi"), ("tuizi", "airen_v2"), ("airen_v2", "xingta"), ("xingta", "airen_v2")):
        for _ in range(32):
            s_i += 1
            airen_specs.append(("airen_a2", 194130000 + s_i, d1, d2))
    assert len(airen_specs) == 256

    # seen-deck B3 anchor with extra xingta protection: 384 games (seeds 194131001..194131384)
    seen_specs = []
    s_j = 0
    for d1, d2, cnt in (("xingta", "xingta", 128), ("tuizi", "tuizi", 64), ("tuizi", "xingta", 96), ("xingta", "tuizi", 96)):
        for _ in range(cnt):
            s_j += 1
            seen_specs.append(("seen_b3", 194131000 + s_j, d1, d2))
    assert len(seen_specs) == 384

    print(f"[R141-Stage2] Collecting {len(airen_specs)} airen_v2 A2-anchor + {len(seen_specs)} seen B3-anchor games...", flush=True)
    airen_anchor, seen_anchor = [], []
    with ProcessPoolExecutor(12, initializer=_init_worker) as pool:
        for res in pool.map(_collect_anchor_game, airen_specs):
            airen_anchor.extend(res)
        for res in pool.map(_collect_anchor_game, seen_specs):
            seen_anchor.extend(res)
    print(f"[R141-Stage2] Collected anchors in {time.perf_counter()-t0:.1f}s: airen_non_act={len(airen_anchor)}, seen_b3={len(seen_anchor)}", flush=True)

    # 2. Pre-training probe on held-out CF test split
    m_b3 = a.build_model_from_checkpoint(a.load_checkpoint(B3_PATH)).eval()
    m_a2 = a.build_model_from_checkpoint(a.load_checkpoint(A2_PATH)).eval()
    probe_b3 = probe_cf_split(m_b3, cf_test)
    probe_a2 = probe_cf_split(m_a2, cf_test)
    print(f"[R141-Stage2] Pre-probe (held-out CF test): B3={probe_b3} | A2={probe_a2}", flush=True)

    # 3. Fine-tune A2 -> C1
    torch.manual_seed(141001)
    rng = random.Random(141001)
    m = a.build_model_from_checkpoint(a.load_checkpoint(A2_PATH)).train()
    m.category_head.yesno_learned_v1.requires_grad_(False)

    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1.5e-4, weight_decay=1e-4)
    epochs = 4
    bs_anchor = 128
    bs_cf = 32
    steps_per_epoch = max(120, min(300, len(airen_anchor) // bs_anchor))
    epoch_logs = []

    for ep in range(1, epochs + 1):
        rng.shuffle(cf_train)
        rng.shuffle(airen_anchor)
        rng.shuffle(seen_anchor)
        tot_cf = tot_kla = tot_kls = 0.0
        for step in range(steps_per_epoch):
            # Sample balanced/cycled CF batch
            cf_start = (step * bs_cf) % max(1, len(cf_train) - bs_cf)
            cf_b = cf_train[cf_start : cf_start + bs_cf]
            a_start = (step * bs_anchor) % max(1, len(airen_anchor) - bs_anchor)
            a_b = airen_anchor[a_start : a_start + bs_anchor]
            s_start = (step * bs_anchor) % max(1, len(seen_anchor) - bs_anchor)
            s_b = seen_anchor[s_start : s_start + bs_anchor]

            # (1) ACT Counterfactual tactical loss
            s_c, c_c, cid_c, cat_c, m_c, yv_c, tac_i, base_i, lbls, w_c = _collate_cf(cf_b)
            lp_c, _, _, _ = m.policy_distribution(s_c, c_c, cid_c, categories=cat_c, mask=m_c, yesno_v1=yv_c)
            r_idx = torch.arange(len(cf_b))
            lp_tac = lp_c[r_idx, tac_i]
            lp_base = lp_c[r_idx, base_i]
            if not (torch.isfinite(lp_tac).all() and torch.isfinite(lp_base).all()):
                raise FloatingPointError("Non-finite log-prob on CF batch")
            logit_diff = lp_tac - lp_base
            bce = F.binary_cross_entropy_with_logits(logit_diff, lbls, reduction="none")
            # Mild NLL push on genuine positive ACTs so probability mass rises above floor
            nll_pos = torch.where(lbls > 0.5, -lp_tac.clamp_min(-20.0), torch.zeros_like(lp_tac))
            loss_cf = ((bce + 0.20 * nll_pos) * w_c).sum() / w_c.sum().clamp_min(1e-8)

            # (2) airen_v2 non-ACT A2 KL + Value anchor
            s_a, c_a, cid_a, cat_a, m_a, yv_a, p_a, v_a, w_a = _collate_anchor(a_b)
            lp_a, _, _, _ = m.policy_distribution(s_a, c_a, cid_a, categories=cat_a, mask=m_a, yesno_v1=yv_a)
            loss_kla = strict_kl_loss(lp_a, p_a, m_a, w_a)
            pred_va = m.critic(m.encode_critic_state(s_a)).squeeze(-1)
            loss_va = F.mse_loss(pred_va, v_a)

            # (3) seen-deck B3 KL (1.5x xingta) + Value anchor
            s_s, c_s, cid_s, cat_s, m_s, yv_s, p_s, v_s, w_s = _collate_anchor(s_b)
            lp_s, _, _, _ = m.policy_distribution(s_s, c_s, cid_s, categories=cat_s, mask=m_s, yesno_v1=yv_s)
            loss_kls = strict_kl_loss(lp_s, p_s, m_s, w_s)
            pred_vs = m.critic(m.encode_critic_state(s_s)).squeeze(-1)
            loss_vs = F.mse_loss(pred_vs, v_s)

            loss = 1.0 * loss_cf + 2.0 * loss_kla + 3.0 * loss_kls + 0.5 * loss_va + 1.0 * loss_vs
            assert torch.isfinite(loss), f"non-finite loss: cf={loss_cf} kla={loss_kla} kls={loss_kls}"
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt.step()

            tot_cf += float(loss_cf.item())
            tot_kla += float(loss_kla.item())
            tot_kls += float(loss_kls.item())

        m.eval()
        ep_probe = probe_cf_split(m, cf_test)
        m.train()
        row = {
            "epoch": ep,
            "steps": steps_per_epoch,
            "loss_cf": round(tot_cf / steps_per_epoch, 4),
            "loss_kl_airen": round(tot_kla / steps_per_epoch, 5),
            "loss_kl_seen": round(tot_kls / steps_per_epoch, 5),
            "test_probe": ep_probe,
        }
        epoch_logs.append(row)
        print(
            f"  [Epoch {ep}/{epochs}] cf={row['loss_cf']} kl_a={row['loss_kl_airen']} kl_s={row['loss_kl_seen']} "
            f"| test pos_p={ep_probe['pos']['mean_p_tac']} neg_p={ep_probe['neg']['mean_p_tac']} gap={ep_probe.get('pos_minus_neg_p_tac')}",
            flush=True,
        )

    m.eval()
    dest = out_dir / "r141_v2_C1.pt"
    payload = ppo.build_ppo_checkpoint_payload(
        m, deck_signature=pool_sig, deck_pool=list(DECK_POOL),
        save_metadata=None, formal_save=False,
    )
    ppo.atomic_save_checkpoint(payload, dest)
    c1_sha = sha(dest)

    r113_data = load_manifests(["r113/shared/data"])
    r129_val = load_r129_val()
    c_eval = eval_critic(m, r113_data, r129_val)
    probe_c1 = probe_cf_split(m, cf_test)
    print(f"[R141-Stage2] Saved C1 sha={c1_sha[:16]}... R113_EV={c_eval['r113_512ep_term']['all']['ev']}", flush=True)

    # 4. Immediate 576-pair dev holdout (B3, A2, C1) on exact R139/R140 seeds
    ho_dev = run_holdout_3x3_576(
        [("B3", B3_PATH, B3_SHA), ("A2", A2_PATH, A2_SHA), ("C1", dest, c1_sha)],
        out_dir, 193950000, file_prefix="holdout576_dev_C1",
    )

    summ = {
        "parent_checkpoint": str(A2_PATH),
        "parent_sha256": A2_SHA,
        "output_checkpoint": str(dest),
        "output_sha256": c1_sha,
        "deck_pool": DECK_POOL,
        "deck_signature": pool_sig,
        "seed_bands": {
            "cf_source": [194110001, 194110192],
            "airen_non_act_anchor": [194130001, 194130256],
            "seen_b3_anchor": [194131001, 194131384],
            "dev_holdout": [193950001, 193950576],
        },
        "cf_train_n": len(cf_train),
        "cf_train_pos": n_pos_tr,
        "cf_train_neg": n_neg_tr,
        "cf_test_n": len(cf_test),
        "airen_anchor_frames": len(airen_anchor),
        "seen_anchor_frames": len(seen_anchor),
        "probe_b3": probe_b3,
        "probe_a2": probe_a2,
        "probe_c1": probe_c1,
        "epoch_logs": epoch_logs,
        "post_anchor_critic_r113": c_eval["r113_512ep_term"]["all"],
        "holdout576_dev": ho_dev,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "r141_stage2_summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
    print(f"=== R141 STAGE 2 TACTICAL ANCHOR COMPLETE in {summ['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
