"""WS-AI R142 Stage 2: 3-Deck ACT Counterfactual Tactical Anchor (P1 -> D1).

Fine-tunes R141_v2_P1 using:
1. Stage 1 paired positive/negative ACT counterfactuals across ALL 3 decks (tuizi, xingta, airen_v2; train split only).
2. Disjoint 576-game 3-deck non-ACT P1 soft-KL + value anchor (seeds 194700001..194700576, 9 matchups x 64 games)
   preserving all of P1's non-ACT strengths across all 3 decks.
3. Explicit finite-logp assertion for all positive-teacher-prob legal actions in KL loss.
4. Per-deck held-out CF test probe + R113 Critic EV + 576-pair dev holdout (B3, A2, P1, D1).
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
R142 = BASE / "r142"
A2_PATH = BASE / "r140" / "ppo_from_A0" / "r139_v2_A2.pt"
A2_SHA = "ac775a99249df59288c0a1477d2d16aaed0093a9ab66842ecc28450fe9999328"
P1_PATH = BASE / "r141" / "ppo_from_C1" / "r139_v2_P1.pt"
P1_SHA = "255081da0c0770771ca124f0fb6248e9254fe6f5e154dd948085eedf9e7bba61"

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
    DECK_POOL, B3_PATH, B3_SHA, compute_pool_signature, run_holdout_3x3_576, sha, verify_disjoint_seed_sets,
)
from r141_tactical_anchor import _collate_anchor, _collate_cf, strict_kl_loss, probe_cf_split  # noqa: E402
from critic_study_v2 import load_manifests, load_r129_val, eval_critic  # noqa: E402

ALL_DEC = {"clock", "main_action", "attack_choice", "attack_mode", "climax_play", "level", "yesno", "choose"}

_W_DB = None
_W_DECKS = None
_W_P1 = None


def _init_worker():
    global _W_DB, _W_DECKS, _W_P1
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _W_DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _W_DECKS = a.load_decks(_W_DB, root, DECK_POOL)
    _W_P1 = a.build_model_from_checkpoint(a.load_checkpoint(P1_PATH)).eval().requires_grad_(False)


@torch.inference_mode()
def _collect_p1_non_act_anchor(spec):
    seed, d1, d2 = spec
    gs = g.ObservedState(_W_DB, (_W_DECKS[d1], _W_DECKS[d2]), seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed)
    eng.rows = [{"seq": 0}]
    eng.episode = f"R142-ANC-{seed}"
    rng = torch.Generator().manual_seed(seed + 777)
    h = players.HeuristicDriver(eng)
    samples = []
    game = eng.play_game()
    try:
        req = next(game)
        while True:
            t = req["t"]
            acts = a.enumerate_actions(eng, req) if t in ALL_DEC else None
            if acts and len(acts) > 1:
                s, c = a.observe(eng, req, acts, action_encoding=2, feature_schema_version=2)
                cid = torch.tensor([_W_P1.card_lookup.get((act.card or {}).get("id"), 0) for act in acts], dtype=torch.long)
                cats = torch.tensor(a.action_categories(t, acts), dtype=torch.long)
                mask = torch.ones((1, len(acts)), dtype=torch.bool)
                yv = yn.live(_W_P1, eng, req)
                lp, _, _, _ = _W_P1.policy_distribution(
                    s.unsqueeze(0), c.unsqueeze(0), cid.unsqueeze(0),
                    categories=cats.unsqueeze(0), mask=mask, yesno_v1=yn.batch([yv]),
                )
                v = float(_W_P1.critic(_W_P1.encode_critic_state(s.unsqueeze(0))).squeeze().item())
                probs = lp[0].exp()
                idx = int(torch.multinomial(probs, 1, generator=rng).item())
                ans = acts[idx].answer
                has_act = (t == "main_action") and any(act.kind == "use_act" for act in acts)
                if not has_act:
                    samples.append((
                        s.numpy(), c.numpy(), cid.numpy(), cats.numpy(),
                        yv, probs.numpy(), v, 1.0,
                    ))
            else:
                ans = acts[0].answer if (acts and len(acts) == 1) else h.answer(req)
            eng.rows.append({"seq": len(eng.rows)})
            req = game.send(ans)
    except StopIteration:
        pass
    return samples


def main():
    t0 = time.perf_counter()
    assert sha(B3_PATH) == B3_SHA
    assert sha(A2_PATH) == A2_SHA
    assert sha(P1_PATH) == P1_SHA
    cf_path = R142 / "stage1_cf" / "all3_act_cf.pt"
    assert cf_path.is_file(), f"Missing Stage 1 counterfactuals: {cf_path}"

    out_dir = R142 / "stage2_anchor"
    out_dir.mkdir(parents=True, exist_ok=False)
    pool_sig = compute_pool_signature()

    all_cf = torch.load(cf_path, map_location="cpu", weights_only=False)
    cf_train = [r for r in all_cf if r["split"] == "train" and r["label"] in (0, 1)]
    cf_test = [r for r in all_cf if r["split"] == "test" and r["label"] in (0, 1)]
    n_pos_tr = sum(1 for r in cf_train if r["label"] == 1)
    n_neg_tr = sum(1 for r in cf_train if r["label"] == 0)
    print(f"[R142-Stage2] Loaded 3-deck CF train={len(cf_train)} (pos={n_pos_tr}, neg={n_neg_tr}), test={len(cf_test)}", flush=True)
    assert n_pos_tr >= 20 and n_neg_tr >= 20

    # 576 disjoint 3-deck P1 non-ACT anchor games (9 ordered matchups x 64 games, seeds 194700001..194700576)
    anc_specs = []
    idx = 0
    for d1 in DECK_POOL:
        for d2 in DECK_POOL:
            for _ in range(64):
                idx += 1
                anc_specs.append((194700000 + idx, d1, d2))
    assert len(anc_specs) == 576
    cf_sources = {int(r["ep_seed"]) for r in all_cf}
    cf_branches = {
        194520000 + int(r["ep_idx"]) * 512 + w_i * 16 + k
        for r in all_cf for w_i in range(5) for k in range(int(r.get("k_pairs", 8)))
    }
    anc_game_seeds = {s for s, _, _ in anc_specs}
    anc_sample_seeds = {s + 777 for s in anc_game_seeds}
    verify_disjoint_seed_sets({
        "cf_source": cf_sources,
        "cf_branches": cf_branches,
        "anchor_game_rng": anc_game_seeds,
        "anchor_sample_rng": anc_sample_seeds,
        "dev_holdout": set(range(193950001, 193950577)),
        "confirm_holdout": set(range(194400001, 194400577)),
    })

    print(f"[R142-Stage2] Collecting {len(anc_specs)} 3-deck P1 non-ACT anchor games...", flush=True)
    anchor_samples = []
    with ProcessPoolExecutor(12, initializer=_init_worker) as pool:
        for res in pool.map(_collect_p1_non_act_anchor, anc_specs):
            anchor_samples.extend(res)
    print(f"[R142-Stage2] Collected {len(anchor_samples)} non-ACT anchor frames in {time.perf_counter()-t0:.1f}s", flush=True)

    m_p1 = a.build_model_from_checkpoint(a.load_checkpoint(P1_PATH)).eval()
    probe_p1_all = probe_cf_split(m_p1, cf_test)
    probe_p1_deck = {dk: probe_cf_split(m_p1, [r for r in cf_test if r["model_deck"] == dk]) for dk in DECK_POOL}
    print(f"[R142-Stage2] Pre-probe P1 (held-out CF test): all={probe_p1_all}", flush=True)

    torch.manual_seed(142001)
    rng = random.Random(142001)
    m = a.build_model_from_checkpoint(a.load_checkpoint(P1_PATH)).train()
    m.category_head.yesno_learned_v1.requires_grad_(False)

    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1.2e-4, weight_decay=1e-4)
    epochs = 4
    bs_anchor = 128
    bs_cf = 32
    steps_per_epoch = max(160, min(320, len(anchor_samples) // bs_anchor))
    epoch_logs = []

    for ep in range(1, epochs + 1):
        rng.shuffle(cf_train)
        rng.shuffle(anchor_samples)
        tot_cf = tot_kl = tot_v = 0.0
        for step in range(steps_per_epoch):
            cf_start = (step * bs_cf) % max(1, len(cf_train) - bs_cf)
            cf_b = cf_train[cf_start : cf_start + bs_cf]
            a_start = (step * bs_anchor) % max(1, len(anchor_samples) - bs_anchor)
            a_b = anchor_samples[a_start : a_start + bs_anchor]

            # (1) 3-deck ACT Counterfactual tactical loss
            s_c, c_c, cid_c, cat_c, m_c, yv_c, tac_i, base_i, lbls, w_c = _collate_cf(cf_b)
            lp_c, _, _, _ = m.policy_distribution(s_c, c_c, cid_c, categories=cat_c, mask=m_c, yesno_v1=yv_c)
            r_idx = torch.arange(len(cf_b))
            lp_tac = lp_c[r_idx, tac_i]
            lp_base = lp_c[r_idx, base_i]
            if not (torch.isfinite(lp_tac).all() and torch.isfinite(lp_base).all()):
                raise FloatingPointError("Non-finite log-prob on CF batch")
            logit_diff = lp_tac - lp_base
            bce = F.binary_cross_entropy_with_logits(logit_diff, lbls, reduction="none")
            nll_pos = torch.where(lbls > 0.5, -lp_tac.clamp_min(-20.0), torch.zeros_like(lp_tac))
            loss_cf = ((bce + 0.15 * nll_pos) * w_c).sum() / w_c.sum().clamp_min(1e-8)

            # (2) 3-deck non-ACT P1 KL + Value anchor
            s_a, c_a, cid_a, cat_a, m_a, yv_a, p_a, v_a, w_a = _collate_anchor(a_b)
            lp_a, _, _, _ = m.policy_distribution(s_a, c_a, cid_a, categories=cat_a, mask=m_a, yesno_v1=yv_a)
            loss_kl = strict_kl_loss(lp_a, p_a, m_a, w_a)
            pred_va = m.critic(m.encode_critic_state(s_a)).squeeze(-1)
            loss_v = F.mse_loss(pred_va, v_a)

            loss = 1.0 * loss_cf + 3.0 * loss_kl + 1.0 * loss_v
            assert torch.isfinite(loss), f"non-finite loss: cf={loss_cf} kl={loss_kl} v={loss_v}"
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt.step()

            tot_cf += float(loss_cf.item())
            tot_kl += float(loss_kl.item())
            tot_v += float(loss_v.item())

        m.eval()
        ep_probe = probe_cf_split(m, cf_test)
        m.train()
        row = {
            "epoch": ep,
            "steps": steps_per_epoch,
            "loss_cf": round(tot_cf / steps_per_epoch, 4),
            "loss_kl": round(tot_kl / steps_per_epoch, 5),
            "loss_v": round(tot_v / steps_per_epoch, 5),
            "test_probe": ep_probe,
        }
        epoch_logs.append(row)
        print(
            f"  [Epoch {ep}/{epochs}] cf={row['loss_cf']} kl={row['loss_kl']} "
            f"| test pos_p={ep_probe['pos']['mean_p_tac']} neg_p={ep_probe['neg']['mean_p_tac']} gap={ep_probe.get('pos_minus_neg_p_tac')}",
            flush=True,
        )

    m.eval()
    dest = out_dir / "r142_v2_D1.pt"
    payload = ppo.build_ppo_checkpoint_payload(
        m, deck_signature=pool_sig, deck_pool=list(DECK_POOL),
        save_metadata=None, formal_save=False,
    )
    ppo.atomic_save_checkpoint(payload, dest)
    d1_sha = sha(dest)

    r113_data = load_manifests(["r113/shared/data"])
    r129_val = load_r129_val()
    c_eval = eval_critic(m, r113_data, r129_val)
    probe_d1_all = probe_cf_split(m, cf_test)
    probe_d1_deck = {dk: probe_cf_split(m, [r for r in cf_test if r["model_deck"] == dk]) for dk in DECK_POOL}
    print(f"[R142-Stage2] Saved D1 sha={d1_sha[:16]}... R113_EV={c_eval['r113_512ep_term']['all']['ev']}", flush=True)

    # Immediate 576-pair dev holdout (B3, A2, P1, D1)
    ho_dev = run_holdout_3x3_576(
        [("B3", B3_PATH, B3_SHA), ("A2", A2_PATH, A2_SHA), ("P1", P1_PATH, P1_SHA), ("D1", dest, d1_sha)],
        out_dir, 193950000, file_prefix="holdout576_dev_D1",
    )
    gate_reasons = []
    p1_overall = ho_dev["models"]["P1"]["overall"]["wr"]
    d1_overall = ho_dev["models"]["D1"]["overall"]["wr"]
    if d1_overall < p1_overall - 0.01:
        gate_reasons.append(f"overall_regression: D1={d1_overall:.4f} < P1={p1_overall:.4f}")
    for dk in DECK_POOL:
        p1_dk = ho_dev["models"]["P1"][f"{dk}_all"]["wr"]
        d1_dk = ho_dev["models"]["D1"][f"{dk}_all"]["wr"]
        if d1_dk < p1_dk - 0.05:
            gate_reasons.append(f"{dk}_regression: D1={d1_dk:.4f} < P1={p1_dk:.4f}")
    gate_decision = {
        "candidate_tag": "D1",
        "candidate_checkpoint": str(dest),
        "candidate_sha256": d1_sha,
        "parent_sha256": P1_SHA,
        "admitted_for_downstream_ppo": len(gate_reasons) == 0,
        "rejection_reasons": gate_reasons,
    }
    (out_dir / "gate_decision.json").write_text(json.dumps(gate_decision, indent=2) + "\n", encoding="utf-8")

    summ = {
        "parent_checkpoint": str(P1_PATH),
        "parent_sha256": P1_SHA,
        "output_checkpoint": str(dest),
        "output_sha256": d1_sha,
        "deck_pool": DECK_POOL,
        "deck_signature": pool_sig,
        "cf_train_n": len(cf_train),
        "cf_train_pos": n_pos_tr,
        "cf_train_neg": n_neg_tr,
        "cf_test_n": len(cf_test),
        "anchor_frames": len(anchor_samples),
        "probe_p1_all": probe_p1_all,
        "probe_p1_deck": probe_p1_deck,
        "probe_d1_all": probe_d1_all,
        "probe_d1_deck": probe_d1_deck,
        "epoch_logs": epoch_logs,
        "post_anchor_critic_r113": c_eval["r113_512ep_term"]["all"],
        "holdout576_dev": ho_dev,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "r142_stage2_summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
    print(f"=== R142 STAGE 2 3-DECK TACTICAL ANCHOR COMPLETE in {summ['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
