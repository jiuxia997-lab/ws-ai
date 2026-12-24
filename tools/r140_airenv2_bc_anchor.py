"""WS-AI R140 Stage 1: Zero-Forgetting airen_v2 BC + B3 KL-Distillation Anchor (B3 -> A0).

Directly targets the R139/R140 diagnostic finding:
- On airen_v2, frozen B3 had 45.9% choose agreement and ~80% yesno/level/main agreement with HeuristicDriver,
  causing pure low-LR on-policy PPO to barely move airen_v2 (+1.04 pp Python, +3.33 pp CH-0.7).
- Here we collect:
  1. 512 HeuristicDriver vs HeuristicDriver games featuring airen_v2 (mirror + cross) -> supervised BC + MC value targets.
  2. 256 B3 self-anchor games on tuizi + xingta -> frozen B3 soft policy distribution (KL distillation) + frozen B3 value
     targets to guarantee ZERO forgetting on seen decks!
- Fine-tunes frozen R136_v2_B3 (keeping category_head.yesno_learned_v1 frozen and exact v2 architecture/vocab)
  into R140_v2_A0, then evaluates A0 vs B3 on the exact R139 576-pair 3x3 Python holdout.
"""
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
import torch.nn.functional as F

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONUTF8"] = "1"
os.environ["WS_GAME_ROOT"] = r"D:\CyberWS CH-0.7"
torch.set_num_threads(1)

REPO = Path(__file__).resolve().parent.parent
TOOLS = REPO / "tools"
BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
R140 = BASE / "r140"

for p in (str(REPO / "trainer" / "sim"), str(TOOLS), str(BASE / "r130")):
    if p not in sys.path:
        sys.path.insert(0, p)

import arena as a  # noqa: E402
import cards  # noqa: E402
import players  # noqa: E402
import ppo_trainer as ppo  # noqa: E402
import training_gate as g  # noqa: E402
import yesno_policy as yn  # noqa: E402
from r139_3deck_ppo import DECK_POOL, B3_PATH, B3_SHA, compute_pool_signature, run_holdout_3x3_576, sha  # noqa: E402
from critic_study_v2 import load_manifests, load_r129_val, eval_critic  # noqa: E402

ALL_DEC = {"clock", "main_action", "attack_choice", "attack_mode", "climax_play", "level", "yesno", "choose"}

_W_DB = None
_W_DECKS = None
_W_B3 = None


def _init_worker():
    global _W_DB, _W_DECKS, _W_B3
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _W_DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _W_DECKS = a.load_decks(_W_DB, root, DECK_POOL)
    _W_B3 = a.build_model_from_checkpoint(a.load_checkpoint(B3_PATH)).eval().requires_grad_(False)


@torch.inference_mode()
def _collect_airen_teacher_game(spec):
    seed, d1, d2 = spec
    gs = g.ObservedState(_W_DB, (_W_DECKS[d1], _W_DECKS[d2]), seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed)
    eng.rows = [{"seq": 0}]
    eng.episode = f"R140-BC-{seed}"
    h = players.HeuristicDriver(eng)
    samples = []
    game = eng.play_game()
    try:
        req = next(game)
        while True:
            p_idx = req["p"]
            p_deck = d1 if p_idx == 1 else d2
            t = req["t"]
            ans = h.answer(req)
            if p_deck == "airen_v2" and t in ALL_DEC:
                acts = a.enumerate_actions(eng, req)
                if acts and len(acts) > 1:
                    h_idx = next((i for i, act in enumerate(acts) if act.answer == ans), None)
                    if h_idx is not None:
                        s, c = a.observe(eng, req, acts, action_encoding=2, feature_schema_version=2)
                        cid = torch.tensor([_W_B3.card_lookup.get((act.card or {}).get("id"), 0) for act in acts], dtype=torch.long)
                        cats = torch.tensor(a.action_categories(t, acts), dtype=torch.long)
                        yv = yn.live(_W_B3, eng, req)
                        samples.append((p_idx, t, s, c, cid, cats, yv, h_idx))
            eng.rows.append({"seq": len(eng.rows)})
            req = game.send(ans)
    except StopIteration:
        pass
    if gs.winner not in (0, 1):
        return []
    win_seat = gs.winner + 1
    out = []
    for p_idx, t, s, c, cid, cats, yv, h_idx in samples:
        ret = 1.0 if p_idx == win_seat else -1.0
        out.append((
            s.numpy(), c.numpy(), cid.numpy(), cats.numpy(),
            yv, h_idx, ret,
        ))
    return out


@torch.inference_mode()
def _collect_seen_anchor_game(spec):
    seed, d1, d2 = spec
    gs = g.ObservedState(_W_DB, (_W_DECKS[d1], _W_DECKS[d2]), seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed)
    eng.rows = [{"seq": 0}]
    eng.episode = f"R140-ANC-{seed}"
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
                cid = torch.tensor([_W_B3.card_lookup.get((act.card or {}).get("id"), 0) for act in acts], dtype=torch.long)
                cats = torch.tensor(a.action_categories(t, acts), dtype=torch.long)
                mask = torch.ones((1, len(acts)), dtype=torch.bool)
                yv = yn.live(_W_B3, eng, req)
                lp, _, _, _ = _W_B3.policy_distribution(
                    s.unsqueeze(0), c.unsqueeze(0), cid.unsqueeze(0),
                    categories=cats.unsqueeze(0), mask=mask, yesno_v1=yn.batch([yv]),
                )
                v = float(_W_B3.critic(_W_B3.encode_critic_state(s.unsqueeze(0))).squeeze().item())
                idx = int(torch.multinomial(lp[0].exp(), 1, generator=rng).item())
                ans = acts[idx].answer
                samples.append((
                    s.numpy(), c.numpy(), cid.numpy(), cats.numpy(),
                    yv, lp[0].exp().numpy(), v,
                ))
            else:
                ans = acts[0].answer if (acts and len(acts) == 1) else h.answer(req)
            eng.rows.append({"seq": len(eng.rows)})
            req = game.send(ans)
    except StopIteration:
        pass
    return samples


def _collate(batch):
    B = len(batch)
    max_n = max(x[1].shape[0] for x in batch)
    c_dim = batch[0][1].shape[1]
    states = torch.stack([torch.from_numpy(x[0]) for x in batch])
    cands = torch.zeros((B, max_n, c_dim), dtype=torch.float32)
    cids = torch.zeros((B, max_n), dtype=torch.long)
    cats = torch.zeros((B, max_n), dtype=torch.long)
    mask = torch.zeros((B, max_n), dtype=torch.bool)
    yvs = yn.batch([x[4] for x in batch])
    for i, x in enumerate(batch):
        n = x[1].shape[0]
        cands[i, :n] = torch.from_numpy(x[1])
        cids[i, :n] = torch.from_numpy(x[2])
        cats[i, :n] = torch.from_numpy(x[3])
        mask[i, :n] = True
    return states, cands, cids, cats, mask, yvs


def main():
    t0 = time.perf_counter()
    assert sha(B3_PATH) == B3_SHA
    out_dir = R140 / "anchor_v3"
    out_dir.mkdir(parents=True, exist_ok=False)
    pool_sig = compute_pool_signature()

    # 1. Collect 512 airen_v2 teacher games (256 mirror + 128 vs tuizi + 128 vs xingta)
    airen_specs = []
    for k in range(256):
        airen_specs.append((194010001 + k, "airen_v2", "airen_v2"))
    for k in range(64):
        airen_specs.append((194011001 + k, "airen_v2", "tuizi"))
        airen_specs.append((194011101 + k, "tuizi", "airen_v2"))
        airen_specs.append((194011201 + k, "airen_v2", "xingta"))
        airen_specs.append((194011301 + k, "xingta", "airen_v2"))

    # 2. Collect 256 B3 seen-deck anchor games (64 each of tuizi/xingta 4 matchups)
    seen_specs = []
    for i, (d1, d2) in enumerate([("tuizi", "tuizi"), ("xingta", "xingta"), ("tuizi", "xingta"), ("xingta", "tuizi")]):
        for k in range(64):
            seen_specs.append((194020001 + i * 100 + k, d1, d2))

    print(f"[R140-Anchor] Collecting {len(airen_specs)} airen_v2 teacher games + {len(seen_specs)} B3 seen-deck anchor games...", flush=True)
    airen_samples, seen_samples = [], []
    with ProcessPoolExecutor(12, initializer=_init_worker) as pool:
        for k, res in enumerate(pool.map(_collect_airen_teacher_game, airen_specs), 1):
            airen_samples.extend(res)
            if k % 128 == 0:
                print(f"  [airen_bc] {k}/{len(airen_specs)} games ({len(airen_samples)} frames, {time.perf_counter()-t0:.1f}s)", flush=True)
        for k, res in enumerate(pool.map(_collect_seen_anchor_game, seen_specs), 1):
            seen_samples.extend(res)
            if k % 128 == 0:
                print(f"  [seen_kl] {k}/{len(seen_specs)} games ({len(seen_samples)} frames, {time.perf_counter()-t0:.1f}s)", flush=True)
    print(f"[R140-Anchor] Collected in {time.perf_counter()-t0:.1f}s: airen_bc={len(airen_samples)} frames, seen_kl={len(seen_samples)} frames", flush=True)

    # 3. Fine-tune B3 -> A0 with Zero-Forgetting KL Anchor (freeze yesno_learned_v1)
    torch.manual_seed(140001)
    rng = random.Random(140001)
    ckpt = a.load_checkpoint(B3_PATH)
    m0 = a.build_model_from_checkpoint(ckpt).eval()
    m = a.build_model_from_checkpoint(ckpt).train()
    m.category_head.yesno_learned_v1.requires_grad_(False)

    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2.5e-4, weight_decay=1e-4)
    epochs = 3
    bs = 128
    epoch_logs = []
    for ep in range(1, epochs + 1):
        rng.shuffle(airen_samples)
        rng.shuffle(seen_samples)
        n_steps = len(airen_samples) // bs
        tot_bc = tot_kl = tot_vc = tot_acc = 0.0
        for step in range(n_steps):
            ab = airen_samples[step * bs : (step + 1) * bs]
            sb_start = (step * bs) % max(1, len(seen_samples) - bs)
            sb = seen_samples[sb_start : sb_start + bs]

            # airen_v2 BC + MC value
            s_a, c_a, cid_a, cat_a, m_a, yv_a = _collate(ab)
            lp_a, _, _, _ = m.policy_distribution(s_a, c_a, cid_a, categories=cat_a, mask=m_a, yesno_v1=yv_a)
            tgt_idx = torch.tensor([x[5] for x in ab], dtype=torch.long)
            tgt_v = torch.tensor([x[6] for x in ab], dtype=torch.float32)
            loss_bc = F.nll_loss(lp_a, tgt_idx)
            pred_va = m.critic(m.encode_critic_state(s_a)).squeeze(-1)
            loss_va = F.mse_loss(pred_va, tgt_v)

            # seen-deck KL distillation + B3 value anchor
            s_s, c_s, cid_s, cat_s, m_s, yv_s = _collate(sb)
            lp_s, _, _, _ = m.policy_distribution(s_s, c_s, cid_s, categories=cat_s, mask=m_s, yesno_v1=yv_s)
            max_ns = lp_s.shape[1]
            p_b3 = torch.zeros((len(sb), max_ns), dtype=torch.float32)
            for i, x in enumerate(sb):
                p_b3[i, :x[5].shape[0]] = torch.from_numpy(x[5])
            active = m_s & (p_b3 > 1e-12) & torch.isfinite(lp_s)
            loss_kl = torch.where(
                active,
                p_b3 * (p_b3.clamp_min(1e-12).log() - lp_s.clamp_min(-50.0)),
                torch.zeros_like(p_b3),
            ).sum(dim=-1).mean()
            pred_vs = m.critic(m.encode_critic_state(s_s)).squeeze(-1)
            b3_vs = torch.tensor([x[6] for x in sb], dtype=torch.float32)
            loss_vs = F.mse_loss(pred_vs, b3_vs)

            loss = loss_bc + 2.0 * loss_kl + 0.25 * loss_va + 1.0 * loss_vs
            assert torch.isfinite(loss), f"non-finite loss: bc={loss_bc} kl={loss_kl} va={loss_va} vs={loss_vs}"
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt.step()

            tot_bc += float(loss_bc.item())
            tot_kl += float(loss_kl.item())
            tot_vc += float(loss_va.item())
            tot_acc += float((lp_a.argmax(dim=-1) == tgt_idx).float().mean().item())

        row = {
            "epoch": ep, "steps": n_steps,
            "airen_bc_nll": round(tot_bc / n_steps, 4),
            "airen_top1_acc": round(tot_acc / n_steps, 4),
            "seen_kl": round(tot_kl / n_steps, 5),
            "airen_mc_mse": round(tot_vc / n_steps, 4),
        }
        epoch_logs.append(row)
        print(f"  [Epoch {ep}/{epochs}] airen_nll={row['airen_bc_nll']} acc={row['airen_top1_acc']:.4f} seen_kl={row['seen_kl']} airen_v_mse={row['airen_mc_mse']}", flush=True)

    m.eval()
    dest = out_dir / "r140_v2_A0.pt"
    payload = ppo.build_ppo_checkpoint_payload(
        m, deck_signature=pool_sig, deck_pool=list(DECK_POOL),
        save_metadata=None,
        formal_save=False,
    )
    ppo.atomic_save_checkpoint(payload, dest)
    a0_sha = sha(dest)

    r113_data = load_manifests(["r113/shared/data"])
    r129_val = load_r129_val()
    c_eval = eval_critic(m, r113_data, r129_val)
    print(f"[R140-Anchor] Saved A0 sha={a0_sha[:16]}... R113_EV={c_eval['r113_512ep_term']['all']['ev']}", flush=True)

    # 4. Immediate 576-pair 3x3 Python holdout (B3 vs A0) on exact R139 seeds
    ho = run_holdout_3x3_576([("B3", B3_PATH, B3_SHA), ("A0", dest, a0_sha)], out_dir, 193950000)

    summ = {
        "parent_sha256": B3_SHA,
        "output_checkpoint": str(dest),
        "output_sha256": a0_sha,
        "deck_pool": DECK_POOL,
        "deck_signature": pool_sig,
        "airen_bc_frames": len(airen_samples),
        "seen_kl_frames": len(seen_samples),
        "epoch_logs": epoch_logs,
        "post_anchor_critic_r113": c_eval["r113_512ep_term"]["all"],
        "holdout576_3x3": ho,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "r140_anchor_summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
    print(f"=== R140 STAGE 1 ANCHOR COMPLETE in {summ['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
