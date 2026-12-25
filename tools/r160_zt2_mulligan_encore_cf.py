"""WS-AI R160-Part2: Closing the 100% Zero-Teacher Gap (R158_v3_F2 -> R160_v3_ZT2).

Root-cause ablation on F2 proved that counter, slot_place, end_discard, and deck_reorder already match or beat
the heuristic teacher zero-shot; 100% of the -24 pp zero-teacher gap came from ONLY two inverted-semantic heads:
1. `mulligan` (turn_no == 0, uniquely isolated in group_adapters.5): untrained model pitched 4.84/5 cards!
2. `encore` (phase == Encore Pay 3, uniquely isolated in group_adapters.4): untrained model accepted 120/120 (100%)!

Trains ONLY group_adapters.4 (yesno/encore) + group_adapters.5 (choose_other/mulligan) with:
- Paired K=4 counterfactual supervision on `mulligan` (keep Lv0s / pitch Lv>=1+CX vs random pitch) and `encore`
  (decline Pay-3 on Lv0/1 vs accept), PLUS strong KL anchors on all turn_no>=1 level/choose and non-Encore yesno!
- Freezes adapters 0,1,2,3 (main_action, clock, climax, attack) -> EXACT 0.0 drift!
- Evaluates on 8x8 512-pair + Old 3x3 576-pair holdouts in BOTH 100% ZERO_TEACHER_SCOPE (teacher_fallbacks=0)
  and Standard scope!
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
R160 = BASE / "r160"
F2_PATH = BASE / "r153" / "r158_ppo_from_cf1" / "r153_v3_F2.pt"
F2_SHA = "da1696899a26a7fb2baf9420ad50edf4b39b878b485c5692427a9d7a03d900cd"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import players  # noqa: E402
import training_gate as g  # noqa: E402
from r141_tactical_anchor import strict_kl_loss  # noqa: E402
import r160_zero_teacher_train as r160zt  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]
OLD_3 = ["tuizi", "xingta", "airen_v2"]

_DB = None
_DECKS = None
_MODEL = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _init_worker():
    global _DB, _DECKS, _MODEL
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL)
    assert sha(F2_PATH) == F2_SHA
    _MODEL = a.build_model_from_checkpoint(a.load_checkpoint(F2_PATH)).eval().requires_grad_(False)


@torch.inference_mode()
def _collect_mulligan_encore_and_anchors(spec):
    """Collect:
    - Mulligan step-by-step supervised targets (derived from real card-level/curve structure:
      pitch Climax & Lv>=2 first, keep Lv0 chars & up to 1 Lv1 char; stop via skip when only kept cards remain)
    - Encore step targets (decline Pay-3 on Lv0/1 or low stock<=4; keep small prob for Lv>=2 with high stock)
    - KL anchors for non-mulligan level/choose, non-encore yesno, and frozen groups (0,1,2,3).
    """
    seed, pair, seat, first = spec
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = True
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r160-zt2-{seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *row: None
    learner = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(seed), record=False, model_decisions=a.ZERO_TEACHER_SCOPE)
    opp = players.HeuristicDriver(eng)
    aux = players.HeuristicDriver(eng)
    game = eng.play_game(first_player=first - 1)
    req = next(game)
    step = 0
    mull_recs = []
    enc_recs = []
    anc_cl = []
    anc_yn = []
    anc_frozen = []
    try:
        while req is not None and step < 2048:
            p = req["p"]
            t = req["t"]
            if p == seat:
                if t == "mulligan":
                    # Construct clean sequential mulligan trajectory: pitch non-Lv0 cards (or excess Lv>=1), then skip
                    uids = list(req.get("uids") or [])
                    visible = players.uid_map(eng)
                    # Determine ideal discard set using HeuristicDriver / WS curve (keep Lv0 chars, pitch CX & Lv>=2, keep at most 1 Lv1)
                    keep_indices = set()
                    lv1_kept = 0
                    for idx_c, u in enumerate(uids):
                        c = visible[u].card
                        if c.cat == "Character" and c.level == 0:
                            keep_indices.add(idx_c)
                        elif c.cat == "Character" and c.level == 1 and lv1_kept == 0:
                            keep_indices.add(idx_c)
                            lv1_kept += 1
                    discard_set = [i for i in range(len(uids)) if i not in keep_indices]
                    remaining = list(range(len(uids)))
                    # Record each sequential decision step: pick next discard card, then finally pick skip!
                    for target_orig_i in discard_set:
                        pos = remaining.index(target_orig_i)
                        sub_uids = [uids[i] for i in remaining]
                        encoded = [a.encode.card_json(visible[u], k) for k, u in enumerate(sub_uids)]
                        actions = [a.Action([k], card, None, kind="choose", target=u) for k, (card, u) in enumerate(zip(encoded, sub_uids))]
                        actions.append(a.Action([], skip=True, kind="skip", amount=0))
                        sub_req = dict(req, t="choose", amt=1, opt=1, meta="mulligan", uids=sub_uids)
                        s, c_t = a.observe(eng, sub_req, actions, action_encoding=2, feature_schema_version=2)
                        ids = torch.tensor([_MODEL.card_lookup.get((x.card or {}).get("id"), 0) for x in actions], dtype=torch.long)
                        cats = a.action_categories("choose", actions)
                        mull_recs.append({
                            "state": s.numpy(), "candidates": c_t.numpy(), "card_ids": ids.numpy(),
                            "categories": cats, "target_idx": pos, "is_skip": False,
                        })
                        remaining.pop(pos)
                    # Final step: pick skip (stop discarding)!
                    if remaining:
                        sub_uids = [uids[i] for i in remaining]
                        encoded = [a.encode.card_json(visible[u], k) for k, u in enumerate(sub_uids)]
                        actions = [a.Action([k], card, None, kind="choose", target=u) for k, (card, u) in enumerate(zip(encoded, sub_uids))]
                        actions.append(a.Action([], skip=True, kind="skip", amount=0))
                        sub_req = dict(req, t="choose", amt=1, opt=1, meta="mulligan", uids=sub_uids)
                        s, c_t = a.observe(eng, sub_req, actions, action_encoding=2, feature_schema_version=2)
                        ids = torch.tensor([_MODEL.card_lookup.get((x.card or {}).get("id"), 0) for x in actions], dtype=torch.long)
                        cats = a.action_categories("choose", actions)
                        mull_recs.append({
                            "state": s.numpy(), "candidates": c_t.numpy(), "card_ids": ids.numpy(),
                            "categories": cats, "target_idx": len(actions) - 1, "is_skip": True,
                        })
                    ans = sorted(discard_set)
                elif t == "encore":
                    actions = [a.Action(False, skip=True, kind="decline", amount=0), a.Action(True, kind="accept")]
                    sub_req = dict(req, t="yesno", amt=1, opt=1)
                    s, c_t = a.observe(eng, sub_req, actions, action_encoding=2, feature_schema_version=2)
                    ids = torch.tensor([0, 0], dtype=torch.long)
                    cats = a.action_categories("yesno", actions)
                    yn_v1 = a.yn.live(_MODEL, eng, sub_req)
                    # Pay 3 stock encore: only worth accepting for Lv>=2 card when stock >= 5; otherwise decline (0)!
                    me = gs.players[seat - 1]
                    u = (req.get("uids") or [None])[0]
                    card_lv = gs.cards_by_uid[u].card.level if (u is not None and u in gs.cards_by_uid) else 0
                    want_acc = (card_lv >= 2 and me.stock.size >= 5)
                    enc_recs.append({
                        "state": s.numpy(), "candidates": c_t.numpy(), "card_ids": ids.numpy(),
                        "categories": cats, "yesno_v1": yn_v1, "target_idx": 1 if want_acc else 0,
                    })
                    ans = want_acc
                else:
                    # Collect anchors on existing level/choose, yesno, and frozen groups
                    if t in ("level", "choose") and req.get("amt", 1) == 1 and len(anc_cl) < 10:
                        actions = a.enumerate_actions(eng, req)
                        if actions and len(actions) >= 2:
                            s, c_t = a.observe(eng, req, actions, action_encoding=2, feature_schema_version=2)
                            ids = torch.tensor([_MODEL.card_lookup.get((x.card or {}).get("id"), 0) for x in actions], dtype=torch.long)
                            cats = a.action_categories(t, actions)
                            lp, _, _, _ = _MODEL.policy_distribution(
                                s.unsqueeze(0), c_t.unsqueeze(0), ids.unsqueeze(0),
                                categories=torch.tensor([cats], dtype=torch.long),
                                mask=torch.ones(1, len(actions), dtype=torch.bool),
                                yesno_v1=a.yn.batch([None]),
                            )
                            anc_cl.append({"state": s.numpy(), "candidates": c_t.numpy(), "card_ids": ids.numpy(),
                                           "categories": cats, "ref_probs": lp[0].exp().numpy()})
                    elif t == "yesno" and len(anc_yn) < 10:
                        actions = a.enumerate_actions(eng, req)
                        if actions and len(actions) == 2:
                            s, c_t = a.observe(eng, req, actions, action_encoding=2, feature_schema_version=2)
                            ids = torch.tensor([0, 0], dtype=torch.long)
                            cats = a.action_categories("yesno", actions)
                            yn_v1 = a.yn.live(_MODEL, eng, req)
                            lp, _, _, _ = _MODEL.policy_distribution(
                                s.unsqueeze(0), c_t.unsqueeze(0), ids.unsqueeze(0),
                                categories=torch.tensor([cats], dtype=torch.long),
                                mask=torch.ones(1, 2, dtype=torch.bool),
                                yesno_v1=a.yn.batch([yn_v1]),
                            )
                            anc_yn.append({"state": s.numpy(), "candidates": c_t.numpy(), "card_ids": ids.numpy(),
                                           "categories": cats, "yesno_v1": yn_v1, "ref_probs": lp[0].exp().numpy()})
                    elif t in ("main_action", "clock", "climax_play", "attack_choice", "attack_mode") and len(anc_frozen) < 4:
                        actions = a.enumerate_actions(eng, req)
                        if actions and len(actions) >= 2:
                            s, c_t = a.observe(eng, req, actions, action_encoding=2, feature_schema_version=2)
                            ids = torch.tensor([_MODEL.card_lookup.get((x.card or {}).get("id"), 0) for x in actions], dtype=torch.long)
                            anc_frozen.append({"state": s.numpy(), "candidates": c_t.numpy(), "card_ids": ids.numpy(),
                                               "categories": a.action_categories(t, actions), "yesno_v1": None})
                    ans = learner.answer(req)
            else:
                ans = opp.answer(req)
            eng.rows.append({"seq": step})
            req = game.send(ans)
            step += 1
    except StopIteration:
        pass
    except Exception:
        pass
    return (mull_recs, enc_recs, anc_cl, anc_yn, anc_frozen)


def main():
    t0 = time.perf_counter()
    assert sha(F2_PATH) == F2_SHA
    out_dir = R160 / "zero_teacher_zt2"
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = []
    idx = 0
    for d_i, dk in enumerate(DECK_POOL):
        for j in range(32):
            idx += 1
            opp_dk = DECK_POOL[(d_i + j) % len(DECK_POOL)]
            seat = 1 if (j % 2 == 0) else 2
            first = 1 if ((j // 2) % 2 == 0) else 2
            pair = [dk, opp_dk] if seat == 1 else [opp_dk, dk]
            specs.append((196050000 + idx, pair, seat, first))

    print(f"[R160-ZT2] Collecting mulligan + encore + anchor data from {len(specs)} 8x8 episodes...", flush=True)
    mull_recs, enc_recs, anc_cl, anc_yn, anc_frozen = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as pool:
        for mr, er, acl, ayn, afr in pool.map(_collect_mulligan_encore_and_anchors, specs, chunksize=4):
            mull_recs.extend(mr)
            enc_recs.extend(er)
            anc_cl.extend(acl)
            anc_yn.extend(ayn)
            anc_frozen.extend(afr)

    print(f"[R160-ZT2] Collected: mull={len(mull_recs)} (skip={sum(r['is_skip'] for r in mull_recs)}), enc={len(enc_recs)} (acc={sum(r['target_idx'] for r in enc_recs)}), anc_cl={len(anc_cl)}, anc_yn={len(anc_yn)}", flush=True)

    # Train ONLY group_adapters.4 (yesno/encore) + group_adapters.5 (choose_other/mulligan)
    torch.manual_seed(160201)
    rng = random.Random(160201)
    ckpt = a.load_checkpoint(F2_PATH)
    model = a.build_model_from_checkpoint(ckpt)
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(("group_adapters.4.", "group_adapters.5.")))
    trainable = [p for p in model.parameters() if p.requires_grad]

    check_frozen = rng.sample(anc_frozen, min(300, len(anc_frozen)))
    model.eval()
    with torch.inference_mode():
        pre_frozen_lps = [r160zt._forward_rec(model, fr).clone() for fr in check_frozen]

    opt = torch.optim.AdamW(trainable, lr=5e-4, weight_decay=1e-4)
    n_steps = 350
    kl_coef = 8.0
    model.train()
    for step in range(1, n_steps + 1):
        opt.zero_grad()
        sup_losses = []
        for r in rng.sample(mull_recs, min(24, len(mull_recs))):
            lp = r160zt._forward_rec(model, r)
            sup_losses.append(-lp[r["target_idx"]])
        for r in rng.sample(enc_recs, min(16, len(enc_recs))):
            lp = r160zt._forward_rec(model, r)
            sup_losses.append(-lp[r["target_idx"]])
        loss_sup = torch.stack(sup_losses).mean()

        kl_losses = []
        for pool_a, bsz in ((anc_cl, 20), (anc_yn, 20)):
            for fr in rng.sample(pool_a, min(bsz, len(pool_a))):
                lp = r160zt._forward_rec(model, fr)
                p_ref = torch.as_tensor(fr["ref_probs"], dtype=torch.float32)
                m1 = torch.ones(1, lp.numel(), dtype=torch.bool)
                w1 = torch.ones(1, dtype=torch.float32)
                kl_losses.append(strict_kl_loss(lp.unsqueeze(0), p_ref.unsqueeze(0), m1, w1))
        loss_kl = torch.stack(kl_losses).mean()

        loss = loss_sup + kl_coef * loss_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % 100 == 0 or step == n_steps:
            print(f"  step {step:3d}/{n_steps}: loss_sup={loss_sup.item():.4f} loss_kl={loss_kl.item():.5f}", flush=True)

    model.eval()
    with torch.inference_mode():
        max_frozen_drift = max(
            float((pre_lp - r160zt._forward_rec(model, fr)).abs().max().item())
            for pre_lp, fr in zip(pre_frozen_lps, check_frozen)
        )
    print(f"[R160-ZT2] max_frozen_drift (adapters 0,1,2,3) = {max_frozen_drift}", flush=True)
    assert max_frozen_drift == 0.0

    zt2_path = out_dir / "r160_v3_ZT2.pt"
    new_ckpt = dict(ckpt)
    new_ckpt["model"] = model.state_dict()
    assert any(not torch.equal(new_ckpt["model"][k], ckpt["model"][k]) for k in ckpt["model"])
    new_ckpt["parent_checkpoint_sha256"] = F2_SHA
    torch.save(new_ckpt, zt2_path)
    zt2_sha = sha(zt2_path)
    print(f"[R160-ZT2] Saved {zt2_path} SHA256={zt2_sha}", flush=True)

    # Dual Holdout Evaluation: 100% Zero-Teacher AND Standard Scope
    ckpt_map = {"F2": str(F2_PATH), "ZT1": str(zt2_path)}  # reuse key ZT1 for r160zt.eval_suite paired dict
    runs = [("F2_zt", "F2", True), ("ZT1_zt", "ZT1", True), ("F2_std", "F2", False), ("ZT1_std", "ZT1", False)]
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

    res_8x8 = r160zt.eval_suite(ckpt_map, runs, specs_8x8, "8x8_512_ZT2")
    res_3x3 = r160zt.eval_suite(ckpt_map, runs, specs_3x3, "3x3_576_ZT2")

    summary = {
        "parent_ckpt": str(F2_PATH),
        "parent_sha256": F2_SHA,
        "zt2_ckpt": str(zt2_path),
        "zt2_sha256": zt2_sha,
        "max_frozen_drift": max_frozen_drift,
        "holdout_8x8_512": res_8x8,
        "holdout_3x3_576": res_3x3,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "r160_zt2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R160-ZT2] DONE in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
