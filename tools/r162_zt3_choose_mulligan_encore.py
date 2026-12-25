"""WS-AI R162 Stage 1: Joint choose + mulligan + encore decoupled training (R160_v3_ZT2 -> R162_v3_ZT3).

Diagnostic on R160_v3_ZT2 proved:
- mulligan, encore, slot_place, deck_reorder, counter, multi, number already match or beat teacher.
- The sole remaining bottleneck in 100% ZERO_TEACHER_SCOPE (and a +9.4 pp upside in Standard scope)
  is `choose` (SearchDeck / SearchWaitingRoom / SearchLocationForTargets / Pay: select a card / Discard),
  which disagreed with tactical HeuristicDriver on 66.7% (404/606) of decisions.

Trains ONLY group_adapters.4 (encore/yesno) and group_adapters.5 (choose/mulligan/level) from R160_v3_ZT2
while freezing shared backbone + adapters 0,1,2,3 (verified exact 0.0 drift!).
Evaluates on BOTH 8x8 512-pair and Old 3x3 576-pair holdouts in BOTH 100% ZERO_TEACHER_SCOPE (fb=0)
and Standard scope, and writes gate_decision.json.
"""
from collections import Counter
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
R162 = BASE / "r162" / "zt3_choose_mulligan_encore"
PARENT_PATH = BASE / "r160" / "zero_teacher_zt2" / "r160_v3_ZT2.pt"
PARENT_SHA = "3f713c80c64f2622bfb03c375b562d16f773220326df9792352a1cf27ec17db4"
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
_F2_MODEL = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _init_worker():
    global _DB, _DECKS, _MODEL, _F2_MODEL
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL)
    assert sha(PARENT_PATH) == PARENT_SHA
    assert sha(F2_PATH) == F2_SHA
    _MODEL = a.build_model_from_checkpoint(a.load_checkpoint(PARENT_PATH)).eval().requires_grad_(False)
    _F2_MODEL = a.build_model_from_checkpoint(a.load_checkpoint(F2_PATH)).eval().requires_grad_(False)


@torch.inference_mode()
def _collect_episode(spec):
    """Collect choose (tactical teacher targets), mulligan, encore, and KL anchors (level + non-encore yesno)."""
    seed, pair, seat, first = spec
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = True
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r162-zt3-{seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *row: None
    learner = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(seed), record=False, model_decisions=a.ZERO_TEACHER_SCOPE)
    opp = players.HeuristicDriver(eng)
    aux = players.HeuristicDriver(eng)
    game = eng.play_game(first_player=first - 1)
    req = next(game)
    step = 0
    choose_recs = []
    mull_recs = []
    enc_recs = []
    anc_level = []
    anc_yn = []
    anc_frozen = []
    try:
        while req is not None and step < 2048:
            p = req["p"]
            t = req["t"]
            if p == seat:
                if t == "mulligan":
                    uids = list(req.get("uids") or [])
                    visible = players.uid_map(eng)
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
                            "categories": cats, "target_idx": pos,
                        })
                        remaining.remove(target_orig_i)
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
                            "categories": cats, "target_idx": len(actions) - 1,
                        })
                elif t == "encore":
                    actions = [
                        a.Action(False, skip=True, kind="decline", amount=0),
                        a.Action(True, kind="accept", amount=1),
                    ]
                    sub_req = dict(req, t="yesno", amt=1, opt=1)
                    s, c_t = a.observe(eng, sub_req, actions, action_encoding=2, feature_schema_version=2)
                    ids = torch.zeros(2, dtype=torch.long)
                    cats = a.action_categories("yesno", actions)
                    pl = eng.gs.players[seat - 1]
                    uid = req.get("uid")
                    visible = players.uid_map(eng)
                    card_obj = visible[uid].card if uid in visible else None
                    should_enc = (
                        card_obj is not None
                        and card_obj.level >= 2
                        and pl.stock.size >= 5
                        and pl.hand.size <= 3
                    )
                    yn_feat = a.yn.live(_MODEL, eng, sub_req)
                    enc_recs.append({
                        "state": s.numpy(), "candidates": c_t.numpy(), "card_ids": ids.numpy(),
                        "categories": cats, "target_idx": 1 if should_enc else 0,
                        "yn_feat": yn_feat,
                    })
                elif t == "choose" and req.get("amt", 1) == 1:
                    actions = a.enumerate_actions(eng, req)
                    if len(actions) > 1:
                        h_ans = aux.answer(req)
                        t_idx = next((i for i, act in enumerate(actions) if act.answer == h_ans), None)
                        if t_idx is not None:
                            s, c_t = a.observe(eng, req, actions, action_encoding=2, feature_schema_version=2)
                            ids = torch.tensor([_MODEL.card_lookup.get((x.card or {}).get("id"), 0) for x in actions], dtype=torch.long)
                            cats = a.action_categories("choose", actions)
                            choose_recs.append({
                                "state": s.numpy(), "candidates": c_t.numpy(), "card_ids": ids.numpy(),
                                "categories": cats, "target_idx": t_idx, "deck": pair[seat - 1],
                            })
                elif t == "level":
                    actions = a.enumerate_actions(eng, req)
                    if len(actions) > 1 and len(anc_level) < 8:
                        s, c_t = a.observe(eng, req, actions, action_encoding=2, feature_schema_version=2)
                        ids = torch.tensor([_MODEL.card_lookup.get((x.card or {}).get("id"), 0) for x in actions], dtype=torch.long)
                        cats = a.action_categories(t, actions)
                        # Anchor level directly to F2 (which holds R156 level_color fix + 70.49% 3x3!)
                        lp, _, _, _ = _F2_MODEL.policy_distribution(
                            s.unsqueeze(0), c_t.unsqueeze(0), ids.unsqueeze(0),
                            categories=torch.tensor([cats], dtype=torch.long),
                            mask=torch.ones((1, len(actions)), dtype=torch.bool),
                        )
                        anc_level.append({
                            "state": s.numpy(), "candidates": c_t.numpy(), "card_ids": ids.numpy(),
                            "categories": cats, "p_ref": lp[0].exp().numpy(),
                        })
                elif t == "yesno":
                    actions = a.enumerate_actions(eng, req)
                    if len(actions) > 1 and len(anc_yn) < 10:
                        s, c_t = a.observe(eng, req, actions, action_encoding=2, feature_schema_version=2)
                        ids = torch.tensor([_MODEL.card_lookup.get((x.card or {}).get("id"), 0) for x in actions], dtype=torch.long)
                        cats = a.action_categories(t, actions)
                        yn_feat = a.yn.live(_F2_MODEL, eng, req)
                        lp, _, _, _ = _F2_MODEL.policy_distribution(
                            s.unsqueeze(0), c_t.unsqueeze(0), ids.unsqueeze(0),
                            categories=torch.tensor([cats], dtype=torch.long),
                            mask=torch.ones((1, len(actions)), dtype=torch.bool),
                            yesno_v1=a.yn.batch([yn_feat]),
                        )
                        anc_yn.append({
                            "state": s.numpy(), "candidates": c_t.numpy(), "card_ids": ids.numpy(),
                            "categories": cats, "p_ref": lp[0].exp().numpy(),
                            "yn_feat": yn_feat,
                        })
                elif t in ("main_action", "clock", "climax_play", "attack_choice", "attack_mode") and len(anc_frozen) < 6:
                    actions = a.enumerate_actions(eng, req)
                    if len(actions) > 1:
                        s, c_t = a.observe(eng, req, actions, action_encoding=2, feature_schema_version=2)
                        ids = torch.tensor([_MODEL.card_lookup.get((x.card or {}).get("id"), 0) for x in actions], dtype=torch.long)
                        cats = a.action_categories(t, actions)
                        lp, _, _, _ = _MODEL.policy_distribution(
                            s.unsqueeze(0), c_t.unsqueeze(0), ids.unsqueeze(0),
                            categories=torch.tensor([cats], dtype=torch.long),
                            mask=torch.ones((1, len(actions)), dtype=torch.bool),
                        )
                        anc_frozen.append({
                            "state": s.numpy(), "candidates": c_t.numpy(), "card_ids": ids.numpy(),
                            "categories": cats, "lp_ref": lp[0].numpy(),
                        })
                ans = learner.answer(req)
            else:
                ans = opp.answer(req)
            req = game.send(ans)
            step += 1
    except StopIteration:
        pass
    return choose_recs, mull_recs, enc_recs, anc_level, anc_yn, anc_frozen


def _eval_batch(model, batch):
    B = len(batch)
    max_a = max(len(x["categories"]) for x in batch)
    s_dim = batch[0]["state"].shape[0]
    c_dim = batch[0]["candidates"].shape[1]
    states = torch.zeros((B, s_dim), dtype=torch.float32)
    cands = torch.zeros((B, max_a, c_dim), dtype=torch.float32)
    ids = torch.zeros((B, max_a), dtype=torch.long)
    cats = torch.zeros((B, max_a), dtype=torch.long)
    mask = torch.zeros((B, max_a), dtype=torch.bool)
    for i, x in enumerate(batch):
        na = len(x["categories"])
        states[i] = torch.from_numpy(x["state"])
        cands[i, :na] = torch.from_numpy(x["candidates"])
        ids[i, :na] = torch.from_numpy(x["card_ids"])
        cats[i, :na] = torch.tensor(x["categories"], dtype=torch.long)
        mask[i, :na] = True
    yn_v1 = a.yn.batch([x.get("yn_feat") for x in batch])
    logp, _, _, _ = model.policy_distribution(states, cands, ids, categories=cats, mask=mask, yesno_v1=yn_v1)
    return logp, mask


def main():
    t0 = time.time()
    R162.mkdir(parents=True, exist_ok=True)
    assert sha(PARENT_PATH) == PARENT_SHA
    assert sha(F2_PATH) == F2_SHA

    # Disjoint seed range: 196210001..196210384 (384 8x8 episodes, extra weight on hyj/gay/mxd/8yfc)
    specs = []
    idx = 0
    for r in range(6):
        for i in range(8):
            for j in range(8):
                idx += 1
                specs.append((196210000 + idx, (DECK_POOL[i], DECK_POOL[j]), 1 if idx % 2 else 2, 1 if (idx // 2) % 2 else 2))

    print(f"[R162-ZT3] Collecting choose + mulligan + encore + anchor data from {len(specs)} 8x8 episodes...", flush=True)
    choose_recs, mull_recs, enc_recs, anc_level, anc_yn, anc_frozen = [], [], [], [], [], []
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as ex:
        for ch, mu, en, al, ay, af in ex.map(_collect_episode, specs):
            choose_recs.extend(ch)
            mull_recs.extend(mu)
            enc_recs.extend(en)
            anc_level.extend(al)
            anc_yn.extend(ay)
            if len(anc_frozen) < 160:
                anc_frozen.extend(af)

    print(f"[R162-ZT3] Collected: choose={len(choose_recs)}, mull={len(mull_recs)}, enc={len(enc_recs)}, "
          f"anc_level={len(anc_level)}, anc_yn={len(anc_yn)}, anc_frozen={len(anc_frozen)}", flush=True)

    ckpt = a.load_checkpoint(PARENT_PATH)
    model = a.build_model_from_checkpoint(ckpt)
    for p in model.parameters():
        p.requires_grad_(False)
    trainable = []
    for name, p in model.named_parameters():
        if name.startswith("group_adapters.4.") or name.startswith("group_adapters.5."):
            p.requires_grad_(True)
            trainable.append(p)
    assert len(trainable) > 0
    opt = torch.optim.Adam(trainable, lr=8e-4, weight_decay=1e-5)

    rng = random.Random(16203)
    model.train()
    steps = 500
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        # Choose (main bottleneck: 64 batch)
        b_ch = rng.sample(choose_recs, min(64, len(choose_recs)))
        lp_ch, _ = _eval_batch(model, b_ch)
        t_ch = torch.tensor([x["target_idx"] for x in b_ch], dtype=torch.long)
        loss_ch = torch.nn.functional.nll_loss(lp_ch, t_ch)

        # Mulligan (keep sharp: 32 batch)
        b_mu = rng.sample(mull_recs, min(32, len(mull_recs)))
        lp_mu, _ = _eval_batch(model, b_mu)
        t_mu = torch.tensor([x["target_idx"] for x in b_mu], dtype=torch.long)
        loss_mu = torch.nn.functional.nll_loss(lp_mu, t_mu)

        # Encore (keep sharp: 32 batch)
        b_en = rng.sample(enc_recs, min(32, len(enc_recs)))
        lp_en, _ = _eval_batch(model, b_en)
        t_en = torch.tensor([x["target_idx"] for x in b_en], dtype=torch.long)
        loss_en = torch.nn.functional.nll_loss(lp_en, t_en)

        # KL anchors on level (to F2) and non-encore yesno (to F2)
        b_lv = rng.sample(anc_level, min(32, len(anc_level)))
        lp_lv, m_lv = _eval_batch(model, b_lv)
        pref_lv = torch.zeros_like(lp_lv)
        for i, x in enumerate(b_lv):
            pref_lv[i, :len(x["p_ref"])] = torch.from_numpy(x["p_ref"])
        kl_lv = strict_kl_loss(lp_lv, pref_lv, m_lv, torch.ones(len(b_lv)))

        b_yn = rng.sample(anc_yn, min(32, len(anc_yn)))
        lp_yn, m_yn = _eval_batch(model, b_yn)
        pref_yn = torch.zeros_like(lp_yn)
        for i, x in enumerate(b_yn):
            pref_yn[i, :len(x["p_ref"])] = torch.from_numpy(x["p_ref"])
        kl_yn = strict_kl_loss(lp_yn, pref_yn, m_yn, torch.ones(len(b_yn)))

        loss = 1.2 * loss_ch + 0.8 * loss_mu + 0.7 * loss_en + 3.0 * kl_lv + 3.0 * kl_yn
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % 100 == 0 or step == steps:
            print(f"  step {step:3d}/{steps}: ch={loss_ch.item():.4f} mu={loss_mu.item():.4f} "
                  f"en={loss_en.item():.4f} kl_lv={kl_lv.item():.5f} kl_yn={kl_yn.item():.5f}", flush=True)

    model.eval()
    # Verify EXACT 0.0 drift on frozen adapters 0, 1, 2, 3
    max_frozen_drift = 0.0
    with torch.inference_mode():
        for x in anc_frozen:
            lp, _ = _eval_batch(model, [x])
            diff = float((lp[0, :len(x["lp_ref"])] - torch.from_numpy(x["lp_ref"])).abs().max().item())
            if diff > max_frozen_drift:
                max_frozen_drift = diff
    print(f"[R162-ZT3] max_frozen_drift (adapters 0,1,2,3) = {max_frozen_drift}", flush=True)
    assert max_frozen_drift == 0.0, f"Frozen adapters drifted: {max_frozen_drift}"

    out_ckpt = R162 / "r162_v3_ZT3.pt"
    new_ckpt = dict(ckpt)
    new_ckpt["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    new_ckpt["parent_sha256"] = PARENT_SHA
    new_ckpt["r162_meta"] = {
        "train_choose": len(choose_recs), "train_mulligan": len(mull_recs),
        "train_encore": len(enc_recs), "anc_level": len(anc_level), "anc_yn": len(anc_yn),
        "steps": steps, "max_frozen_drift": max_frozen_drift,
    }
    torch.save(new_ckpt, out_ckpt)
    zt3_sha = sha(out_ckpt)
    print(f"[R162-ZT3] Saved {out_ckpt} SHA256={zt3_sha}", flush=True)

    # Dual holdout evaluation: EXACT R156/R158/R160 8x8 512-pair (195390001..512) + 3x3 576-pair (193950001..576)
    ckpt_map = {"F2": str(PARENT_PATH), "ZT1": str(out_ckpt)}
    runs = [("F2_zt", "F2", True), ("ZT1_zt", "ZT1", True), ("F2_std", "F2", False), ("ZT1_std", "ZT1", False)]
    eval_specs_8 = []
    s_i = 0
    for d1 in DECK_POOL:
        for d2 in DECK_POOL:
            for seat in (1, 2):
                for first in (1, 2):
                    for rep in range(2):
                        s_i += 1
                        eval_specs_8.append((195390000 + s_i, [d1, d2], seat, first))
    eval_specs_3 = []
    s_i = 0
    for d1 in OLD_3:
        for d2 in OLD_3:
            for seat in (1, 2):
                for first in (1, 2):
                    for rep in range(16):
                        s_i += 1
                        eval_specs_3.append((193950000 + s_i, [d1, d2], seat, first))

    raw_8 = r160zt.eval_suite(ckpt_map, runs, eval_specs_8, "8x8_512_ZT3")
    raw_3 = r160zt.eval_suite(ckpt_map, runs, eval_specs_3, "3x3_576_ZT3")

    def _relabel(d):
        m = d["models"]
        p = d["paired"]
        return {
            "models": {
                "ZT2_zt": m["F2_zt"],
                "ZT3_zt": m["ZT1_zt"],
                "ZT2_std": m["F2_std"],
                "ZT3_std": m["ZT1_std"],
            },
            "paired": {
                "ZT3_zt_vs_ZT2_zt": p["ZT1_zt_vs_F2_zt"],
                "ZT3_std_vs_ZT2_std": p["ZT1_std_vs_F2_std"],
            },
        }

    res_8 = _relabel(raw_8)
    res_3 = _relabel(raw_3)

    zt3_8_zt = res_8["models"]["ZT3_zt"]["wr"]
    zt2_8_zt = res_8["models"]["ZT2_zt"]["wr"]
    zt3_8_std = res_8["models"]["ZT3_std"]["wr"]
    zt3_3_std = res_3["models"]["ZT3_std"]["wr"]
    admitted = (
        max_frozen_drift == 0.0
        and res_8["models"]["ZT3_zt"]["teacher_fallbacks"] == 0
        and res_3["models"]["ZT3_zt"]["teacher_fallbacks"] == 0
        and zt3_8_zt >= zt2_8_zt + 0.02
        and zt3_8_std >= 0.64
    )

    gate = {
        "candidate": "R162_v3_ZT3",
        "candidate_path": str(out_ckpt),
        "candidate_sha256": zt3_sha,
        "parent_sha256": PARENT_SHA,
        "admitted": admitted,
        "admitted_for_downstream_ppo": admitted,
        "max_frozen_drift": max_frozen_drift,
        "zt3_8x8_zt_wr": zt3_8_zt,
        "zt3_8x8_std_wr": zt3_8_std,
        "zt3_3x3_std_wr": zt3_3_std,
    }
    (R162 / "gate_decision.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")

    summary = {
        "parent_ckpt": str(PARENT_PATH),
        "parent_sha256": PARENT_SHA,
        "zt3_ckpt": str(out_ckpt),
        "zt3_sha256": zt3_sha,
        "max_frozen_drift": max_frozen_drift,
        "admitted": admitted,
        "holdout_8x8_512": res_8,
        "holdout_3x3_576": res_3,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (R162 / "r162_zt3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R162-ZT3] DONE in {time.time() - t0:.1f}s | admitted={admitted} | "
          f"ZT3_zt 8x8={zt3_8_zt:.2%} (vs ZT2 {zt2_8_zt:.2%}) | "
          f"ZT3_std 8x8={zt3_8_std:.2%} | ZT3_std 3x3={zt3_3_std:.2%}", flush=True)


if __name__ == "__main__":
    main()
