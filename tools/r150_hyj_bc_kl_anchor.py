"""WS-AI R150 Stage 1: 4-Deck Zero-Forgetting hyj BC + Old-3-Deck KL Anchor (P1 -> V3_H0).

1. Warm-starts ArenaNetV3 from R141_v2_P1 with lossless extra_vocab expansion (79 -> 101 cards).
2. Collects 256 balanced hyj teacher episodes (hyj vs hyj/tuizi/xingta/airen_v2, seeds 197210001..197210256)
   and 144 old-3-deck frozen P1 KL anchor episodes (seeds 197220001..197220144).
3. Trains Actor only (Critic frozen, card_id_dropout_p=0.25 during BC, reset to 0.0 on save) with
   strong strict_kl_loss on old 3 decks (2x weight on airen_v2 main_action frames to protect use_act!).
4. Saves r150_v3_H0.pt (network_version=3, 4-deck pool & signature) and evaluates offline hyj Top-1 & old-3-deck KL.
"""
from collections import Counter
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
import torch.nn.functional as F

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONUTF8"] = "1"
os.environ["WS_GAME_ROOT"] = r"D:\CyberWS CH-0.7"
torch.set_num_threads(1)

REPO = Path(__file__).resolve().parent.parent
BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
R150 = BASE / "r150"
P1_PATH = BASE / "r141" / "ppo_from_C1" / "r139_v2_P1.pt"
P1_SHA = "255081da0c0770771ca124f0fb6248e9254fe6f5e154dd948085eedf9e7bba61"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import players  # noqa: E402
import training_gate as g  # noqa: E402
import r139_3deck_ppo as r139  # noqa: E402
from r141_tactical_anchor import strict_kl_loss  # noqa: E402

SEEN_3 = ["tuizi", "xingta", "airen_v2"]
DECK_POOL_4 = ["tuizi", "xingta", "airen_v2", "hyj"]
SCOPE = {"level", "clock", "main_action", "climax_play", "attack_choice", "attack_mode", "yesno", "choose"}

_DB = None
_DECKS = None
_REF = None
_VOCAB_MAP = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compute_4deck_signature() -> str:
    root = Path(os.environ["WS_GAME_ROOT"])
    db = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    decks = a.load_decks(db, root, DECK_POOL_4)
    sigs = [(name, a.deck_fingerprint(db, deck)) for name, deck in decks.items()]
    return hashlib.sha256(repr(sigs).encode("utf-8")).hexdigest()


def _init_worker(full_vocab: list[str]):
    global _DB, _DECKS, _REF, _VOCAB_MAP
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL_4)
    assert sha(P1_PATH) == P1_SHA
    _REF = a.build_model_from_checkpoint(a.load_checkpoint(P1_PATH)).eval().requires_grad_(False)
    _VOCAB_MAP = {cid: i + 1 for i, cid in enumerate(full_vocab)}


def _collect_hyj_teacher(spec):
    ep_seed, pair, seat, first = spec
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=ep_seed)
    gs.moves = []
    eng = g.StrictEngine(gs, ep_seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = False
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r150-hyj-{ep_seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *row: None
    h = players.HeuristicDriver(eng)
    game = eng.play_game(first_player=first - 1)
    req = next(game)
    rows = []
    step = 0
    while req is not None and step < 2048:
        p, t = req["p"], req["t"]
        ans = h.answer(req)
        if p == seat and t in SCOPE and not (t == "choose" and g.choose_teacher_reason(eng, req)):
            actions = a.enumerate_actions(eng, req)
            if len(actions) >= 2:
                idx = next((i for i, act in enumerate(actions) if act.answer == ans), None)
                if idx is not None:
                    s, c = a.observe(eng, req, actions, action_encoding=2, feature_schema_version=2)
                    ids = [_VOCAB_MAP.get((x.card or {}).get("id"), 0) for x in actions]
                    cats = a.action_categories(t, actions)
                    yn_v1 = a.yn.live(_REF, eng, req)
                    rows.append({
                        "t": t, "s": s.numpy(), "c": c.numpy(),
                        "ids": ids, "cats": cats, "yn_v1": yn_v1, "idx": idx,
                    })
        eng.rows.append({"seq": step})
        try:
            req = game.send(ans)
        except StopIteration:
            req = None
        step += 1
    return rows


@torch.inference_mode()
def _collect_seen3_kl(spec):
    ep_seed, pair, seat, first = spec
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=ep_seed)
    gs.moves = []
    eng = g.StrictEngine(gs, ep_seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = False
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r150-kl-{ep_seed}"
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
    rows = []
    step = 0
    while req is not None and step < 2048:
        p, t = req["p"], req["t"]
        if p == seat and t in SCOPE and not (t == "choose" and g.choose_teacher_reason(eng, req)):
            actions = a.enumerate_actions(eng, req)
            if len(actions) >= 2:
                s, c = a.observe(eng, req, actions, action_encoding=2, feature_schema_version=2)
                ids = [_VOCAB_MAP.get((x.card or {}).get("id"), 0) for x in actions]
                cats = a.action_categories(t, actions)
                yn_v1 = a.yn.live(_REF, eng, req)
                lp, _, _, _ = _REF.policy_distribution(
                    s.unsqueeze(0), c.unsqueeze(0),
                    torch.tensor([ids], dtype=torch.long),
                    categories=torch.tensor([cats], dtype=torch.long),
                    mask=torch.ones(1, len(actions), dtype=torch.bool),
                    yesno_v1=a.yn.batch([yn_v1]),
                )
                has_act = any(x.kind == "use_act" for x in actions)
                w = 2.0 if (pair[seat - 1] == "airen_v2" and has_act) else 1.0
                rows.append({
                    "t": t, "deck": pair[seat - 1], "w": w,
                    "s": s.numpy(), "c": c.numpy(), "ids": ids,
                    "cats": cats, "yn_v1": yn_v1, "ref_probs": lp[0].exp().numpy(),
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
    return rows


def _collate(batch, is_kl: bool):
    B = len(batch)
    max_k = max(len(r["ids"]) for r in batch)
    s = torch.stack([torch.as_tensor(r["s"], dtype=torch.float32) for r in batch])
    c = torch.zeros(B, max_k, a.ACTION_DIM_V2, dtype=torch.float32)
    ids = torch.zeros(B, max_k, dtype=torch.long)
    cats = torch.zeros(B, max_k, dtype=torch.long)
    mask = torch.zeros(B, max_k, dtype=torch.bool)
    yn_v1 = a.yn.batch([r["yn_v1"] for r in batch])
    for i, r in enumerate(batch):
        k = len(r["ids"])
        c[i, :k] = torch.as_tensor(r["c"], dtype=torch.float32)
        ids[i, :k] = torch.tensor(r["ids"], dtype=torch.long)
        cats[i, :k] = torch.tensor(r["cats"], dtype=torch.long)
        mask[i, :k] = True
    if not is_kl:
        tgt = torch.tensor([r["idx"] for r in batch], dtype=torch.long)
        return s, c, ids, cats, mask, yn_v1, tgt
    p_ref = torch.zeros(B, max_k, dtype=torch.float32)
    w = torch.tensor([r["w"] for r in batch], dtype=torch.float32)
    for i, r in enumerate(batch):
        k = len(r["ids"])
        p_ref[i, :k] = torch.as_tensor(r["ref_probs"], dtype=torch.float32)
    return s, c, ids, cats, mask, yn_v1, p_ref, w


@torch.inference_mode()
def _eval_bc(model, rows):
    model.eval()
    tot_nll, tot_ok, tot_n, ch_ok, ch_n = 0.0, 0, 0, 0, 0
    for start in range(0, len(rows), 128):
        batch = rows[start:start + 128]
        s, c, ids, cats, mask, yn_v1, tgt = _collate(batch, is_kl=False)
        lp, _, _, _ = model.policy_distribution(s, c, ids, categories=cats, mask=mask, yesno_v1=yn_v1)
        tot_nll += F.nll_loss(lp, tgt, reduction="sum").item()
        pred = lp.argmax(dim=1)
        tot_ok += int((pred == tgt).sum().item())
        tot_n += len(batch)
        for i, r in enumerate(batch):
            if r["t"] == "choose":
                ch_n += 1
                if int(pred[i].item()) == int(tgt[i].item()):
                    ch_ok += 1
    return {
        "n": tot_n, "nll": round(tot_nll / max(1, tot_n), 4),
        "top1": round(tot_ok / max(1, tot_n), 4),
        "choose_acc": round(ch_ok / max(1, ch_n), 4) if ch_n else None,
    }


@torch.inference_mode()
def _eval_kl(model, rows):
    model.eval()
    vals = []
    for start in range(0, len(rows), 128):
        batch = rows[start:start + 128]
        s, c, ids, cats, mask, yn_v1, p_ref, w = _collate(batch, is_kl=True)
        lp, _, _, _ = model.policy_distribution(s, c, ids, categories=cats, mask=mask, yesno_v1=yn_v1)
        vals.append(float(strict_kl_loss(lp, p_ref, mask, torch.ones_like(w)).item()))
    return round(sum(vals) / max(1, len(vals)), 6)


def main():
    t0 = time.perf_counter()
    assert sha(P1_PATH) == P1_SHA
    out_dir = R150 / "stage1_hyj_anchor"
    out_dir.mkdir(parents=True, exist_ok=False)

    r139.verify_disjoint_seed_sets({
        "dev_holdout": set(range(193950001, 193950577)),
        "confirm_holdout": set(range(194400001, 194400577)),
        "r150_hyj_bc": set(range(197210001, 197210257)),
        "r150_seen3_kl": set(range(197220001, 197220145)),
        "r150_4deck_holdout": set(range(197400001, 197400513)),
    })

    ckpt_p1 = a.load_checkpoint(P1_PATH)
    old_vocab = list(ckpt_p1["card_vocab"])
    hyj_cards = sorted(set(l.strip() for l in (REPO / "decks/ch07/hyj.txt").read_text(encoding="utf-8").splitlines() if l.strip()))
    added = [c for c in hyj_cards if c not in set(old_vocab)]
    full_vocab = old_vocab + added
    pool_sig_4 = compute_4deck_signature()
    print(f"[R150-S1] Vocab expansion: {len(old_vocab)} -> {len(full_vocab)} (+{len(added)} hyj cards)", flush=True)

    # 256 hyj episodes (224 train / 32 val) + 144 old-3-deck KL anchor episodes (126 train / 18 val)
    hyj_specs = []
    idx = 0
    for rep in range(16):
        for opp in DECK_POOL_4:
            for seat in (1, 2):
                for first in (1, 2):
                    idx += 1
                    hyj_specs.append((197210000 + idx, ["hyj", opp] if seat == 1 else [opp, "hyj"], seat, first))
    assert len(hyj_specs) == 256

    seen_pairs = [[d1, d2] for d1 in SEEN_3 for d2 in SEEN_3]
    kl_specs = []
    k_idx = 0
    for rep in range(4):
        for pair in seen_pairs:
            for seat in (1, 2):
                for first in (1, 2):
                    k_idx += 1
                    kl_specs.append((197220000 + k_idx, pair, seat, first))
    assert len(kl_specs) == 144

    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(full_vocab,)) as pool:
        hyj_ep_rows = list(pool.map(_collect_hyj_teacher, hyj_specs, chunksize=4))
        kl_ep_rows = list(pool.map(_collect_seen3_kl, kl_specs, chunksize=4))

    hyj_train = [r for ep in hyj_ep_rows[:224] for r in ep]
    hyj_val = [r for ep in hyj_ep_rows[224:] for r in ep]
    kl_train = [r for ep in kl_ep_rows[:126] for r in ep]
    kl_val = [r for ep in kl_ep_rows[126:] for r in ep]
    print(f"[R150-S1] Collected hyj_train={len(hyj_train)}, hyj_val={len(hyj_val)}, kl_train={len(kl_train)}, kl_val={len(kl_val)} in {time.perf_counter()-t0:.1f}s", flush=True)

    # Warm-start ArenaNetV3 with lossless vocab expansion & card_id_dropout_p=0.25 during BC
    torch.manual_seed(150001)
    rng = random.Random(150001)
    model = a.ArenaNetV3.from_v2_checkpoint(ckpt_p1, card_id_dropout_p=0.25, extra_vocab=added)
    for name, p in model.named_parameters():
        if name.startswith(("critic_encoder.", "critic.")):
            p.requires_grad_(False)
    actor_params = [p for p in model.parameters() if p.requires_grad]

    pre_hyj = _eval_bc(model, hyj_val)
    pre_kl = _eval_kl(model, kl_val)
    print(f"[R150-S1] Pre-anchor hyj_val={pre_hyj} seen3_kl={pre_kl}", flush=True)

    opt = torch.optim.AdamW(actor_params, lr=2.5e-4, weight_decay=1e-4)
    n_steps = 450
    bc_bs = 64
    kl_bs = 64
    kl_coef = 3.0
    model.train()
    for step in range(1, n_steps + 1):
        bc_batch = rng.sample(hyj_train, bc_bs)
        kl_batch = rng.sample(kl_train, kl_bs)
        s_b, c_b, ids_b, cats_b, m_b, yn_b, tgt_b = _collate(bc_batch, is_kl=False)
        s_k, c_k, ids_k, cats_k, m_k, yn_k, pref_k, w_k = _collate(kl_batch, is_kl=True)
        opt.zero_grad()
        lp_b, _, _, _ = model.policy_distribution(s_b, c_b, ids_b, categories=cats_b, mask=m_b, yesno_v1=yn_b)
        loss_bc = F.nll_loss(lp_b, tgt_b)
        lp_k, _, _, _ = model.policy_distribution(s_k, c_k, ids_k, categories=cats_k, mask=m_k, yesno_v1=yn_k)
        loss_kl = strict_kl_loss(lp_k, pref_k, m_k, w_k)
        loss = loss_bc + kl_coef * loss_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
        opt.step()
        if step % 90 == 0 or step == n_steps:
            print(f"  step {step:3d}/{n_steps}: loss_bc={loss_bc.item():.4f} loss_kl={loss_kl.item():.5f}", flush=True)

    model.card_id_dropout_p = 0.0
    model.eval()
    post_hyj = _eval_bc(model, hyj_val)
    post_kl = _eval_kl(model, kl_val)
    print(f"[R150-S1] Post-anchor hyj_val={post_hyj} seen3_kl={post_kl}", flush=True)

    h0_path = out_dir / "r150_v3_H0.pt"
    ckpt_h0 = copy.deepcopy(ckpt_p1)
    ckpt_h0["network_version"] = 3
    ckpt_h0["d_model"] = a.ArenaNetV3.width
    ckpt_h0["card_vocab"] = full_vocab
    ckpt_h0["deck_pool"] = DECK_POOL_4
    ckpt_h0["deck_signature"] = pool_sig_4
    ckpt_h0["parent_sha256"] = P1_SHA
    ckpt_h0["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(ckpt_h0, h0_path)
    h0_sha = sha(h0_path)
    reloaded = a.build_model_from_checkpoint(a.load_checkpoint(h0_path))
    assert isinstance(reloaded, a.ArenaNetV3) and len(reloaded.card_vocab) == len(full_vocab)

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "parent_sha256": P1_SHA,
        "output_checkpoint": str(h0_path),
        "output_sha256": h0_sha,
        "vocab_size": len(full_vocab),
        "added_hyj_cards": len(added),
        "deck_pool": DECK_POOL_4,
        "deck_signature": pool_sig_4,
        "pre_hyj_val": pre_hyj,
        "post_hyj_val": post_hyj,
        "pre_seen3_kl": pre_kl,
        "post_seen3_kl": post_kl,
    }
    (out_dir / "stage1_hyj_anchor_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== R150 STAGE 1 (4-DECK V3_H0 ANCHOR) COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
