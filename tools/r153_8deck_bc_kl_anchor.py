"""WS-AI R153 Stage 1: 8-Deck Zero-Forgetting 8ytjll+gay BC + Old-6-Deck KL Anchor (V3_S2 -> V3_E0).

1. Expands ArenaNetV3 from R152_v3_S2 (141 vocab) to 8-deck vocab (+8ytjll +gay) with exact 0.0 drift.
2. Builds lossless expanded frozen opponent mirrors (S2_exp, P1_exp) for Stage 2 8x8 matrix PPO.
3. Collects 256 balanced 8ytjll+gay teacher episodes (seeds 199110001..199110256) and 144 old-6-deck
   frozen V3_S2 KL anchor episodes (seeds 199120001..199120144).
4. Trains Actor only (Critic frozen, card_id_dropout_p=0.25 during BC, reset to 0.0 on save) with
   strict_kl_loss on old 6 decks (2x weight on airen_v2/hyj use_act frames).
5. Saves r153_v3_E0.pt (network_version=3, 8-deck pool & signature).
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
R153 = BASE / "r153"
S2_PATH = BASE / "r152" / "ppo_6deck_v3" / "r152_v3_S2.pt"
S2_SHA = "0b3c13acda7f9b120a5066dea6a2af767e2913feeadc8d857e5f4a00ab4d54f7"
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

SEEN_6 = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc"]
NEW_2 = ["8ytjll", "gay"]
DECK_POOL_8 = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]
SCOPE = {"level", "clock", "main_action", "climax_play", "attack_choice", "attack_mode", "yesno", "choose"}

_DB = None
_DECKS = None
_REF = None
_VOCAB_MAP = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compute_8deck_signature() -> str:
    root = Path(os.environ["WS_GAME_ROOT"])
    db = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    decks = a.load_decks(db, root, DECK_POOL_8)
    sigs = [(name, a.deck_fingerprint(db, deck)) for name, deck in decks.items()]
    return hashlib.sha256(repr(sigs).encode("utf-8")).hexdigest()


def _init_worker(full_vocab: list[str]):
    global _DB, _DECKS, _REF, _VOCAB_MAP
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL_8)
    assert sha(S2_PATH) == S2_SHA
    _REF = a.build_model_from_checkpoint(a.load_checkpoint(S2_PATH)).eval().requires_grad_(False)
    _VOCAB_MAP = {cid: i + 1 for i, cid in enumerate(full_vocab)}


def _collect_new_teacher(spec):
    ep_seed, pair, seat, first = spec
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=ep_seed)
    gs.moves = []
    eng = g.StrictEngine(gs, ep_seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = False
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r153-new-{ep_seed}"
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
                        "t": t, "deck": pair[seat - 1], "s": s.numpy(), "c": c.numpy(),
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
def _collect_seen6_kl(spec):
    ep_seed, pair, seat, first = spec
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=ep_seed)
    gs.moves = []
    eng = g.StrictEngine(gs, ep_seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = False
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r153-kl-{ep_seed}"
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
                w = 2.0 if (pair[seat - 1] in ("airen_v2", "hyj") and has_act) else 1.0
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
    tot_nll, tot_ok, tot_n = 0.0, 0, 0
    by_dk = {}
    for start in range(0, len(rows), 128):
        batch = rows[start:start + 128]
        s, c, ids, cats, mask, yn_v1, tgt = _collate(batch, is_kl=False)
        lp, _, _, _ = model.policy_distribution(s, c, ids, categories=cats, mask=mask, yesno_v1=yn_v1)
        tot_nll += F.nll_loss(lp, tgt, reduction="sum").item()
        pred = lp.argmax(dim=1)
        tot_ok += int((pred == tgt).sum().item())
        tot_n += len(batch)
        for i, r in enumerate(batch):
            dk = r["deck"]
            d = by_dk.setdefault(dk, [0, 0])
            d[1] += 1
            if int(pred[i].item()) == int(tgt[i].item()):
                d[0] += 1
    return {
        "n": tot_n, "nll": round(tot_nll / max(1, tot_n), 4),
        "top1": round(tot_ok / max(1, tot_n), 4),
        "by_deck": {dk: round(ok / max(1, n), 4) for dk, (ok, n) in sorted(by_dk.items())},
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


def _save_expanded_mirror(src_path: Path, src_sha: str, full_vocab: list[str], pool_sig: str, dest: Path) -> str:
    assert sha(src_path) == src_sha
    ckpt = a.load_checkpoint(src_path)
    old_vocab = list(ckpt["card_vocab"])
    assert full_vocab[:len(old_vocab)] == old_vocab, f"{src_path.name} vocab prefix mismatch"
    extra = full_vocab[len(old_vocab):]
    m_exp = a.ArenaNetV3.expand_vocab(ckpt, extra_vocab=extra, card_id_dropout_p=0.0).eval()
    out = copy.deepcopy(ckpt)
    out["network_version"] = 3
    out["d_model"] = a.ArenaNetV3.width
    out["card_vocab"] = list(full_vocab)
    out["deck_pool"] = list(DECK_POOL_8)
    out["deck_signature"] = pool_sig
    out["parent_sha256"] = src_sha
    out["model"] = {k: v.detach().cpu() for k, v in m_exp.state_dict().items()}
    torch.save(out, dest)
    reloaded = a.build_model_from_checkpoint(a.load_checkpoint(dest))
    assert isinstance(reloaded, a.ArenaNetV3) and list(reloaded.card_vocab) == full_vocab
    return sha(dest)


def main():
    t0 = time.perf_counter()
    assert sha(S2_PATH) == S2_SHA
    out_dir = R153 / "stage1_8deck_anchor"
    out_dir.mkdir(parents=True, exist_ok=False)

    r139.verify_disjoint_seed_sets({
        "dev_holdout": set(range(193950001, 193950577)),
        "confirm_holdout": set(range(194400001, 194400577)),
        "r152_6deck_holdout": set(range(198400001, 198400577)),
        "r153_new2_bc": set(range(199110001, 199110257)),
        "r153_seen6_kl": set(range(199120001, 199120145)),
        "r153_8deck_holdout": set(range(199400001, 199400513)),
    })

    ckpt_s2 = a.load_checkpoint(S2_PATH)
    old_vocab = list(ckpt_s2["card_vocab"])
    new_cards = []
    for dk in NEW_2:
        cards_dk = sorted(set(l.strip() for l in (REPO / f"decks/ch07/{dk}.txt").read_text(encoding="utf-8").splitlines() if l.strip()))
        for cid in cards_dk:
            if cid not in set(old_vocab) and cid not in new_cards:
                new_cards.append(cid)
    full_vocab = old_vocab + new_cards
    pool_sig_8 = compute_8deck_signature()
    print(f"[R153-S1] Vocab expansion: {len(old_vocab)} -> {len(full_vocab)} (+{len(new_cards)} 8ytjll/gay cards)", flush=True)

    mirrors = {}
    for tag, src_p, src_s in (("S2", S2_PATH, S2_SHA), ("P1", P1_PATH, P1_SHA)):
        mp = out_dir / f"r153_opp_{tag}_{len(full_vocab)}.pt"
        msha = _save_expanded_mirror(src_p, src_s, full_vocab, pool_sig_8, mp)
        mirrors[tag] = {"path": str(mp), "sha256": msha, "source_sha256": src_s}
        print(f"  [mirror] {tag} -> {mp.name} ({msha[:16]}...)", flush=True)

    # 256 balanced new-2 teacher eps: 4 reps x 2 new_decks x 8 opps x 2 seats x 2 first = 256 (224 train / 32 val)
    new_specs = []
    idx = 0
    for rep in range(4):
        for ndk in NEW_2:
            for opp in DECK_POOL_8:
                for seat in (1, 2):
                    for first in (1, 2):
                        idx += 1
                        pair = [ndk, opp] if seat == 1 else [opp, ndk]
                        new_specs.append((199110000 + idx, pair, seat, first))
    assert len(new_specs) == 256

    # 144 balanced old-6-deck KL anchor eps: 36 ordered 6x6 pairs x 2 seats x 2 first = 144 (120 train / 24 val)
    seen_pairs = [[d1, d2] for d1 in SEEN_6 for d2 in SEEN_6]
    kl_specs = []
    k_idx = 0
    for pair in seen_pairs:
        for seat in (1, 2):
            for first in (1, 2):
                k_idx += 1
                kl_specs.append((199120000 + k_idx, pair, seat, first))
    assert len(kl_specs) == 144

    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(full_vocab,)) as pool:
        new_ep_rows = list(pool.map(_collect_new_teacher, new_specs, chunksize=4))
        kl_ep_rows = list(pool.map(_collect_seen6_kl, kl_specs, chunksize=4))

    # Stratified train/val split across both new decks (112+112 train / 16+16 val) and all 36 6x6 KL pairs
    new_train = [r for i, ep in enumerate(new_ep_rows) if (i % 32) < 28 for r in ep]
    new_val = [r for i, ep in enumerate(new_ep_rows) if (i % 32) >= 28 for r in ep]
    kl_train = [r for i, ep in enumerate(kl_ep_rows) if (i % 4) < 3 for r in ep]
    kl_val = [r for i, ep in enumerate(kl_ep_rows) if (i % 4) == 3 for r in ep]
    print(f"[R153-S1] Collected new_train={len(new_train)}, new_val={len(new_val)}, kl_train={len(kl_train)}, kl_val={len(kl_val)} in {time.perf_counter()-t0:.1f}s", flush=True)

    torch.manual_seed(153001)
    rng = random.Random(153001)
    model = a.ArenaNetV3.expand_vocab(ckpt_s2, extra_vocab=new_cards, card_id_dropout_p=0.25)
    for name, p in model.named_parameters():
        if name.startswith(("critic_encoder.", "critic.")):
            p.requires_grad_(False)
    actor_params = [p for p in model.parameters() if p.requires_grad]

    pre_new = _eval_bc(model, new_val)
    pre_kl = _eval_kl(model, kl_val)
    print(f"[R153-S1] Pre-anchor new2_val={pre_new} seen6_kl={pre_kl}", flush=True)

    opt = torch.optim.AdamW(actor_params, lr=2.5e-4, weight_decay=1e-4)
    n_steps = 500
    bc_bs = 64
    kl_bs = 64
    kl_coef = 3.0
    model.train()
    for step in range(1, n_steps + 1):
        bc_batch = rng.sample(new_train, bc_bs)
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
        if step % 100 == 0 or step == n_steps:
            print(f"  step {step:3d}/{n_steps}: loss_bc={loss_bc.item():.4f} loss_kl={loss_kl.item():.5f}", flush=True)

    model.card_id_dropout_p = 0.0
    model.eval()
    post_new = _eval_bc(model, new_val)
    post_kl = _eval_kl(model, kl_val)
    print(f"[R153-S1] Post-anchor new2_val={post_new} seen6_kl={post_kl}", flush=True)

    e0_path = out_dir / "r153_v3_E0.pt"
    ckpt_e0 = copy.deepcopy(ckpt_s2)
    ckpt_e0["network_version"] = 3
    ckpt_e0["d_model"] = a.ArenaNetV3.width
    ckpt_e0["card_vocab"] = full_vocab
    ckpt_e0["deck_pool"] = DECK_POOL_8
    ckpt_e0["deck_signature"] = pool_sig_8
    ckpt_e0["parent_sha256"] = S2_SHA
    ckpt_e0["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(ckpt_e0, e0_path)
    e0_sha = sha(e0_path)
    reloaded = a.build_model_from_checkpoint(a.load_checkpoint(e0_path))
    assert isinstance(reloaded, a.ArenaNetV3) and len(reloaded.card_vocab) == len(full_vocab)

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "parent_sha256": S2_SHA,
        "output_checkpoint": str(e0_path),
        "output_sha256": e0_sha,
        "vocab_size": len(full_vocab),
        "added_cards": len(new_cards),
        "deck_pool": DECK_POOL_8,
        "deck_signature": pool_sig_8,
        "opponent_mirrors": mirrors,
        "pre_new2_val": pre_new,
        "post_new2_val": post_new,
        "pre_seen6_kl": pre_kl,
        "post_seen6_kl": post_kl,
    }
    (out_dir / "stage1_8deck_anchor_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== R153 STAGE 1 (8-DECK V3_E0 ANCHOR) COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
