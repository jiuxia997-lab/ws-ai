"""WS-AI R147 Experiment B: Controlled Same-Budget Zero-Shot Generalization (BC-v3 vs BC-v2 on Unseen 4th Deck bd2).

Trains ArenaNetV2 (baseline) and ArenaNetV3 (decoupled 6-group adapters + semantic card_id_gate +
card_id_dropout_p=0.35) from scratch on IDENTICAL 3-deck (tuizi/xingta/airen_v2) teacher data,
same seed, same epochs, same optimizer/LR, and 3-deck-only vocabulary (all bd2 cards are OOV id=0).

Evaluates BOTH on:
1. Seen 3-deck validation split (NLL, Top-1, choose acc)
2. Unseen 4th-deck bd2 zero-shot validation split (NLL, Top-1, choose acc, 100% OOV)
3. 128-pair zero-shot gameplay on unseen bd2 (bd2 mirror 64 + bd2_vs_tuizi 32 + bd2_vs_xingta 32)
   with exact paired McNemar test (BC-v3 vs BC-v2).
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
import torch.nn.functional as F

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONUTF8"] = "1"
os.environ["WS_GAME_ROOT"] = r"D:\CyberWS CH-0.7"
torch.set_num_threads(1)

REPO = Path(__file__).resolve().parent.parent
BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
R147 = BASE / "r147"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import players  # noqa: E402
import training_gate as g  # noqa: E402
import r139_3deck_ppo as r139  # noqa: E402

SEEN_DECKS = ["tuizi", "xingta", "airen_v2"]
ALL_DECKS = ["tuizi", "xingta", "airen_v2", "bd2"]
SCOPE = {"level", "clock", "main_action", "climax_play", "attack_choice", "attack_mode", "yesno", "choose"}

_DB = None
_DECKS = None
_VOCAB_MAP = None


def _init_collect(vocab_list):
    global _DB, _DECKS, _VOCAB_MAP
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, ALL_DECKS)
    _VOCAB_MAP = {cid: i + 1 for i, cid in enumerate(vocab_list)}


def _collect_teacher_ep(spec):
    ep_seed, pair, seat, first = spec
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=ep_seed)
    gs.moves = []
    eng = g.StrictEngine(gs, ep_seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = False
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r147-bc-{ep_seed}"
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
                    rows.append({
                        "t": t, "s": s.numpy(), "c": c.numpy(),
                        "ids": ids, "cats": cats, "idx": idx,
                    })
        eng.rows.append({"seq": step})
        try:
            req = game.send(ans)
        except StopIteration:
            req = None
        step += 1
    return rows


def _batch_collate(batch):
    B = len(batch)
    max_k = max(len(r["ids"]) for r in batch)
    s = torch.stack([torch.as_tensor(r["s"], dtype=torch.float32) for r in batch])
    c = torch.zeros(B, max_k, a.ACTION_DIM_V2, dtype=torch.float32)
    ids = torch.zeros(B, max_k, dtype=torch.long)
    cats = torch.zeros(B, max_k, dtype=torch.long)
    mask = torch.zeros(B, max_k, dtype=torch.bool)
    tgt = torch.tensor([r["idx"] for r in batch], dtype=torch.long)
    for i, r in enumerate(batch):
        k = len(r["ids"])
        c[i, :k] = torch.as_tensor(r["c"], dtype=torch.float32)
        ids[i, :k] = torch.tensor(r["ids"], dtype=torch.long)
        cats[i, :k] = torch.tensor(r["cats"], dtype=torch.long)
        mask[i, :k] = True
    return s, c, ids, cats, mask, tgt


def _train_bc(model, train_rows, seed: int, epochs: int = 4, batch_size: int = 64, lr: float = 1e-3):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    actor_params = [p for n, p in model.named_parameters() if not n.startswith(("critic_encoder.", "critic."))]
    opt = torch.optim.AdamW(actor_params, lr=lr, weight_decay=1e-4)
    model.train()
    updates = 0
    for ep in range(1, epochs + 1):
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            batch = [train_rows[i] for i in order[start:start + batch_size]]
            if len(batch) < 8:
                continue
            s, c, ids, cats, mask, tgt = _batch_collate(batch)
            opt.zero_grad()
            lp, _, _, _ = model.policy_distribution(s, c, ids, categories=cats, mask=mask)
            loss = F.nll_loss(lp, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            opt.step()
            updates += 1
    model.eval()
    return updates


@torch.inference_mode()
def _eval_bc(model, rows, batch_size: int = 128):
    model.eval()
    tot_nll = 0.0
    tot_ok = 0
    tot_n = 0
    ch_ok = 0
    ch_n = 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        s, c, ids, cats, mask, tgt = _batch_collate(batch)
        lp, _, _, _ = model.policy_distribution(s, c, ids, categories=cats, mask=mask)
        nll = F.nll_loss(lp, tgt, reduction="sum").item()
        pred = lp.argmax(dim=1)
        tot_nll += nll
        tot_ok += int((pred == tgt).sum().item())
        tot_n += len(batch)
        for i, r in enumerate(batch):
            if r["t"] == "choose":
                ch_n += 1
                if int(pred[i].item()) == int(tgt[i].item()):
                    ch_ok += 1
    return {
        "n": tot_n,
        "nll": round(tot_nll / max(1, tot_n), 4),
        "top1_acc": round(tot_ok / max(1, tot_n), 4),
        "choose_acc": round(ch_ok / max(1, ch_n), 4) if ch_n else None,
        "choose_n": ch_n,
    }


_PLAY_MODELS = None


def _init_play(ckpt_paths: dict[str, str]):
    global _DB, _DECKS, _PLAY_MODELS
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, ALL_DECKS)
    _PLAY_MODELS = {
        k: a.build_model_from_checkpoint(a.load_checkpoint(Path(p))).eval().requires_grad_(False)
        for k, p in ckpt_paths.items()
    }


@torch.inference_mode()
def _play_one_bd2(spec):
    tag, seed, pair, seat, first, stratum = spec
    model = _PLAY_MODELS[tag]
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = False
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r147-bd2-{tag}-{seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *row: None
    learner = a.ArenaDriver(
        eng, model, torch.Generator().manual_seed(seed),
        record=False, model_decisions=SCOPE, category_mix_eps=0.0,
    )
    opp = players.HeuristicDriver(eng)
    aux = players.HeuristicDriver(eng)
    game = eng.play_game(first_player=first - 1)
    req = next(game)
    step = 0
    winner = None
    try:
        while req is not None and step < 2048:
            p, t = req["p"], req["t"]
            if p != seat:
                ans = opp.answer(req)
            elif t == "choose" and g.choose_teacher_reason(eng, req):
                ans = aux.answer(req)
            elif t in SCOPE:
                ans = learner.answer(req)
            else:
                ans = aux.answer(req)
            eng.rows.append({"seq": step})
            req = game.send(ans)
            step += 1
        winner = gs.winner
    except StopIteration as stop:
        winner = stop.value if stop.value is not None else gs.winner
    except Exception:
        winner = None
    return {
        "tag": tag, "seed": seed, "stratum": stratum,
        "valid": winner is not None,
        "won": (winner == seat - 1) if winner is not None else False,
    }


def _save_bc_ckpt(model, vocab, path: Path, deck_sig: str):
    payload = {
        "arena_version": a.HIERARCHICAL_FORMAT_VERSION,
        "decision_protocol_version": a.DECISION_PROTOCOL_VERSION,
        "action_encoding_version": a.ACTION_ENCODING_VERSION,
        "feature_schema_version": a.FEATURE_SCHEMA_V2,
        "policy_arch_version": a.POLICY_ARCH_HIERARCHICAL_V1,
        "independent_critic_encoder": True,
        "network_version": model.network_version,
        "d_model": model.width,
        "yesno_mode": "off",
        "deck_signature": deck_sig,
        "deck_pool": SEEN_DECKS,
        "card_vocab": vocab,
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    t0 = time.perf_counter()
    out_dir = R147 / "exp_b_zeroshot_bd2"
    out_dir.mkdir(parents=True, exist_ok=False)

    r139.verify_disjoint_seed_sets({
        "dev_holdout": set(range(193950001, 193950577)),
        "confirm_holdout": set(range(194400001, 194400577)),
        "r147_bc_train": set(range(196010001, 196010217)),
        "r147_bd2_val": set(range(196020001, 196020049)),
        "r147_bd2_play": set(range(196050001, 196050129)),
    })

    # Build 3-deck-only vocabulary (bd2 cards are 100% OOV -> id=0)
    root = Path(os.environ["WS_GAME_ROOT"])
    db = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    decks = a.load_decks(db, root, ALL_DECKS)
    vocab = sorted({c for dk in SEEN_DECKS for c in decks[dk]})
    bd2_ids = set(decks["bd2"])
    oov_count = sum(1 for cid in bd2_ids if cid not in set(vocab))
    deck_sig = r139.compute_pool_signature()
    print(f"[R147-B] 3-deck vocab={len(vocab)}, bd2 unique cards={len(bd2_ids)}, bd2 OOV={oov_count}/{len(bd2_ids)}", flush=True)

    # 1. Collect 180 seen-3-deck train eps + 36 seen-3-deck val eps + 48 unseen bd2 val eps
    seen_pairs = [[d1, d2] for d1 in SEEN_DECKS for d2 in SEEN_DECKS]
    train_specs, val_seen_specs, val_bd2_specs = [], [], []
    idx = 0
    for rep in range(6):
        for pair in seen_pairs:
            for seat in (1, 2):
                for first in (1, 2):
                    idx += 1
                    sp = (196010000 + idx, pair, seat, first)
                    if rep < 5:
                        train_specs.append(sp)
                    else:
                        val_seen_specs.append(sp)
    assert len(train_specs) == 180 and len(val_seen_specs) == 36

    b_idx = 0
    for opp_dk in ("bd2", "tuizi", "xingta", "airen_v2"):
        for rep in range(3):
            for seat in (1, 2):
                for first in (1, 2):
                    b_idx += 1
                    pair = ["bd2", opp_dk] if seat == 1 else [opp_dk, "bd2"]
                    val_bd2_specs.append((196020000 + b_idx, pair, seat, first))
    assert len(val_bd2_specs) == 48

    with ProcessPoolExecutor(max_workers=8, initializer=_init_collect, initargs=(vocab,)) as pool:
        train_rows = [r for ch in pool.map(_collect_teacher_ep, train_specs, chunksize=4) for r in ch]
        val_seen_rows = [r for ch in pool.map(_collect_teacher_ep, val_seen_specs, chunksize=4) for r in ch]
        val_bd2_rows = [r for ch in pool.map(_collect_teacher_ep, val_bd2_specs, chunksize=4) for r in ch]
    print(f"[R147-B] Collected train={len(train_rows)}, val_seen={len(val_seen_rows)}, val_bd2={len(val_bd2_rows)} in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Train BC-v2 vs BC-v3 (card_id_dropout_p=0.35) with IDENTICAL budget
    m_v2 = a.ArenaNetV2(
        card_vocab=vocab, action_encoding=2, feature_schema_version=2,
        policy_arch_version=a.POLICY_ARCH_HIERARCHICAL_V1,
        independent_critic_encoder=True, yesno_mode="off",
    )
    m_v3 = a.ArenaNetV3(
        card_vocab=vocab, card_id_dropout_p=0.35, action_encoding=2, feature_schema_version=2,
        policy_arch_version=a.POLICY_ARCH_HIERARCHICAL_V1,
        independent_critic_encoder=True, yesno_mode="off",
    )
    t_tr = time.perf_counter()
    u_v2 = _train_bc(m_v2, train_rows, seed=147201, epochs=4, batch_size=64, lr=1e-3)
    print(f"[R147-B] Trained BC-v2 ({u_v2} updates) in {time.perf_counter()-t_tr:.1f}s", flush=True)
    t_tr = time.perf_counter()
    u_v3 = _train_bc(m_v3, train_rows, seed=147201, epochs=4, batch_size=64, lr=1e-3)
    print(f"[R147-B] Trained BC-v3 ({u_v3} updates) in {time.perf_counter()-t_tr:.1f}s", flush=True)

    ev_v2_seen = _eval_bc(m_v2, val_seen_rows)
    ev_v3_seen = _eval_bc(m_v3, val_seen_rows)
    ev_v2_bd2 = _eval_bc(m_v2, val_bd2_rows)
    ev_v3_bd2 = _eval_bc(m_v3, val_bd2_rows)

    p_v2 = out_dir / "r147_bc_v2.pt"
    p_v3 = out_dir / "r147_bc_v3.pt"
    sha_v2 = _save_bc_ckpt(m_v2, vocab, p_v2, deck_sig)
    sha_v3 = _save_bc_ckpt(m_v3, vocab, p_v3, deck_sig)

    # 3. 128-pair zero-shot gameplay on unseen bd2 (64 bd2_mirror + 32 bd2_vs_tuizi + 32 bd2_vs_xingta)
    play_specs = []
    p_idx = 0
    for stratum, opp_dk, n_g in (("bd2_mirror", "bd2", 64), ("bd2_vs_tuizi", "tuizi", 32), ("bd2_vs_xingta", "xingta", 32)):
        for k in range(n_g):
            p_idx += 1
            seat = 1 if (k % 2 == 0) else 2
            first = 1 if ((k // 2) % 2 == 0) else 2
            pair = ["bd2", opp_dk] if seat == 1 else [opp_dk, "bd2"]
            for tag in ("BC_v2", "BC_v3"):
                play_specs.append((tag, 196050000 + p_idx, pair, seat, first, stratum))
    assert p_idx == 128

    play_res = {"BC_v2": {}, "BC_v3": {}}
    with ProcessPoolExecutor(max_workers=8, initializer=_init_play, initargs=({"BC_v2": str(p_v2), "BC_v3": str(p_v3)},)) as pool:
        for r in pool.map(_play_one_bd2, play_specs, chunksize=4):
            play_res[r["tag"]][r["seed"]] = r

    common = sorted(s for s in play_res["BC_v2"] if play_res["BC_v2"][s]["valid"] and play_res["BC_v3"][s]["valid"])
    w2 = sum(play_res["BC_v2"][s]["won"] for s in common)
    w3 = sum(play_res["BC_v3"][s]["won"] for s in common)
    b = sum(1 for s in common if play_res["BC_v3"][s]["won"] and not play_res["BC_v2"][s]["won"])
    c = sum(1 for s in common if play_res["BC_v2"][s]["won"] and not play_res["BC_v3"][s]["won"])
    per_stratum = {}
    for st in ("bd2_mirror", "bd2_vs_tuizi", "bd2_vs_xingta"):
        ss = [s for s in common if play_res["BC_v2"][s]["stratum"] == st]
        sw2 = sum(play_res["BC_v2"][s]["won"] for s in ss)
        sw3 = sum(play_res["BC_v3"][s]["won"] for s in ss)
        sb = sum(1 for s in ss if play_res["BC_v3"][s]["won"] and not play_res["BC_v2"][s]["won"])
        sc = sum(1 for s in ss if play_res["BC_v2"][s]["won"] and not play_res["BC_v3"][s]["won"])
        per_stratum[st] = {
            "n": len(ss), "v2_wr": round(sw2 / max(1, len(ss)), 4), "v3_wr": round(sw3 / max(1, len(ss)), 4),
            "delta_pp": round(100.0 * (sw3 - sw2) / max(1, len(ss)), 2),
            "b": sb, "c": sc, "mcnemar_p": r139.exact_mcnemar_p(sb, sc),
        }

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "vocab_size": len(vocab),
        "bd2_oov": f"{oov_count}/{len(bd2_ids)}",
        "train_decisions": len(train_rows),
        "updates": {"BC_v2": u_v2, "BC_v3": u_v3},
        "params": {
            "BC_v2": sum(p.numel() for p in m_v2.parameters()),
            "BC_v3": sum(p.numel() for p in m_v3.parameters()),
        },
        "checkpoints": {"BC_v2": sha_v2, "BC_v3": sha_v3},
        "val_seen_3deck": {"BC_v2": ev_v2_seen, "BC_v3": ev_v3_seen},
        "val_unseen_bd2_zeroshot": {"BC_v2": ev_v2_bd2, "BC_v3": ev_v3_bd2},
        "gameplay_unseen_bd2_128": {
            "mutually_valid": len(common),
            "v2_wins": w2, "v3_wins": w3,
            "v2_wr": round(w2 / max(1, len(common)), 4),
            "v3_wr": round(w3 / max(1, len(common)), 4),
            "delta_pp": round(100.0 * (w3 - w2) / max(1, len(common)), 2),
            "b": b, "c": c, "mcnemar_p": r139.exact_mcnemar_p(b, c),
            "per_stratum": per_stratum,
        },
    }
    (out_dir / "exp_b_zeroshot_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== R147 EXP B (ZERO-SHOT BD2 GENERALIZATION: V3 vs V2) COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
