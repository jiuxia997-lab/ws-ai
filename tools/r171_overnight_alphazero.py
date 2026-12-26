"""R171 observer-conditioned search and distillation with isolated outputs."""
import argparse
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
import numpy as np
import torch
import torch.nn.functional as F

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONUTF8"] = "1"
os.environ["WS_GAME_ROOT"] = r"D:\CyberWS CH-0.7"
torch.set_num_threads(1)

REPO = Path(__file__).resolve().parent.parent
BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
import r174_shards

OUT = BASE / "r174" / "observer_sampling_v3"
SP5_PATH = BASE / "r168" / "elo_gated_ppo" / "r168_v3_SP5.pt"
SP1_PATH = BASE / "r166" / "selfplay_ppo" / "r166_v3_SP1.pt"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import live_search as ls
import training_gate as g  # noqa: E402
import r163_selfplay_league as league  # noqa: E402
import r168_elo_gated_selfplay_ppo as r168  # noqa: E402
import r169_full_backbone_exploration_ppo as r169  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]
SEARCH_DECISIONS = frozenset(("main_action", "yesno", "clock", "level", "climax_play", "attack_choice", "choose"))

_DB = None
_DECKS = None
_MODEL = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _init_search_worker(model_path: str):
    global _DB, _DECKS, _MODEL
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL)
    _MODEL = a.build_model_from_checkpoint(a.load_checkpoint(Path(model_path))).eval().requires_grad_(False)


def _make_eng(pair, seed):
    gs = ls.TrackedState(_DB, [_DECKS[pair[0]], _DECKS[pair[1]]], seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = True
    eng.protected_seats = {1, 2}
    eng.rule_audit = Counter()
    eng.episode = f"r171-{seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *r: None
    return gs, eng


@torch.inference_mode()
def _eval_state_value(model, eng, req, perspective_seat: int) -> float:
    acts = a.enumerate_actions(eng, req)
    if not acts:
        return 0.0
    s, _ = a.observe(eng, req, acts, action_encoding=2, feature_schema_version=a.FEATURE_SCHEMA_V3)
    v = float(model.critic(model.critic_encoder(s.unsqueeze(0))).squeeze().item())
    return v if req["p"] == perspective_seat else -v


@torch.inference_mode()
def _within_turn_rollout_value(pair, ep_seed, first, prefix_answers, branch_answer,
                               seat: int, start_turn: int, det_seed: int) -> float:
    gs, eng = _make_eng(pair, ep_seed)
    p1 = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(det_seed + 1),
                       record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)
    p2 = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(det_seed + 2),
                       record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)
    gen = eng.play_game(first_player=first - 1)
    req = next(gen)
    step = 0
    try:
        for ans in prefix_answers:
            if req is None:
                raise ValueError("incomplete replay")
            eng.rows.append({"seq": step})
            req = gen.send(ans)
            step += 1
        if req is None:
            raise ValueError("missing replay root")
        if req["p"] != seat:
            raise ValueError("prefix observer mismatch")
        ls.sample_replay_world(eng, req, [_DECKS[k] for k in pair], det_seed)

        eng.rows.append({"seq": step})
        req = gen.send(branch_answer)
        step += 1

        roll_steps = 0
        while req is not None and roll_steps < 60:
            if gs.winner in (0, 1):
                break
            if gs.turn != start_turn:
                return _eval_state_value(_MODEL, eng, req, seat)
            ans = p1.answer(req) if req["p"] == 1 else p2.answer(req)
            eng.rows.append({"seq": step})
            req = gen.send(ans)
            step += 1
            roll_steps += 1
    except StopIteration:
        pass

    if gs.winner == (seat - 1):
        return 1.0
    if gs.winner == (1 - (seat - 1)):
        return -1.0
    if req is not None and gs.turn == start_turn:
        raise ValueError("rollout step limit")
    if req is not None:
        return _eval_state_value(_MODEL, eng, req, seat)
    return 0.0


@torch.inference_mode()
def _collect_search_game(spec):
    """Run 1 full 8-deck game with BOTH seats running WithinTurnSearch(K=k_det) and record search targets."""
    ep_seed, d1, d2, first, k_det, search_both = spec
    pair = (d1, d2)
    gs, eng = _make_eng(pair, ep_seed)
    p1 = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(ep_seed + 1),
                       record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)
    p2 = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(ep_seed + 2),
                       record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)
    gen = eng.play_game(first_player=first - 1)
    req = next(gen)
    step = 0
    prefix_answers = []
    recs = []
    n_searched, n_changed, yn_tot, yn_dec = 0, 0, 0, 0
    search_seats = {1, 2} if search_both else {1 if ep_seed % 2 else 2}
    rng_play = random.Random(ep_seed + 999)
    exploration = torch.Generator().manual_seed(ep_seed + 1000)

    try:
        while req is not None and step < 2048:
            p = req["p"]
            t = req["t"]
            if p in search_seats and t in SEARCH_DECISIONS and not (t == "choose" and req.get("amt", 1) > 1):
                acts = a.enumerate_actions(eng, req)
                if acts and len(acts) >= 2:
                    start_turn = gs.turn
                    s, c_t = a.observe(eng, req, acts, action_encoding=2, feature_schema_version=a.FEATURE_SCHEMA_V3)
                    ids = torch.tensor([_MODEL.card_lookup.get((x.card or {}).get("id"), 0) for x in acts], dtype=torch.long)
                    cats = a.action_categories(t, acts)
                    yn_feat = a.yn.live(_MODEL, eng, req) if t == "yesno" else None
                    lp, _, _, _ = _MODEL.policy_distribution(
                        s.unsqueeze(0), c_t.unsqueeze(0), ids.unsqueeze(0),
                        categories=torch.tensor([cats], dtype=torch.long),
                        mask=torch.ones((1, len(acts)), dtype=torch.bool),
                        yesno_v1=a.yn.batch([yn_feat]),
                    )
                    probs = lp[0].exp()

                    if t == "yesno":
                        cand_idxs = list(range(len(acts)))
                    else:
                        top_k = 3 if t in ("main_action", "choose", "attack_choice", "level") else 2
                        cand_idxs = list(torch.topk(probs, min(top_k, len(acts))).indices.tolist())
                        for ci, act in enumerate(acts):
                            if (act.skip or act.kind == "pass") and ci not in cand_idxs:
                                cand_idxs.append(ci)
                                break

                    if len(cand_idxs) >= 2:
                        q_vals = {}
                        for ci in cand_idxs:
                            q_sum = 0.0
                            for k in range(k_det):
                                det_seed = (len(prefix_answers) + 1) * 1009 + start_turn * 37 + k + 1
                                q_sum += _within_turn_rollout_value(
                                    pair, ep_seed, first, prefix_answers, acts[ci].answer, p, start_turn, det_seed
                                )
                            q_vals[ci] = q_sum / k_det

                        # Build soft AlphaZero search target distribution over ALL actions
                        best_ci = max(cand_idxs, key=lambda ci: q_vals[ci] + 1e-3 * float(probs[ci].item()))
                        q_max = max(q_vals.values())
                        q_min = min(q_vals.values())
                        q_gap = max(0.0, q_max - q_min)

                        logits_q = torch.full((len(acts),), -1e9, dtype=torch.float32)
                        for ci in cand_idxs:
                            logits_q[ci] = (q_vals[ci] - q_max) / 0.08 + 1e-3 * float(probs[ci].item())
                        p_q = torch.softmax(logits_q, dim=0)
                        if q_gap < 0.015:
                            # Smooth tie blend with prior over evaluated candidates
                            p_sub = torch.zeros(len(acts), dtype=torch.float32)
                            for ci in cand_idxs:
                                p_sub[ci] = float(probs[ci].item())
                            p_sub = p_sub / p_sub.sum().clamp_min(1e-6)
                            p_search = 0.70 * p_q + 0.30 * p_sub
                        else:
                            p_search = p_q

                        recs.append({
                            "game_id": ep_seed, "observer_protocol": 3,
                            "actions": [(act.kind, bool(act.skip), (act.card or {}).get("id") or "",
                                         hashlib.sha256(c_t[i].numpy().astype(np.float16).tobytes()).hexdigest())
                                        for i, act in enumerate(acts)],
                            "q_values": {i: float(value) for i, value in q_vals.items()},
                            "seat": p,
                            "t": t,
                            "state": s.numpy().astype(np.float16),
                            "candidates": c_t.numpy().astype(np.float16),
                            "card_ids": ids.numpy().astype(np.int32),
                            "categories": np.array(cats, dtype=np.int16),
                            "yn_feat": yn_feat,
                            "p_search": p_search.numpy().astype(np.float32),
                            "p_ref": probs.numpy().astype(np.float32),
                            "v_root": float(q_max),
                            "q_gap": float(q_gap),
                        })

                        n_searched += 1
                        if best_ci != int(torch.argmax(probs).item()):
                            n_changed += 1
                        if t == "yesno":
                            yn_tot += 1
                            if acts[best_ci].answer is False:
                                yn_dec += 1

                        # Mild root exploration in first 6 turns (10% sample from p_search) for game diversity
                        if gs.turn_no <= 6 and rng_play.random() < 0.10:
                            pick_ci = int(torch.multinomial(p_search, 1, generator=exploration).item())
                        else:
                            pick_ci = best_ci
                        ans = acts[pick_ci].answer
                    else:
                        ans = acts[cand_idxs[0]].answer
                else:
                    ans = p1.answer(req) if p == 1 else p2.answer(req)
            else:
                ans = p1.answer(req) if p == 1 else p2.answer(req)

            prefix_answers.append(ans)
            eng.rows.append({"seq": step})
            req = gen.send(ans)
            step += 1
    except StopIteration:
        pass

    fb = (
        sum(v for (_, s), v in p1.decision_sources.items() if s in ("fallback", "heuristic", "teacher", "unrepresented_teacher"))
        + sum(v for (_, s), v in p2.decision_sources.items() if s in ("fallback", "heuristic", "teacher", "unrepresented_teacher"))
    )
    if gs.winner not in (0, 1) or not recs:
        return [], fb, n_searched, n_changed, yn_tot, yn_dec, 0

    for r in recs:
        r["z_term"] = 1.0 if gs.winner == (r["seat"] - 1) else -1.0
    return recs, fb, n_searched, n_changed, yn_tot, yn_dec, 1


def _eval_batch_azs(model, batch):
    max_n = max(len(x["card_ids"]) for x in batch)
    bsz = len(batch)
    s_t = torch.stack([torch.from_numpy(x["state"]).float() for x in batch], dim=0)
    c_dim = batch[0]["candidates"].shape[1]
    c_t = torch.zeros((bsz, max_n, c_dim), dtype=torch.float32)
    ids_t = torch.zeros((bsz, max_n), dtype=torch.long)
    cats_t = torch.zeros((bsz, max_n), dtype=torch.long)
    mask_t = torch.zeros((bsz, max_n), dtype=torch.bool)
    p_search_t = torch.zeros((bsz, max_n), dtype=torch.float32)
    p_ref_t = torch.zeros((bsz, max_n), dtype=torch.float32)
    yn_feats = []
    for i, x in enumerate(batch):
        n = len(x["card_ids"])
        c_t[i, :n] = torch.from_numpy(x["candidates"]).float()
        ids_t[i, :n] = torch.from_numpy(x["card_ids"]).long()
        cats_t[i, :n] = torch.from_numpy(x["categories"]).long()
        mask_t[i, :n] = True
        p_search_t[i, :n] = torch.from_numpy(x["p_search"]).float()
        p_ref_t[i, :n] = torch.from_numpy(x["p_ref"]).float()
        yn_feats.append(x["yn_feat"])

    lp, _, _, val = model.policy_distribution(
        s_t, c_t, ids_t, categories=cats_t, mask=mask_t, yesno_v1=a.yn.batch(yn_feats),
    )
    return lp, mask_t, val.squeeze(-1), p_search_t, p_ref_t


def train_azs_generation(tag: str, parent_ckpt: Path, replay_samples: list, seed: int,
                         kl_coef: float = 0.15, lr_scale: float = 1.0, epochs: int = 4):
    """Distill AlphaZero search targets into ArenaNetV3 with game-level validation & critic regularization."""
    t0 = time.time()
    parent_sha = sha(parent_ckpt)

    # Game-level 90/10 split (zero game leakage!)
    game_ids = sorted({x["game_id"] for x in replay_samples})
    rng = random.Random(seed)
    rng.shuffle(game_ids)
    n_val_g = max(1, len(game_ids) // 10)
    val_gset = set(game_ids[:n_val_g])
    tr_data = [x for x in replay_samples if x["game_id"] not in val_gset]
    va_data = [x for x in replay_samples if x["game_id"] in val_gset]

    ckpt = a.load_checkpoint(parent_ckpt)
    model = a.build_model_from_checkpoint(ckpt)

    adapter_params, backbone_params, critic_params = [], [], []
    for name, p in model.named_parameters():
        if name.startswith("card_embedding."):
            p.requires_grad_(False)  # Keep 176-card vocab embeddings stable
        elif name.startswith(("critic.", "critic_encoder.")):
            p.requires_grad_(True)
            critic_params.append(p)
        elif name.startswith(("group_adapters.", "category_head.", "yesno_")):
            p.requires_grad_(True)
            adapter_params.append(p)
        else:
            p.requires_grad_(True)
            backbone_params.append(p)

    opt = torch.optim.AdamW([
        {"params": adapter_params, "lr": 1.5e-4 * lr_scale, "weight_decay": 1e-4},
        {"params": backbone_params, "lr": 4.0e-5 * lr_scale, "weight_decay": 1e-4},
        {"params": critic_params, "lr": 1.5e-4 * lr_scale, "weight_decay": 1e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def eval_split(data):
        model.eval()
        ce_s, kl_s, v_s, acc_s, n_tot = 0.0, 0.0, 0.0, 0.0, 0
        with torch.inference_mode():
            for st in range(0, len(data), 256):
                b = data[st:st + 256]
                lp, mask, val, ps, pr = _eval_batch_azs(model, b)
                lp_c = lp.clamp_min(-30.0)
                ce = -(ps * lp_c * mask.float()).sum(dim=1)
                kl = (pr * (pr.clamp_min(1e-7).log() - lp_c) * mask.float()).sum(dim=1)
                vt = torch.tensor([0.5 * x["z_term"] + 0.5 * x["v_root"] for x in b], dtype=torch.float32)
                vmse = (val - vt).pow(2)
                acc = (lp.argmax(dim=1) == ps.argmax(dim=1)).float()
                bsz = len(b)
                ce_s += float(ce.sum().item()); kl_s += float(kl.sum().item())
                v_s += float(vmse.sum().item()); acc_s += float(acc.sum().item())
                n_tot += bsz
        return {
            "ce": round(ce_s / max(1, n_tot), 4),
            "kl": round(kl_s / max(1, n_tot), 4),
            "vmse": round(v_s / max(1, n_tot), 4),
            "top1_match": round(acc_s / max(1, n_tot), 4),
        }

    base_val = eval_split(va_data)
    best_score = base_val["ce"] + 0.5 * kl_coef * base_val["kl"]
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_critic_mse = base_val["vmse"]
    best_critic_state = {k: v.detach().clone() for k, v in model.state_dict().items()
                         if k.startswith(("critic.", "critic_encoder."))}

    batch_size = 256
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(tr_data)
        for st in range(0, len(tr_data) - batch_size + 1, batch_size):
            b = tr_data[st:st + batch_size]
            opt.zero_grad(set_to_none=True)
            lp, mask, val, ps, pr = _eval_batch_azs(model, b)
            lp_c = lp.clamp_min(-30.0)
            # Weight high-gap tactical corrections higher (up to 2x)
            w_t = torch.tensor([1.0 + 2.0 * min(0.5, x["q_gap"]) for x in b], dtype=torch.float32)
            ce = (-(ps * lp_c * mask.float()).sum(dim=1) * w_t).mean()
            kl = (pr * (pr.clamp_min(1e-7).log() - lp_c) * mask.float()).sum(dim=1).mean()
            vt = torch.tensor([0.5 * x["z_term"] + 0.5 * x["v_root"] for x in b], dtype=torch.float32)
            vloss = F.mse_loss(val, vt)
            loss = ce + kl_coef * kl + 0.35 * vloss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter_params + backbone_params + critic_params, 1.0)
            opt.step()
        sched.step()
        vm = eval_split(va_data)
        score = vm["ce"] + 0.5 * kl_coef * vm["kl"]
        print(f"  [{tag}] ep {ep}/{epochs}: val_ce={vm['ce']:.4f} val_kl={vm['kl']:.4f} "
              f"val_top1={vm['top1_match']:.3f} val_vmse={vm['vmse']:.4f}", flush=True)
        if score < best_score:
            best_score = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if vm["vmse"] < best_critic_mse:
            best_critic_mse = vm["vmse"]
            best_critic_state = {k: v.detach().clone() for k, v in model.state_dict().items()
                                 if k.startswith(("critic.", "critic_encoder."))}

    # Combine best policy state + best regularized critic state (preventing critic overfit!)
    for k, v in best_critic_state.items():
        best_state[k] = v
    model.load_state_dict(best_state)
    model.eval()
    final_val = eval_split(va_data)

    out_ckpt = OUT / f"r171_v3_{tag}.pt"
    new_ckpt = dict(ckpt)
    new_ckpt["feature_schema_version"] = a.FEATURE_SCHEMA_V3
    new_ckpt["parent_sha256"] = parent_sha
    new_ckpt["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    new_ckpt["r171_meta"] = {
        "tag": tag, "n_train": len(tr_data), "n_val": len(va_data),
        "kl_coef": kl_coef, "lr_scale": lr_scale,
        "base_val": base_val, "final_val": final_val,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    torch.save(new_ckpt, out_ckpt)
    return out_ckpt, sha(out_ckpt), new_ckpt["r171_meta"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast 8-game 1-gen smoke test")
    ap.add_argument("--max-gens", type=int, default=10)
    ap.add_argument("--games-per-gen", type=int, default=128, help="Both-seat search games per gen (256 episodes, ~22k decisions)")
    ap.add_argument("--k-det", type=int, default=3)
    ap.add_argument("--budget-hours", type=float, default=8.2)
    ap.add_argument("--gate-games", type=int, default=256)
    args = ap.parse_args()

    if args.smoke:
        args.max_gens = 1
        args.games_per_gen = 8
        args.k_det = 2
        args.gate_games = 16
        args.budget_hours = 0.5

    config = r174_shards.search_config(args.k_det, args.games_per_gen, args.gate_games, args.smoke)
    t_global = time.time()
    budget_sec = args.budget_hours * 3600.0
    OUT.mkdir(parents=True, exist_ok=True)
    shards_dir = OUT / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    state_path = OUT / ("r171_smoke_state.json" if args.smoke else "r171_overnight_state.json")
    if not args.smoke and state_path.is_file():
        run_state = json.loads(state_path.read_text(encoding="utf-8"))
        champ_name = run_state["champ_name"]
        champ_path = Path(run_state["champ_path"])
        gen_logs = run_state["gen_logs"]
        shard_paths = [Path(p) for p in run_state["shard_paths"]]
        if (sha(champ_path) != run_state["champ_sha256"]
                or (champ_path != SP5_PATH and not champ_path.resolve().is_relative_to(OUT.resolve()))):
            raise ValueError("unverified resume checkpoint")
        for _ in r174_shards.verified(run_state, shards_dir, latest=True, expected=config):
            pass
        start_gen = len(gen_logs) + 1
        print(f"[R171] Resuming from Gen {start_gen} | current champion={champ_name} ({champ_path.name})", flush=True)
    else:
        champ_name = "SP5"
        champ_path = SP5_PATH
        gen_logs = []
        shard_paths = []
        start_gen = 1

    print(f"[R171] Starting Overnight AlphaZero Policy Iteration | max_gens={args.max_gens} "
          f"games/gen={args.games_per_gen} k_det={args.k_det} budget={args.budget_hours:.1f}h "
          f"smoke={args.smoke}", flush=True)

    for g_idx in range(start_gen, args.max_gens + 1):
        elapsed_h = (time.time() - t_global) / 3600.0
        if (time.time() - t_global) > budget_sec:
            print(f"[R171] Time budget ({args.budget_hours:.1f}h) reached at {elapsed_h:.2f}h; moving to final Elo league!", flush=True)
            break

        tag = f"AZS{g_idx}" if not args.smoke else "SMOKE1"
        t_g = time.time()

        # 1. Collect Determinized Within-Turn Search games using current champion
        specs = []
        for idx in range(args.games_per_gen):
            i = (idx // 8) % 8
            j = idx % 8
            ep_seed = 197100000 + g_idx * 10000 + idx + 1
            specs.append((ep_seed, DECK_POOL[i], DECK_POOL[j], 1 + (idx // 64) % 2, args.k_det, True))

        print(f"\n[{tag}] Gen {g_idx}/{args.max_gens} (elapsed {elapsed_h:.2f}h): Collecting {len(specs)} "
              f"both-seat WithinTurnSearch(K={args.k_det}) games with {champ_name}...", flush=True)
        generation_inputs = r174_shards.inputs(champ_path)
        gen_recs = []
        tot_fb, tot_ns, tot_nc, tot_yn, tot_ynd, valid_g = 0, 0, 0, 0, 0, 0
        with ProcessPoolExecutor(max_workers=8, initializer=_init_search_worker, initargs=(str(champ_path),)) as ex:
            for done_i, (recs, fb, ns, nc, ynt, ynd, vg) in enumerate(ex.map(_collect_search_game, specs, chunksize=2), 1):
                gen_recs.extend(recs)
                tot_fb += fb; tot_ns += ns; tot_nc += nc
                tot_yn += ynt; tot_ynd += ynd; valid_g += vg
                if done_i % 48 == 0 or done_i == len(specs):
                    print(f"  [{tag}] {done_i}/{len(specs)} games | recs={len(gen_recs)} "
                          f"| override={tot_nc}/{tot_ns} ({tot_nc/max(1,tot_ns):.1%}) "
                          f"| yn_dec={tot_ynd}/{tot_yn} ({tot_ynd/max(1,tot_yn):.1%}) "
                          f"| {time.time()-t_g:.0f}s", flush=True)
        if tot_fb or valid_g != len(specs):
            raise ValueError(f"incomplete generation: fb={tot_fb}, valid={valid_g}/{len(specs)}")

        shard_p = shards_dir / f"{tag}_search_shard.pt"
        if shard_p in shard_paths:
            raise ValueError("refusing to replace committed generation")
        r174_shards.archive_uncommitted(shard_p, shards_dir)
        with shard_p.open("xb") as stream:
            torch.save(gen_recs, stream)
        provenance = dict(gen=g_idx, tag=tag, search_games=valid_g, search_decisions=len(gen_recs),
                          observer_protocol=3, search_config=config, inputs=generation_inputs, shard_sha256=sha(shard_p), producer=r174_shards.producer())
        shard_paths.append(shard_p)

        # Build sliding-window replay buffer (latest 2 generations)
        replay_samples = []
        for sp, record in zip(shard_paths[-2:], (gen_logs + [provenance])[-2:], strict=True):
            replay_samples.extend(r174_shards.load(sp, shards_dir, record["gen"], record, smoke=args.smoke))
        print(f"[{tag}] Replay buffer: {len(replay_samples)} search decisions from {len(shard_paths[-2:])} shard(s)", flush=True)

        # 2. Distill + H2H Elo Gate (with 1 automatic tighter-KL retry if first attempt misses gate)
        attempts = [(0.15, 1.0, tag), (0.40, 0.5, f"{tag}r")]
        promoted = False
        best_attempt = None
        for kl_c, lr_s, a_tag in attempts:
            cand_p, cand_sha, meta = train_azs_generation(
                a_tag, champ_path, replay_samples,
                seed=17100 + g_idx * 10 + (0 if kl_c < 0.2 else 1),
                kl_coef=kl_c, lr_scale=lr_s, epochs=3 if args.smoke else 6,
            )
            yn_cand = r169.measure_yesno_decline_rate(cand_p, n_games=8 if args.smoke else 32)
            cw, hw, nt, wr = r168.run_h2h_gate(
                a_tag, cand_p, champ_name, champ_path,
                seed_base=197150000 + g_idx * 2000 + (0 if kl_c < 0.2 else 1000),
                n_games=args.gate_games,
            )
            is_win = cw > hw
            print(f"[{a_tag}] yesno_decline={yn_cand} | H2H vs {champ_name}: {cw}-{hw} ({wr:.2%}, nt={nt}) "
                  f"-> {'PROMOTED!' if is_win else 'REJECTED'}", flush=True)
            rec_a = {
                "tag": a_tag, "ckpt": str(cand_p), "sha256": cand_sha, "meta": meta,
                "yesno_decline": yn_cand, "vs_champ": champ_name,
                "h2h_wins": cw, "h2h_losses": hw, "h2h_wr": wr, "non_term": nt, "promoted": is_win,
            }
            if best_attempt is None or wr > best_attempt["h2h_wr"]:
                best_attempt = rec_a
            if is_win:
                promoted = True
                champ_name, champ_path = a_tag, cand_p
                break

        gen_log = {
            **provenance,
            "search_override_rate": round(tot_nc / max(1, tot_ns), 4),
            "search_yn_decline_rate": round(tot_ynd / max(1, tot_yn), 4),
            "best_attempt": best_attempt, "promoted": promoted,
            "active_champion": champ_name, "active_champion_path": str(champ_path),
            "gen_elapsed_sec": round(time.time() - t_g, 1),
        }
        gen_logs.append(gen_log)

        # Save resumable state after EVERY generation!
        if not args.smoke:
            pending = state_path.with_suffix(".pending")
            pending.write_text(json.dumps({
                "champ_name": champ_name, "champ_path": str(champ_path),
                "champ_sha256": sha(champ_path), "search_config": config,
                "shard_paths": [str(p) for p in shard_paths],
                "gen_logs": gen_logs,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, indent=2), encoding="utf-8")
            pending.replace(state_path)

    # 3. Final Full-Roster Pure Zero-Teacher Elo League
    roster = {
        "E2": league.ROSTER["E2"],
        "CF1": league.ROSTER["CF1"],
        "ZT2": league.ROSTER["ZT2"],
        "ZT3": league.ROSTER["ZT3"],
        "SP1": SP1_PATH,
        "SP5": SP5_PATH,
    }
    for gl in gen_logs:
        ba = gl["best_attempt"]
        roster[ba["tag"]] = Path(ba["ckpt"])

    names = list(roster.keys())
    specs_lg = []
    s_i = 0
    n_opp_off = 1 if args.smoke else 4
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            m_a, m_b = names[i], names[j]
            for d_idx in range(8):
                for opp_off in range(n_opp_off):
                    d1, d2 = DECK_POOL[d_idx], DECK_POOL[(d_idx + opp_off) % 8]
                    for swap in (0, 1):
                        s_i += 1
                        seed = 197180000 + s_i
                        specs_lg.append((m_a, m_b, d1, d2, seed, 1 if s_i % 2 else 2) if swap == 0
                                        else (m_b, m_a, d2, d1, seed, 2 if s_i % 2 else 1))

    print(f"\n[R171] Running Final {len(specs_lg)}-game {len(names)}-Model Pure Zero-Teacher Elo League (fb=0)...", flush=True)
    wins = {a_n: {b_n: 0 for b_n in names} for a_n in names}
    games = {a_n: {b_n: 0 for b_n in names} for a_n in names}
    total_fb, non_term = 0, 0
    with ProcessPoolExecutor(max_workers=8, initializer=league._init_worker,
                             initargs=({k: str(v) for k, v in roster.items()},)) as ex:
        for m1, m2, winner, fb in ex.map(league._play_match, specs_lg, chunksize=4):
            total_fb += fb
            if winner == 0:
                wins[m1][m2] += 1; games[m1][m2] += 1; games[m2][m1] += 1
            elif winner == 1:
                wins[m2][m1] += 1; games[m1][m2] += 1; games[m2][m1] += 1
            else:
                non_term += 1

    assert total_fb == 0 and non_term == 0
    elos = league.compute_elo(names, wins)
    standings = {
        k: {
            "wins": sum(wins[k][o] for o in names if o != k),
            "games": sum(games[k][o] for o in names if o != k),
            "wr": round(sum(wins[k][o] for o in names if o != k) / max(1, sum(games[k][o] for o in names if o != k)), 4),
            "elo": elos[k],
        }
        for k in names
    }
    top_elo_name = max(names, key=lambda x: elos[x])

    summary = {
        "smoke": args.smoke,
        "generations_completed": len(gen_logs),
        "gate_champion": champ_name,
        "gate_champion_path": str(champ_path),
        "gate_champion_sha256": sha(champ_path),
        "elo_champion": top_elo_name,
        "elo_champion_path": str(roster[top_elo_name]),
        "elo_champion_sha256": sha(roster[top_elo_name]),
        "gen_logs": gen_logs,
        "league_games": len(specs_lg),
        "non_terminal": non_term,
        "total_teacher_fallbacks": total_fb,
        "elo_standings": standings,
        "head_to_head_wins": wins,
        "elapsed_sec": round(time.time() - t_global, 1),
    }
    sum_p = OUT / ("r171_smoke_summary.json" if args.smoke else "r171_overnight_summary.json")
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[R171] ALL DONE in {summary['elapsed_sec']/60:.1f} min | gate_champ={champ_name} | elo_champ={top_elo_name} | fb=0", flush=True)
    for k in sorted(names, key=lambda x: -elos[x]):
        st = standings[k]
        print(f"  {k:6s}: Elo={st['elo']:6.1f}  WR={st['wins']:4d}/{st['games']:4d} ({st['wr']:.2%})", flush=True)


if __name__ == "__main__":
    main()
