"""WS-AI R169: Anti-Saturation Exploration + 100% Full-Backbone Unfrozen Pure Zero-Teacher Self-Play PPO.

Directly addresses the two bottlenecks diagnosed from live human play (task-8237) and R168 (+6.5 Elo):
1. Saturated `yesno` head (`p(accept) = 0.98-1.00`, 8/8 blind accept -> vanishing gradient & zero exploration):
   Uses an exploration behavior policy `q(a|s)` during self-play rollouts (yesno: 0.80*softmax(lp/1.25)+0.20*unif;
   choose/level: 0.85*softmax(lp/1.25)+0.15*unif; others: softmax(lp/1.15)) with bounded off-policy IS weights
   [0.25, 2.0] and entropy regularization so explored `decline` / `skip` wins deliver strong, un-vanished gradients!
2. Frozen 90% backbone + tiny KL (0.0003) capacity ceiling:
   Unfreezes 100% of ArenaNetV3 (state/action encoders, card_embedding, set-attention interact, fuse, category_head,
   all 6 group_adapters, critic) with differential LRs (backbone 2e-5, adapters 4e-5, critic 1.5e-4) and healthy
   trust-region KL guard (0.015).

Runs 2 rounds x 4,096 Pure Zero-Teacher Self-Play games (8,192 games, 0% teacher, fb=0) with 256-game paired H2H
Elo gates after every round, plus a full Pure Zero-Teacher Elo League and `yesno` decline-rate telemetry.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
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
OUT = BASE / "r169" / "full_backbone_ppo"
SP5_PATH = BASE / "r168" / "elo_gated_ppo" / "r168_v3_SP5.pt"
SP1_PATH = BASE / "r166" / "selfplay_ppo" / "r166_v3_SP1.pt"
AZ1_PATH = BASE / "r164" / "az1_lookahead" / "r164_v3_AZ1.pt"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import training_gate as g  # noqa: E402
import r163_selfplay_league as league  # noqa: E402
import r164_alphazero_lookahead_selfplay as r164  # noqa: E402
import r168_elo_gated_selfplay_ppo as r168  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]
PPO_DECISIONS = frozenset(("main_action", "clock", "level", "climax_play", "attack_choice", "attack_mode", "choose", "yesno"))

_DB = None
_DECKS = None
_MODEL = None
_OPPS = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _init_worker(model_path: str, opp_paths: dict):
    global _DB, _DECKS, _MODEL, _OPPS
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL)
    _MODEL = a.build_model_from_checkpoint(a.load_checkpoint(Path(model_path))).eval().requires_grad_(False)
    _OPPS = {
        k: a.build_model_from_checkpoint(a.load_checkpoint(Path(v))).eval().requires_grad_(False)
        for k, v in opp_paths.items()
    }


def _behavior_probs(logp_row: torch.Tensor, dec_type: str) -> torch.Tensor:
    """Anti-saturation exploration distribution q(a|s) for rollouts."""
    n = logp_row.shape[0]
    unif = torch.full((n,), 1.0 / n, dtype=torch.float32)
    if dec_type == "yesno":
        p_temp = torch.softmax(logp_row / 1.25, dim=0)
        return (0.80 * p_temp + 0.20 * unif).clamp_min(1e-6)
    if dec_type in ("choose", "level"):
        p_temp = torch.softmax(logp_row / 1.25, dim=0)
        return (0.85 * p_temp + 0.15 * unif).clamp_min(1e-6)
    return torch.softmax(logp_row / 1.15, dim=0).clamp_min(1e-6)


@torch.inference_mode()
def _collect_explored_episode(spec):
    """Play 1 full 100% Zero-Teacher Self-Play game with anti-saturation exploration on the learner seat."""
    ep_seed, pair, seat, first, opp_name = spec
    gs = g.ObservedState(_DB, [_DECKS[pair[0]], _DECKS[pair[1]]], seed=ep_seed)
    gs.moves = []
    eng = g.StrictEngine(gs, ep_seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = True
    eng.protected_seats = {1, 2}
    eng.rule_audit = Counter()
    eng.episode = f"r169-{ep_seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *r: None

    learner = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(ep_seed + 1),
                            record=False, greedy=False, model_decisions=a.ZERO_TEACHER_SCOPE)
    opp_m = _MODEL if opp_name == "SELF" else _OPPS[opp_name]
    opp = a.ArenaDriver(eng, opp_m, torch.Generator().manual_seed(ep_seed + 2),
                        record=False, greedy=False, model_decisions=a.ZERO_TEACHER_SCOPE)
    gen = eng.play_game(first_player=first - 1)
    req = next(gen)
    step = 0
    traj = []
    try:
        while req is not None and step < 2048:
            p = req["p"]
            t = req["t"]
            if p == seat:
                if t in PPO_DECISIONS and not (t == "choose" and req.get("amt", 1) > 1):
                    acts = a.enumerate_actions(eng, req)
                    if acts and len(acts) >= 2:
                        s, c_t = a.observe(eng, req, acts, action_encoding=2, feature_schema_version=a.FEATURE_SCHEMA_V3)
                        ids = torch.tensor([_MODEL.card_lookup.get((x.card or {}).get("id"), 0) for x in acts], dtype=torch.long)
                        cats = a.action_categories(t, acts)
                        yn_feat = a.yn.live(_MODEL, eng, req) if t == "yesno" else None
                        lp, _, _, val = _MODEL.policy_distribution(
                            s.unsqueeze(0), c_t.unsqueeze(0), ids.unsqueeze(0),
                            categories=torch.tensor([cats], dtype=torch.long),
                            mask=torch.ones((1, len(acts)), dtype=torch.bool),
                            yesno_v1=a.yn.batch([yn_feat]),
                        )
                        lp0 = lp[0]
                        q_probs = _behavior_probs(lp0, t)
                        idx = int(torch.multinomial(q_probs, 1, generator=learner.rng))
                        ans = acts[idx].answer
                        p_old = float(lp0[idx].exp().item())
                        q_beh = float(q_probs[idx].item())
                        is_w = max(0.25, min(2.0, p_old / max(q_beh, 1e-6)))
                        traj.append({
                            "state": s.numpy(), "candidates": c_t.numpy(), "card_ids": ids.numpy(),
                            "categories": cats, "yn_feat": yn_feat, "act_idx": idx,
                            "old_lp": float(lp0[idx].item()), "is_w": is_w,
                            "old_val": float(val[0].item()), "t": t,
                        })
                    else:
                        ans = learner.answer(req)
                else:
                    ans = learner.answer(req)
            else:
                ans = opp.answer(req)
            eng.rows.append({"seq": step})
            req = gen.send(ans)
            step += 1
    except StopIteration:
        pass
    except ValueError:
        gs.winner = None

    fb = (
        sum(v for (_, s), v in learner.decision_sources.items() if s in ("fallback", "heuristic", "teacher", "unrepresented_teacher"))
        + sum(v for (_, s), v in opp.decision_sources.items() if s in ("fallback", "heuristic", "teacher", "unrepresented_teacher"))
    )
    if gs.winner not in (0, 1) or not traj:
        return [], 0, 0, fb

    z = 1.0 if gs.winner == (seat - 1) else -1.0
    gamma, lam = 0.99, 0.95
    gae = 0.0
    next_val = 0.0
    for i in range(len(traj) - 1, -1, -1):
        r = z if i == len(traj) - 1 else 0.0
        delta = r + gamma * next_val - traj[i]["old_val"]
        gae = delta + gamma * lam * gae
        traj[i]["adv"] = gae
        traj[i]["ret"] = gae + traj[i]["old_val"]
        next_val = traj[i]["old_val"]

    # Always keep ALL yesno & level & choose transitions (where exploration matters most!), plus sample remaining up to 28
    priority = [x for x in traj if x["t"] in ("yesno", "level", "choose")]
    other = [x for x in traj if x["t"] not in ("yesno", "level", "choose")]
    rng_ep = random.Random(ep_seed)
    if len(priority) > 14:
        priority = rng_ep.sample(priority, 14)
    keep_other = max(0, 28 - len(priority))
    if len(other) > keep_other:
        other = rng_ep.sample(other, keep_other)
    return priority + other, 1 if z > 0 else 0, 1, fb


@torch.inference_mode()
def measure_yesno_decline_rate(ckpt_path: Path, n_games: int = 32):
    """Measure greedy yesno decline rate across 32 8-deck games to verify anti-saturation."""
    root = Path(os.environ["WS_GAME_ROOT"])
    db = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    decks = a.load_decks(db, root, DECK_POOL)
    m = a.build_model_from_checkpoint(a.load_checkpoint(ckpt_path)).eval().requires_grad_(False)
    yn_tot, yn_dec = 0, 0
    for i in range(n_games):
        d1, d2 = DECK_POOL[i % 8], DECK_POOL[(i // 8 + 2) % 8]
        seed = 196990000 + i
        gs = g.ObservedState(db, [decks[d1], decks[d2]], seed=seed); gs.moves = []
        eng = g.StrictEngine(gs, seed, deck_reorder=True)
        eng.clock_audit = True; eng.slot_enabled = True; eng.protected_seats = {1, 2}
        eng.rule_audit = Counter(); eng.episode = "yn"; eng.rows = [{"seq": 0}]; eng.attack_observer = lambda *r: None
        p1 = a.ArenaDriver(eng, m, torch.Generator().manual_seed(seed + 1), record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)
        p2 = a.ArenaDriver(eng, m, torch.Generator().manual_seed(seed + 2), record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)
        gen = eng.play_game(first_player=i % 2); req = next(gen); step = 0
        try:
            while req is not None and step < 2048:
                if req["p"] == 1 and req["t"] == "yesno":
                    ans = p1.answer(req)
                    yn_tot += 1
                    if ans is False:
                        yn_dec += 1
                else:
                    ans = p1.answer(req) if req["p"] == 1 else p2.answer(req)
                req = gen.send(ans); step += 1
        except (StopIteration, ValueError):
            pass
    return {"yesno_total": yn_tot, "yesno_decline": yn_dec, "decline_rate": round(yn_dec / max(1, yn_tot), 4)}


def run_full_backbone_round(tag: str, parent_ckpt: Path, opp_paths: dict, seed_base: int, ppo_seed: int,
                            backbone_lr: float = 2.0e-5, adapter_lr: float = 4.0e-5, reuse_existing: bool = True):
    out_ckpt = OUT / f"r169_v3_{tag}.pt"
    if reuse_existing and out_ckpt.is_file():
        ck = a.load_checkpoint(out_ckpt)
        if "r169_meta" in ck:
            out_sha = sha(out_ckpt)
            print(f"[{tag}] Reusing existing {out_ckpt.name} SHA256={out_sha[:16]}... meta={ck['r169_meta']}", flush=True)
            return out_ckpt, out_sha, ck["r169_meta"]
    t0 = time.time()
    parent_sha = sha(parent_ckpt)
    opp_keys = list(opp_paths.keys())
    opp_schedule = [("SELF" if k % 2 == 0 else opp_keys[(k // 2) % len(opp_keys)]) for k in range(64)]

    specs = []
    idx = 0
    for r in range(64):  # 4,096 games!
        opp_name = opp_schedule[r]
        for i in range(8):
            for j in range(8):
                idx += 1
                specs.append((seed_base + idx, (DECK_POOL[i], DECK_POOL[j]),
                              1 if idx % 2 else 2, 1 if (idx // 2) % 2 else 2, opp_name))

    print(f"[{tag}] Collecting {len(specs)} Explored Pure Zero-Teacher Self-Play games (backbone_lr={backbone_lr:.1e}, 0% teacher)...", flush=True)
    all_trans = []
    wins, valid_g, total_fb = 0, 0, 0
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(str(parent_ckpt), opp_paths)) as ex:
        for tr, w, vg, fb in ex.map(_collect_explored_episode, specs, chunksize=8):
            all_trans.extend(tr); wins += w; valid_g += vg; total_fb += fb
    assert total_fb == 0
    n_yn = sum(1 for x in all_trans if x["t"] == "yesno")
    print(f"[{tag}] Collected {len(all_trans)} transitions (yesno={n_yn}) from {valid_g}/{len(specs)} games "
          f"(WR={wins}/{valid_g}={wins/max(1,valid_g):.2%}, fb=0) in {time.time()-t0:.1f}s", flush=True)

    advs = torch.tensor([x["adv"] for x in all_trans], dtype=torch.float32)
    adv_mean, adv_std = float(advs.mean().item()), float(advs.std().clamp_min(1e-6).item())
    for x in all_trans:
        x["adv_norm"] = (x["adv"] - adv_mean) / adv_std

    ckpt = a.load_checkpoint(parent_ckpt)
    model = a.build_model_from_checkpoint(ckpt)
    backbone_params, adapter_params, critic_params = [], [], []
    for name, p in model.named_parameters():
        p.requires_grad_(True)
        if name.startswith(("critic.", "critic_encoder.")):
            critic_params.append(p)
        elif name.startswith("group_adapters."):
            adapter_params.append(p)
        else:
            backbone_params.append(p)

    opt = torch.optim.Adam([
        {"params": backbone_params, "lr": backbone_lr},
        {"params": adapter_params, "lr": adapter_lr},
        {"params": critic_params, "lr": 1.5e-4},
    ])

    rng = random.Random(ppo_seed)
    model.train()
    batch_size = 256
    clip_eps = 0.20
    kl_limit = 0.015
    updates = 0
    last_kl = 0.0
    stopped_early = False

    for ep in range(3):
        rng.shuffle(all_trans)
        ep_kls, ep_clips, ep_vloss, ep_ent = [], [], [], []
        for start in range(0, len(all_trans) - batch_size + 1, batch_size):
            batch = all_trans[start:start + batch_size]
            opt.zero_grad(set_to_none=True)
            lp, mask, val = r164._eval_batch(model, batch)
            act_t = torch.tensor([x["act_idx"] for x in batch], dtype=torch.long)
            old_lp_t = torch.tensor([x["old_lp"] for x in batch], dtype=torch.float32)
            is_w_t = torch.tensor([x["is_w"] for x in batch], dtype=torch.float32)
            adv_t = torch.tensor([x["adv_norm"] for x in batch], dtype=torch.float32)
            ret_t = torch.tensor([x["ret"] for x in batch], dtype=torch.float32)

            new_lp = lp.gather(1, act_t.unsqueeze(1)).squeeze(1)
            log_ratio = (new_lp - old_lp_t).clamp(-5.0, 5.0)
            ratio = torch.exp(log_ratio)
            # Off-policy anti-saturation PPO: when an explored action was very unlikely under old policy (old_lp < -3.0)
            # and had positive advantage, use un-vanished log_p gradient weighted by bounded IS weight!
            surr1 = is_w_t * ratio * adv_t
            surr2 = is_w_t * ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t
            ppo_obj = torch.min(surr1, surr2)
            explored_win = (old_lp_t < -2.5) & (adv_t > 0)
            anti_sat_obj = is_w_t * adv_t * new_lp.clamp_min(-10.0)
            policy_loss = -torch.where(explored_win, anti_sat_obj, ppo_obj).mean()

            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean()
            probs = lp.exp()
            entropy = -(probs * lp.clamp_min(-30.0) * mask.float()).sum(dim=1).mean()
            val_loss = F.mse_loss(val.squeeze(-1), ret_t)

            loss = policy_loss + 0.5 * val_loss + 0.03 * approx_kl - 0.008 * entropy
            loss.backward()
            torch.nn.utils.clip_grad_norm_(backbone_params + adapter_params + critic_params, 0.5)
            opt.step()
            updates += 1
            ep_kls.append(float(approx_kl.item()))
            ep_clips.append(float(clip_frac.item()))
            ep_vloss.append(float(val_loss.item()))
            ep_ent.append(float(entropy.item()))

            if len(ep_kls) >= 20 and sum(ep_kls[-20:]) / 20.0 > kl_limit:
                stopped_early = True
                break
        last_kl = sum(ep_kls) / max(1, len(ep_kls))
        print(f"  [{tag}] epoch {ep+1}/3: updates={updates} kl={last_kl:.5f} "
              f"clip={sum(ep_clips)/max(1,len(ep_clips)):.3f} ent={sum(ep_ent)/max(1,len(ep_ent)):.3f} "
              f"vloss={sum(ep_vloss)/max(1,len(ep_vloss)):.4f}", flush=True)
        if stopped_early:
            print(f"  [{tag}] Early stop triggered (kl > {kl_limit})", flush=True)
            break

    model.eval()
    out_ckpt = OUT / f"r169_v3_{tag}.pt"
    new_ckpt = dict(ckpt)
    new_ckpt["feature_schema_version"] = a.FEATURE_SCHEMA_V3
    new_ckpt["parent_sha256"] = parent_sha
    new_ckpt["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    new_ckpt["r169_meta"] = {
        "tag": tag, "games": valid_g, "transitions": len(all_trans), "yesno_trans": n_yn,
        "updates": updates, "mean_kl": round(last_kl, 6), "backbone_lr": backbone_lr,
        "adapter_lr": adapter_lr, "stopped_early": stopped_early,
    }
    torch.save(new_ckpt, out_ckpt)
    out_sha = sha(out_ckpt)
    print(f"[{tag}] Saved {out_ckpt.name} SHA256={out_sha[:16]}... ({time.time()-t0:.1f}s)", flush=True)
    return out_ckpt, out_sha, new_ckpt["r169_meta"]


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    assert SP5_PATH.is_file()

    yn_before = measure_yesno_decline_rate(SP5_PATH)
    print(f"[R169] Baseline SP5 yesno decline rate: {yn_before}", flush=True)

    opp_paths = {
        "SP5": str(SP5_PATH), "SP1": str(SP1_PATH),
        "ZT3": str(league.ROSTER["ZT3"]), "ZT2": str(league.ROSTER["ZT2"]),
    }

    champ_name, champ_path = "SP5", SP5_PATH
    b_lr, a_lr = 2.0e-5, 4.0e-5
    round_logs = []

    for r_idx, tag in enumerate(("FB1", "FB2"), start=1):
        cand_path, cand_sha, meta = run_full_backbone_round(
            tag, champ_path, opp_paths,
            seed_base=196900000 + r_idx * 10000,
            ppo_seed=16900 + r_idx,
            backbone_lr=b_lr, adapter_lr=a_lr,
        )
        yn_cand = measure_yesno_decline_rate(cand_path)
        cw, hw, nt, wr = r168.run_h2h_gate(tag, cand_path, champ_name, champ_path, seed_base=196950000 + r_idx * 1000, n_games=256)
        promoted = cw > hw
        print(f"[{tag}] yesno_decline={yn_cand} | H2H vs {champ_name}: {cw}-{hw} ({wr:.2%}, nt={nt}) -> {'PROMOTED!' if promoted else 'REJECTED'}", flush=True)
        round_logs.append({
            "tag": tag, "ckpt": str(cand_path), "sha256": cand_sha, "meta": meta,
            "yesno_decline": yn_cand, "vs_champ": champ_name,
            "h2h_wins": cw, "h2h_losses": hw, "h2h_wr": wr, "promoted": promoted,
        })
        if promoted:
            champ_name, champ_path = tag, cand_path
            opp_paths[tag] = str(cand_path)
        else:
            b_lr *= 0.6
            a_lr *= 0.6

    # Final 8-Model Pure Zero-Teacher Elo League
    roster = {
        "E2": league.ROSTER["E2"], "CF1": league.ROSTER["CF1"],
        "ZT2": league.ROSTER["ZT2"], "ZT3": league.ROSTER["ZT3"],
        "SP1": SP1_PATH, "SP5": SP5_PATH,
    }
    for rl in round_logs:
        roster[rl["tag"]] = Path(rl["ckpt"])

    names = list(roster.keys())
    specs_lg = []
    s_i = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            m_a, m_b = names[i], names[j]
            for d_idx in range(8):
                for opp_off in range(4):
                    d1, d2 = DECK_POOL[d_idx], DECK_POOL[(d_idx + opp_off) % 8]
                    for swap in (0, 1):
                        s_i += 1
                        seed = 196980000 + s_i
                        specs_lg.append((m_a, m_b, d1, d2, seed, 1 if s_i % 2 else 2) if swap == 0
                                        else (m_b, m_a, d2, d1, seed, 2 if s_i % 2 else 1))

    print(f"[R169] Running {len(specs_lg)}-game {len(names)}-Model Pure Zero-Teacher Elo League...", flush=True)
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

    assert total_fb == 0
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
    summary = {
        "baseline_sp5_yesno": yn_before,
        "final_champion": champ_name, "final_champion_path": str(champ_path),
        "final_champion_sha256": sha(champ_path),
        "rounds": round_logs, "league_games": len(specs_lg), "non_terminal": non_term,
        "total_teacher_fallbacks": total_fb, "elo_standings": standings,
        "head_to_head_wins": wins, "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "r169_fb_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R169] DONE in {summary['elapsed_sec']}s | final_champion={champ_name} | fb={total_fb}", flush=True)
    for k in sorted(names, key=lambda x: -elos[x]):
        st = standings[k]
        print(f"  {k:5s}: Elo={st['elo']:6.1f}  WR={st['wins']:3d}/{st['games']:3d} ({st['wr']:.2%})", flush=True)


if __name__ == "__main__":
    main()
