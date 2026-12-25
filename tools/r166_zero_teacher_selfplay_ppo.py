"""WS-AI R166: Full-Head 4,096-Game Pure Zero-Teacher Self-Play PPO (ZT3_s3 -> SP1 -> SP2).

100% Teacher-Free (0% HeuristicDriver in rollouts & league evaluation; teacher_fallbacks == 0!):
- Starts from #1 Elo leader `r163_v3_ZT3_schema3_init.pt` (FEATURE_SCHEMA_V3 = 3, Elo 1672.6).
- Runs 2 rounds x 2,048 games = 4,096 full 8x8 Pure Zero-Teacher Self-Play games vs League {SELF, ZT3, ZT2, AZ1, SP1}.
- Updates ALL 6 decision heads (`group_adapters.0..5` -> main_action, clock, climax, attack, yesno, choose/level)
  + Critic + gradient-masked NEW 6 `schema=3` columns (`[:, -6:]` of state_encoder.0 / action_encoder.0; old columns
  strictly frozen with 0 gradient to prevent catastrophic forgetting!).
- Uses exact per-episode GAE(gamma=0.99, lam=0.95), PPO-Clip(0.15), trust-region KL penalty + hard KL early-stop (0.015).
- Evaluates SP1 & SP2 in a 1,344-game 7-Model Pure Zero-Teacher Elo League + real tactical metrics.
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
OUT = BASE / "r166" / "selfplay_ppo"
INIT_S3 = BASE / "r163" / "selfplay_league" / "r163_v3_ZT3_schema3_init.pt"
AZ1_PATH = BASE / "r164" / "az1_lookahead" / "r164_v3_AZ1.pt"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import training_gate as g  # noqa: E402
import r163_selfplay_league as league  # noqa: E402
import r164_alphazero_lookahead_selfplay as r164  # noqa: E402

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


@torch.inference_mode()
def _collect_ppo_episode(spec):
    """Play 1 full 100% Zero-Teacher Self-Play game and return GAE-annotated trajectory transitions."""
    ep_seed, pair, seat, first, opp_name = spec
    gs = g.ObservedState(_DB, [_DECKS[pair[0]], _DECKS[pair[1]]], seed=ep_seed)
    gs.moves = []
    eng = g.StrictEngine(gs, ep_seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = True
    eng.protected_seats = {1, 2}
    eng.rule_audit = Counter()
    eng.episode = f"r166-{ep_seed}"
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
                        probs = lp[0].exp()
                        idx = int(torch.multinomial(probs, 1, generator=learner.rng))
                        ans = acts[idx].answer
                        traj.append({
                            "state": s.numpy(), "candidates": c_t.numpy(), "card_ids": ids.numpy(),
                            "categories": cats, "yn_feat": yn_feat, "act_idx": idx,
                            "old_lp": float(lp[0, idx].item()), "old_val": float(val[0].item()),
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

    fb = (
        sum(v for (_, s), v in learner.decision_sources.items() if s in ("fallback", "heuristic", "teacher", "unrepresented_teacher"))
        + sum(v for (_, s), v in opp.decision_sources.items() if s in ("fallback", "heuristic", "teacher", "unrepresented_teacher"))
    )
    if gs.winner not in (0, 1) or not traj:
        return [], 0, 0, fb

    z = 1.0 if gs.winner == (seat - 1) else -1.0
    # Compute exact GAE(gamma=0.99, lam=0.95)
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

    # Subsample up to 24 transitions/episode to keep memory compact while covering all 6 heads uniformly
    if len(traj) > 24:
        rng_ep = random.Random(ep_seed)
        traj = rng_ep.sample(traj, 24)
    return traj, 1 if z > 0 else 0, 1, fb


def run_ppo_round(tag: str, parent_ckpt: Path, opp_paths: dict, seed_base: int, ppo_seed: int, n_games: int = 2048):
    t0 = time.time()
    parent_sha = sha(parent_ckpt)
    opp_keys = list(opp_paths.keys())
    # 50% SELF + 50% strong league snapshots
    opp_schedule = []
    for k in range(32):
        if k % 2 == 0:
            opp_schedule.append("SELF")
        else:
            opp_schedule.append(opp_keys[(k // 2) % len(opp_keys)])

    specs = []
    idx = 0
    for r in range(n_games // 64):
        opp_name = opp_schedule[r % len(opp_schedule)]
        for i in range(8):
            for j in range(8):
                idx += 1
                specs.append((seed_base + idx, (DECK_POOL[i], DECK_POOL[j]),
                              1 if idx % 2 else 2, 1 if (idx // 2) % 2 else 2, opp_name))

    print(f"[{tag}] Collecting {len(specs)} Pure Zero-Teacher Self-Play games (0% teacher)...", flush=True)
    all_trans = []
    wins, valid_g, total_fb = 0, 0, 0
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(str(parent_ckpt), opp_paths)) as ex:
        for tr, w, vg, fb in ex.map(_collect_ppo_episode, specs, chunksize=8):
            all_trans.extend(tr)
            wins += w
            valid_g += vg
            total_fb += fb
    assert total_fb == 0, f"Non-zero teacher fallback: {total_fb}"
    print(f"[{tag}] Collected {len(all_trans)} transitions from {valid_g}/{len(specs)} games "
          f"(WR={wins}/{valid_g}={wins/max(1,valid_g):.2%}, fb=0) in {time.time()-t0:.1f}s", flush=True)

    # Normalize advantages globally
    advs = torch.tensor([x["adv"] for x in all_trans], dtype=torch.float32)
    adv_mean, adv_std = float(advs.mean().item()), float(advs.std().clamp_min(1e-6).item())
    for x in all_trans:
        x["adv_norm"] = (x["adv"] - adv_mean) / adv_std

    # Load model & set up gradient-masked parameter groups (protect old schema=2 input columns!)
    ckpt = a.load_checkpoint(parent_ckpt)
    model = a.build_model_from_checkpoint(ckpt)
    for p in model.parameters():
        p.requires_grad_(False)

    actor_params, critic_params, masked_input_params = [], [], []
    for name, p in model.named_parameters():
        if name.startswith("group_adapters."):
            p.requires_grad_(True)
            actor_params.append(p)
        elif name in ("state_encoder.0.weight", "action_encoder.0.weight"):
            p.requires_grad_(True)
            masked_input_params.append((name, p))
            actor_params.append(p)
        elif name.startswith(("critic.", "critic_encoder.")):
            p.requires_grad_(True)
            critic_params.append(p)

    opt = torch.optim.Adam([
        {"params": actor_params, "lr": 1.5e-5},
        {"params": critic_params, "lr": 1.5e-4},
    ])

    rng = random.Random(ppo_seed)
    model.train()
    batch_size = 128
    clip_eps = 0.15
    kl_limit = 0.015
    updates = 0
    last_kl = 0.0
    stopped_early = False

    for ep in range(3):
        rng.shuffle(all_trans)
        ep_kls, ep_clips, ep_vloss = [], [], []
        for start in range(0, len(all_trans) - batch_size + 1, batch_size):
            batch = all_trans[start:start + batch_size]
            opt.zero_grad(set_to_none=True)
            lp, mask, val = r164._eval_batch(model, batch)
            act_t = torch.tensor([x["act_idx"] for x in batch], dtype=torch.long)
            old_lp_t = torch.tensor([x["old_lp"] for x in batch], dtype=torch.float32)
            adv_t = torch.tensor([x["adv_norm"] for x in batch], dtype=torch.float32)
            ret_t = torch.tensor([x["ret"] for x in batch], dtype=torch.float32)

            new_lp = lp.gather(1, act_t.unsqueeze(1)).squeeze(1)
            log_ratio = (new_lp - old_lp_t).clamp(-5.0, 5.0)
            ratio = torch.exp(log_ratio)
            surr1 = ratio * adv_t
            surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t
            policy_loss = -torch.min(surr1, surr2).mean()

            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean()
            probs = lp.exp()
            entropy = -(probs * lp.clamp_min(-30.0) * mask.float()).sum(dim=1).mean()
            val_loss = F.mse_loss(val.squeeze(-1), ret_t)

            loss = policy_loss + 0.5 * val_loss + 0.05 * approx_kl - 0.002 * entropy
            loss.backward()

            # Zero gradients on ALL original schema=2 columns so ONLY the 6 new schema=3 columns update!
            for _n, p_in in masked_input_params:
                if p_in.grad is not None:
                    p_in.grad[:, :-6].zero_()

            torch.nn.utils.clip_grad_norm_(actor_params + critic_params, 0.5)
            opt.step()
            updates += 1
            ep_kls.append(float(approx_kl.item()))
            ep_clips.append(float(clip_frac.item()))
            ep_vloss.append(float(val_loss.item()))

            if len(ep_kls) >= 20 and sum(ep_kls[-20:]) / 20.0 > kl_limit:
                stopped_early = True
                break
        last_kl = sum(ep_kls) / max(1, len(ep_kls))
        print(f"  [{tag}] epoch {ep+1}/3: updates={updates} kl={last_kl:.5f} "
              f"clip={sum(ep_clips)/max(1,len(ep_clips)):.3f} vloss={sum(ep_vloss)/max(1,len(ep_vloss)):.4f}", flush=True)
        if stopped_early:
            print(f"  [{tag}] Early stop triggered (kl > {kl_limit})", flush=True)
            break

    model.eval()
    out_ckpt = OUT / f"r166_v3_{tag}.pt"
    new_ckpt = dict(ckpt)
    new_ckpt["feature_schema_version"] = a.FEATURE_SCHEMA_V3
    new_ckpt["parent_sha256"] = parent_sha
    new_ckpt["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    new_ckpt["r166_meta"] = {
        "tag": tag, "games": valid_g, "transitions": len(all_trans),
        "updates": updates, "mean_kl": round(last_kl, 6), "stopped_early": stopped_early,
    }
    torch.save(new_ckpt, out_ckpt)
    out_sha = sha(out_ckpt)
    print(f"[{tag}] Saved {out_ckpt.name} SHA256={out_sha[:16]}... ({time.time()-t0:.1f}s)", flush=True)
    return out_ckpt, out_sha, new_ckpt["r166_meta"]


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    assert INIT_S3.is_file() and AZ1_PATH.is_file()

    opp_paths = {
        "ZT3": str(league.ROSTER["ZT3"]),
        "ZT2": str(league.ROSTER["ZT2"]),
        "AZ1": str(AZ1_PATH),
    }

    # Round 1: ZT3_s3 -> SP1 (2,048 pure zero-teacher self-play games)
    sp1_ckpt, sp1_sha, m_sp1 = run_ppo_round("SP1", INIT_S3, opp_paths, seed_base=196610000, ppo_seed=16601, n_games=2048)
    opp_paths["SP1"] = str(sp1_ckpt)

    # Round 2: SP1 -> SP2 (2,048 pure zero-teacher self-play games)
    sp2_ckpt, sp2_sha, m_sp2 = run_ppo_round("SP2", sp1_ckpt, opp_paths, seed_base=196620000, ppo_seed=16602, n_games=2048)

    # Tactical metrics for SP1 & SP2
    print("[R166] Measuring real tactical metrics for SP1 and SP2...", flush=True)
    tac_sp1 = r164._eval_tactical_metrics(sp1_ckpt)
    tac_sp2 = r164._eval_tactical_metrics(sp2_ckpt)
    print("  SP1 tactical:", json.dumps(tac_sp1), flush=True)
    print("  SP2 tactical:", json.dumps(tac_sp2), flush=True)

    # 1,344-game 7-Model Pure Zero-Teacher Self-Play Elo League (0% teacher!)
    roster7 = {
        "E2": league.ROSTER["E2"], "CF1": league.ROSTER["CF1"],
        "ZT2": league.ROSTER["ZT2"], "ZT3": league.ROSTER["ZT3"],
        "AZ1": AZ1_PATH, "SP1": sp1_ckpt, "SP2": sp2_ckpt,
    }
    names = list(roster7.keys())
    specs_lg = []
    s_i = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            m_a, m_b = names[i], names[j]
            for d_idx in range(8):
                for opp_off in range(4):
                    d1 = DECK_POOL[d_idx]
                    d2 = DECK_POOL[(d_idx + opp_off) % 8]
                    for swap in (0, 1):
                        s_i += 1
                        seed = 196680000 + s_i
                        specs_lg.append((m_a, m_b, d1, d2, seed, 1 if s_i % 2 else 2) if swap == 0
                                        else (m_b, m_a, d2, d1, seed, 2 if s_i % 2 else 1))

    print(f"[R166] Running {len(specs_lg)}-game 7-Model Pure Zero-Teacher Elo League...", flush=True)
    wins = {a_n: {b_n: 0 for b_n in names} for a_n in names}
    games = {a_n: {b_n: 0 for b_n in names} for a_n in names}
    total_fb, non_term = 0, 0
    with ProcessPoolExecutor(max_workers=8, initializer=league._init_worker,
                             initargs=({k: str(v) for k, v in roster7.items()},)) as ex:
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
        "sp1_ckpt": str(sp1_ckpt), "sp1_sha256": sp1_sha, "sp1_meta": m_sp1, "sp1_tactical": tac_sp1,
        "sp2_ckpt": str(sp2_ckpt), "sp2_sha256": sp2_sha, "sp2_meta": m_sp2, "sp2_tactical": tac_sp2,
        "league_games": len(specs_lg), "non_terminal": non_term, "total_teacher_fallbacks": total_fb,
        "elo_standings": standings, "head_to_head_wins": wins, "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "r166_sp1_sp2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R166] DONE in {summary['elapsed_sec']}s | non_term={non_term} | fb={total_fb}", flush=True)
    for k in sorted(names, key=lambda x: -elos[x]):
        st = standings[k]
        print(f"  {k:5s}: Elo={st['elo']:6.1f}  WR={st['wins']:3d}/{st['games']:3d} ({st['wr']:.2%})", flush=True)
    print(f"  H2H SP2 vs ZT3: {wins['SP2']['ZT3']}-{wins['ZT3']['SP2']} | SP2 vs ZT2: {wins['SP2']['ZT2']}-{wins['ZT2']['SP2']} | SP1 vs ZT3: {wins['SP1']['ZT3']}-{wins['ZT3']['SP1']}", flush=True)


if __name__ == "__main__":
    main()
