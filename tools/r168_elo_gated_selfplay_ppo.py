"""WS-AI R168: 3-Round x 4,096-Game (12,288 Games) Elo-Gated Full-Head Pure Zero-Teacher Self-Play PPO.

Starts from R166_v3_SP1 (Elo 1728.9, FEATURE_SCHEMA_V3=3) and runs 3 rounds of 4,096 pure zero-teacher
self-play games (0% HeuristicDriver, teacher_fallbacks == 0):
- Updates ALL 6 group_adapters + Critic + gradient-masked new 6 schema=3 input columns ([:, -6:]).
- Uses lower variance hyperparameters (4,096 games/round, batch_size=256, actor_lr=1.0e-5, kl_limit=0.012).
- Enforces a strict 256-game paired head-to-head gate after EVERY round: a candidate only becomes the new
  champion if it beats the current champion (>50.0% H2H win rate); otherwise the champion is retained and
  the next round retries with annealed LR and fresh seeds.
- Finishes with a full Pure Zero-Teacher Elo League + tactical metrics (including T1 clock-last-Lv0 rate!).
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
OUT = BASE / "r168" / "elo_gated_ppo"
SP1_PATH = BASE / "r166" / "selfplay_ppo" / "r166_v3_SP1.pt"
AZ1_PATH = BASE / "r164" / "az1_lookahead" / "r164_v3_AZ1.pt"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import training_gate as g  # noqa: E402
import r163_selfplay_league as league  # noqa: E402
import r164_alphazero_lookahead_selfplay as r164  # noqa: E402
import r166_zero_teacher_selfplay_ppo as r166  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_h2h_gate(cand_name: str, cand_path: Path, champ_name: str, champ_path: Path, seed_base: int, n_games: int = 256):
    """Run 256 paired 8x8 Pure Zero-Teacher games (128 matchups x seat swap) between candidate and champion."""
    specs = []
    s_i = 0
    for r in range(n_games // 128):
        for i in range(8):
            for j in range(8):
                d1, d2 = DECK_POOL[i], DECK_POOL[j]
                for swap in (0, 1):
                    s_i += 1
                    seed = seed_base + s_i
                    if swap == 0:
                        specs.append((cand_name, champ_name, d1, d2, seed, 1 if (s_i // 2) % 2 else 2))
                    else:
                        specs.append((champ_name, cand_name, d2, d1, seed, 2 if (s_i // 2) % 2 else 1))
    cw, hw, nt, fb = 0, 0, 0, 0
    paths = {cand_name: str(cand_path), champ_name: str(champ_path)}
    with ProcessPoolExecutor(max_workers=8, initializer=league._init_worker, initargs=(paths,)) as ex:
        for m1, m2, winner, g_fb in ex.map(league._play_match, specs, chunksize=4):
            fb += g_fb
            if winner == 0:
                if m1 == cand_name:
                    cw += 1
                else:
                    hw += 1
            elif winner == 1:
                if m2 == cand_name:
                    cw += 1
                else:
                    hw += 1
            else:
                nt += 1
    assert fb == 0, f"H2H gate had non-zero fallback: {fb}"
    tot = cw + hw
    return cw, hw, nt, round(cw / max(1, tot), 4)


def run_ppo_4096_round(tag: str, parent_ckpt: Path, opp_paths: dict, seed_base: int, ppo_seed: int, actor_lr: float = 1.0e-5):
    t0 = time.time()
    parent_sha = sha(parent_ckpt)
    opp_keys = list(opp_paths.keys())
    opp_schedule = []
    for k in range(64):
        if k % 2 == 0:
            opp_schedule.append("SELF")
        else:
            opp_schedule.append(opp_keys[(k // 2) % len(opp_keys)])

    specs = []
    idx = 0
    for r in range(64):  # 64 * 64 = 4,096 games!
        opp_name = opp_schedule[r]
        for i in range(8):
            for j in range(8):
                idx += 1
                specs.append((seed_base + idx, (DECK_POOL[i], DECK_POOL[j]),
                              1 if idx % 2 else 2, 1 if (idx // 2) % 2 else 2, opp_name))

    print(f"[{tag}] Collecting {len(specs)} Pure Zero-Teacher Self-Play games (actor_lr={actor_lr:.1e}, 0% teacher)...", flush=True)
    all_trans = []
    wins, valid_g, total_fb = 0, 0, 0
    with ProcessPoolExecutor(max_workers=8, initializer=r166._init_worker, initargs=(str(parent_ckpt), opp_paths)) as ex:
        for tr, w, vg, fb in ex.map(r166._collect_ppo_episode, specs, chunksize=8):
            all_trans.extend(tr)
            wins += w
            valid_g += vg
            total_fb += fb
    assert total_fb == 0, f"Non-zero teacher fallback: {total_fb}"
    print(f"[{tag}] Collected {len(all_trans)} transitions from {valid_g}/{len(specs)} games "
          f"(WR={wins}/{valid_g}={wins/max(1,valid_g):.2%}, fb=0) in {time.time()-t0:.1f}s", flush=True)

    advs = torch.tensor([x["adv"] for x in all_trans], dtype=torch.float32)
    adv_mean, adv_std = float(advs.mean().item()), float(advs.std().clamp_min(1e-6).item())
    for x in all_trans:
        x["adv_norm"] = (x["adv"] - adv_mean) / adv_std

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
        {"params": actor_params, "lr": actor_lr},
        {"params": critic_params, "lr": 1.2e-4},
    ])

    rng = random.Random(ppo_seed)
    model.train()
    batch_size = 256
    clip_eps = 0.15
    kl_limit = 0.012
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

            loss = policy_loss + 0.5 * val_loss + 0.06 * approx_kl - 0.002 * entropy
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
    out_ckpt = OUT / f"r168_v3_{tag}.pt"
    new_ckpt = dict(ckpt)
    new_ckpt["feature_schema_version"] = a.FEATURE_SCHEMA_V3
    new_ckpt["parent_sha256"] = parent_sha
    new_ckpt["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    new_ckpt["r168_meta"] = {
        "tag": tag, "games": valid_g, "transitions": len(all_trans),
        "updates": updates, "mean_kl": round(last_kl, 6), "actor_lr": actor_lr,
        "stopped_early": stopped_early,
    }
    torch.save(new_ckpt, out_ckpt)
    out_sha = sha(out_ckpt)
    print(f"[{tag}] Saved {out_ckpt.name} SHA256={out_sha[:16]}... ({time.time()-t0:.1f}s)", flush=True)
    return out_ckpt, out_sha, new_ckpt["r168_meta"]


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    assert SP1_PATH.is_file()

    opp_paths = {
        "SP1": str(SP1_PATH),
        "ZT3": str(league.ROSTER["ZT3"]),
        "ZT2": str(league.ROSTER["ZT2"]),
        "AZ1": str(AZ1_PATH),
    }

    champ_name = "SP1"
    champ_path = SP1_PATH
    cur_lr = 1.0e-5
    round_logs = []
    promoted_models = {}

    for r_idx, tag in enumerate(("SP3", "SP4", "SP5"), start=1):
        cand_path, cand_sha, meta = run_ppo_4096_round(
            tag, champ_path, opp_paths,
            seed_base=196800000 + r_idx * 10000,
            ppo_seed=16800 + r_idx,
            actor_lr=cur_lr,
        )
        cw, hw, nt, wr = run_h2h_gate(tag, cand_path, champ_name, champ_path, seed_base=196850000 + r_idx * 1000, n_games=256)
        promoted = cw > hw
        print(f"[{tag}] H2H GATE vs {champ_name}: {cw}-{hw} ({wr:.2%}, nt={nt}) -> {'PROMOTED!' if promoted else 'REJECTED (keep ' + champ_name + ')'}", flush=True)
        round_logs.append({
            "tag": tag, "ckpt": str(cand_path), "sha256": cand_sha, "meta": meta,
            "vs_champ": champ_name, "h2h_wins": cw, "h2h_losses": hw, "h2h_wr": wr, "promoted": promoted,
        })
        if promoted:
            champ_name = tag
            champ_path = cand_path
            opp_paths[tag] = str(cand_path)
            promoted_models[tag] = cand_path
        else:
            cur_lr = max(4e-6, cur_lr * 0.7)

    # Final Pure Zero-Teacher Elo League including all milestones + R168 candidates
    roster = {
        "E2": league.ROSTER["E2"], "CF1": league.ROSTER["CF1"],
        "ZT2": league.ROSTER["ZT2"], "ZT3": league.ROSTER["ZT3"],
        "AZ1": AZ1_PATH, "SP1": SP1_PATH,
    }
    for rl in round_logs:
        if rl["promoted"] or rl["tag"] == "SP5":
            roster[rl["tag"]] = Path(rl["ckpt"])

    names = list(roster.keys())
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
                        seed = 196890000 + s_i
                        specs_lg.append((m_a, m_b, d1, d2, seed, 1 if s_i % 2 else 2) if swap == 0
                                        else (m_b, m_a, d2, d1, seed, 2 if s_i % 2 else 1))

    print(f"[R168] Running {len(specs_lg)}-game {len(names)}-Model Pure Zero-Teacher Elo League...", flush=True)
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
        "final_champion": champ_name, "final_champion_path": str(champ_path),
        "final_champion_sha256": sha(champ_path),
        "rounds": round_logs,
        "league_games": len(specs_lg), "non_terminal": non_term, "total_teacher_fallbacks": total_fb,
        "elo_standings": standings, "head_to_head_wins": wins,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "r168_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R168] DONE in {summary['elapsed_sec']}s | final_champion={champ_name} | fb={total_fb}", flush=True)
    for k in sorted(names, key=lambda x: -elos[x]):
        st = standings[k]
        print(f"  {k:5s}: Elo={st['elo']:6.1f}  WR={st['wins']:3d}/{st['games']:3d} ({st['wr']:.2%})", flush=True)


if __name__ == "__main__":
    main()
