"""WS-AI R165: Fast 2-Turn Value-Bootstrapped Lookahead AlphaZero (AZ1 -> AZ2 -> AZ3, 0% Weak Teacher).

Upgrades R164's full-game lookahead to true AlphaZero Value-Bootstrapped Lookahead:
- Each lookahead branch runs for `horizon_turns = 2` turns of 100% Zero-Teacher Self-Play, then evaluates
  non-terminal leaf states using the trained Critic Value Network `V(s) -> (V+1)/2` (~8x faster than full-game rollouts!).
- Runs TWO consecutive 0%-teacher AlphaZero iterations:
  * Iter 1: `R164_v3_AZ1` -> `R165_v3_AZ2` (320 lookahead eps + 512 pure self-play league games)
  * Iter 2: `R165_v3_AZ2` -> `R165_v3_AZ3` (320 lookahead eps + 512 pure self-play league games)
- Evaluates ALL 7 models (`AZ3, AZ2, AZ1, ZT2, ZT3, CF1, E2`) in a 1,344-game 100% Pure Zero-Teacher Elo League
  (`total_teacher_fallbacks == 0`) plus tracks `gay` Level quest, `hyj` Exp-8000, and `RestAndMoveToBackstage` waste!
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
OUT = BASE / "r174" / "observer_sampling_v1" / "az_bootstrapped"
AZ1_PATH = BASE / "r174" / "observer_sampling_v1" / "az1_lookahead" / "r164_v3_AZ1.pt"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import quest_features as qf  # noqa: E402
import live_search as ls
import training_gate as g  # noqa: E402
from r141_tactical_anchor import strict_kl_loss  # noqa: E402
import r163_selfplay_league as league  # noqa: E402
import r164_alphazero_lookahead_selfplay as r164  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]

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


def _make_eng(pair, seed):
    gs = ls.TrackedState(_DB, [_DECKS[pair[0]], _DECKS[pair[1]]], seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = True
    eng.protected_seats = {1, 2}
    eng.rule_audit = Counter()
    eng.episode = f"r165-{seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *r: None
    return gs, eng


@torch.inference_mode()
def _leaf_value_for_seat(eng, req, target_seat: int) -> float:
    """Evaluate a non-terminal leaf state in [0, 1] from target_seat's perspective using the Critic."""
    acts = a.enumerate_actions(eng, req)
    if not acts:
        acts = [a.Action([], skip=True, kind="skip", amount=0)]
    s, c_t = a.observe(eng, req, acts[:1], action_encoding=2, feature_schema_version=a.FEATURE_SCHEMA_V3)
    # Critic only needs state_encoder/critic_encoder!
    v = float(_MODEL.critic(_MODEL.critic_encoder(s.unsqueeze(0))).squeeze().item())
    v = max(-1.0, min(1.0, v))
    # Critic predicts value for req["p"]; flip sign if req["p"] != target_seat
    if req["p"] != target_seat:
        v = -v
    return 0.5 * (v + 1.0)


@torch.inference_mode()
def _run_bootstrapped_branch(pair, ep_seed, first, prefix_answers, branch_answer, target_seat, cf_seed, horizon_turns=2):
    """Replay prefix_answers, take branch_answer, play up to `horizon_turns` turns, then bootstrap with Critic V(s)."""
    gs, eng = _make_eng(pair, ep_seed)
    p1 = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(cf_seed + 1),
                       record=False, greedy=False, model_decisions=a.ZERO_TEACHER_SCOPE)
    p2 = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(cf_seed + 2),
                       record=False, greedy=False, model_decisions=a.ZERO_TEACHER_SCOPE)
    gen = eng.play_game(first_player=first - 1)
    req = next(gen)
    step = 0
    try:
        for ans in prefix_answers:
            if req is None:
                return None
            eng.rows.append({"seq": step})
            req = gen.send(ans)
            step += 1
        if req is None:
            return None
        start_turn = gs.turn_no
        eng.rows.append({"seq": step})
        ls.sample_replay_world(eng, req, [_DECKS[k] for k in pair], cf_seed)
        req = gen.send(branch_answer)
        step += 1
        while req is not None and step < 2048:
            if gs.turn_no >= start_turn + horizon_turns and req["t"] in ("clock", "main_action", "attack_choice", "level"):
                return _leaf_value_for_seat(eng, req, target_seat)
            ans = p1.answer(req) if req["p"] == 1 else p2.answer(req)
            eng.rows.append({"seq": step})
            req = gen.send(ans)
            step += 1
    except StopIteration:
        pass
    if gs.winner in (0, 1):
        return 1.0 if gs.winner == (target_seat - 1) else 0.0
    return None


@torch.inference_mode()
def _collect_bootstrapped_episode(spec):
    """Run 1 pure zero-teacher game with fast 2-turn value-bootstrapped lookahead (K=4 paired seeds)."""
    ep_seed, pair, first = spec
    gs, eng = _make_eng(pair, ep_seed)
    p1 = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(ep_seed + 11),
                       record=False, greedy=False, model_decisions=a.ZERO_TEACHER_SCOPE)
    p2 = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(ep_seed + 22),
                       record=False, greedy=False, model_decisions=a.ZERO_TEACHER_SCOPE)
    gen = eng.play_game(first_player=first - 1)
    req = next(gen)
    step = 0
    prefix_answers = []
    search_nodes = []
    max_nodes = 6
    K = 4
    try:
        while req is not None and step < 2048:
            seat = req["p"]
            t = req["t"]
            drv = p1 if seat == 1 else p2

            do_search = False
            if len(search_nodes) < max_nodes and t in ("level", "choose", "climax_play", "clock", "attack_choice"):
                acts = a.enumerate_actions(eng, req)
                if acts and len(acts) >= 2:
                    s_sem, c_sem = qf.extract_semantic_features(eng, req, acts)
                    if t == "level" and (s_sem[4] > 0.5 or any(c[2] > 0.5 for c in c_sem)):
                        do_search = True
                    elif t == "choose" and (s_sem[2] > 0.5 or s_sem[3] > 0.5):
                        do_search = True
                    elif t in ("clock", "climax_play", "choose", "attack_choice") and (step % 8 == 0):
                        do_search = True

            if do_search:
                s, c_t = a.observe(eng, req, acts, action_encoding=2, feature_schema_version=a.FEATURE_SCHEMA_V3)
                ids = torch.tensor([_MODEL.card_lookup.get((x.card or {}).get("id"), 0) for x in acts], dtype=torch.long)
                cats = a.action_categories(t, acts)
                lp, _, _, _ = _MODEL.policy_distribution(
                    s.unsqueeze(0), c_t.unsqueeze(0), ids.unsqueeze(0),
                    categories=torch.tensor([cats], dtype=torch.long),
                    mask=torch.ones((1, len(acts)), dtype=torch.bool),
                    yesno_v1=a.yn.batch([None]),
                )
                probs = lp[0].exp()
                cand_idxs = list(torch.topk(probs, min(2, len(acts))).indices.tolist())
                for ci, cs in enumerate(c_sem):
                    if cs[0] > 0.5 or cs[2] > 0.5 or cs[4] > 0.5 or cs[5] > 0.5:
                        if ci not in cand_idxs and len(cand_idxs) < 4:
                            cand_idxs.append(ci)
                if len(cand_idxs) < min(3, len(acts)):
                    for ci in range(len(acts)):
                        if ci not in cand_idxs and len(cand_idxs) < min(3, len(acts)):
                            cand_idxs.append(ci)

                if len(cand_idxs) >= 2:
                    q_vals = {}
                    for ci in cand_idxs:
                        tot_v, cnt_v = 0.0, 0
                        for k in range(K):
                            cf_seed = ep_seed * 100 + len(search_nodes) * 16 + k + 1
                            v = _run_bootstrapped_branch(pair, ep_seed, first, prefix_answers, acts[ci].answer, seat, cf_seed, horizon_turns=2)
                            if v is not None:
                                tot_v += v
                                cnt_v += 1
                        if cnt_v == K:
                            q_vals[ci] = tot_v / cnt_v
                    if len(q_vals) == len(cand_idxs):
                        q_max = max(q_vals.values())
                        q_min = min(q_vals.values())
                        # Bootstrapped leaf values are lower-variance than binary terminal -> threshold 0.08
                        if q_max - q_min >= 0.08:
                            best_ci = max(q_vals, key=lambda idx_k: q_vals[idx_k])
                            logits_q = torch.full((len(acts),), -1e9, dtype=torch.float32)
                            for ci, qv in q_vals.items():
                                logits_q[ci] = qv / 0.12
                            p_search = torch.softmax(logits_q, dim=0).numpy()
                            search_nodes.append({
                                "state": s.numpy(), "candidates": c_t.numpy(),
                                "card_ids": ids.numpy(), "categories": cats,
                                "p_search": p_search, "best_idx": best_ci,
                                "q_gap": round(q_max - q_min, 3), "t": t,
                                "is_quest": bool(s_sem[4] > 0.5), "is_back": bool(s_sem[2] > 0.5),
                                "p_ref": probs.numpy(),
                            })

            ans = drv.answer(req)
            prefix_answers.append(ans)
            eng.rows.append({"seq": step})
            req = gen.send(ans)
            step += 1
    except StopIteration:
        pass
    return search_nodes


def run_iteration(iter_tag: str, parent_ckpt: Path, opp_paths: dict, seed_base: int, train_seed: int):
    t0 = time.time()
    parent_sha = sha(parent_ckpt)

    # 1. 320 episodes of 2-turn value-bootstrapped lookahead (extra coverage on gay/hyj/airen_v2 + full 8x8)
    search_specs = []
    idx = 0
    for r in range(4):
        for i in range(8):
            for j in range(8):
                idx += 1
                search_specs.append((seed_base + idx, (DECK_POOL[i], DECK_POOL[j]), 1 if idx % 2 else 2))
    for dk in ("gay", "hyj", "airen_v2", "gay", "hyj", "gay", "hyj", "airen_v2"):
        for opp_dk in DECK_POOL:
            idx += 1
            search_specs.append((seed_base + idx, (dk, opp_dk), 1 if idx % 2 else 2))

    print(f"[{iter_tag}] Phase 1: 2-Turn Bootstrapped Lookahead on {len(search_specs)} episodes (K=4, 0% teacher)...", flush=True)
    search_nodes = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(str(parent_ckpt), opp_paths)) as ex:
        for nodes in ex.map(_collect_bootstrapped_episode, search_specs, chunksize=4):
            search_nodes.extend(nodes)
    n_quest = sum(1 for x in search_nodes if x["is_quest"])
    n_back = sum(1 for x in search_nodes if x["is_back"])
    print(f"[{iter_tag}] Phase 1 done ({time.time()-t0:.1f}s): {len(search_nodes)} lookahead nodes (quest={n_quest}, backstage={n_back})", flush=True)

    # 2. 512 full pure zero-teacher self-play league games (0% teacher!)
    sp_specs = []
    opp_keys = list(opp_paths.keys())
    opp_cycle = ["SELF", opp_keys[-1], "ZT2", "ZT3", "SELF", opp_keys[-1], "CF1", "SELF"]
    idx = 0
    for r in range(8):
        for i in range(8):
            for j in range(8):
                idx += 1
                sp_specs.append((seed_base + 50000 + idx, (DECK_POOL[i], DECK_POOL[j]),
                                 1 if idx % 2 else 2, 1 if (idx // 2) % 2 else 2, opp_cycle[r]))
    print(f"[{iter_tag}] Phase 2: {len(sp_specs)} Pure Zero-Teacher Self-Play games...", flush=True)
    sp_recs = []
    sp_wins = 0
    with ProcessPoolExecutor(max_workers=8, initializer=r164._init_worker, initargs=(str(parent_ckpt), opp_paths)) as ex:
        for recs, w in ex.map(r164._collect_selfplay_rollout, sp_specs, chunksize=4):
            sp_recs.extend(recs)
            sp_wins += w
    print(f"[{iter_tag}] Phase 2 done ({time.time()-t0:.1f}s): {len(sp_recs)} steps, WR={sp_wins}/{len(sp_specs)} ({sp_wins/len(sp_specs):.2%})", flush=True)

    # 3. Joint AlphaZero Training (schema=3 input encoders + all 6 adapters + critic)
    ckpt = a.load_checkpoint(parent_ckpt)
    model = a.build_model_from_checkpoint(ckpt)
    for p in model.parameters():
        p.requires_grad_(False)
    trainable = []
    for name, p in model.named_parameters():
        if name.startswith(("state_encoder.0.", "action_encoder.0.", "critic_encoder.0.", "group_adapters.", "critic.")):
            p.requires_grad_(True)
            trainable.append(p)
    opt = torch.optim.Adam(trainable, lr=2.5e-4, weight_decay=1e-5)

    rng = random.Random(train_seed)
    model.train()
    steps = 600
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        loss_search = torch.tensor(0.0)
        if search_nodes:
            b_s = rng.sample(search_nodes, min(48, len(search_nodes)))
            lp_s, m_s, _ = r164._eval_batch(model, b_s)
            pt_s = torch.zeros_like(lp_s)
            for i, x in enumerate(b_s):
                pt_s[i, :len(x["p_search"])] = torch.from_numpy(x["p_search"])
            loss_search = -(pt_s * lp_s.clamp_min(-30.0) * m_s.float()).sum(dim=1).mean()

        b_sp = rng.sample(sp_recs, min(64, len(sp_recs)))
        lp_sp, m_sp, val_sp = r164._eval_batch(model, b_sp)
        z_t = torch.tensor([x["z"] for x in b_sp], dtype=torch.float32)
        act_t = torch.tensor([x["act_idx"] for x in b_sp], dtype=torch.long)
        adv = (z_t - torch.tensor([x["val_old"] for x in b_sp], dtype=torch.float32)).clamp(-2.0, 2.0)
        awr_w = torch.exp(0.5 * adv).clamp(0.1, 4.0)
        chosen_lp = lp_sp.gather(1, act_t.unsqueeze(1)).squeeze(1)
        loss_awr = -(awr_w * chosen_lp).mean()
        loss_val = F.mse_loss(val_sp.squeeze(-1), z_t)

        pref_sp = torch.zeros_like(lp_sp)
        for i, x in enumerate(b_sp):
            pref_sp[i, :len(x["p_ref"])] = torch.from_numpy(x["p_ref"])
        loss_kl = strict_kl_loss(lp_sp, pref_sp, m_sp, torch.ones(len(b_sp)))

        loss = 1.6 * loss_search + 0.40 * loss_awr + 0.5 * loss_val + 4.5 * loss_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % 200 == 0 or step == steps:
            print(f"  [{iter_tag}] step {step:3d}/{steps}: search={loss_search.item():.4f} awr={loss_awr.item():.4f} "
                  f"val={loss_val.item():.4f} kl={loss_kl.item():.5f}", flush=True)

    model.eval()
    out_ckpt = OUT / f"r165_v3_{iter_tag}.pt"
    new_ckpt = dict(ckpt)
    new_ckpt["feature_schema_version"] = a.FEATURE_SCHEMA_V3
    new_ckpt["parent_sha256"] = parent_sha
    new_ckpt["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    new_ckpt["r165_meta"] = {
        "iter": iter_tag, "search_nodes": len(search_nodes), "quest_nodes": n_quest,
        "backstage_nodes": n_back, "selfplay_steps": len(sp_recs), "train_steps": steps,
    }
    torch.save(new_ckpt, out_ckpt)
    out_sha = sha(out_ckpt)
    print(f"[{iter_tag}] Saved {out_ckpt.name} SHA256={out_sha[:16]}... ({time.time()-t0:.1f}s)", flush=True)
    return out_ckpt, out_sha, {"search_nodes": len(search_nodes), "quest_nodes": n_quest, "backstage_nodes": n_back, "selfplay_steps": len(sp_recs)}


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    assert AZ1_PATH.is_file()

    opp_paths = {k: str(v) for k, v in league.ROSTER.items()}
    opp_paths["AZ1"] = str(AZ1_PATH)

    eval_only = "--eval-only" in sys.argv
    if eval_only:
        az2_ckpt = OUT / "r165_v3_AZ2.pt"
        az3_ckpt = OUT / "r165_v3_AZ3.pt"
        az2_sha, az3_sha = sha(az2_ckpt), sha(az3_ckpt)
        m_az2 = a.load_checkpoint(az2_ckpt).get("r165_meta", {})
        m_az3 = a.load_checkpoint(az3_ckpt).get("r165_meta", {})
    else:
        # Iter 1: AZ1 -> AZ2
        az2_ckpt, az2_sha, m_az2 = run_iteration("AZ2", AZ1_PATH, opp_paths, seed_base=196510000, train_seed=16501)
        opp_paths["AZ2"] = str(az2_ckpt)
        # Iter 2: AZ2 -> AZ3
        az3_ckpt, az3_sha, m_az3 = run_iteration("AZ3", az2_ckpt, opp_paths, seed_base=196520000, train_seed=16502)

    # Tactical metrics for AZ2 & AZ3
    print("[R165] Measuring real tactical metrics for AZ2 and AZ3...", flush=True)
    tac_az2 = r164._eval_tactical_metrics(az2_ckpt)
    tac_az3 = r164._eval_tactical_metrics(az3_ckpt)
    print("  AZ2 tactical:", json.dumps(tac_az2), flush=True)
    print("  AZ3 tactical:", json.dumps(tac_az3), flush=True)

    # 7-Model Pure Zero-Teacher Self-Play Elo League (21 pairs x 64 games = 1,344 games, 0% teacher!)
    roster7 = {
        "E2": league.ROSTER["E2"], "CF1": league.ROSTER["CF1"],
        "ZT2": league.ROSTER["ZT2"], "ZT3": league.ROSTER["ZT3"],
        "AZ1": AZ1_PATH, "AZ2": az2_ckpt, "AZ3": az3_ckpt,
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
                        seed = 196560000 + s_i
                        if swap == 0:
                            specs_lg.append((m_a, m_b, d1, d2, seed, 1 if s_i % 2 else 2))
                        else:
                            specs_lg.append((m_b, m_a, d2, d1, seed, 2 if s_i % 2 else 1))

    print(f"[R165] Running {len(specs_lg)}-game 7-Model Pure Zero-Teacher Elo League (0% teacher)...", flush=True)
    wins = {a_n: {b_n: 0 for b_n in names} for a_n in names}
    games = {a_n: {b_n: 0 for b_n in names} for a_n in names}
    total_fb = 0
    non_term = 0
    paths_str = {k: str(v) for k, v in roster7.items()}
    with ProcessPoolExecutor(max_workers=8, initializer=league._init_worker, initargs=(paths_str,)) as ex:
        for m1, m2, winner, fb in ex.map(league._play_match, specs_lg, chunksize=4):
            total_fb += fb
            if winner == 0:
                wins[m1][m2] += 1
                games[m1][m2] += 1
                games[m2][m1] += 1
            elif winner == 1:
                wins[m2][m1] += 1
                games[m1][m2] += 1
                games[m2][m1] += 1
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
        "az2_ckpt": str(az2_ckpt), "az2_sha256": az2_sha, "az2_meta": m_az2, "az2_tactical": tac_az2,
        "az3_ckpt": str(az3_ckpt), "az3_sha256": az3_sha, "az3_meta": m_az3, "az3_tactical": tac_az3,
        "league_games": len(specs_lg), "non_terminal": non_term, "total_teacher_fallbacks": total_fb,
        "elo_standings": standings, "head_to_head_wins": wins,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "r165_az2_az3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R165] DONE in {summary['elapsed_sec']}s | total_teacher_fallbacks={total_fb}", flush=True)
    for k in sorted(names, key=lambda x: -elos[x]):
        st = standings[k]
        print(f"  {k:5s}: Elo={st['elo']:6.1f}  WR={st['wins']:3d}/{st['games']:3d} ({st['wr']:.2%})", flush=True)
    print(f"  H2H AZ3 vs ZT3: {wins['AZ3']['ZT3']}-{wins['ZT3']['AZ3']} | AZ3 vs ZT2: {wins['AZ3']['ZT2']}-{wins['ZT2']['AZ3']}", flush=True)


if __name__ == "__main__":
    main()
