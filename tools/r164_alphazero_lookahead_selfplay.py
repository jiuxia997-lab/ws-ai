"""WS-AI R164: AlphaZero Lookahead + Pure Zero-Teacher Self-Play on FEATURE_SCHEMA_V3 (ZT3_s3 -> R164_v3_AZ1).

100% Teacher-Free (0% HeuristicDriver in search, self-play, and league evaluation; teacher_fallbacks == 0!):
1. Starts from lossless schema-v3 init `r163_v3_ZT3_schema3_init.pt` (universal CardDB quest + prompt-intent features).
2. Phase 1 (Lookahead Search): Runs 160 8x8 pure zero-teacher self-play games; at high-leverage tactical nodes
   (level with unmet quest, RestAndMoveToBackstage choose, climax_play, clock, choose, attack_choice), branches
   with K=6 paired self-play rollouts per candidate to compute true self-play Q(s, a) and search-improved policy targets.
3. Phase 2 (Pure Self-Play League Rollouts): Collects 384 full 8x8 zero-teacher self-play games vs {ZT3, ZT2, CF1, F2}
   with true terminal outcomes z in {+1, -1} for Advantage-Weighted Policy (AWR) + Value learning.
4. Phase 3 (Joint Schema-v3 Training): Trains state/action/critic input projections (opening the new schema-v3 semantic
   features!) + group_adapters + critic head with trust-region KL anchor to ZT3_s3 -> `R164_v3_AZ1.pt`.
5. Phase 4 (Verification):
   - Evaluates `AZ1` in the 100% Pure Zero-Teacher Self-Play Elo League (vs ZT3, ZT2, CF1, F2, E2);
   - Directly measures 3 tactical metrics (ZT3 vs AZ1): gay Level-quest completion rate, hyj Experience-8000
     completion rate, and RestAndMoveToBackstage standing-attacker waste rate!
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
OUT = BASE / "r174" / "observer_sampling_v1" / "az1_lookahead"
INIT_S3 = BASE / "r163" / "selfplay_league" / "r163_v3_ZT3_schema3_init.pt"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import quest_features as qf  # noqa: E402
import live_search as ls
import training_gate as g  # noqa: E402
from r141_tactical_anchor import strict_kl_loss  # noqa: E402
import r163_selfplay_league as league  # noqa: E402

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
    eng.episode = f"r164-{seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *r: None
    return gs, eng


@torch.inference_mode()
def _run_selfplay_branch(pair, ep_seed, first, prefix_answers, branch_answer, cf_seed):
    """Replay prefix_answers, apply branch_answer, then run 100% Zero-Teacher Self-Play to terminal."""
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
        eng.rows.append({"seq": step})
        ls.sample_replay_world(eng, req, [_DECKS[k] for k in pair], cf_seed)
        req = gen.send(branch_answer)
        step += 1
        while req is not None and step < 2048:
            ans = p1.answer(req) if req["p"] == 1 else p2.answer(req)
            eng.rows.append({"seq": step})
            req = gen.send(ans)
            step += 1
    except StopIteration:
        pass
    return gs.winner


@torch.inference_mode()
def _collect_lookahead_episode(spec):
    """Run 1 pure zero-teacher self-play game and perform K=6 paired lookahead search at key tactical nodes."""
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
    max_nodes = 4
    K = 6
    try:
        while req is not None and step < 2048:
            seat = req["p"]
            t = req["t"]
            drv = p1 if seat == 1 else p2

            # Decide whether to run lookahead search at this node
            do_search = False
            if len(search_nodes) < max_nodes and t in ("level", "choose", "climax_play", "clock"):
                acts = a.enumerate_actions(eng, req)
                if acts and len(acts) >= 2:
                    s_sem, c_sem = qf.extract_semantic_features(eng, req, acts)
                    if t == "level" and (s_sem[4] > 0.5 or any(c[2] > 0.5 for c in c_sem)):
                        do_search = True
                    elif t == "choose" and s_sem[2] > 0.5:  # RestAndMoveToBackstage!
                        do_search = True
                    elif t == "choose" and s_sem[3] > 0.5:  # PutIntoLevel!
                        do_search = True
                    elif t in ("clock", "climax_play") and (step % 7 == 0):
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
                # Pick up to 4 informative candidates: top-2 by model + quest-satisfying + skip/rested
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
                        wins_c = 0
                        valid_c = 0
                        for k in range(K):
                            cf_seed = ep_seed * 100 + len(search_nodes) * 20 + k + 1
                            w = _run_selfplay_branch(pair, ep_seed, first, prefix_answers, acts[ci].answer, cf_seed)
                            if w in (0, 1):
                                valid_c += 1
                                if w == (seat - 1):
                                    wins_c += 1
                        if valid_c == K:
                            q_vals[ci] = wins_c / valid_c
                    if len(q_vals) == len(cand_idxs):
                        q_max = max(q_vals.values())
                        q_min = min(q_vals.values())
                        if q_max - q_min >= 0.25:
                            # Build search-improved target distribution over ALL actions (concentrated on evaluated winners)
                            best_ci = max(q_vals, key=lambda idx_k: q_vals[idx_k])
                            # Soft target over evaluated candidates with temperature 0.20
                            logits_q = torch.full((len(acts),), -1e9, dtype=torch.float32)
                            for ci, qv in q_vals.items():
                                logits_q[ci] = qv / 0.20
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


@torch.inference_mode()
def _collect_selfplay_rollout(spec):
    """Collect 1 full 100% Zero-Teacher Self-Play episode vs league opponent for AWR + Value + KL anchor."""
    ep_seed, pair, seat, first, opp_name = spec
    gs, eng = _make_eng(pair, ep_seed)
    learner = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(ep_seed + 1),
                            record=False, greedy=False, model_decisions=a.ZERO_TEACHER_SCOPE)
    opp_m = _MODEL if opp_name == "SELF" else _OPPS[opp_name]
    opp = a.ArenaDriver(eng, opp_m, torch.Generator().manual_seed(ep_seed + 2),
                        record=False, greedy=False, model_decisions=a.ZERO_TEACHER_SCOPE)
    gen = eng.play_game(first_player=first - 1)
    req = next(gen)
    step = 0
    recs = []
    try:
        while req is not None and step < 2048:
            p = req["p"]
            t = req["t"]
            if p == seat:
                # Record standard enumerable steps for AWR + Value + KL anchor
                acts = a.enumerate_actions(eng, req)
                if acts and len(acts) >= 2 and t in ("main_action", "clock", "level", "climax_play", "attack_choice", "attack_mode", "choose", "yesno"):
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
                    if len(recs) < 28:
                        recs.append({
                            "state": s.numpy(), "candidates": c_t.numpy(), "card_ids": ids.numpy(),
                            "categories": cats, "yn_feat": yn_feat, "act_idx": idx,
                            "p_ref": probs.numpy(), "val_old": float(val[0].item()),
                        })
                else:
                    ans = learner.answer(req)
            else:
                ans = opp.answer(req)
            eng.rows.append({"seq": step})
            req = gen.send(ans)
            step += 1
    except StopIteration:
        pass
    z = 1.0 if gs.winner == (seat - 1) else -1.0
    for r in recs:
        r["z"] = z
    return recs, int(gs.winner == (seat - 1))


@torch.inference_mode()
def _eval_tactical_metrics(model_path: Path):
    """Measure real tactical behavior on gay (Level quest), hyj (Exp 8000), and RestAndMoveToBackstage."""
    root = Path(os.environ["WS_GAME_ROOT"])
    db = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    decks = a.load_decks(db, root, DECK_POOL)
    m = a.build_model_from_checkpoint(a.load_checkpoint(model_path)).eval().requires_grad_(False)
    q_gay = qf.analyze_deck_quests(db, decks["gay"])
    q_hyj = qf.analyze_deck_quests(db, decks["hyj"])

    gay_quest_met, gay_games = 0, 0
    hyj_exp_met, hyj_games = 0, 0
    back_total, back_stand_waste, back_rest_good, back_skip = 0, 0, 0, 0

    for dk, n_g in (("gay", 32), ("hyj", 32), ("airen_v2", 16)):
        for i in range(n_g):
            opp_dk = DECK_POOL[(i + 3) % 8]
            seed = 196490000 + hash((dk, i)) % 50000
            gs = g.ObservedState(db, [decks[dk], decks[opp_dk]], seed=seed)
            gs.moves = []
            eng = g.StrictEngine(gs, seed, deck_reorder=True)
            eng.clock_audit = True; eng.slot_enabled = True; eng.protected_seats = {1, 2}
            eng.rule_audit = Counter(); eng.episode = "tac"; eng.rows = [{"seq": 0}]; eng.attack_observer = lambda *r: None
            p1 = a.ArenaDriver(eng, m, torch.Generator().manual_seed(seed + 1), record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)
            p2 = a.ArenaDriver(eng, m, torch.Generator().manual_seed(seed + 2), record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)
            gen = eng.play_game(first_player=i % 2)
            req = next(gen)
            step = 0
            try:
                while req is not None and step < 2048:
                    if req["p"] == 1 and req["t"] == "choose":
                        acts = a.enumerate_actions(eng, req)
                        if acts and len(acts) >= 2:
                            s_sem, c_sem = qf.extract_semantic_features(eng, req, acts)
                            if s_sem[2] > 0.5:  # RestAndMoveToBackstage
                                ans = p1.answer(req)
                                ci = next((k for k, x in enumerate(acts) if x.answer == ans), None)
                                if ci is not None:
                                    back_total += 1
                                    if c_sem[ci][3] > 0.5:
                                        back_stand_waste += 1
                                    elif c_sem[ci][4] > 0.5:
                                        back_rest_good += 1
                                    elif c_sem[ci][5] > 0.5:
                                        back_skip += 1
                                req = gen.send(ans); step += 1; continue
                    ans = p1.answer(req) if req["p"] == 1 else p2.answer(req)
                    req = gen.send(ans); step += 1
            except StopIteration:
                pass
            p0 = gs.players[0]
            if dk == "gay" and p0.level >= 1:
                gay_games += 1
                if not q_gay.unmet_level_reqs(p0.level_zone.cards):
                    gay_quest_met += 1
            elif dk == "hyj" and p0.level >= 1:
                hyj_games += 1
                if q_hyj.current_experience(p0.level_zone.cards) >= q_hyj.max_exp_req:
                    hyj_exp_met += 1

    return {
        "gay_level_quest_met": f"{gay_quest_met}/{gay_games} ({gay_quest_met/max(1,gay_games):.1%})",
        "hyj_exp8000_met": f"{hyj_exp_met}/{hyj_games} ({hyj_exp_met/max(1,hyj_games):.1%})",
        "backstage_retreat": {
            "total": back_total,
            "standing_attacker_wasted": back_stand_waste,
            "waste_rate": round(back_stand_waste / max(1, back_total), 4),
            "rested_saved": back_rest_good,
            "skipped": back_skip,
        },
    }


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
    logp, _, _, val = model.policy_distribution(states, cands, ids, categories=cats, mask=mask, yesno_v1=yn_v1)
    return logp, mask, val


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    assert INIT_S3.is_file(), f"Missing {INIT_S3}"
    init_sha = sha(INIT_S3)
    opp_paths = {k: str(v) for k, v in league.ROSTER.items()}

    # Phase 1: Pure Zero-Teacher Lookahead Search (160 episodes, weighted toward gay/hyj/airen_v2 + all 8 decks)
    search_specs = []
    idx = 0
    for r in range(2):
        for i in range(8):
            for j in range(8):
                idx += 1
                search_specs.append((196410000 + idx, (DECK_POOL[i], DECK_POOL[j]), 1 if idx % 2 else 2))
    # Extra 32 episodes focused on quest/backstage decks (gay, hyj, airen_v2) vs all 8 decks
    for dk in ("gay", "hyj", "airen_v2", "gay"):
        for opp_dk in DECK_POOL:
            idx += 1
            search_specs.append((196410000 + idx, (dk, opp_dk), 1 if idx % 2 else 2))

    print(f"[R164-AZ1] Phase 1: Running Pure Zero-Teacher Lookahead Search on {len(search_specs)} episodes (K=6, 0% teacher)...", flush=True)
    search_nodes = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(str(INIT_S3), opp_paths)) as ex:
        for nodes in ex.map(_collect_lookahead_episode, search_specs, chunksize=2):
            search_nodes.extend(nodes)
    n_quest = sum(1 for x in search_nodes if x["is_quest"])
    n_back = sum(1 for x in search_nodes if x["is_back"])
    print(f"[R164-AZ1] Phase 1 done ({time.time()-t0:.1f}s): {len(search_nodes)} high-signal lookahead nodes "
          f"(quest={n_quest}, backstage={n_back})", flush=True)

    # Phase 2: Pure Zero-Teacher Self-Play League Rollouts (384 full games, 0% teacher!)
    sp_specs = []
    opp_cycle = ["SELF", "ZT3", "ZT2", "CF1", "F2", "SELF"]
    idx = 0
    for r in range(6):
        for i in range(8):
            for j in range(8):
                idx += 1
                sp_specs.append((196420000 + idx, (DECK_POOL[i], DECK_POOL[j]),
                                 1 if idx % 2 else 2, 1 if (idx // 2) % 2 else 2, opp_cycle[r]))
    print(f"[R164-AZ1] Phase 2: Running {len(sp_specs)} Pure Zero-Teacher Self-Play games (0% teacher)...", flush=True)
    sp_recs = []
    sp_wins = 0
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(str(INIT_S3), opp_paths)) as ex:
        for recs, w in ex.map(_collect_selfplay_rollout, sp_specs, chunksize=4):
            sp_recs.extend(recs)
            sp_wins += w
    print(f"[R164-AZ1] Phase 2 done ({time.time()-t0:.1f}s): {len(sp_recs)} self-play steps, WR={sp_wins}/{len(sp_specs)} ({sp_wins/len(sp_specs):.2%})", flush=True)

    # Phase 3: Joint Schema-v3 AlphaZero Training (unfreeze input encoders + all 6 group_adapters + critic!)
    ckpt = a.load_checkpoint(INIT_S3)
    model = a.build_model_from_checkpoint(ckpt)
    for p in model.parameters():
        p.requires_grad_(False)
    trainable = []
    for name, p in model.named_parameters():
        if name.startswith((
            "state_encoder.0.", "action_encoder.0.", "critic_encoder.0.",
            "group_adapters.", "critic.",
        )):
            p.requires_grad_(True)
            trainable.append(p)
    opt = torch.optim.Adam(trainable, lr=3e-4, weight_decay=1e-5)

    rng = random.Random(16401)
    model.train()
    steps = 450
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        # 1. AlphaZero Lookahead Search policy distillation (pure self-play Q targets!)
        loss_search = torch.tensor(0.0)
        if search_nodes:
            b_s = rng.sample(search_nodes, min(32, len(search_nodes)))
            lp_s, m_s, _ = _eval_batch(model, b_s)
            pt_s = torch.zeros_like(lp_s)
            for i, x in enumerate(b_s):
                pt_s[i, :len(x["p_search"])] = torch.from_numpy(x["p_search"])
            loss_search = -(pt_s * lp_s.clamp_min(-30.0) * m_s.float()).sum(dim=1).mean()

        # 2. Pure Self-Play AWR + Value + Trust-Region KL Anchor
        b_sp = rng.sample(sp_recs, min(64, len(sp_recs)))
        lp_sp, m_sp, val_sp = _eval_batch(model, b_sp)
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

        loss = 1.5 * loss_search + 0.35 * loss_awr + 0.5 * loss_val + 4.0 * loss_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % 150 == 0 or step == steps:
            print(f"  step {step:3d}/{steps}: search={loss_search.item():.4f} awr={loss_awr.item():.4f} "
                  f"val={loss_val.item():.4f} kl={loss_kl.item():.5f}", flush=True)

    model.eval()
    out_ckpt = OUT / "r164_v3_AZ1.pt"
    new_ckpt = dict(ckpt)
    new_ckpt["feature_schema_version"] = a.FEATURE_SCHEMA_V3
    new_ckpt["parent_sha256"] = init_sha
    new_ckpt["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    new_ckpt["r164_meta"] = {
        "search_nodes": len(search_nodes), "quest_nodes": n_quest, "backstage_nodes": n_back,
        "selfplay_steps": len(sp_recs), "train_steps": steps,
    }
    torch.save(new_ckpt, out_ckpt)
    az1_sha = sha(out_ckpt)
    print(f"[R164-AZ1] Saved {out_ckpt} SHA256={az1_sha}", flush=True)

    # Phase 4a: Tactical Metrics Comparison (ZT3_s3 vs AZ1)
    print("[R164-AZ1] Phase 4a: Measuring real tactical metrics (gay quest, hyj Exp 8000, backstage waste)...", flush=True)
    tac_before = _eval_tactical_metrics(INIT_S3)
    tac_after = _eval_tactical_metrics(out_ckpt)
    print("  BEFORE (ZT3_s3):", json.dumps(tac_before), flush=True)
    print("  AFTER  (AZ1)   :", json.dumps(tac_after), flush=True)

    # Phase 4b: Full 6-Model Pure Zero-Teacher Self-Play Elo League (960 games, 0% teacher!)
    roster6 = dict(league.ROSTER)
    roster6["AZ1"] = out_ckpt
    names = list(roster6.keys())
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
                        seed = 196450000 + s_i
                        if swap == 0:
                            specs_lg.append((m_a, m_b, d1, d2, seed, 1 if s_i % 2 else 2))
                        else:
                            specs_lg.append((m_b, m_a, d2, d1, seed, 2 if s_i % 2 else 1))

    print(f"[R164-AZ1] Phase 4b: Running {len(specs_lg)}-game 6-Model Pure Zero-Teacher Elo League...", flush=True)
    wins = {a_n: {b_n: 0 for b_n in names} for a_n in names}
    games = {a_n: {b_n: 0 for b_n in names} for a_n in names}
    total_fb = 0
    paths_str = {k: str(v) for k, v in roster6.items()}
    with ProcessPoolExecutor(max_workers=8, initializer=league._init_worker, initargs=(paths_str,)) as ex:
        for m1, m2, winner, fb in ex.map(league._play_match, specs_lg, chunksize=4):
            total_fb += fb
            if winner == 0:
                wins[m1][m2] += 1
            elif winner == 1:
                wins[m2][m1] += 1
            else:
                raise RuntimeError(f"Non-terminal winner={winner}")
            games[m1][m2] += 1
            games[m2][m1] += 1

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
        "init_ckpt": str(INIT_S3), "init_sha256": init_sha,
        "az1_ckpt": str(out_ckpt), "az1_sha256": az1_sha,
        "search_nodes": len(search_nodes), "quest_nodes": n_quest, "backstage_nodes": n_back,
        "selfplay_steps": len(sp_recs),
        "tactical_before_ZT3": tac_before,
        "tactical_after_AZ1": tac_after,
        "league_games": len(specs_lg), "total_teacher_fallbacks": total_fb,
        "elo_standings": standings,
        "head_to_head_wins": wins,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "r164_az1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R164-AZ1] DONE in {summary['elapsed_sec']}s | total_teacher_fallbacks={total_fb}", flush=True)
    for k in sorted(names, key=lambda x: -elos[x]):
        st = standings[k]
        print(f"  {k:5s}: Elo={st['elo']:6.1f}  WR={st['wins']:3d}/{st['games']:3d} ({st['wr']:.2%})", flush=True)
    print(f"  Head-to-head AZ1 vs ZT3: {wins['AZ1']['ZT3']}-{wins['ZT3']['AZ1']}", flush=True)


if __name__ == "__main__":
    main()
