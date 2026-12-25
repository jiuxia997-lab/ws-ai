"""WS-AI R160: First 100% Zero-Teacher Self-Play & Counterfactual Training (R158_v3_F2 -> R160_v3_ZT1).

Trains ONLY group_adapters.5 (choose_other: owns mulligan, slot_place, choose_multi, counter, end_discard,
level, choose) via:
1. 100% Zero-Teacher Self-Play (ZERO HeuristicDriver calls on learner!): 512 8x8 games of F2 (ZERO_TEACHER_SCOPE)
   playing against F2 / Heuristic, collecting win-weighted RL trajectories on the newly taken-over zero-teacher
   decisions (mulligan, slot_place, choose_multi, counter, end_discard) using advantage-weighted REINFORCE /
   policy-gradient updates!
2. Strong KL anchor on existing level & single-choose frames from F2 so existing F2 performance stays intact.
3. Exact 0.0 drift verified on frozen adapters 0,1,2,3,4 (main_action, clock, climax, attack, yesno).
4. Dual Holdout Evaluation (8x8 512-pair + Old 3x3 576-pair) comparing F2_zero_teacher vs ZT1_zero_teacher
   (100.0% model decisions, 0 teacher fallbacks) and F2_standard vs ZT1_standard!
"""
from collections import Counter, defaultdict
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
R160 = BASE / "r160"
F2_PATH = BASE / "r153" / "r158_ppo_from_cf1" / "r153_v3_F2.pt"
F2_SHA = "da1696899a26a7fb2baf9420ad50edf4b39b878b485c5692427a9d7a03d900cd"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import players  # noqa: E402
import training_gate as g  # noqa: E402
from r141_tactical_anchor import strict_kl_loss  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]
OLD_3 = ["tuizi", "xingta", "airen_v2"]
BASE_SCOPE = {"level", "clock", "main_action", "climax_play", "attack_choice", "attack_mode", "yesno", "choose"}

_DB = None
_DECKS = None
_MODEL = None
_MODELS = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def exact_mcnemar(b_over_a: int, a_over_b: int) -> float:
    n = b_over_a + a_over_b
    if n == 0:
        return 1.0
    k = min(b_over_a, a_over_b)
    log_half = math.log(0.5)
    lg_n = math.lgamma(n + 1)
    p = sum(math.exp(lg_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + n * log_half) for i in range(k + 1)) * 2.0
    return min(1.0, p)


def _init_collect_worker():
    global _DB, _DECKS, _MODEL
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL)
    assert sha(F2_PATH) == F2_SHA
    _MODEL = a.build_model_from_checkpoint(a.load_checkpoint(F2_PATH)).eval().requires_grad_(False)


@torch.inference_mode()
def _collect_zt_episode(spec):
    """Run a 100% zero-teacher episode (learner uses ZERO_TEACHER_SCOPE with stochastic exploration),
    recording all newly taken-over decisions (mulligan, slot_place, choose_multi, counter, end_discard)
    plus KL anchor frames for existing level/choose and frozen-group checks."""
    seed, pair, seat, first, opp_kind = spec
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = True
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r160-zt-{seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *row: None

    # Use mild exploration (category_mix_eps=0.10) on learner so mulligan/slot/choose_multi explore diverse choices
    learner = a.ArenaDriver(
        eng, _MODEL, torch.Generator().manual_seed(seed),
        record=True, model_decisions=a.ZERO_TEACHER_SCOPE, category_mix_eps=0.10,
    )
    if opp_kind == "selfplay":
        opp = a.ArenaDriver(
            eng, _MODEL, torch.Generator().manual_seed(seed + 7919),
            record=False, model_decisions=a.ZERO_TEACHER_SCOPE, category_mix_eps=0.0,
        )
    else:
        opp = players.HeuristicDriver(eng)

    game = eng.play_game(first_player=first - 1)
    req = next(game)
    step = 0
    zt_steps = []
    anc_choose_level = []
    anc_frozen = []
    try:
        while req is not None and step < 2048:
            p = req["p"]
            t = req["t"]
            if p == seat:
                pre_len = len(learner.trajectory)
                ans = learner.answer(req)
                new_decs = learner.trajectory[pre_len:]
                # Record newly taken-over decisions for advantage-weighted policy gradient
                if t in ("mulligan", "slot_place", "counter", "end_discard") or (t == "choose" and req.get("amt", 1) > 1):
                    for d in new_decs:
                        # Infer action categories (all choose_select except last skip if optional)
                        n_act = d.candidates.shape[0]
                        is_opt = (t in ("mulligan", "counter") or (t == "choose" and bool(req.get("opt", False))))
                        cats = [a.CATEGORY_INDEX["choose_select"]] * n_act
                        if is_opt and n_act >= 2:
                            cats[-1] = a.CATEGORY_INDEX["choose_skip"]
                        zt_steps.append({
                            "t": t,
                            "state": d.state.numpy(),
                            "candidates": d.candidates.numpy(),
                            "card_ids": d.card_ids.numpy(),
                            "categories": cats,
                            "index": d.index,
                        })
                elif t in ("level", "choose") and new_decs and len(anc_choose_level) < 8:
                    d = new_decs[0]
                    actions = a.enumerate_actions(eng, req)
                    if actions and len(actions) == d.candidates.shape[0]:
                        cats = a.action_categories(t, actions)
                        lp, _, _, _ = _MODEL.policy_distribution(
                            d.state.unsqueeze(0), d.candidates.unsqueeze(0), d.card_ids.unsqueeze(0),
                            categories=torch.tensor([cats], dtype=torch.long),
                            mask=torch.ones(1, len(actions), dtype=torch.bool),
                            yesno_v1=a.yn.batch([None]),
                        )
                        anc_choose_level.append({
                            "t": t,
                            "state": d.state.numpy(),
                            "candidates": d.candidates.numpy(),
                            "card_ids": d.card_ids.numpy(),
                            "categories": cats,
                            "ref_probs": lp[0].exp().numpy(),
                        })
                elif t in ("main_action", "clock", "climax_play", "attack_choice", "attack_mode", "yesno") and new_decs and len(anc_frozen) < 4:
                    d = new_decs[0]
                    actions = a.enumerate_actions(eng, req)
                    if actions and len(actions) == d.candidates.shape[0]:
                        anc_frozen.append({
                            "t": t,
                            "state": d.state.numpy(),
                            "candidates": d.candidates.numpy(),
                            "card_ids": d.card_ids.numpy(),
                            "categories": a.action_categories(t, actions),
                            "yesno_v1": a.yn.live(_MODEL, eng, req),
                        })
            else:
                ans = opp.answer(req)
            eng.rows.append({"seq": step})
            req = game.send(ans)
            step += 1
    except StopIteration as stop:
        w = stop.value if stop.value is not None else gs.winner
        win = 1 if w == seat - 1 else (0 if w is not None else None)
    except Exception:
        win = None
    if win is None:
        return None
    fb = sum(v for (_, src), v in learner.decision_sources.items() if src in ("fallback", "heuristic"))
    assert fb == 0, f"Unexpected teacher fallback in ZERO_TEACHER_SCOPE: {learner.decision_sources}"
    for s_item in zt_steps:
        s_item["reward"] = 1.0 if win == 1 else -1.0
    return (win, zt_steps, anc_choose_level, anc_frozen)


def _forward_rec(model, rec):
    s = torch.as_tensor(rec["state"], dtype=torch.float32).unsqueeze(0)
    c = torch.as_tensor(rec["candidates"], dtype=torch.float32).unsqueeze(0)
    ids = torch.as_tensor(rec["card_ids"], dtype=torch.long).unsqueeze(0)
    cats = torch.as_tensor(rec["categories"], dtype=torch.long).unsqueeze(0)
    mask = torch.ones(1, ids.shape[1], dtype=torch.bool)
    yn_v1 = a.yn.batch([rec.get("yesno_v1")])
    lp, _, _, _ = model.policy_distribution(s, c, ids, categories=cats, mask=mask, yesno_v1=yn_v1)
    return lp[0]


def _init_eval_worker(ckpt_map):
    global _DB, _DECKS, _MODELS
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL)
    _MODELS = {
        name: a.build_model_from_checkpoint(a.load_checkpoint(Path(path))).eval().requires_grad_(False)
        for name, path in ckpt_map.items()
    }


@torch.inference_mode()
def _eval_one(args):
    tag, model_key, zero_teacher, seed, pair, seat, first = args
    model = _MODELS[model_key]
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = bool(zero_teacher)
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r160-eval-{tag}-{seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *row: None
    scope = a.ZERO_TEACHER_SCOPE if zero_teacher else BASE_SCOPE
    learner = a.ArenaDriver(eng, model, torch.Generator().manual_seed(seed), record=False, model_decisions=scope)
    opp = players.HeuristicDriver(eng)
    aux = players.HeuristicDriver(eng)
    game = eng.play_game(first_player=first - 1)
    req = next(game)
    step = 0
    try:
        while req is not None and step < 2048:
            p = req["p"]
            t = req["t"]
            if p == seat:
                if not zero_teacher and t == "choose" and g.choose_teacher_reason(eng, req):
                    ans = aux.answer(req)
                elif t in scope:
                    ans = learner.answer(req)
                else:
                    ans = aux.answer(req)
            else:
                ans = opp.answer(req)
            eng.rows.append({"seq": step})
            req = game.send(ans)
            step += 1
    except StopIteration as stop:
        w = stop.value if stop.value is not None else gs.winner
        win = 1 if w == seat - 1 else (0 if w is not None else None)
    except Exception:
        win = None
    fb = sum(v for (_, src), v in learner.decision_sources.items() if src in ("fallback", "heuristic"))
    return (tag, seed, pair[seat - 1], win, fb)


def eval_suite(ckpt_map, runs, specs, label):
    tasks = [(tag, mk, zt, seed, pair, seat, first) for tag, mk, zt in runs for seed, pair, seat, first in specs]
    by_tag = defaultdict(list)
    with ProcessPoolExecutor(max_workers=8, initializer=_init_eval_worker, initargs=(ckpt_map,)) as pool:
        for res in pool.map(_eval_one, tasks, chunksize=8):
            by_tag[res[0]].append(res)
    out = {}
    seed_maps = {}
    for tag, _, _ in runs:
        rows = by_tag[tag]
        valid = [r for r in rows if r[3] is not None]
        wins = sum(r[3] for r in valid)
        fb = sum(r[4] for r in valid)
        by_dk = {}
        for dk in sorted({r[2] for r in valid}):
            dr = [r for r in valid if r[2] == dk]
            by_dk[dk] = {"n": len(dr), "wins": sum(r[3] for r in dr), "wr": round(sum(r[3] for r in dr) / len(dr), 4)}
        out[tag] = {"n": len(valid), "wins": wins, "wr": round(wins / len(valid), 4), "teacher_fallbacks": fb, "by_deck": by_dk}
        seed_maps[tag] = {r[1]: r[3] for r in valid}
        print(f"  [{label}] {tag:18s}: {wins}/{len(valid)} ({out[tag]['wr']*100:.2f}%) teacher_fallbacks={fb}", flush=True)
    paired = {}
    for a_tag, b_tag in (("F2_zt", "ZT1_zt"), ("F2_std", "ZT1_std")):
        if a_tag in seed_maps and b_tag in seed_maps:
            common = sorted(set(seed_maps[a_tag]) & set(seed_maps[b_tag]))
            bo = sum(1 for s in common if seed_maps[b_tag][s] == 1 and seed_maps[a_tag][s] == 0)
            ao = sum(1 for s in common if seed_maps[a_tag][s] == 1 and seed_maps[b_tag][s] == 0)
            diff = round(100.0 * (sum(seed_maps[b_tag][s] for s in common) - sum(seed_maps[a_tag][s] for s in common)) / len(common), 2)
            paired[f"{b_tag}_vs_{a_tag}"] = {
                "common": len(common), "diff_pp": diff, "b_over_a": bo, "a_over_b": ao,
                "mcnemar_p": round(exact_mcnemar(bo, ao), 6),
            }
    return {"models": out, "paired": paired}


def main():
    t0 = time.perf_counter()
    assert sha(F2_PATH) == F2_SHA
    out_dir = R160 / "zero_teacher_zt1"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Collect 512 100% zero-teacher episodes across all 8 decks (256 selfplay + 256 heuristic)
    specs = []
    idx = 0
    for d_i, dk in enumerate(DECK_POOL):
        for j in range(64):
            idx += 1
            opp_dk = DECK_POOL[(d_i + j) % len(DECK_POOL)]
            seat = 1 if (j % 2 == 0) else 2
            first = 1 if ((j // 2) % 2 == 0) else 2
            pair = [dk, opp_dk] if seat == 1 else [opp_dk, dk]
            opp_kind = "selfplay" if (j < 32) else "heuristic"
            specs.append((196010000 + idx, pair, seat, first, opp_kind))

    print(f"[R160] Collecting {len(specs)} 100% Zero-Teacher episodes (0 heuristic fallbacks)...", flush=True)
    zt_steps, anc_cl, anc_frozen = [], [], []
    wins = 0
    n_ok = 0
    with ProcessPoolExecutor(max_workers=8, initializer=_init_collect_worker) as pool:
        for res in pool.map(_collect_zt_episode, specs, chunksize=4):
            if res is None:
                continue
            w, zs, ac, af = res
            n_ok += 1
            wins += w
            zt_steps.extend(zs)
            anc_cl.extend(ac)
            anc_frozen.extend(af)

    by_t = Counter(s["t"] for s in zt_steps)
    print(f"[R160] Collected {n_ok}/{len(specs)} eps (wr={wins/max(1,n_ok)*100:.1f}%), zt_steps={len(zt_steps)} {dict(by_t)}, anc_cl={len(anc_cl)}", flush=True)

    # 2. Advantage-weighted policy gradient on ONLY group_adapters.5 (choose_other) with strong KL anchor
    torch.manual_seed(160101)
    rng = random.Random(160101)
    ckpt = a.load_checkpoint(F2_PATH)
    model = a.build_model_from_checkpoint(ckpt)
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("group_adapters.5."))
    trainable = [p for p in model.parameters() if p.requires_grad]

    check_frozen = rng.sample(anc_frozen, min(300, len(anc_frozen)))
    model.eval()
    with torch.inference_mode():
        pre_frozen_lps = [_forward_rec(model, fr).clone() for fr in check_frozen]

    # Center rewards to zero-mean advantage per decision type
    mean_r = sum(s["reward"] for s in zt_steps) / max(1, len(zt_steps))
    for s_item in zt_steps:
        s_item["adv"] = s_item["reward"] - mean_r

    opt = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
    n_steps = 300
    kl_coef = 8.0
    model.train()
    for step in range(1, n_steps + 1):
        opt.zero_grad()
        pg_losses = []
        for s_item in rng.sample(zt_steps, min(32, len(zt_steps))):
            lp = _forward_rec(model, s_item)
            # Advantage-weighted negative log-likelihood (only push up winning actions, gently push down losing)
            adv = float(s_item["adv"])
            w = 1.0 if adv > 0 else 0.35
            pg_losses.append(-w * adv * lp[s_item["index"]])
        loss_pg = torch.stack(pg_losses).mean()

        kl_losses = []
        for fr in rng.sample(anc_cl, min(24, len(anc_cl))):
            lp = _forward_rec(model, fr)
            p_ref = torch.as_tensor(fr["ref_probs"], dtype=torch.float32)
            m1 = torch.ones(1, lp.numel(), dtype=torch.bool)
            w1 = torch.ones(1, dtype=torch.float32)
            kl_losses.append(strict_kl_loss(lp.unsqueeze(0), p_ref.unsqueeze(0), m1, w1))
        loss_kl = torch.stack(kl_losses).mean()

        loss = loss_pg + kl_coef * loss_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % 100 == 0 or step == n_steps:
            print(f"  step {step:3d}/{n_steps}: loss_pg={loss_pg.item():+.4f} loss_kl={loss_kl.item():.5f}", flush=True)

    model.eval()
    with torch.inference_mode():
        max_frozen_drift = max(
            float((pre_lp - _forward_rec(model, fr)).abs().max().item())
            for pre_lp, fr in zip(pre_frozen_lps, check_frozen)
        )
    print(f"[R160] max_frozen_drift (adapters 0,1,2,3,4) = {max_frozen_drift}", flush=True)
    assert max_frozen_drift == 0.0

    zt1_path = out_dir / "r160_v3_ZT1.pt"
    new_ckpt = dict(ckpt)
    new_ckpt["model"] = model.state_dict()
    assert any(not torch.equal(new_ckpt["model"][k], ckpt["model"][k]) for k in ckpt["model"])
    new_ckpt["parent_checkpoint_sha256"] = F2_SHA
    torch.save(new_ckpt, zt1_path)
    zt1_sha = sha(zt1_path)
    print(f"[R160] Saved {zt1_path} SHA256={zt1_sha}", flush=True)

    # 3. Dual Holdout Evaluation (100% Zero-Teacher AND Standard Scope)
    ckpt_map = {"F2": str(F2_PATH), "ZT1": str(zt1_path)}
    runs = [("F2_zt", "F2", True), ("ZT1_zt", "ZT1", True), ("F2_std", "F2", False), ("ZT1_std", "ZT1", False)]
    specs_8x8 = []
    s_i = 0
    for d1 in DECK_POOL:
        for d2 in DECK_POOL:
            for seat in (1, 2):
                for first in (1, 2):
                    for rep in range(2):
                        s_i += 1
                        specs_8x8.append((195390000 + s_i, [d1, d2], seat, first))
    specs_3x3 = []
    s_i = 0
    for d1 in OLD_3:
        for d2 in OLD_3:
            for seat in (1, 2):
                for first in (1, 2):
                    for rep in range(16):
                        s_i += 1
                        specs_3x3.append((193950000 + s_i, [d1, d2], seat, first))

    res_8x8 = eval_suite(ckpt_map, runs, specs_8x8, "8x8_512")
    res_3x3 = eval_suite(ckpt_map, runs[:2], specs_3x3, "3x3_576_ZT")

    summary = {
        "parent_ckpt": str(F2_PATH),
        "parent_sha256": F2_SHA,
        "zt1_ckpt": str(zt1_path),
        "zt1_sha256": zt1_sha,
        "collected_episodes": n_ok,
        "zt_steps_by_type": dict(by_t),
        "max_frozen_drift": max_frozen_drift,
        "holdout_8x8_512": res_8x8,
        "holdout_3x3_576_zt": res_3x3,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "r160_zt1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R160] DONE in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
