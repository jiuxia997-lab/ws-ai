"""WS-AI R156 Stage 2 & 3: Decoupled ArenaNetV3 Adapter Distillation (R153_v3_E2 -> R156_v3_CF1)
& Dual Holdout Verification (8x8 512-pair + Old 3x3 576-pair).

Trains ONLY the 4 statistically-verified decoupled adapters of ArenaNetV3:
- group_adapters.0 (main_action):  t1_first_overplay (+4.03 pp, p=0.0140) + KL anchor on non-T1 main_action
- group_adapters.1 (clock):        clock_lv3 (+4.30 pp, p=0.000010) + KL anchor on clock lv0/1/2
- group_adapters.2 (climax):       low_atk_climax t1/atk1 (+4.73 pp, p=0.0126) + KL anchor on atk>=2 climax
- group_adapters.5 (choose_other): level_color (+4.38 pp, p=0.000002) + KL anchor on choose/non-color-lock level

Freezes ALL shared backbone, critic, group_adapters.3 (attack), and group_adapters.4 (yesno) -> EXACT 0.0 drift!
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
R156 = BASE / "r156"
CF_PATH = R156 / "stage1_blunder_cf" / "blunder_cf_records.pt"
E2_PATH = BASE / "r153" / "ppo_8deck_v3" / "r153_v3_E2.pt"
E2_SHA = "15880409929442957b7f694b67210df4db9d05de65127211c1e68d09ead04f3b"
P1_PATH = BASE / "r141" / "ppo_from_C1" / "r139_v2_P1.pt"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import players  # noqa: E402
import training_gate as g  # noqa: E402
from r141_tactical_anchor import strict_kl_loss  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]
OLD_3 = ["tuizi", "xingta", "airen_v2"]
SCOPE = {"level", "clock", "main_action", "climax_play", "attack_choice", "attack_mode", "yesno", "choose"}

_DB = None
_DECKS = None
_MODEL = None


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


def _forward_one(model, rec):
    s = torch.as_tensor(rec["state"], dtype=torch.float32).unsqueeze(0)
    c = torch.as_tensor(rec["candidates"], dtype=torch.float32).unsqueeze(0)
    ids = torch.as_tensor(rec["card_ids"], dtype=torch.long).unsqueeze(0)
    cats = torch.as_tensor(rec["categories"], dtype=torch.long).unsqueeze(0)
    mask = torch.ones(1, ids.shape[1], dtype=torch.bool)
    yn_v1 = a.yn.batch([rec["yesno_v1"]])
    lp, _, _, _ = model.policy_distribution(s, c, ids, categories=cats, mask=mask, yesno_v1=yn_v1)
    return lp[0]


def _init_anchor_worker():
    global _DB, _DECKS, _MODEL
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL)
    _MODEL = a.build_model_from_checkpoint(a.load_checkpoint(E2_PATH)).eval().requires_grad_(False)


@torch.inference_mode()
def _collect_anchor_ep(spec):
    seed, pair, seat, first = spec
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = False
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r156-anc-{seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *row: None
    learner = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(seed), record=False, model_decisions=SCOPE)
    opp = a.ArenaDriver(eng, _MODEL, torch.Generator().manual_seed(seed + 7919), record=False, model_decisions=SCOPE)
    aux = players.HeuristicDriver(eng)
    game = eng.play_game(first_player=first - 1)
    req = next(game)
    frames = []
    step = 0
    while req is not None and step < 2048:
        p = req["p"]
        t = req["t"]
        if p == seat and t in SCOPE and not (t == "choose" and g.choose_teacher_reason(eng, req)):
            actions = a.enumerate_actions(eng, req)
            if len(actions) >= 2:
                me = gs.players[seat - 1]
                me_lv = me.level_zone.size
                stand_front = sum(1 for s_name in ("left", "mid", "right")
                                  if me.stage[s_name].top is not None and me.stage[s_name].top.pos == "Stand")
                s, c = a.observe(eng, req, actions, action_encoding=2, feature_schema_version=2)
                ids = torch.tensor([_MODEL.card_lookup.get((x.card or {}).get("id"), 0) for x in actions], dtype=torch.long)
                cats = torch.tensor(a.action_categories(t, actions), dtype=torch.long)
                yn_v1 = a.yn.live(_MODEL, eng, req)
                lp, _, _, _ = _MODEL.policy_distribution(
                    s.unsqueeze(0), c.unsqueeze(0), ids.unsqueeze(0),
                    categories=cats.unsqueeze(0),
                    mask=torch.ones(1, len(actions), dtype=torch.bool),
                    yesno_v1=a.yn.batch([yn_v1]),
                )
                frames.append({
                    "t": t,
                    "lv": me_lv,
                    "turn_no": gs.turn_no,
                    "stand_front": stand_front,
                    "has_act": any(x.kind == "use_act" for x in actions),
                    "state": s.numpy(),
                    "candidates": c.numpy(),
                    "card_ids": ids.numpy(),
                    "categories": cats.numpy(),
                    "yesno_v1": yn_v1,
                    "ref_probs": lp[0].exp().numpy(),
                })
        if p == seat:
            ans = aux.answer(req) if (t == "choose" and g.choose_teacher_reason(eng, req)) else (learner.answer(req) if t in SCOPE else aux.answer(req))
        else:
            ans = aux.answer(req) if (t == "choose" and g.choose_teacher_reason(eng, req)) else (opp.answer(req) if t in SCOPE else aux.answer(req))
        eng.rows.append({"seq": step})
        try:
            req = game.send(ans)
        except StopIteration:
            req = None
        step += 1
    return frames


def _eval_cf_probe(model, recs):
    if not recs:
        return {"n": 0, "mean_p_tac": 0.0, "top1_tac": 0.0}
    ps = []
    top1 = 0
    with torch.inference_mode():
        for r in recs:
            lp = _forward_one(model, r)
            probs = lp.exp()
            ps.append(float(probs[r["tac_idx"]].item()))
            if int(lp.argmax().item()) == r["tac_idx"]:
                top1 += 1
    return {
        "n": len(recs),
        "mean_p_tac": round(sum(ps) / len(ps), 4),
        "top1_tac": round(top1 / len(recs), 4),
    }


# Holdout evaluator worker
_EVAL_MODELS = None


def _init_eval_worker(ckpt_map):
    global _DB, _DECKS, _EVAL_MODELS
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL)
    _EVAL_MODELS = {
        name: a.build_model_from_checkpoint(a.load_checkpoint(Path(path))).eval().requires_grad_(False)
        for name, path in ckpt_map.items()
    }


@torch.inference_mode()
def _eval_one_game(args):
    model_name, seed, pair, seat, first = args
    model = _EVAL_MODELS[model_name]
    gs = g.ObservedState(_DB, [_DECKS[k] for k in pair], seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = False
    eng.protected_seats = {seat}
    eng.rule_audit = Counter()
    eng.episode = f"r156-eval-{model_name}-{seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *row: None
    learner = a.ArenaDriver(eng, model, torch.Generator().manual_seed(seed), record=False, model_decisions=SCOPE)
    opp = players.HeuristicDriver(eng)
    aux = players.HeuristicDriver(eng)
    game = eng.play_game(first_player=first - 1)
    req = next(game)
    step = 0
    act_used = 0
    t1_chars = 0
    t1_cx = 0
    lv3_clk_skips = 0
    lv3_clk_total = 0
    try:
        while req is not None and step < 2048:
            p = req["p"]
            t = req["t"]
            if p == seat:
                if t == "choose" and g.choose_teacher_reason(eng, req):
                    ans = aux.answer(req)
                elif t in SCOPE:
                    me = gs.players[seat - 1]
                    ans = learner.answer(req)
                    if t == "main_action" and isinstance(ans, dict) and ans.get("kind") == "use_act":
                        act_used += 1
                    if t == "main_action" and gs.turn_no == 1 and isinstance(ans, dict) and ans.get("kind") == "play_char":
                        t1_chars += 1
                    if t == "climax_play" and gs.turn_no == 1 and ans is not None and ans != -1:
                        t1_cx += 1
                    if t == "clock" and me.level_zone.size == 3:
                        lv3_clk_total += 1
                        if ans is None or ans == -1:
                            lv3_clk_skips += 1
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
    return (model_name, seed, pair[seat - 1], win, act_used, t1_chars, t1_cx, lv3_clk_skips, lv3_clk_total)


def run_holdout(ckpt_map, specs, label):
    tasks = []
    for name in ckpt_map:
        for seed, pair, seat, first in specs:
            tasks.append((name, seed, pair, seat, first))
    by_model = defaultdict(list)
    with ProcessPoolExecutor(max_workers=8, initializer=_init_eval_worker, initargs=(ckpt_map,)) as pool:
        for res in pool.map(_eval_one_game, tasks, chunksize=8):
            by_model[res[0]].append(res)
    out = {}
    for name, rows in by_model.items():
        valid = [r for r in rows if r[3] is not None]
        wins = sum(r[3] for r in valid)
        by_dk = {}
        for dk in sorted({r[2] for r in valid}):
            dr = [r for r in valid if r[2] == dk]
            by_dk[dk] = {"n": len(dr), "wins": sum(r[3] for r in dr), "wr": round(sum(r[3] for r in dr) / len(dr), 4)}
        lv3_tot = sum(r[8] for r in valid)
        out[name] = {
            "n": len(valid),
            "wins": wins,
            "wr": round(wins / len(valid), 4) if valid else 0.0,
            "act_used": sum(r[4] for r in valid),
            "t1_overplay_games": sum(1 for r in valid if r[5] >= 2),
            "t1_climax_games": sum(1 for r in valid if r[6] >= 1),
            "lv3_clk_skip_rate": round(sum(r[7] for r in valid) / lv3_tot, 4) if lv3_tot else 0.0,
            "by_deck": by_dk,
            "_by_seed": {r[1]: r[3] for r in valid},
        }
    # Paired McNemar CF1 vs E2
    a_map = out["R153_v3_E2"]["_by_seed"]
    b_map = out["R156_v3_CF1"]["_by_seed"]
    common = sorted(set(a_map) & set(b_map))
    b_over_a = sum(1 for s in common if b_map[s] == 1 and a_map[s] == 0)
    a_over_b = sum(1 for s in common if a_map[s] == 1 and b_map[s] == 0)
    diff_pp = round(100.0 * (sum(b_map[s] for s in common) - sum(a_map[s] for s in common)) / len(common), 2)
    paired = {
        "common": len(common),
        "E2_wins": sum(a_map[s] for s in common),
        "CF1_wins": sum(b_map[s] for s in common),
        "diff_pp": diff_pp,
        "CF1_over_E2": b_over_a,
        "E2_over_CF1": a_over_b,
        "mcnemar_p": round(exact_mcnemar(b_over_a, a_over_b), 6),
    }
    for name in out:
        del out[name]["_by_seed"]
    print(
        f"[{label}] E2={out['R153_v3_E2']['wins']}/{out['R153_v3_E2']['n']} ({out['R153_v3_E2']['wr']*100:.2f}%) "
        f"-> CF1={out['R156_v3_CF1']['wins']}/{out['R156_v3_CF1']['n']} ({out['R156_v3_CF1']['wr']*100:.2f}%) "
        f"diff={diff_pp:+.2f} pp ({b_over_a}:{a_over_b}, p={paired['mcnemar_p']:.6f})",
        flush=True,
    )
    print(
        f"   Blunders E2->CF1: t1_overplay={out['R153_v3_E2']['t1_overplay_games']}->{out['R156_v3_CF1']['t1_overplay_games']} "
        f"t1_cx={out['R153_v3_E2']['t1_climax_games']}->{out['R156_v3_CF1']['t1_climax_games']} "
        f"lv3_skip={out['R153_v3_E2']['lv3_clk_skip_rate']*100:.1f}%->{out['R156_v3_CF1']['lv3_clk_skip_rate']*100:.1f}% "
        f"act={out['R153_v3_E2']['act_used']}->{out['R156_v3_CF1']['act_used']}",
        flush=True,
    )
    return {"models": out, "paired_CF1_vs_E2": paired}


def main():
    t0 = time.perf_counter()
    assert sha(E2_PATH) == E2_SHA
    out_dir = R156 / "distill"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Stage 1 CF records (filter to the 4 statistically significant positive families)
    all_cf = torch.load(CF_PATH, weights_only=False)
    active_fams = ("level_color", "clock_lv3", "t1_first_overplay", "low_atk_climax")
    train_by_fam = defaultdict(list)
    test_by_fam = defaultdict(list)
    for r in all_cf:
        fam = r["family"]
        if fam not in active_fams:
            continue
        if fam == "low_atk_climax" and r["subtag"] == "atk0":
            continue  # Exclude atk0 (-7.81 pp); keep only t1 & atk1 (+4.73 pp, p=0.0126)
        if r["split"] == "train":
            # Assign calibrated target probability based on paired CF outcome
            if r["label"] == 1:
                tgt, w = 0.90, 2.0
            elif r["label"] == 0:
                tgt, w = (0.45 if fam == "level_color" else 0.25), 0.6
            else:
                tgt, w = (0.78 if fam == "level_color" else 0.72), 1.0
            train_by_fam[fam].append((r, tgt, w))
        else:
            test_by_fam[fam].append(r)

    print("[R156-S2] Train CF counts:", {k: len(v) for k, v in train_by_fam.items()}, flush=True)

    # 2. Collect 128 fresh KL anchor episodes (195690001..195690128) across all 8 decks
    anc_specs = []
    idx = 0
    for d_i, dk in enumerate(DECK_POOL):
        for j in range(16):
            idx += 1
            opp_dk = DECK_POOL[(d_i + j) % len(DECK_POOL)]
            seat = 1 if (j % 2 == 0) else 2
            first = 1 if ((j // 2) % 2 == 0) else 2
            pair = [dk, opp_dk] if seat == 1 else [opp_dk, dk]
            anc_specs.append((195690000 + idx, pair, seat, first))
    anchor_frames = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init_anchor_worker) as pool:
        for chunk in pool.map(_collect_anchor_ep, anc_specs, chunksize=4):
            anchor_frames.extend(chunk)

    anc_main = [fr for fr in anchor_frames if fr["t"] == "main_action" and fr["turn_no"] >= 2]
    anc_clk = [fr for fr in anchor_frames if fr["t"] == "clock" and fr["lv"] in (0, 1, 2)]
    anc_cx = [fr for fr in anchor_frames if fr["t"] == "climax_play" and fr["turn_no"] >= 2 and fr["stand_front"] >= 2]
    anc_other = [fr for fr in anchor_frames if fr["t"] == "choose"]
    anc_frozen = [fr for fr in anchor_frames if fr["t"] in ("attack_choice", "attack_mode", "yesno")]
    print(
        f"[R156-S2] Anchor pools: main={len(anc_main)} clk012={len(anc_clk)} cx2+={len(anc_cx)} "
        f"choose={len(anc_other)} frozen_check={len(anc_frozen)}",
        flush=True,
    )

    # 3. Load R153_v3_E2 and freeze EVERYTHING except group_adapters.{0,1,2,5}
    torch.manual_seed(156101)
    rng = random.Random(156101)
    ckpt = a.load_checkpoint(E2_PATH)
    model = a.build_model_from_checkpoint(ckpt)
    allowed_prefixes = ("group_adapters.0.", "group_adapters.1.", "group_adapters.2.", "group_adapters.5.")
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(allowed_prefixes))
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[R156-S2] Trainable params (adapters 0,1,2,5 only): {sum(p.numel() for p in trainable):,} / {sum(p.numel() for p in model.parameters()):,}", flush=True)

    # Snapshot frozen-group logps before training
    check_frozen = rng.sample(anc_frozen, min(300, len(anc_frozen)))
    model.eval()
    with torch.inference_mode():
        pre_frozen_lps = [_forward_one(model, fr).clone() for fr in check_frozen]
    pre_probes = {fam: _eval_cf_probe(model, test_by_fam[fam]) for fam in active_fams}

    # 4. Joint decoupled distillation (4 adapters updated independently with strong per-group KL anchors)
    opt = torch.optim.AdamW(trainable, lr=4e-4, weight_decay=1e-4)
    n_steps = 350
    kl_coef = 6.0
    model.train()
    for step in range(1, n_steps + 1):
        opt.zero_grad()
        cf_losses = []
        for fam in active_fams:
            pool_f = train_by_fam[fam]
            if not pool_f:
                continue
            for r, tgt, w in rng.sample(pool_f, min(8, len(pool_f))):
                lp = _forward_one(model, r)
                p_tac = lp[r["tac_idx"]].exp().clamp(1e-6, 1.0 - 1e-6)
                bce = -(tgt * torch.log(p_tac) + (1.0 - tgt) * torch.log(1.0 - p_tac))
                cf_losses.append(w * bce)
        loss_cf = torch.stack(cf_losses).mean()

        kl_losses = []
        for pool_a, bsz in ((anc_main, 16), (anc_clk, 16), (anc_cx, 12), (anc_other, 12)):
            if not pool_a:
                continue
            for fr in rng.sample(pool_a, min(bsz, len(pool_a))):
                lp = _forward_one(model, fr)
                p_ref = torch.as_tensor(fr["ref_probs"], dtype=torch.float32)
                m1 = torch.ones(1, lp.numel(), dtype=torch.bool)
                w1 = torch.ones(1, dtype=torch.float32)
                kl_losses.append(strict_kl_loss(lp.unsqueeze(0), p_ref.unsqueeze(0), m1, w1))
        loss_kl = torch.stack(kl_losses).mean()

        loss = loss_cf + kl_coef * loss_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % 50 == 0 or step == n_steps:
            print(f"  step {step:3d}/{n_steps}: loss_cf={loss_cf.item():.4f} loss_kl={loss_kl.item():.5f}", flush=True)

    model.eval()
    post_probes = {fam: _eval_cf_probe(model, test_by_fam[fam]) for fam in active_fams}
    with torch.inference_mode():
        max_frozen_drift = max(
            float((pre_lp - _forward_one(model, fr)).abs().max().item())
            for pre_lp, fr in zip(pre_frozen_lps, check_frozen)
        )
    print(f"[R156-S2] max_frozen_drift (attack+yesno) = {max_frozen_drift}", flush=True)
    assert max_frozen_drift == 0.0, f"Expected exact 0.0 drift on frozen groups, got {max_frozen_drift}"
    for fam in active_fams:
        print(f"  probe [{fam:18s}]: pre={pre_probes[fam]} -> post={post_probes[fam]}", flush=True)

    # Save R156_v3_CF1 checkpoint (arena.load_checkpoint reads key "model")
    cf1_path = out_dir / "r156_v3_CF1.pt"
    new_ckpt = dict(ckpt)
    new_ckpt["model"] = model.state_dict()
    assert any(not torch.equal(new_ckpt["model"][k], ckpt["model"][k]) for k in ckpt["model"]), "No weights changed!"
    new_ckpt["parent_checkpoint_sha256"] = E2_SHA
    new_ckpt["r156_distill_meta"] = {
        "trainable_adapters": [0, 1, 2, 5],
        "frozen_adapters": [3, 4],
        "max_frozen_drift": max_frozen_drift,
        "pre_probes": pre_probes,
        "post_probes": post_probes,
    }
    torch.save(new_ckpt, cf1_path)
    cf1_sha = sha(cf1_path)
    print(f"[R156-S2] Saved {cf1_path} SHA256={cf1_sha}", flush=True)

    # 5. Stage 3: Dual Holdout Evaluation (8x8 512-pair + Old 3x3 Dev 576-pair)
    ckpt_map = {
        "R153_v3_E2": str(E2_PATH),
        "R156_v3_CF1": str(cf1_path),
    }
    # 8x8 512-pair holdout (exact R153 seed band 195390001..195390512)
    specs_8x8 = []
    s_i = 0
    for d1 in DECK_POOL:
        for d2 in DECK_POOL:
            for seat in (1, 2):
                for first in (1, 2):
                    for rep in range(2):
                        s_i += 1
                        specs_8x8.append((195390000 + s_i, [d1, d2], seat, first))
    assert len(specs_8x8) == 512

    # Old 3x3 Dev 576-pair holdout (exact seed band 193950001..193950576)
    specs_3x3 = []
    s_i = 0
    for d1 in OLD_3:
        for d2 in OLD_3:
            for seat in (1, 2):
                for first in (1, 2):
                    for rep in range(16):
                        s_i += 1
                        specs_3x3.append((193950000 + s_i, [d1, d2], seat, first))
    assert len(specs_3x3) == 576

    res_8x8 = run_holdout(ckpt_map, specs_8x8, "8x8_512")
    res_3x3 = run_holdout(ckpt_map, specs_3x3, "3x3_576")

    # Gate decision
    admitted = (
        max_frozen_drift == 0.0
        and res_8x8["paired_CF1_vs_E2"]["diff_pp"] >= -1.0
        and res_3x3["paired_CF1_vs_E2"]["diff_pp"] >= -2.0
    )
    summary = {
        "parent_ckpt": str(E2_PATH),
        "parent_sha256": E2_SHA,
        "cf1_ckpt": str(cf1_path),
        "cf1_sha256": cf1_sha,
        "max_frozen_drift": max_frozen_drift,
        "pre_probes": pre_probes,
        "post_probes": post_probes,
        "holdout_8x8_512": res_8x8,
        "holdout_3x3_576": res_3x3,
        "admitted": admitted,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "r156_distill_and_holdout_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "gate_decision.json").write_text(json.dumps({
        "checkpoint": str(cf1_path),
        "checkpoint_sha256": cf1_sha,
        "admitted": admitted,
        "reason": "R156 decoupled blunder distillation passed zero-drift & dual-holdout gate" if admitted else "Rejected by dual-holdout gate",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R156-S2+S3] DONE in {summary['elapsed_sec']}s admitted={admitted}", flush=True)


if __name__ == "__main__":
    main()
