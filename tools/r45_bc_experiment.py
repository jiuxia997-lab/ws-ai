"""R45 Controlled Behavioral Cloning (BC) Experiment Runner.

Stages:
  pilot        - 8-game HeuristicDriver quality & coverage check
  collect      - 80-game independent demonstration_rows dataset (64 train / 16 val by episode)
  train        - Freeze r45_bc_plan.json, execute ONE controlled BC run (4 epochs), evaluate & verify reload
  eval-natural - 8 independent held-out natural games comparing R44 frozen init vs R45 BC best
  package      - Assemble R45-audit.zip
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys
import time
import zipfile

import torch

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "trainer" / "sim"
sys.path.insert(0, str(SIM))

import arena
import bc_pipeline as bcp
import cards
import training_gate as gate
import verify_round44 as vr44


DEFAULT_GAME_ROOT = Path(r"D:\temp\ws-d11-native-9bfda18\client")
DEFAULT_LEGACY_CKPT = Path(r"D:\temp\ws-d11-native-9bfda18\r19\r19-test-v2.pt")
DEFAULT_OUT_DIR = Path(r"D:\temp\ws-d11-native-9bfda18\r45")


def _load_env(game_root: Path, legacy_ckpt: Path):
    legacy_sha = bcp.sha256_file(legacy_ckpt)
    legacy_data = arena.load_checkpoint(legacy_ckpt)
    vocab = tuple(legacy_data.get("card_vocab", ()))
    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(db, decks)
    return db, decks, vocab, deck_sig, legacy_sha


def _build_fresh_r44_model(vocab: tuple[str, ...], init_seed: int = 44000) -> arena.ArenaNet:
    torch.manual_seed(init_seed)
    return arena.ArenaNet(
        card_vocab=vocab,
        action_encoding=arena.ACTION_ENCODING_VERSION,
        feature_schema_version=arena.FEATURE_SCHEMA_V2,
        policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
    )


def _save_v4_checkpoint(path: Path, model: arena.ArenaNet, deck_sig: str, extra: dict | None = None):
    payload = {
        "arena_version": arena.HIERARCHICAL_FORMAT_VERSION,
        "decision_protocol_version": arena.DECISION_PROTOCOL_VERSION,
        "action_encoding_version": arena.ACTION_ENCODING_VERSION,
        "feature_schema_version": arena.FEATURE_SCHEMA_V2,
        "policy_arch_version": arena.POLICY_ARCH_HIERARCHICAL_V1,
        "deck_signature": deck_sig,
        "deck_pool": ["bd2", "xingta"],
        "card_vocab": list(model.card_vocab),
        "model": model.state_dict(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def cmd_pilot(args):
    db, decks, vocab, _, _ = _load_env(args.game_root, args.legacy_ckpt)
    lookup = {cid: i for i, cid in enumerate(vocab, start=1)}
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    admitted = 0
    dt_counts = Counter()
    cat_counts = Counter()
    unique_states = set()
    total_demos = 0
    total_moves = 0
    total_loops = 0
    episodes = []

    for i in range(8):
        seed = 450001 + i
        first = 1 if i % 2 == 0 else 2
        pair = ["bd2", "xingta"] if (i // 2) % 2 == 0 else ["xingta", "bd2"]
        ep = bcp.collect_bc_episode(f"R45-pilot-{i+1:02d}", db, decks, pair, seed=seed, first=first, card_lookup=lookup)
        if ep["admitted"]:
            admitted += 1
        total_demos += ep["demo_count"]
        total_moves += ep["move_count"]
        total_loops += ep["adj_loops"]
        for row in ep["demonstration_rows"]:
            dt_counts[row["decision_type"]] += 1
            cat_counts[arena.ACTION_CATEGORIES[row["selected_category"]]] += 1
            unique_states.add(row["before_hash"])
        episodes.append({k: v for k, v in ep.items() if k != "demonstration_rows"})

    summary = {
        "pilot_games": 8,
        "admitted": admitted,
        "total_demos": total_demos,
        "unique_state_hashes": len(unique_states),
        "total_moves": total_moves,
        "total_adj_loops": total_loops,
        "decision_type_counts": dict(dt_counts),
        "selected_category_counts": dict(cat_counts),
        "episodes": episodes,
    }
    (out_dir / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))


def cmd_collect(args):
    db, decks, vocab, _, _ = _load_env(args.game_root, args.legacy_ckpt)
    lookup = {cid: i for i, cid in enumerate(vocab, start=1)}
    ds_dir = args.out_dir / "dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)

    target_games = args.games
    all_eps = []
    admitted_eps = []
    t0 = time.perf_counter()
    for i in range(target_games):
        seed = 450001 + i
        first = 1 if i % 2 == 0 else 2
        pair = ["bd2", "xingta"] if (i // 2) % 2 == 0 else ["xingta", "bd2"]
        ep = bcp.collect_bc_episode(f"R45-demo-{i+1:03d}", db, decks, pair, seed=seed, first=first, card_lookup=lookup)
        all_eps.append({k: v for k, v in ep.items() if k != "demonstration_rows"})
        if ep["admitted"]:
            admitted_eps.append(ep)
    elapsed = time.perf_counter() - t0

    # Strict complete-episode 80/20 split (ZERO episode overlap)
    n_adm = len(admitted_eps)
    n_train = int(round(n_adm * 0.8))
    train_eps = admitted_eps[:n_train]
    val_eps = admitted_eps[n_train:]

    train_ep_ids = [e["episode_id"] for e in train_eps]
    val_ep_ids = [e["episode_id"] for e in val_eps]
    assert not (set(train_ep_ids) & set(val_ep_ids)), "Train/val episode overlap!"

    train_rows = [r for e in train_eps for r in e["demonstration_rows"]]
    val_rows = [r for e in val_eps for r in e["demonstration_rows"]]

    train_path = ds_dir / "train_demos.json"
    val_path = ds_dir / "val_demos.json"
    train_path.write_text(json.dumps(train_rows), encoding="utf-8")
    val_path.write_text(json.dumps(val_rows), encoding="utf-8")
    train_sha = bcp.sha256_file(train_path)
    val_sha = bcp.sha256_file(val_path)

    dt_train = Counter(r["decision_type"] for r in train_rows)
    dt_val = Counter(r["decision_type"] for r in val_rows)
    cat_train = Counter(arena.ACTION_CATEGORIES[r["selected_category"]] for r in train_rows)

    summary = {
        "requested_games": target_games,
        "admitted_games": n_adm,
        "rejected_games": target_games - n_adm,
        "elapsed_sec": round(elapsed, 2),
        "teacher_version": bcp.TEACHER_VERSION,
        "train_episodes": len(train_eps),
        "val_episodes": len(val_eps),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_sha256": train_sha,
        "val_sha256": val_sha,
        "train_episode_ids": train_ep_ids,
        "val_episode_ids": val_ep_ids,
        "decision_type_train": dict(dt_train),
        "decision_type_val": dict(dt_val),
        "selected_category_train": dict(cat_train),
        "total_moves": sum(e["move_count"] for e in all_eps),
        "total_adj_loops": sum(e["adj_loops"] for e in all_eps),
        "episodes_meta": all_eps,
    }
    (ds_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("episodes_meta", "train_episode_ids", "val_episode_ids")}, indent=2))


def cmd_train(args):
    torch.set_num_threads(1)
    db, decks, vocab, deck_sig, legacy_sha_before = _load_env(args.game_root, args.legacy_ckpt)
    out_dir = args.out_dir
    ds_dir = out_dir / "dataset"
    train_path = ds_dir / "train_demos.json"
    val_path = ds_dir / "val_demos.json"
    train_rows = json.loads(train_path.read_text(encoding="utf-8"))
    val_rows = json.loads(val_path.read_text(encoding="utf-8"))
    train_sha = bcp.sha256_file(train_path)
    val_sha = bcp.sha256_file(val_path)

    # 1. Save frozen R44 initial hierarchical_v1 model (init_seed=44000, NEVER modified!)
    init_model = _build_fresh_r44_model(vocab, init_seed=44000).eval()
    init_ckpt_path = out_dir / "r44_init_frozen.pt"
    _save_v4_checkpoint(init_ckpt_path, init_model, deck_sig, extra={"init_seed": 44000, "tag": "r44_init_frozen"})
    init_ckpt_sha = bcp.sha256_file(init_ckpt_path)
    init_weights_sha = gate.weights(init_model)

    # 2. Evaluate frozen R44 initial model on train & val (baseline before any BC step)
    init_val_eval = bcp.evaluate_bc_dataset(init_model, val_rows)
    init_train_eval = bcp.evaluate_bc_dataset(init_model, train_rows)

    # 3. Freeze r45_bc_plan.json BEFORE step 1
    epochs = 4
    batch_size = 64
    lr = 1e-3
    weight_decay = 1e-4
    ent_coef = 0.05
    train_seed = 45100
    steps_per_epoch = math.ceil(len(train_rows) / batch_size)
    planned_updates = epochs * steps_per_epoch

    model = deepcopy(init_model).train()
    param_whitelist = [name for name, p in model.named_parameters() if p.requires_grad]
    # Note: critic parameters have no BC gradient (zero update) and are explicitly tracked!
    plan = {
        "experiment_id": "R45-BC-COLD-START-01",
        "purpose": "Single controlled Behavioral Cloning run on isolated hierarchical_v1 ArenaNet",
        "legacy_r19_ckpt_sha256": legacy_sha_before,
        "init_model_path": str(init_ckpt_path),
        "init_model_ckpt_sha256": init_ckpt_sha,
        "init_model_weights_sha256": init_weights_sha,
        "train_data_sha256": train_sha,
        "val_data_sha256": val_sha,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "policy_arch_version": arena.POLICY_ARCH_HIERARCHICAL_V1,
        "feature_schema_version": arena.FEATURE_SCHEMA_V2,
        "optimizer": "Adam",
        "lr": lr,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "epochs": epochs,
        "ent_coef": ent_coef,
        "ent_coef_rationale": "Moderate entropy regularization (0.05) to discourage category-head collapse on uncovered actions (move, play_event, use_act) while learning covered teacher behaviors.",
        "train_seed": train_seed,
        "planned_backward_steps": planned_updates,
        "planned_adam_steps": planned_updates,
        "parameter_update_whitelist": param_whitelist,
        "allowed_modules": ["state_encoder", "action_encoder", "action_bias", "category_head", "card_embedding"],
        "frozen_or_unused_modules": ["critic (not in BC loss)"],
    }
    plan_path = out_dir / "r45_bc_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    # 4. Execute EXACTLY ONE controlled BC training run within frozen budget
    init_params_snap = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = random.Random(train_seed)
    torch.manual_seed(train_seed)

    actual_backwards = 0
    actual_adam_steps = 0
    step_logs = []
    epoch_logs = []
    best_val_nll = float("inf")
    best_state_dict = None
    best_epoch = 0

    for ep_idx in range(1, epochs + 1):
        model.train()
        indices = list(range(len(train_rows)))
        rng.shuffle(indices)
        ep_nll_sum = 0.0
        ep_ent_sum = 0.0
        ep_loss_sum = 0.0
        ep_steps = 0
        for b_start in range(0, len(indices), batch_size):
            batch_idx = indices[b_start : b_start + batch_size]
            chunk = [train_rows[k] for k in batch_idx]
            batch = bcp.collate_bc_batch(chunk)
            optimizer.zero_grad()
            out = bcp.hierarchical_bc_loss(model, batch, ent_coef=ent_coef)
            loss = out["loss"]
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite BC loss")
            loss.backward()
            actual_backwards += 1
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0).item())
            optimizer.step()
            actual_adam_steps += 1
            ep_steps += 1
            ep_loss_sum += float(loss.item())
            ep_nll_sum += float(out["nll"].item())
            ep_ent_sum += float(out["entropy"].item())
            step_logs.append({
                "step": actual_adam_steps,
                "epoch": ep_idx,
                "loss": round(float(loss.item()), 5),
                "nll": round(float(out["nll"].item()), 5),
                "entropy": round(float(out["entropy"].item()), 5),
                "grad_norm": round(grad_norm, 5),
            })

        val_eval = bcp.evaluate_bc_dataset(model, val_rows)
        epoch_logs.append({
            "epoch": ep_idx,
            "train_loss": round(ep_loss_sum / ep_steps, 4),
            "train_nll": round(ep_nll_sum / ep_steps, 4),
            "train_entropy": round(ep_ent_sum / ep_steps, 4),
            "val_nll": val_eval["nll"],
            "val_top1_acc": val_eval["top1_acc"],
            "val_cat_acc": val_eval["cat_acc"],
            "val_entropy": val_eval["mean_entropy"],
        })
        print(f"Epoch {ep_idx}/{epochs}: train_nll={ep_nll_sum/ep_steps:.4f} val_nll={val_eval['nll']:.4f} "
              f"val_top1={val_eval['top1_acc']:.4f} val_cat={val_eval['cat_acc']:.4f} val_ent={val_eval['mean_entropy']:.4f}")
        if val_eval["nll"] < best_val_nll:
            best_val_nll = val_eval["nll"]
            best_state_dict = deepcopy(model.state_dict())
            best_epoch = ep_idx

    assert actual_backwards == planned_updates and actual_adam_steps == planned_updates

    # 5. Parameter delta audit
    param_deltas = {}
    for name, p in model.named_parameters():
        delta = (p.detach() - init_params_snap[name]).norm().item()
        base_norm = init_params_snap[name].norm().item()
        param_deltas[name] = {
            "init_norm": round(base_norm, 6),
            "final_norm": round(p.detach().norm().item(), 6),
            "l2_delta": round(delta, 6),
        }

    # 6. Save isolated checkpoints & optimizer state
    final_ckpt_path = out_dir / "r45_bc_final.pt"
    best_ckpt_path = out_dir / "r45_bc_best.pt"
    opt_path = out_dir / "r45_bc_optimizer.pt"
    _save_v4_checkpoint(final_ckpt_path, model.eval(), deck_sig, extra={"bc_epoch": epochs, "plan_sha256": bcp.sha256_file(plan_path)})

    best_model = _build_fresh_r44_model(vocab, init_seed=44000).eval()
    best_model.load_state_dict(best_state_dict)
    _save_v4_checkpoint(best_ckpt_path, best_model, deck_sig, extra={"bc_epoch": best_epoch, "plan_sha256": bcp.sha256_file(plan_path)})
    torch.save(optimizer.state_dict(), opt_path)

    # 7. Reload verification via arena.load_checkpoint() + build_model_from_checkpoint()
    reloaded_data = arena.load_checkpoint(best_ckpt_path, deck_signature=deck_sig)
    reloaded_model = arena.build_model_from_checkpoint(reloaded_data).eval()
    assert gate.weights(reloaded_model) == gate.weights(best_model), "Reloaded weights hash mismatch!"
    best_val_eval = bcp.evaluate_bc_dataset(reloaded_model, val_rows)
    best_train_eval = bcp.evaluate_bc_dataset(reloaded_model, train_rows)
    assert abs(best_val_eval["nll"] - best_val_nll) <= 1e-5, "Reloaded val NLL mismatch!"

    # Verify historical checkpoints untouched
    assert bcp.sha256_file(args.legacy_ckpt) == legacy_sha_before, "Legacy r19-test-v2.pt modified!"
    assert bcp.sha256_file(init_ckpt_path) == init_ckpt_sha, "Frozen r44_init_frozen.pt modified!"

    training_summary = {
        "plan_sha256": bcp.sha256_file(plan_path),
        "actual_backward_steps": actual_backwards,
        "actual_adam_steps": actual_adam_steps,
        "best_epoch": best_epoch,
        "best_ckpt_sha256": bcp.sha256_file(best_ckpt_path),
        "best_weights_sha256": gate.weights(best_model),
        "final_ckpt_sha256": bcp.sha256_file(final_ckpt_path),
        "final_weights_sha256": gate.weights(model),
        "reload_verified": True,
        "legacy_r19_unchanged": True,
        "r44_init_unchanged": True,
        "epoch_logs": epoch_logs,
        "param_deltas": param_deltas,
        "init_train_eval": init_train_eval,
        "init_val_eval": init_val_eval,
        "best_train_eval": best_train_eval,
        "best_val_eval": best_val_eval,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(training_summary, indent=2), encoding="utf-8")
    (out_dir / "training_steps.json").write_text(json.dumps(step_logs, indent=2), encoding="utf-8")
    print("\n=== STAGE 6 VALIDATION COMPARISON (R44 INIT vs R45 BC BEST) ===")
    print("R44 INIT VAL:", json.dumps({k: v for k, v in init_val_eval.items() if k != "main_action_category_probs"}, indent=2))
    print("R45 BEST VAL:", json.dumps({k: v for k, v in best_val_eval.items() if k != "main_action_category_probs"}, indent=2))
    print("R45 MAIN CATEGORY PROBS:", json.dumps(best_val_eval["main_action_category_probs"], indent=2))


def cmd_eval_natural(args):
    """Stage 7: 8 independent held-out natural games (seeds 459001..459008) comparing R44 init vs R45 BC best."""
    torch.set_num_threads(1)
    db, decks, vocab, deck_sig, legacy_sha_before = _load_env(args.game_root, args.legacy_ckpt)
    out_dir = args.out_dir
    nat_dir = out_dir / "natural_eval"
    nat_dir.mkdir(parents=True, exist_ok=True)

    init_ckpt = arena.load_checkpoint(out_dir / "r44_init_frozen.pt", deck_signature=deck_sig)
    bc_ckpt = arena.load_checkpoint(out_dir / "r45_bc_best.pt", deck_signature=deck_sig)
    init_model = arena.build_model_from_checkpoint(init_ckpt).eval()
    bc_model = arena.build_model_from_checkpoint(bc_ckpt).eval()
    w_init_before = gate.weights(init_model)
    w_bc_before = gate.weights(bc_model)

    # 8 strictly independent held-out seeds (never in 450001..450080 or R42 420001..420104)
    schedule = [
        ("H1", "heuristic", 459001, 1, 1, ["bd2", "xingta"]),
        ("H2", "heuristic", 459002, 2, 1, ["bd2", "xingta"]),
        ("H3", "heuristic", 459003, 1, 2, ["bd2", "xingta"]),
        ("H4", "heuristic", 459004, 2, 2, ["bd2", "xingta"]),
        ("S1", "selfplay",  459005, 1, 1, ["bd2", "xingta"]),
        ("S2", "selfplay",  459006, 2, 1, ["bd2", "xingta"]),
        ("S3", "selfplay",  459007, 1, 2, ["bd2", "xingta"]),
        ("S4", "selfplay",  459008, 2, 2, ["bd2", "xingta"]),
    ]

    comparison = {}
    for label, model in (("r44_init", init_model), ("r45_bc_best", bc_model)):
        ep_results = []
        sub_dir = nat_dir / label
        sub_dir.mkdir(parents=True, exist_ok=True)
        for tag, mode, seed, seat, first, pair in schedule:
            ep_name = f"{label}-{tag}"
            job = gate.layered_v2_job(
                ep_name, decks, pair, seed=seed, seat=seat, first=first,
                opponent_mode=mode, model=model, db=db,
            )
            rec = gate.collect_layered_v2(job, db, decks, model, capture=False)
            ver = None
            if rec["layered_v2"]["admitted"]:
                ver = gate.verify_layered_v2(rec, job, model, db, decks, replay=False)
            (sub_dir / f"{ep_name}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
            m = vr44.analyze_episode_metrics(rec, seat)
            ep_results.append({
                "episode": ep_name, "mode": mode, "seed": seed, "seat": seat, "first": first,
                "admitted": rec["layered_v2"]["admitted"], "terminated": rec["terminated"],
                "truncated": rec["truncated"], "winner": rec["winner"], "reward": rec["reward"],
                "exception": rec.get("exception"),
                "max_logp_err": ver["max_logp_err"] if ver else None,
                **m,
            })
        heur_eps = [e for e in ep_results if e["mode"] == "heuristic"]
        sp_eps = [e for e in ep_results if e["mode"] == "selfplay"]
        comparison[label] = {
            "admitted": sum(1 for e in ep_results if e["admitted"]),
            "terminated": sum(1 for e in ep_results if e["terminated"]),
            "truncated_60": sum(1 for e in ep_results if e["truncated"]),
            "heuristic_wins": sum(1 for e in heur_eps if e["reward"] == 1),
            "heuristic_games": len(heur_eps),
            "avg_turns_heuristic": round(sum(e["turns"] for e in heur_eps) / len(heur_eps), 2),
            "avg_turns_selfplay": round(sum(e["turns"] for e in sp_eps) / len(sp_eps), 2),
            "total_main_actions": sum(e["learner_main"] for e in ep_results),
            "total_moves": sum(e["learner_moves"] for e in ep_results),
            "move_ratio": round(sum(e["learner_moves"] for e in ep_results) / max(1, sum(e["learner_main"] for e in ep_results)), 4),
            "total_adj_2step": sum(e["adj_2step_loops"] for e in ep_results),
            "total_multi3": sum(e["multi3_cycles"] for e in ep_results),
            "total_repeat_state": sum(e["repeat_state_moves"] for e in ep_results),
            "max_logp_err": max((e["max_logp_err"] for e in ep_results if e["max_logp_err"] is not None), default=None),
            "episodes": ep_results,
        }

    assert gate.weights(init_model) == w_init_before and gate.weights(bc_model) == w_bc_before
    assert bcp.sha256_file(args.legacy_ckpt) == legacy_sha_before
    (nat_dir / "natural_eval_summary.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    for label in ("r44_init", "r45_bc_best"):
        print(f"=== NATURAL EVAL {label} ===")
        print(json.dumps({k: v for k, v in comparison[label].items() if k != "episodes"}, indent=2))


def cmd_package(args):
    out_dir = args.out_dir
    zip_path = out_dir / "R45-audit.zip"
    include_files = [
        out_dir / "pilot_summary.json",
        out_dir / "dataset" / "dataset_summary.json",
        out_dir / "r45_bc_plan.json",
        out_dir / "training_summary.json",
        out_dir / "training_steps.json",
        out_dir / "natural_eval" / "natural_eval_summary.json",
        ROOT / "reports" / "native-parity-issue30" / "round45.md",
    ]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in include_files:
            if f.exists():
                arc = f.relative_to(out_dir) if str(f).startswith(str(out_dir)) else Path("reports") / f.name
                zf.write(f, arcname=str(arc))
        for sub in ("r44_init", "r45_bc_best"):
            sd = out_dir / "natural_eval" / sub
            if sd.exists():
                for jf in sorted(sd.glob("*.json")):
                    zf.write(jf, arcname=str(jf.relative_to(out_dir)))
    print(f"Packaged {zip_path} ({zip_path.stat().st_size} bytes, sha256={bcp.sha256_file(zip_path)})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["pilot", "collect", "train", "eval-natural", "package"])
    p.add_argument("--game-root", type=Path, default=DEFAULT_GAME_ROOT)
    p.add_argument("--legacy-ckpt", type=Path, default=DEFAULT_LEGACY_CKPT)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--games", type=int, default=80)
    args = p.parse_args()
    {"pilot": cmd_pilot, "collect": cmd_collect, "train": cmd_train,
     "eval-natural": cmd_eval_natural, "package": cmd_package}[args.cmd](args)


if __name__ == "__main__":
    main()
