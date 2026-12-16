"""R47-B: Independent Monte Carlo Return Critic Warm-up with strict Actor & Shared Encoder freeze.

Strictly updates ONLY model.critic.* (6,273 params) on R47-A 96-game training set,
evaluates without gradients on 32-game validation set, verifies bit-exact Actor & Shared Encoder
invariance across ALL 1,791 validation transitions, and atomically saves r47_critic_warmed.pt
ONLY if validation MC MSE beats the constant-zero baseline and all freeze checks pass.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = REPO_ROOT / "trainer" / "sim"
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import arena  # noqa: E402
import cards  # noqa: E402
import ppo_trainer as ppo  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402

HISTORICAL_CKPTS_EXPECTED = {
    "r19-test-v2.pt": "fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e",
    "r44_init_frozen.pt": "2c35e3342de4d7cc4ff59abaa69dd040f539b0470cfbc57ffcb22ddd00d9c3a3",
    "r45_bc_best.pt": "2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe",
    "r45_bc_final.pt": "fbd92a0811fa873ff82a669ad8087c419b9844dccaf6d691f32d3b333b235b51",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def hash_named_tensors(pairs: list[tuple[str, torch.Tensor]]) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(pairs, key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        arr = tensor.detach().cpu().contiguous().numpy()
        h.update(str(arr.shape).encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def module_fingerprints(model: arena.ArenaNet) -> dict[str, Any]:
    actor_excl = [
        (n, p) for n, p in model.named_parameters()
        if not n.startswith("critic.") and not n.startswith("critic_encoder.") and not n.startswith("state_encoder.")
    ]
    shared_enc = [(n, p) for n, p in model.named_parameters() if n.startswith("state_encoder.")]
    non_critic_p = [
        (n, p) for n, p in model.named_parameters()
        if not n.startswith("critic.") and not n.startswith("critic_encoder.")
    ]
    critic_p = [(n, p) for n, p in model.named_parameters() if n.startswith("critic.")]
    critic_enc_p = [(n, p) for n, p in model.named_parameters() if n.startswith("critic_encoder.")]
    non_critic_b = [
        (n, b) for n, b in model.named_buffers()
        if not n.startswith("critic.") and not n.startswith("critic_encoder.")
    ]
    return {
        "actor_exclusive_sha256": hash_named_tensors(actor_excl),
        "shared_encoder_sha256": hash_named_tensors(shared_enc),
        "non_critic_params_sha256": hash_named_tensors(non_critic_p),
        "non_critic_buffers_sha256": hash_named_tensors(non_critic_b),
        "critic_params_sha256": hash_named_tensors(critic_p),
        "critic_encoder_sha256": hash_named_tensors(critic_enc_p),
        "critic_param_count": sum(p.numel() for _, p in critic_p),
        "critic_encoder_param_count": sum(p.numel() for _, p in critic_enc_p),
        "non_critic_param_count": sum(p.numel() for _, p in non_critic_p),
        "critic_tensor_names": [n for n, _ in critic_p],
    }


def load_split_trajectories(split_dir: Path, manifest_name: str) -> tuple[list[rlc.RLTrajectory], list[dict[str, Any]]]:
    m = json.loads((split_dir / manifest_name).read_text(encoding="utf-8"))
    trajs: list[rlc.RLTrajectory] = []
    meta_records: list[dict[str, Any]] = []
    for entry in m["episodes"]:
        ep_file = split_dir / f"{entry['episode']}.json"
        if sha256_file(ep_file) != entry["dataset_sha256"]:
            raise ValueError(f"dataset SHA256 mismatch for {ep_file}")
        obj = json.loads(ep_file.read_text(encoding="utf-8"))
        em = obj["meta"]
        meta = rlc.RLEpisodeMeta(
            episode_id=em["episode_id"],
            seat=int(em["seat"]),
            model_sha256=em["model_sha256"],
            policy_arch_version=em["policy_arch_version"],
            feature_schema_version=int(em["feature_schema_version"]),
            seed=int(em["seed"]),
            opponent_id=em["opponent_id"],
            game_result=int(em["game_result"]),
            category_mix_eps=float(em["category_mix_eps"]),
        )
        trs = tuple(rlc.RLTransition.from_dict(d) for d in obj["transitions"])
        trajs.append(rlc.RLTrajectory(
            meta=meta, transitions=trs,
            gamma=float(em["gamma"]), lam=float(em["lam"]),
            use_env_step_discount=bool(em["use_env_step_discount"]),
        ))
        meta_records.append(em)
    return trajs, meta_records


def build_mc_label_rows(trajs: list[rlc.RLTrajectory], metas: list[dict[str, Any]], *, gamma: float = 0.99) -> list[dict[str, Any]]:
    rows = []
    for traj, em in zip(trajs, metas, strict=True):
        r_t = float(traj.meta.game_result)
        t_len = len(traj.transitions)
        deck_name = em["decks"][traj.meta.seat - 1]
        turn_order = "first" if int(em["first"]) == traj.meta.seat else "second"
        for t_idx, tr in enumerate(traj.transitions):
            mc_g = (gamma ** (t_len - 1 - t_idx)) * r_t
            rows.append({
                "episode_id": traj.meta.episode_id,
                "raw_seq": tr.raw_seq,
                "step_index": t_idx,
                "T": t_len,
                "seat": traj.meta.seat,
                "deck": deck_name,
                "seat_deck": f"P{traj.meta.seat}_{deck_name}",
                "turn_order": turn_order,
                "opponent_mode": em["opponent_mode"],
                "terminal_reward": r_t,
                "mc_return": mc_g,
            })
    return rows


@torch.inference_mode()
def full_actor_outputs(model: arena.ArenaNet, trajs: list[rlc.RLTrajectory]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    model.eval()
    all_lp, all_prob = [], []
    for traj in trajs:
        for tr in traj.transitions:
            s = torch.tensor([tr.state], dtype=torch.float32)
            c = torch.tensor([tr.candidates], dtype=torch.float32)
            ids = torch.tensor([tr.card_ids], dtype=torch.long)
            m = torch.tensor([tr.action_mask], dtype=torch.bool)
            cats = torch.tensor([tr.categories], dtype=torch.long)
            lp, _, _, _ = model.policy_distribution(
                s, c, ids, categories=cats, mask=m, category_mix_eps=tr.category_mix_eps,
            )
            probs = torch.where(m, lp.exp(), torch.zeros_like(lp))
            all_lp.append(lp[0, m[0]].detach().clone())
            all_prob.append(probs[0, m[0]].detach().clone())
    return all_lp, all_prob


@torch.inference_mode()
def evaluate_stratified_mc(
    model: arena.ArenaNet,
    trajs: list[rlc.RLTrajectory],
    label_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    model.eval()
    preds_list = []
    for traj in trajs:
        states = torch.tensor([t.state for t in traj.transitions], dtype=torch.float32)
        vals = model.critic(model.state_encoder(states)).squeeze(-1).numpy()
        preds_list.append(vals)
    preds = np.concatenate(preds_list).astype(np.float64)
    targets = np.array([r["mc_return"] for r in label_rows], dtype=np.float64)
    assert len(preds) == len(targets)

    def _metrics(p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        mse = float(np.mean((p - y) ** 2))
        mae = float(np.mean(np.abs(p - y)))
        rmse = float(math.sqrt(mse))
        zero_mse = float(np.mean(y ** 2))
        corr = float(np.corrcoef(p, y)[0, 1]) if (np.std(p) > 1e-8 and np.std(y) > 1e-8) else 0.0
        win_m = y > 0
        return {
            "count": int(len(y)),
            "mse": round(mse, 6),
            "mae": round(mae, 6),
            "rmse": round(rmse, 6),
            "zero_baseline_mse": round(zero_mse, 6),
            "mse_vs_zero_delta": round(mse - zero_mse, 6),
            "pearson_corr": round(corr, 6),
            "pred_mean": round(float(np.mean(p)), 6),
            "pred_std": round(float(np.std(p)), 6),
            "target_mean": round(float(np.mean(y)), 6),
            "target_std": round(float(np.std(y)), 6),
            "pred_win_mean": round(float(np.mean(p[win_m])), 6) if np.any(win_m) else None,
            "pred_loss_mean": round(float(np.mean(p[~win_m])), 6) if np.any(~win_m) else None,
        }

    stratified: dict[str, dict[str, Any]] = {}
    for gkey in ("seat_deck", "opponent_mode", "turn_order"):
        idx_by_val: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(label_rows):
            idx_by_val[r[gkey]].append(i)
        stratified[gkey] = {
            k: _metrics(preds[idxs], targets[idxs]) for k, idxs in sorted(idx_by_val.items())
        }

    return {"overall": _metrics(preds, targets), "stratified": stratified}


def main():
    ap = argparse.ArgumentParser(description="R47-B Independent MC Return Critic Warm-up")
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT"))
    ap.add_argument("--r47a-dir", required=True)
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--git-sha", default="455915c3071dbdc3580215c7b44724739f630490")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=472001)
    args = ap.parse_args()

    game_root = Path(args.game_root).resolve()
    r47a_dir = Path(args.r47a_dir).resolve()
    base_ckpt = Path(args.base_ckpt).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify base checkpoint & dataset integrity
    base_sha = sha256_file(base_ckpt)
    assert base_sha == HISTORICAL_CKPTS_EXPECTED["r45_bc_best.pt"], f"unexpected base ckpt sha: {base_sha}"

    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(db, decks)

    ckpt_data = arena.load_checkpoint(base_ckpt, deck_signature=deck_sig)
    model = arena.build_model_from_checkpoint(ckpt_data).eval()

    train_trajs, train_metas = load_split_trajectories(r47a_dir / "dataset" / "train", "train_manifest.json")
    val_trajs, val_metas = load_split_trajectories(r47a_dir / "dataset" / "validation", "val_manifest.json")
    train_ids = {t.meta.episode_id for t in train_trajs}
    val_ids = {t.meta.episode_id for t in val_trajs}
    assert len(train_trajs) == 96 and len(val_trajs) == 32
    assert len(train_ids & val_ids) == 0, "train/val overlap detected!"

    # 2. Construct & persist independent MC Return labels
    mc_train_rows = build_mc_label_rows(train_trajs, train_metas, gamma=args.gamma)
    mc_val_rows = build_mc_label_rows(val_trajs, val_metas, gamma=args.gamma)
    assert len(mc_train_rows) == 4973 and len(mc_val_rows) == 1791

    mc_train_path = out_dir / "mc_labels_train.json"
    mc_val_path = out_dir / "mc_labels_val.json"
    mc_train_path.write_text(json.dumps(mc_train_rows, indent=2), encoding="utf-8")
    mc_val_path.write_text(json.dumps(mc_val_rows, indent=2), encoding="utf-8")
    mc_manifest = {
        "gamma": args.gamma,
        "use_env_step_discount": False,
        "train_episodes": len(train_trajs),
        "train_count": len(mc_train_rows),
        "train_sha256": sha256_file(mc_train_path),
        "val_episodes": len(val_trajs),
        "val_count": len(mc_val_rows),
        "val_sha256": sha256_file(mc_val_path),
        "total_count": len(mc_train_rows) + len(mc_val_rows),
    }
    mc_manifest_path = out_dir / "mc_labels_manifest.json"
    mc_manifest_path.write_text(json.dumps(mc_manifest, indent=2), encoding="utf-8")

    # 3. Pre-training fingerprints & full-validation-set Actor baseline
    fp_before = module_fingerprints(model)
    assert fp_before["critic_param_count"] == 6273, f"expected 6273 critic params, got {fp_before['critic_param_count']}"
    val_lp_before, val_prob_before = full_actor_outputs(model, val_trajs)
    train_eval_before = evaluate_stratified_mc(model, train_trajs, mc_train_rows)
    val_eval_before = evaluate_stratified_mc(model, val_trajs, mc_val_rows)

    # 4. Run gated Critic Warm-up strictly on critic.* with independent MC Return
    config_record = {
        "stage": "R47-B-critic-warmup",
        "git_sha": args.git_sha,
        "base_checkpoint": str(base_ckpt),
        "base_checkpoint_sha256": base_sha,
        "target_mode": "mc",
        "gamma": args.gamma,
        "use_env_step_discount": False,
        "loss": "MSE",
        "optimizer": "Adam",
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "max_grad_norm": args.max_grad_norm,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "seed": args.seed,
        "trainable_module": "critic.*",
        "critic_param_count": fp_before["critic_param_count"],
        "frozen_param_count": fp_before["non_critic_param_count"],
        "train_episodes": len(train_trajs),
        "val_episodes": len(val_trajs),
        "train_transitions": len(mc_train_rows),
        "val_transitions": len(mc_val_rows),
    }
    (out_dir / "training_config.json").write_text(json.dumps(config_record, indent=2), encoding="utf-8")

    warmup_res = ppo.run_critic_warmup(
        model,
        train_trajs,
        val_trajectories=val_trajs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_updates=2000,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        target_mode="mc",
        gamma=args.gamma,
        patience=args.patience,
    )

    # 5. Post-training full Actor invariance verification across ALL 1,791 validation transitions
    fp_after = module_fingerprints(model)
    val_lp_after, val_prob_after = full_actor_outputs(model, val_trajs)
    full_val_max_lp_delta = max(
        float((a - b).abs().max().item()) for a, b in zip(val_lp_after, val_lp_before, strict=True)
    )
    full_val_max_prob_delta = max(
        float((a - b).abs().max().item()) for a, b in zip(val_prob_after, val_prob_before, strict=True)
    )
    actor_freeze_proof = {
        "actor_exclusive_unchanged": fp_after["actor_exclusive_sha256"] == fp_before["actor_exclusive_sha256"],
        "shared_encoder_unchanged": fp_after["shared_encoder_sha256"] == fp_before["shared_encoder_sha256"],
        "non_critic_params_unchanged": fp_after["non_critic_params_sha256"] == fp_before["non_critic_params_sha256"],
        "non_critic_buffers_unchanged": fp_after["non_critic_buffers_sha256"] == fp_before["non_critic_buffers_sha256"],
        "critic_params_changed": fp_after["critic_params_sha256"] != fp_before["critic_params_sha256"],
        "full_val_transitions_checked": len(val_lp_after),
        "full_val_max_logp_delta": full_val_max_lp_delta,
        "full_val_max_prob_delta": full_val_max_prob_delta,
        "before": fp_before,
        "after": fp_after,
    }
    actor_freeze_ok = (
        actor_freeze_proof["actor_exclusive_unchanged"]
        and actor_freeze_proof["shared_encoder_unchanged"]
        and actor_freeze_proof["non_critic_params_unchanged"]
        and actor_freeze_proof["non_critic_buffers_unchanged"]
        and full_val_max_lp_delta == 0.0
        and full_val_max_prob_delta == 0.0
    )
    (out_dir / "actor_freeze_proof.json").write_text(json.dumps(actor_freeze_proof, indent=2), encoding="utf-8")

    train_eval_after = evaluate_stratified_mc(model, train_trajs, mc_train_rows)
    val_eval_after = evaluate_stratified_mc(model, val_trajs, mc_val_rows)

    zero_val_mse = val_eval_after["overall"]["zero_baseline_mse"]
    r45_val_mse = val_eval_before["overall"]["mse"]
    warmed_val_mse = val_eval_after["overall"]["mse"]
    beats_zero = warmed_val_mse < zero_val_mse
    beats_r45 = warmed_val_mse < r45_val_mse

    if not actor_freeze_ok:
        verdict = "FAIL"
    elif beats_zero and beats_r45:
        verdict = "PASS"
    else:
        verdict = "PARTIAL"

    # 6. Atomically save r47_critic_warmed.pt ONLY if verdict == "PASS"
    ckpt_identity: dict[str, Any] = {"saved": False, "verdict": verdict, "path": None, "sha256": None}
    if verdict == "PASS":
        target_ckpt = out_dir / "r47_critic_warmed.pt"
        payload = {
            "arena_version": arena.HIERARCHICAL_FORMAT_VERSION,
            "decision_protocol_version": arena.DECISION_PROTOCOL_VERSION,
            "action_encoding_version": arena.ACTION_ENCODING_VERSION,
            "feature_schema_version": model.feature_schema_version,
            "policy_arch_version": model.policy_arch_version,
            "deck_signature": deck_sig,
            "deck_pool": ["bd2", "xingta"],
            "card_vocab": list(model.card_vocab),
            "model": model.state_dict(),
            "r47b_metadata": {
                "base_model_sha256": base_sha,
                "mc_labels_manifest_sha256": sha256_file(mc_manifest_path),
                "mc_labels_train_sha256": mc_manifest["train_sha256"],
                "mc_labels_val_sha256": mc_manifest["val_sha256"],
                "train_episode_ids": sorted(train_ids),
                "val_episode_ids": sorted(val_ids),
                "training_config": config_record,
                "epochs_completed": warmup_res["epochs_completed"],
                "best_epoch": warmup_res["best_epoch"],
                "best_val_mse": warmed_val_mse,
                "actor_exclusive_sha256": fp_after["actor_exclusive_sha256"],
                "shared_encoder_sha256": fp_after["shared_encoder_sha256"],
                "critic_params_sha256": fp_after["critic_params_sha256"],
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
                "git_sha": args.git_sha,
            },
        }
        ppo.atomic_save_checkpoint(payload, target_ckpt)
        # Verify reload compatibility via arena.load_checkpoint
        reloaded = arena.load_checkpoint(target_ckpt, deck_signature=deck_sig)
        reloaded_model = arena.build_model_from_checkpoint(reloaded).eval()
        assert gate.weights(reloaded_model) == gate.weights(model), "reloaded checkpoint weight mismatch!"
        ckpt_identity = {
            "saved": True,
            "verdict": verdict,
            "path": str(target_ckpt),
            "sha256": sha256_file(target_ckpt),
            "weights_sha256": gate.weights(model),
            "reload_verified": True,
        }

    (out_dir / "checkpoint_identity.json").write_text(json.dumps(ckpt_identity, indent=2), encoding="utf-8")
    (out_dir / "training_log.json").write_text(json.dumps(warmup_res, indent=2), encoding="utf-8")

    val_results = {
        "verdict": verdict,
        "beats_zero_baseline": beats_zero,
        "beats_r45_baseline": beats_r45,
        "actor_freeze_ok": actor_freeze_ok,
        "train_before": train_eval_before,
        "train_after": train_eval_after,
        "val_before": val_eval_before,
        "val_after": val_eval_after,
    }
    (out_dir / "validation_results.json").write_text(json.dumps(val_results, indent=2), encoding="utf-8")

    # Verify base checkpoint untouched
    assert sha256_file(base_ckpt) == base_sha, "CRITICAL: base checkpoint mutated!"

    print(json.dumps({
        "verdict": verdict,
        "epochs_completed": warmup_res["epochs_completed"],
        "best_epoch": warmup_res["best_epoch"],
        "updates_executed": warmup_res["updates_executed"],
        "actor_freeze_ok": actor_freeze_ok,
        "full_val_max_logp_delta": full_val_max_lp_delta,
        "full_val_max_prob_delta": full_val_max_prob_delta,
        "val_zero_baseline_mse": zero_val_mse,
        "val_r45_mse": r45_val_mse,
        "val_warmed_mse": warmed_val_mse,
        "val_r45_pearson": val_eval_before["overall"]["pearson_corr"],
        "val_warmed_pearson": val_eval_after["overall"]["pearson_corr"],
        "train_r45_mse": train_eval_before["overall"]["mse"],
        "train_warmed_mse": train_eval_after["overall"]["mse"],
        "train_warmed_pearson": train_eval_after["overall"]["pearson_corr"],
        "val_stratified_after": val_eval_after["stratified"],
        "checkpoint_identity": ckpt_identity,
    }, indent=2))


if __name__ == "__main__":
    main()
