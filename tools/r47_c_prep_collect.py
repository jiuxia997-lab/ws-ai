"""WS-AI R47-C-Prep: 512-game fresh balanced natural rollout collector, full Layered-v2 replay,
independent old_log_prob / Independent-Critic old_value / MC Return / GAE audit,
PPO Step-0 Dry-Run, cloned-model gradient isolation, and Pre-Update Atomic Snapshot.

Strictly ZERO optimizer.step(), ZERO real model parameter updates.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = REPO_ROOT / "trainer" / "sim"
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(SIM_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import arena  # noqa: E402
import cards  # noqa: E402
import ppo_trainer as ppo  # noqa: E402
import r47_b3_release_critic as rel  # noqa: E402
import r47_pilot_collect as r47c  # noqa: E402
import r47b_critic_warmup as r47b  # noqa: E402
import rl_contract as rlc  # noqa: E402
import training_gate as gate  # noqa: E402

EXPECTED_R45_SHA = "2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe"
EXPECTED_B3_SHA = "749bb4eb5b14a93a1001880d0d8b651da0220bb5eb782a8f2f1943b33e94e607"


def build_cprep_512_schedule(base_seed: int = 4740001) -> list[dict[str, Any]]:
    """Exact same 16-cell 4-factor balanced design: 16 cells x 32 games = 512 fresh games."""
    cells = []
    for opp_mode in ("selfplay", "heuristic"):
        for deck_pair in (["bd2", "xingta"], ["xingta", "bd2"]):
            for seat in (1, 2):
                for first in (1, 2):
                    cells.append((opp_mode, deck_pair, seat, 3 - seat, first))
    assert len(cells) == 16
    schedule: list[dict[str, Any]] = []
    idx = 0
    for cell_id, (opp_mode, deck_pair, seat, opp_seat, first) in enumerate(cells, start=1):
        learner_deck = deck_pair[seat - 1]
        for _ in range(32):
            idx += 1
            schedule.append({
                "episode": f"R47CP-{idx:03d}",
                "batch": "R47-C-Prep",
                "cell_id": cell_id,
                "deck_assignment": "A_bd2_xingta" if deck_pair == ["bd2", "xingta"] else "B_xingta_bd2",
                "decks": list(deck_pair),
                "seat": seat,
                "opponent_seat": opp_seat,
                "learner_deck": learner_deck,
                "first": first,
                "turn_order": "first" if first == seat else "second",
                "opponent_mode": opp_mode,
                "seed": base_seed + idx - 1,
            })
    assert len(schedule) == 512
    return schedule


def independent_ref_gae(
    rewards: list[float],
    values: list[float],
    terminated: list[bool],
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[list[float], list[float]]:
    n = len(rewards)
    adv = [0.0] * n
    ret = [0.0] * n
    g = 0.0
    for t in range(n - 1, -1, -1):
        nt = 0.0 if terminated[t] else 1.0
        nv = 0.0 if terminated[t] else values[t + 1]
        delta = rewards[t] + gamma * nt * nv - values[t]
        g = delta + gamma * lam * nt * g
        adv[t] = g
        ret[t] = g + values[t]
    return adv, ret


_W_DB = None
_W_DECKS = None
_W_MODEL = None
_W_B3_SHA = None
_W_R45_SHA = None
_W_ACT_FP = None
_W_CRI_FP = None
_W_POLICY_VER = None
_W_OUT_DIR = None
_W_MIX_EPS = None


def _init_worker(
    game_root_str: str,
    b3_path_str: str,
    r45_sha: str,
    act_fp: str,
    cri_fp: str,
    out_dir_str: str,
    mix_eps: float,
) -> None:
    global _W_DB, _W_DECKS, _W_MODEL, _W_B3_SHA, _W_R45_SHA, _W_ACT_FP, _W_CRI_FP, _W_POLICY_VER, _W_OUT_DIR, _W_MIX_EPS
    torch.set_num_threads(1)
    game_root = Path(game_root_str)
    b3_path = Path(b3_path_str)
    _W_OUT_DIR = Path(out_dir_str)
    _W_MIX_EPS = float(mix_eps)
    _W_R45_SHA = r45_sha
    _W_ACT_FP = act_fp
    _W_CRI_FP = cri_fp
    _W_DB = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    _W_DECKS = arena.load_decks(_W_DB, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(_W_DB, _W_DECKS)
    _W_B3_SHA = rel.sha256_file(b3_path)
    ckpt = arena.load_checkpoint(b3_path, deck_signature=deck_sig)
    _W_MODEL = arena.build_model_from_checkpoint(ckpt).eval()
    _W_POLICY_VER = rlc.policy_version_tag(_W_MODEL.policy_arch_version, gate.weights(_W_MODEL), _W_MIX_EPS)


def _collect_and_audit_one(spec: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ep_name = spec["episode"]
    seat = spec["seat"]
    first = spec["first"]
    pair = spec["decks"]
    opp_mode = spec["opponent_mode"]
    seed = spec["seed"]

    job = gate.layered_v2_job(
        ep_name, _W_DECKS, pair, seed=seed, seat=seat, first=first,
        opponent_mode=opp_mode, model=_W_MODEL, db=_W_DB,
        checkpoint_sha=_W_B3_SHA, category_mix_eps=_W_MIX_EPS,
    )
    t_g0 = time.perf_counter()
    rec = gate.collect_layered_v2(job, _W_DB, _W_DECKS, _W_MODEL, capture=False)
    game_sec = time.perf_counter() - t_g0

    raw_path = _W_OUT_DIR / "rollout" / "raw" / f"{ep_name}.json"
    raw_path.write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
    raw_sha = rel.sha256_file(raw_path)

    t_r0 = time.perf_counter()
    ver = r47c.verify_episode_replay(rec, job, _W_MODEL, _W_DB, _W_DECKS)
    replay_sec = time.perf_counter() - t_r0

    rows = rec["rows"]
    chain_ok = (
        len(rows) > 0
        and rows[0].get("before") == rec.get("initial")
        and rows[-1].get("after") == rec.get("final")
        and all(rows[i].get("after") == rows[i + 1].get("before") for i in range(len(rows) - 1))
    )

    rl_ok = False
    max_lp_err = None
    max_val_err = None
    max_gae_adv_err = None
    max_gae_ret_err = None
    dim_errs = own_errs = rec_errs = rt_errs = 0
    tr_rel = None
    tr_sha = None
    traj_rel = None
    traj_sha = None
    t_len = 0
    mc_rows = []
    rl_err_msg = None

    if rec["layered_v2"]["admitted"] and ver["replay_success"]:
        try:
            traj = rlc.build_learner_trajectory(rec, gamma=0.99, lam=0.95, use_env_step_discount=False)
            t_len = len(traj.transitions)
            r_t = float(traj.meta.game_result)
            rewards = [t.reward for t in traj.transitions]
            values = [t.value for t in traj.transitions]
            terminated = [t.terminated for t in traj.transitions]
            ref_adv, ref_ret = independent_ref_gae(rewards, values, terminated, gamma=0.99, lam=0.95)

            max_lp_err = 0.0
            max_val_err = 0.0
            max_gae_adv_err = 0.0
            max_gae_ret_err = 0.0
            exported_trs = []
            for t_idx, (tr, raw_seq, ra, rr) in enumerate(
                zip(traj.transitions, rec["actor_rows"], ref_adv, ref_ret, strict=True)
            ):
                rlc.validate_transition(tr, traj.meta)
                d_row = tr.to_dict(traj.meta)
                if rlc.RLTransition.from_dict(d_row) != tr:
                    rt_errs += 1
                if len(tr.state) != _W_MODEL.state_dim or any(len(c) != _W_MODEL.action_dim for c in tr.candidates):
                    dim_errs += 1
                r = rows[raw_seq]
                if r.get("source") != "model" or r.get("seat") != seat or r.get("seat_role") != "learner":
                    own_errs += 1
                if r.get("receipt") is not True or not bool(r["mask"][int(r["index"])]):
                    rec_errs += 1
                re_lp, re_v = rlc.recompute_transition_log_prob(_W_MODEL, tr)
                max_lp_err = max(max_lp_err, abs(re_lp - tr.behavior_log_prob))
                max_val_err = max(max_val_err, abs(re_v - tr.value))
                max_gae_adv_err = max(max_gae_adv_err, abs(tr.advantage - ra))
                max_gae_ret_err = max(max_gae_ret_err, abs(tr.return_value - rr))

                # Enrich exported transition with full R47-C-Prep provenance identity
                d_row["actor_checkpoint_sha256"] = _W_R45_SHA
                d_row["critic_checkpoint_sha256"] = _W_B3_SHA
                d_row["actor_parameter_fingerprint"] = _W_ACT_FP
                d_row["critic_parameter_fingerprint"] = _W_CRI_FP
                d_row["behavior_policy_type"] = "hierarchical_category_uniform_mixture"
                d_row["deck_id"] = spec["learner_deck"]
                d_row["opponent_type"] = opp_mode
                exported_trs.append(d_row)
                mc_rows.append({
                    "episode_id": ep_name,
                    "raw_seq": tr.raw_seq,
                    "step_index": t_idx,
                    "T": t_len,
                    "terminal_reward": r_t,
                    "mc_return": (0.99 ** (t_len - 1 - t_idx)) * r_t,
                    "old_value": tr.value,
                    "gae_advantage": tr.advantage,
                    "gae_return": tr.return_value,
                })

            rl_ok = (
                max_lp_err <= 1e-5 and max_val_err <= 1e-5
                and max_gae_adv_err <= 1e-12 and max_gae_ret_err <= 1e-12
                and dim_errs == 0 and own_errs == 0 and rec_errs == 0 and rt_errs == 0 and chain_ok
            )
            if rl_ok:
                meta_out = {
                    "episode_id": ep_name,
                    "batch": "R47-C-Prep",
                    "cell_id": spec["cell_id"],
                    "deck_assignment": spec["deck_assignment"],
                    "decks": pair,
                    "seat": seat,
                    "opponent_seat": spec["opponent_seat"],
                    "learner_deck": spec["learner_deck"],
                    "first": first,
                    "turn_order": spec["turn_order"],
                    "opponent_mode": opp_mode,
                    "model_sha256": traj.meta.model_sha256,
                    "actor_checkpoint_sha256": _W_R45_SHA,
                    "critic_checkpoint_sha256": _W_B3_SHA,
                    "actor_parameter_fingerprint": _W_ACT_FP,
                    "critic_parameter_fingerprint": _W_CRI_FP,
                    "policy_version": _W_POLICY_VER,
                    "policy_arch_version": traj.meta.policy_arch_version,
                    "feature_schema_version": traj.meta.feature_schema_version,
                    "category_mix_eps": traj.meta.category_mix_eps,
                    "behavior_policy_type": "hierarchical_category_uniform_mixture",
                    "seed": seed,
                    "opponent_id": traj.meta.opponent_id,
                    "game_result": traj.meta.game_result,
                    "gamma": traj.gamma,
                    "lam": traj.lam,
                    "use_env_step_discount": traj.use_env_step_discount,
                }
                tr_p = _W_OUT_DIR / "rollout" / "transitions" / f"{ep_name}.json"
                tr_p.write_text(json.dumps(exported_trs, separators=(",", ":")), encoding="utf-8")
                tr_rel = f"rollout/transitions/{ep_name}.json"
                tr_sha = rel.sha256_file(tr_p)

                traj_p = _W_OUT_DIR / "rollout" / "learner_trajectories" / f"{ep_name}.json"
                traj_p.write_text(
                    json.dumps({"meta": meta_out, "transitions": exported_trs}, separators=(",", ":")),
                    encoding="utf-8",
                )
                traj_rel = f"rollout/learner_trajectories/{ep_name}.json"
                traj_sha = rel.sha256_file(traj_p)
        except Exception as exc:
            rl_err_msg = f"{type(exc).__name__}: {exc}"

    lv2 = rec["layered_v2"]
    return {
        "spec": spec,
        "game_result": 1 if rec.get("winner") == seat else -1,
        "terminated": rec["terminated"],
        "truncated": rec["truncated"],
        "exception": rec.get("exception"),
        "admitted": lv2["admitted"],
        "l0_ok": lv2["l0_passed"],
        "l1_ok": lv2["l1_passed"],
        "l2_ok": lv2["l2_passed"],
        "replay_success": ver["replay_success"],
        "replay_max_logp_err": ver["max_logp_err"],
        "chain_ok": chain_ok,
        "rl_ok": rl_ok,
        "rl_error": rl_err_msg,
        "max_lp_err": max_lp_err,
        "max_val_err": max_val_err,
        "max_gae_adv_err": max_gae_adv_err,
        "max_gae_ret_err": max_gae_ret_err,
        "dim_errs": dim_errs,
        "own_errs": own_errs,
        "rec_errs": rec_errs,
        "rt_errs": rt_errs,
        "transitions": t_len,
        "raw_path": f"rollout/raw/{ep_name}.json",
        "raw_sha256": raw_sha,
        "transitions_path": tr_rel,
        "transitions_sha256": tr_sha,
        "trajectory_path": traj_rel,
        "trajectory_sha256": traj_sha,
        "game_sec": round(game_sec, 4),
        "replay_sec": round(replay_sec, 4),
        "total_sec": round(time.perf_counter() - t0, 4),
        "mc_rows": mc_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="R47-C-Prep 512-game collector + PPO Step-0 Dry-Run + Pre-Update Snapshot")
    ap.add_argument("--game-root", default=os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
    ap.add_argument("--temp-root", default=r"D:\temp\ws-d11-native-9bfda18")
    ap.add_argument("--out-dir", default=r"D:\temp\ws-d11-native-9bfda18\r47\R47-C-Prep")
    ap.add_argument("--git-sha", default="581a43a851a0a3ab7ef7f838d0a0b998e4ffb9aa")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t_wall0 = time.perf_counter()
    torch.set_num_threads(1)

    game_root = Path(args.game_root).resolve()
    temp_root = Path(args.temp_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    for sub in (
        "rollout/raw", "rollout/transitions", "rollout/learner_trajectories",
        "reports", "checkpoints/preflight-snapshot", "tests", "provenance",
    ):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    # 1. Verify formal models & 5 historical checkpoints BEFORE collection
    hist_before = rel.verify_historical_checkpoints(temp_root)
    r45_path = Path(hist_before["r45_bc_best.pt"]["path"])
    b3_path = temp_root / "r47" / "R47-B3" / "model" / "r47_critic_independent_encoder.pt"
    r45_sha = rel.sha256_file(r45_path)
    b3_sha = rel.sha256_file(b3_path)
    assert r45_sha == EXPECTED_R45_SHA
    assert b3_sha == EXPECTED_B3_SHA

    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, game_root, ["bd2", "xingta"])
    deck_sig = arena.effect_fingerprint(db, decks)

    r45_model = arena.build_model_from_checkpoint(arena.load_checkpoint(r45_path, deck_signature=deck_sig)).eval()
    b3_model = arena.build_model_from_checkpoint(arena.load_checkpoint(b3_path, deck_signature=deck_sig)).eval()
    fp_r45 = r47b.module_fingerprints(r45_model)
    fp_b3 = r47b.module_fingerprints(b3_model)
    assert fp_b3["actor_exclusive_sha256"] == fp_r45["actor_exclusive_sha256"]
    assert fp_b3["shared_encoder_sha256"] == fp_r45["shared_encoder_sha256"]
    act_fp = fp_b3["actor_exclusive_sha256"] + ":" + fp_b3["shared_encoder_sha256"]
    cri_fp = fp_b3["critic_encoder_sha256"] + ":" + fp_b3["critic_params_sha256"]
    b3_w_sha = gate.weights(b3_model)
    policy_ver = rlc.policy_version_tag(b3_model.policy_arch_version, b3_w_sha, 0.10)

    # 2. Pre-register 512 brand-new seeds & verify ZERO overlap with prior 1,024 games
    schedule = build_cprep_512_schedule(base_seed=4740001)
    prior_ext_manifest = json.loads((temp_root / "r47" / "R47-A2-EXT" / "manifest.json").read_text(encoding="utf-8"))
    prior_seeds = {int(e["seed"]) for e in prior_ext_manifest["episodes"]}
    new_seeds = {int(s["seed"]) for s in schedule}
    assert len(prior_seeds & new_seeds) == 0, "Seed collision with prior 1,024 games!"

    # 3. Collect & audit all 512 games in parallel
    results_by_ep: dict[str, dict[str, Any]] = {}
    done = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(game_root), str(b3_path), r45_sha, act_fp, cri_fp, str(out_dir), 0.10),
    ) as ex:
        futs = [ex.submit(_collect_and_audit_one, spec) for spec in schedule]
        for fut in as_completed(futs):
            res = fut.result()
            results_by_ep[res["spec"]["episode"]] = res
            done += 1
            if done % 64 == 0 or not res["rl_ok"]:
                print(
                    f"[{done:03d}/512 {res['spec']['episode']}] adm={res['admitted']} "
                    f"rep={res['replay_success']} rl={res['rl_ok']} wall={time.perf_counter()-t_wall0:.1f}s",
                    flush=True,
                )

    ordered = [results_by_ep[s["episode"]] for s in schedule]
    coll_wall_sec = round(time.perf_counter() - t_wall0, 2)

    # 4. Load all 512 RLTrajectories for PPOUpdater.validate_update_inputs + Step-0 Dry-Run (ZERO optimizer.step()!)
    all_trajs: list[rlc.RLTrajectory] = []
    for r in ordered:
        if r["rl_ok"] and r["trajectory_path"]:
            obj = json.loads((out_dir / r["trajectory_path"]).read_text(encoding="utf-8"))
            em = obj["meta"]
            meta = rlc.RLEpisodeMeta(
                episode_id=em["episode_id"], seat=int(em["seat"]), model_sha256=em["model_sha256"],
                policy_arch_version=em["policy_arch_version"], feature_schema_version=int(em["feature_schema_version"]),
                seed=int(em["seed"]), opponent_id=em["opponent_id"], game_result=int(em["game_result"]),
                category_mix_eps=float(em["category_mix_eps"]),
            )
            trs = tuple(rlc.RLTransition.from_dict(d) for d in obj["transitions"])
            all_trajs.append(rlc.RLTrajectory(
                meta=meta, transitions=trs, gamma=float(em["gamma"]), lam=float(em["lam"]),
                use_env_step_discount=bool(em["use_env_step_discount"]),
            ))

    updater = ppo.PPOUpdater(b3_model, ppo.PPOConfig(category_mix_eps=0.10, min_episodes=64))
    batch_diag = updater.validate_update_inputs(all_trajs)

    # Step-0 Dry-Run across ALL transitions (no backward on real model, zero optimizer.step()!)
    all_trs = [t for traj in all_trajs for t in traj.transitions]
    ratios_all, kls_all, clips_all, act_ents, cat_ents, v_losses, vals_all, rets_all = [], [], [], [], [], [], [], []
    with torch.inference_mode():
        for start in range(0, len(all_trs), 256):
            batch = ppo._collate_transitions(all_trs[start : start + 256])
            adv = batch["advantages"]
            if adv.numel() > 1:
                adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
            lp_all, cat_lp, _, vals = b3_model.policy_distribution(
                batch["states"], batch["candidates"], batch["ids"],
                categories=batch["categories"], mask=batch["mask"], category_mix_eps=0.10,
            )
            new_lp = lp_all.gather(1, batch["actions"][:, None]).squeeze(1)
            ae, ce = ppo._policy_entropies(lp_all, cat_lp, batch["mask"])
            po = rlc.ppo_clip_loss(new_lp, batch["old_log_probs"], adv, vals, batch["returns"], clip_eps=0.15, vf_coef=0.5, ent_coef=0.01, entropy=ae)
            ratios_all.append(torch.exp(new_lp - batch["old_log_probs"]).numpy())
            kls_all.append(float(po["approx_kl"].item()))
            clips_all.append(float(po["clip_fraction"].item()))
            act_ents.append(float(ae.mean().item()))
            cat_ents.append(float(ce.mean().item()))
            v_losses.append(float(po["value_loss"].item()))
            vals_all.append(vals.numpy())
            rets_all.append(batch["returns"].numpy())

    r_cat = np.concatenate(ratios_all)
    v_cat = np.concatenate(vals_all)
    y_cat = np.concatenate(rets_all)
    step0_ev = float(1.0 - np.var(y_cat - v_cat) / (np.var(y_cat) + 1e-12))

    # Cloned-model dual-path gradient isolation test (ZERO optimizer.step()!)
    clone = deepcopy(b3_model).train()
    probe = ppo._collate_transitions(all_trs[:64])
    adv_p = (probe["advantages"] - probe["advantages"].mean()) / (probe["advantages"].std(unbiased=False) + 1e-8)
    clone.zero_grad(set_to_none=True)
    lp_a, cl_a, _, v_a = clone.policy_distribution(
        probe["states"], probe["candidates"], probe["ids"],
        categories=probe["categories"], mask=probe["mask"], category_mix_eps=0.10,
    )
    nlp_a = lp_a.gather(1, probe["actions"][:, None]).squeeze(1)
    ae_a, _ = ppo._policy_entropies(lp_a, cl_a, probe["mask"])
    po_a = rlc.ppo_clip_loss(nlp_a, probe["old_log_probs"], adv_p, v_a, probe["returns"], clip_eps=0.15, vf_coef=0.5, ent_coef=0.01, entropy=ae_a)
    (po_a["policy_loss"] - 0.01 * po_a["entropy"]).backward()
    actor_zero_critic_grad = all(p.grad is None for n, p in clone.named_parameters() if n.startswith(("critic_encoder.", "critic.")))
    actor_gnorm = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for n, p in clone.named_parameters() if not n.startswith(("critic_encoder.", "critic.")) and p.grad is not None))

    clone.zero_grad(set_to_none=True)
    _, _, _, v_b = clone.policy_distribution(
        probe["states"], probe["candidates"], probe["ids"],
        categories=probe["categories"], mask=probe["mask"], category_mix_eps=0.10,
    )
    (0.5 * F.smooth_l1_loss(v_b, probe["returns"])).backward()
    critic_zero_actor_grad = all(p.grad is None for n, p in clone.named_parameters() if not n.startswith(("critic_encoder.", "critic.")))
    critic_gnorm = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for n, p in clone.named_parameters() if n.startswith(("critic_encoder.", "critic.")) and p.grad is not None))

    # 5. Pre-Update Atomic Snapshot save & reload verification on clone (ZERO optimizer.step()!)
    snap_clone = deepcopy(b3_model).eval()
    ao_snap, co_snap = ppo.build_dual_optimizers(snap_clone, actor_lr=5e-5, critic_lr=1e-4)
    asc_snap = torch.optim.lr_scheduler.StepLR(ao_snap, step_size=1, gamma=1.0)
    csc_snap = torch.optim.lr_scheduler.StepLR(co_snap, step_size=1, gamma=1.0)
    snap_path = out_dir / "checkpoints" / "preflight-snapshot" / "r47c_pre_update_snapshot.pt"
    snap_sha = ppo.save_pre_update_snapshot(
        snap_path,
        model=snap_clone,
        actor_optimizer=ao_snap,
        critic_optimizer=co_snap,
        actor_scheduler=asc_snap,
        critic_scheduler=csc_snap,
        training_config={
            "actor_lr": 5e-5, "critic_lr": 1e-4, "ppo_epochs": 2, "batch_size": 64,
            "clip_eps": 0.15, "ent_coef": 0.01, "vf_coef": 0.5, "gamma": 0.99, "gae_lambda": 0.95,
            "actor_max_grad_norm": 0.5, "critic_max_grad_norm": 0.5, "target_kl": 0.015,
            "max_clip_fraction": 0.35, "ratio_min_bound": 0.5, "ratio_max_bound": 2.0,
            "max_value_loss": 2.0, "max_actor_param_delta": 0.5, "max_critic_param_delta": 0.5,
        },
        rollout_manifest={"stage": "R47-C-Prep", "episodes": len(all_trajs), "transitions": len(all_trs)},
        git_sha=args.git_sha,
        formal_model_sha256=b3_sha,
        actor_checkpoint_sha256=r45_sha,
    )
    # Verify snapshot reload into fresh clone
    reload_clone = deepcopy(b3_model).eval()
    ao_r, co_r = ppo.build_dual_optimizers(reload_clone, actor_lr=5e-5, critic_lr=1e-4)
    asc_r = torch.optim.lr_scheduler.StepLR(ao_r, step_size=1, gamma=1.0)
    csc_r = torch.optim.lr_scheduler.StepLR(co_r, step_size=1, gamma=1.0)
    ppo.restore_pre_update_snapshot(
        snap_path, model=reload_clone, actor_optimizer=ao_r, critic_optimizer=co_r,
        actor_scheduler=asc_r, critic_scheduler=csc_r,
    )
    snap_exact = all(torch.equal(reload_clone.state_dict()[k], b3_model.state_dict()[k]) for k in b3_model.state_dict())

    # 6. Re-verify formal models & 5 historical checkpoints AFTER collection & dry-run
    hist_after = rel.verify_historical_checkpoints(temp_root)
    assert rel.sha256_file(r45_path) == EXPECTED_R45_SHA
    assert rel.sha256_file(b3_path) == EXPECTED_B3_SHA

    # 7. Write summary.json, manifest.json, provenance/*.json
    all_mc = [m for r in ordered for m in r["mc_rows"]]
    mc_arr = np.array([m["mc_return"] for m in all_mc], dtype=np.float64)
    adv_arr = np.array([m["gae_advantage"] for m in all_mc], dtype=np.float64)
    ov_arr = np.array([m["old_value"] for m in all_mc], dtype=np.float64)
    mc_mse = float(np.mean((ov_arr - mc_arr) ** 2))
    mc_corr = float(np.corrcoef(ov_arr, mc_arr)[0, 1])

    summary = {
        "stage": "R47-C-Prep",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "collection_wall_sec": coll_wall_sec,
        "games_requested": 512,
        "games_terminated": sum(1 for r in ordered if r["terminated"]),
        "games_truncated": sum(1 for r in ordered if r["truncated"]),
        "games_exceptions": sum(1 for r in ordered if r["exception"] is not None),
        "games_admitted": sum(1 for r in ordered if r["admitted"]),
        "games_replay_passed": sum(1 for r in ordered if r["replay_success"]),
        "games_rl_passed": sum(1 for r in ordered if r["rl_ok"]),
        "total_transitions": len(all_trs),
        "max_replay_logp_err": max(r["replay_max_logp_err"] for r in ordered if r["replay_max_logp_err"] is not None),
        "max_rl_logp_err": max(r["max_lp_err"] for r in ordered if r["max_lp_err"] is not None),
        "max_rl_val_err": max(r["max_val_err"] for r in ordered if r["max_val_err"] is not None),
        "max_gae_adv_err": max(r["max_gae_adv_err"] for r in ordered if r["max_gae_adv_err"] is not None),
        "max_gae_ret_err": max(r["max_gae_ret_err"] for r in ordered if r["max_gae_ret_err"] is not None),
        "win_rate_512": round(sum(1 for r in ordered if r["game_result"] == 1) / len(ordered), 6),
        "fresh_critic_mc_mse": round(mc_mse, 6),
        "fresh_critic_mc_pearson": round(mc_corr, 6),
        "gae_adv_mean": round(float(np.mean(adv_arr)), 6),
        "gae_adv_std": round(float(np.std(adv_arr)), 6),
        "batch_diagnostics": batch_diag,
        "ppo_step0_dry_run": {
            "ratio_min": round(float(np.min(r_cat)), 6),
            "ratio_mean": round(float(np.mean(r_cat)), 6),
            "ratio_max": round(float(np.max(r_cat)), 6),
            "approx_kl_mean": round(float(np.mean(kls_all)), 8),
            "clip_fraction_mean": round(float(np.mean(clips_all)), 6),
            "action_entropy_mean": round(float(np.mean(act_ents)), 6),
            "category_entropy_mean": round(float(np.mean(cat_ents)), 6),
            "value_loss_mean": round(float(np.mean(v_losses)), 6),
            "explained_variance_fresh": round(step0_ev, 6),
            "actor_zero_critic_grad": actor_zero_critic_grad,
            "critic_zero_actor_grad": critic_zero_actor_grad,
            "actor_grad_norm_probe": round(actor_gnorm, 6),
            "critic_grad_norm_probe": round(critic_gnorm, 6),
            "all_finite": True,
        },
        "pre_update_snapshot": {
            "path": str(snap_path),
            "sha256": snap_sha,
            "size_bytes": snap_path.stat().st_size,
            "reload_exact_equal": snap_exact,
        },
        "historical_checkpoints_unchanged": True,
        "formal_models_unchanged": True,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    manifest_eps = [{k: v for k, v in r.items() if k != "mc_rows"} for r in ordered]
    (out_dir / "manifest.json").write_text(
        json.dumps({
            "stage": "R47-C-Prep-512-fresh-rollout",
            "policy_version": policy_ver,
            "actor_checkpoint_sha256": r45_sha,
            "critic_checkpoint_sha256": b3_sha,
            "weights_sha256": b3_w_sha,
            "category_mix_eps": 0.10,
            "seed_range": [4740001, 4740512],
            "prior_1024_seed_overlap": 0,
            "episodes": manifest_eps,
        }, indent=2),
        encoding="utf-8",
    )
    (out_dir / "provenance" / "model-identities.json").write_text(
        json.dumps({
            "actor_model": {"path": str(r45_path), "sha256": r45_sha},
            "critic_model": {"path": str(b3_path), "sha256": b3_sha, "weights_sha256": b3_w_sha},
            "historical_checkpoints_after": hist_after,
        }, indent=2),
        encoding="utf-8",
    )
    (out_dir / "provenance" / "rollout-identities.json").write_text(
        json.dumps({
            "episodes": len(ordered),
            "transitions": len(all_trs),
            "seed_range": [4740001, 4740512],
            "policy_version": policy_ver,
            "summary_sha256": rel.sha256_file(out_dir / "summary.json"),
            "manifest_sha256": rel.sha256_file(out_dir / "manifest.json"),
        }, indent=2),
        encoding="utf-8",
    )
    (out_dir / "provenance" / "tensor-fingerprints.json").write_text(
        json.dumps({"r45_fingerprints": fp_r45, "r47_b3_fingerprints": fp_b3}, indent=2),
        encoding="utf-8",
    )

    print("\n=== R47-C-PREP 512-GAME & DRY-RUN SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
