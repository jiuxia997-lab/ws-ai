"""Independent R42 verification entry point (L0/L1/L2 + optional 8-game bd2 vs xingta natural validation).

Strictly read-only with respect to model weights and historical data.
Never executes backward() or optimizer updates.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "trainer" / "sim"
sys.path.insert(0, str(SIM))

import arena
import cards
import effects
import training_gate as gate


def _sha_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _re_seal(record: dict) -> dict:
    r = deepcopy(record)
    r.pop("seal", None)
    r["seal"] = gate.digest(r)
    return r


def run_12_gate_checks() -> dict:
    """Verify all 12 mandatory Task D checks independently."""
    checks = {}
    db, decks = gate.synthetic_inputs()
    model = arena.ArenaNet(card_vocab=("SYNTHETIC/UNPLAYABLE",)).eval()
    w_before = gate.weights(model)

    # 1. L0 positive case
    job = gate.layered_v2_job(
        "R42-check-l0-pos", decks, ["fixture", "fixture"],
        seed=42101, seat=1, first=1, opponent_mode="heuristic", model=model, db=db,
    )
    rec = gate.collect_layered_v2(job, db, decks, model)
    ver = gate.verify_layered_v2(rec, job, model, db, decks, replay=True)
    assert rec["layered_v2"]["admitted"] and not rec["training_eligible"]
    assert ver["max_logp_err"] <= 1e-5
    checks["1_l0_positive"] = {"ok": True, "actor_count": ver["actor_count"], "max_logp_err": ver["max_logp_err"]}

    # 2. L0 negative case (wrong mask + wrong log_prob + broken chain)
    l0_neg = []
    for tag, mutate in [
        ("bad_log_prob", lambda b: b["rows"][b["actor_rows"][0]].__setitem__("log_prob", b["rows"][b["actor_rows"][0]]["log_prob"] + 0.01)),
        ("bad_mask", lambda b: b["rows"][b["actor_rows"][0]].__setitem__("mask", [False] * len(b["rows"][b["actor_rows"][0]]["mask"]))),
        ("broken_chain", lambda b: b["rows"][0].__setitem__("before", "deadbeef")),
    ]:
        bad = deepcopy(rec)
        mutate(bad)
        try:
            gate.verify_layered_v2(_re_seal(bad), job, model, db, decks, replay=False)
            raise AssertionError(f"L0 negative failed to reject: {tag}")
        except ValueError as exc:
            l0_neg.append((tag, str(exc)))
    checks["2_l0_negative"] = {"ok": True, "rejected": l0_neg}

    # 3. L1 unknown DSL command rejected
    bad = deepcopy(rec)
    bad["rules"]["TEST/001 command: UnknownDslCmd"] = 1
    try:
        gate.verify_layered_v2(_re_seal(bad), job, model, db, decks, replay=False)
        raise AssertionError("L1 unknown command not rejected")
    except ValueError as exc:
        checks["3_l1_unknown_command"] = {"ok": True, "error": str(exc)}

    # 4. L1 UNKNOWN condition rejected + neither branch executes
    c_db = {"T/1": cards.Card(id="T/1", name="T/1", power=1000)}
    gs = gate.ObservedState(c_db, [["T/1"] * 50, ["T/1"] * 50], seed=1)
    gs.moves = []
    eng = gate.StrictEngine(gs, 1, deck_reorder=True)
    eng.episode, eng.rows = "chk-unk", []
    src = gs.players[0].deck.cards[0]
    gs.move(src, gs.players[0].stage["left"])
    list(eng.fx.run(["If UnknownClauseV42", "{", "GainPower 4000", "}", "Else", "{", "GainPower 5000", "}"], src, gs.players[0], targets=[src]))
    assert src.power() == 1000, "UNKNOWN condition must not execute If or Else"
    l1_unk = gate.l1_violations(eng.rule_audit, eng.programs)
    assert l1_unk, "L1 must flag UNKNOWN condition"
    bad = deepcopy(rec)
    bad["rules"].update(eng.rule_audit)
    try:
        gate.verify_layered_v2(_re_seal(bad), job, model, db, decks, replay=False)
        raise AssertionError("L1 UNKNOWN condition not rejected")
    except ValueError as exc:
        checks["4_l1_unknown_condition"] = {"ok": True, "error": str(exc)}

    # 5. L1 unknown control flow rejected + child block not executed
    gs2 = gate.ObservedState(c_db, [["T/1"] * 50, ["T/1"] * 50], seed=2)
    gs2.moves = []
    eng2 = gate.StrictEngine(gs2, 2, deck_reorder=True)
    eng2.episode, eng2.rows = "chk-cf", []
    src2 = gs2.players[0].deck.cards[0]
    gs2.move(src2, gs2.players[0].stage["left"])
    list(eng2.fx.run(["ScheduleEffectForTargets EndOfMyTurn", "{", "MoveCard WaitingRoom", "}"], src2, gs2.players[0], targets=[src2]))
    assert src2.zone is gs2.players[0].stage["left"], "Unknown control flow must not execute child block"
    l1_cf = gate.l1_violations(eng2.rule_audit, eng2.programs)
    assert l1_cf, "L1 must flag unknown control flow"
    bad = deepcopy(rec)
    bad["rules"].update(eng2.rule_audit)
    try:
        gate.verify_layered_v2(_re_seal(bad), job, model, db, decks, replay=False)
        raise AssertionError("L1 unknown control flow not rejected")
    except ValueError as exc:
        checks["5_l1_unknown_control_flow"] = {"ok": True, "error": str(exc)}

    # 6. L1 unverified target count rejected
    bad = deepcopy(rec)
    bad["rules"]["unverified target count: ChooseCharacterFromTargets"] = 1
    try:
        gate.verify_layered_v2(_re_seal(bad), job, model, db, decks, replay=False)
        raise AssertionError("L1 unverified target count not rejected")
    except ValueError as exc:
        checks["6_l1_unverified_target_count"] = {"ok": True, "error": str(exc)}

    # 7. L2 legal aux teacher action passes
    gate.validate_aux_teacher({"t": "mulligan", "p": 1, "uids": [1, 2, 3, 4, 5]}, [0, 2])
    gate.validate_aux_teacher({"t": "deck_reorder", "p": 1, "uids": [10, 20]}, [[10, 20]])
    checks["7_l2_teacher_legal"] = {"ok": True}

    # 8. L2 illegal aux teacher action rejected
    l2_rej = []
    for req_bad, ans_bad in [
        ({"t": "main_action", "p": 1}, {"kind": "pass"}),
        ({"t": "choose", "p": 1, "amt": 1, "opt": False, "uids": [1, 2]}, []),
        ({"t": "deck_reorder", "p": 1, "uids": [10, 20]}, [[10, 99]]),
    ]:
        try:
            gate.validate_aux_teacher(req_bad, ans_bad)
            raise AssertionError("Illegal aux teacher not rejected")
        except ValueError as exc:
            l2_rej.append(str(exc))
    checks["8_l2_teacher_illegal"] = {"ok": True, "rejected": l2_rej}

    # 9. L2 teacher & actor_rows isolation
    aux_indices = [i for i, r in enumerate(rec["rows"]) if r["source"] == "aux_teacher"]
    assert aux_indices and not (set(aux_indices) & set(rec["actor_rows"]))
    bad = deepcopy(rec)
    bad["actor_rows"].append(aux_indices[0])
    try:
        gate.verify_layered_v2(_re_seal(bad), job, model, db, decks, replay=False)
        raise AssertionError("Teacher contamination in actor_rows not rejected")
    except ValueError as exc:
        checks["9_l2_teacher_isolation"] = {"ok": True, "error": str(exc)}

    # 10. Tampered evidence (seal mismatch) rejected
    bad = deepcopy(rec)
    bad["reward"] = -bad["reward"]
    try:
        gate.verify_layered_v2(bad, job, model, db, decks, replay=False)
        raise AssertionError("Tampered seal not rejected")
    except ValueError as exc:
        checks["10_tamper_rejected"] = {"ok": True, "error": str(exc)}

    # 11. Legacy strict gate regression (natural plan still rejected)
    legacy_job = dict(
        kind="natural", frozen=True, episode="R42-legacy-check", first=1, seat=1,
        decks=["fixture", "fixture"], seed=42102, teacher=["mulligan", "end_discard"],
        decisions=sorted(arena.LIVE_DECISIONS), weights=gate.weights(model),
        vocab=gate.digest(model.card_vocab), encoding=arena.ACTION_ENCODING_VERSION,
        engine=arena.engine_fingerprint(), effects=arena.effect_fingerprint(db, decks),
        decks_sha=gate.digest(decks),
    )
    leg_rec = gate.collect(legacy_job, db, decks, model)
    assert leg_rec["status"] == "rejected" and "no approved natural plan" in leg_rec["reasons"]
    checks["11_legacy_strict_gate"] = {"ok": True, "reasons": dict(leg_rec["reasons"])}

    # 12. Optimizer update disabled & model weights unchanged
    try:
        arena.update(model, None, [(1, [])], False, 0.01)
        raise AssertionError("arena.update did not raise PermissionError")
    except PermissionError as exc:
        assert gate.weights(model) == w_before
        checks["12_update_disabled"] = {"ok": True, "error": str(exc), "weights_unchanged": True}

    return checks


def run_8_natural_games(game_root: Path, checkpoint: Path, out_dir: Path) -> dict:
    """Run Task E: 8 frozen natural bd2 vs xingta games (4 heuristic + 4 selfplay)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    ckpt_sha = _sha_file(checkpoint)
    ckpt_data = arena.load_checkpoint(checkpoint)
    model = arena.ArenaNet(
        card_vocab=ckpt_data.get("card_vocab", ()),
        action_encoding=arena.checkpoint_action_encoding(ckpt_data),
    ).eval()
    model.load_state_dict(ckpt_data["model"])
    weights_before = gate.weights(model)

    db = cards.CardDB(game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = arena.load_decks(db, game_root, ["bd2", "xingta"])

    # Fixed, balanced 8-game schedule: 4 heuristic + 4 selfplay, balanced seats & first player.
    schedule = [
        ("R42-H1", "heuristic", 420001, 1, 1, ["bd2", "xingta"]),
        ("R42-H2", "heuristic", 420002, 2, 1, ["bd2", "xingta"]),
        ("R42-H3", "heuristic", 420003, 1, 2, ["bd2", "xingta"]),
        ("R42-H4", "heuristic", 420004, 2, 2, ["bd2", "xingta"]),
        ("R42-S1", "selfplay",  420101, 1, 1, ["bd2", "xingta"]),
        ("R42-S2", "selfplay",  420102, 2, 1, ["bd2", "xingta"]),
        ("R42-S3", "selfplay",  420103, 1, 2, ["bd2", "xingta"]),
        ("R42-S4", "selfplay",  420104, 2, 2, ["bd2", "xingta"]),
    ]

    git_head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).decode().strip()
    summaries = []
    for ep, mode, seed, seat, first, pair in schedule:
        job = gate.layered_v2_job(
            ep, decks, pair,
            seed=seed, seat=seat, first=first, opponent_mode=mode,
            model=model, db=db, checkpoint_sha=ckpt_sha,
        )
        t0 = time.perf_counter()
        rec = gate.collect_layered_v2(job, db, decks, model, capture=False)
        elapsed = time.perf_counter() - t0

        verify_info = None
        verify_err = None
        if rec["layered_v2"]["admitted"]:
            try:
                verify_info = gate.verify_layered_v2(rec, job, model, db, decks, replay=True)
            except Exception as exc:
                verify_err = f"{type(exc).__name__}: {exc}"

        # Compute behavior diagnostics (moves ratio, main_action count, etc.)
        learner_model_rows = [r for r in rec["rows"] if r.get("source") == "model" and r.get("seat") == seat]
        main_rows = [r for r in learner_model_rows if r.get("t") == "main_action"]
        move_rows = [r for r in main_rows if r.get("selected", [None])[0] == "move"]

        ep_file = out_dir / f"{ep}.json"
        ep_file.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")

        summaries.append(dict(
            episode=ep,
            opponent_mode=mode,
            seed=seed,
            seat=seat,
            first=first,
            decks=pair,
            seconds=round(elapsed, 3),
            total_rows=len(rec["rows"]),
            learner_model_actions=len(learner_model_rows),
            learner_main_actions=len(main_rows),
            learner_stage_moves=len(move_rows),
            aux_teacher_actions=rec["layered_v2"]["aux_teacher_count"],
            terminated=rec["terminated"],
            truncated=rec["truncated"],
            winner=rec["winner"],
            reward=rec["reward"],
            status=rec["status"],
            l0_passed=rec["layered_v2"]["l0_passed"],
            l0_failures=rec["layered_v2"]["l0_failures"],
            l1_passed=rec["layered_v2"]["l1_passed"],
            l1_failures=rec["layered_v2"]["l1_failures"],
            l2_passed=rec["layered_v2"]["l2_passed"],
            l2_failures=rec["layered_v2"]["l2_failures"],
            admitted=rec["layered_v2"]["admitted"] and verify_err is None,
            verified=verify_info,
            verify_error=verify_err,
            reasons=dict(rec["reasons"]),
            record_sha256=_sha_file(ep_file),
        ))

    weights_after = gate.weights(model)
    assert weights_before == weights_after, "Model weights changed!"
    assert _sha_file(checkpoint) == ckpt_sha, "Checkpoint file changed!"

    report = dict(
        git_head=git_head,
        python=platform.python_version(),
        torch=str(torch.__version__),
        checkpoint=str(checkpoint),
        checkpoint_sha256=ckpt_sha,
        weights_before=weights_before,
        weights_after=weights_after,
        weights_unchanged=weights_before == weights_after,
        parameter_updates=0,
        engine_fingerprint=arena.engine_fingerprint(),
        effect_fingerprint=arena.effect_fingerprint(db, decks),
        decks_sha256=gate.digest(decks),
        admitted_count=sum(1 for s in summaries if s["admitted"]),
        heuristic_admitted=sum(1 for s in summaries if s["opponent_mode"] == "heuristic" and s["admitted"]),
        selfplay_admitted=sum(1 for s in summaries if s["opponent_mode"] == "selfplay" and s["admitted"]),
        episodes=summaries,
    )
    (out_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-natural", action="store_true", help="Also execute the 8 frozen natural bd2 vs xingta games")
    ap.add_argument("--game-root", type=Path, default=Path(r"D:\temp\ws-d11-native-9bfda18\client"))
    ap.add_argument("--checkpoint", type=Path, default=Path(r"D:\temp\ws-d11-native-9bfda18\r19\r19-test-v2.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path(r"D:\temp\ws-d11-native-9bfda18\r42"))
    args = ap.parse_args()

    checks = run_12_gate_checks()
    print(f"TASK_D_12_CHECKS: {len(checks)}/12 PASSED")
    for k, v in checks.items():
        print(f"  OK {k}: {v}")

    if args.run_natural:
        report = run_8_natural_games(args.game_root, args.checkpoint, args.out_dir)
        print(f"\nTASK_E_8_NATURAL_GAMES: admitted={report['admitted_count']}/8 "
              f"(heuristic={report['heuristic_admitted']}/4, selfplay={report['selfplay_admitted']}/4) "
              f"weights_unchanged={report['weights_unchanged']}")
        for ep in report["episodes"]:
            print(f"  {ep['episode']} ({ep['opponent_mode']} s={ep['seed']} seat={ep['seat']} first={ep['first']}): "
                  f"status={ep['status']} term={ep['terminated']} trunc={ep['truncated']} "
                  f"actor={ep['learner_model_actions']} moves={ep['learner_stage_moves']}/{ep['learner_main_actions']} "
                  f"aux={ep['aux_teacher_actions']} t={ep['seconds']}s "
                  f"l0={ep['l0_passed']} l1={ep['l1_passed']} l2={ep['l2_passed']} "
                  f"max_lp_err={ep['verified']['max_logp_err'] if ep['verified'] else None} "
                  f"reasons={ep['reasons']}")


if __name__ == "__main__":
    main()
