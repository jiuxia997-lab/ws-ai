"""Summarize local ACT experiment directories without exporting raw observations."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json

import torch

import act_map
from native_arena import _act_settlement, _checked_projection, _same_wire_value, audit, load_policy, records


def decision_key(row):
    return row["session"], row["episode"], row["decision"]


def verified_recall(row):
    """Verify the explicit native RECALL fixture without admitting a policy receipt."""
    try:
        ability = row["action"]["ability"]
        block = act_map.resolve("STS/W140-001", ability, require_verified=False,
                                card_instance=row["action"]["instance"])
        if block != 2 or ability["granted"] is not True or ability["origin"]["instance"] != ability["card"]["instance"]:
            return False
        evidence = row["evidence"]
        costs = evidence["costs"]
        if evidence["schema"] != 2 or evidence["outcome"] != "settled" or len(costs) != 1 or "fault_injected" in evidence:
            return False
        expected = {"scope": "activation", "parts": ["Stock", "Send"], "stock_paid": 0,
                    "rested": 0, "sent": 1, "expected_stock": 0, "expected_rested": 0, "expected_sent": 1,
                    "moves": 1, "engine_committed": True, "verified": True}
        return (all(_same_wire_value(costs[0][key], value) for key, value in expected.items())
                and evidence["effect_completed"] is True and evidence["queue_completed"] is True
                and evidence["optional_answer"] is None
                and all(evidence["recall"][key] is True for key in (
                    "other_to_memory", "level_zero_top_to_hand", "source_stayed_on_stage"))
                and all(row[key] is True for key in (
                    "wrong_payment_rejected", "memory_cap_rejected", "same_name_rejected", "old_episode_rejected",
                    "same_turn_locked", "replacement_can_pay", "stale_after_use")))
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        return False


def revoke_evidence(trace):
    results = Counter()
    applied = {}
    blocked_turn = {}
    for row in trace:
        if row["event"] == "act_apply" and row["effect_type"] == "CannotUseOwnAct":
            key = (row["session"], row["episode"], row["seat"], row["card_instance"])
            before, after = row["before"], row["after"]
            if (before["actEffects"] and before["actEffects"] == after["actEffects"]
                    and not any(effect["type"] == "CannotUseOwnAct" for effect in before["applied"])
                    and any(effect["type"] == "CannotUseOwnAct" for effect in after["applied"])):
                applied[key] = row["frame"]
                results["native_applied"] += 1
        elif row["event"] == "act_probe":
            for card in row["cards"]:
                key = (row["session"], row["episode"], row["seat"], card["instance"])
                if key not in applied or row["frame"] <= applied[key] or card["slot"] < 0:
                    continue
                can_act = any(action["type"] == "UseAct" for action in card["actions"])
                restricted = any(effect["type"] == "CannotUseOwnAct" for effect in card["applied"])
                if restricted and not can_act and key not in blocked_turn:
                    blocked_turn[key] = row["turn"]
                    results["blocked_on_stage"] += 1
                if (key in blocked_turn and row["turn"] > blocked_turn[key] and not restricted and can_act):
                    results["restored_same_instance"] += 1
                    del applied[key]
    return dict(results)


def summarize(path, model, policy_sha):
    trace = list(records(path / "native_policy.jsonl"))
    predictions = list(records(path / "predictions.jsonl"))
    native = Counter()
    wire = Counter()
    projectable = Counter()
    by_ability = defaultdict(Counter)
    decisions = {}
    fallbacks = Counter()
    execution = defaultdict(Counter)
    receipts = Counter()
    receipt_totals = Counter()
    fallback_rows = []
    rejected = {}
    recall = Counter()
    invocations = set()
    invalid_projections = Counter()
    for row in trace:
        event = row["event"]
        if event == "act_probe":
            for card in row["cards"]:
                for action in card["actions"]:
                    if action["type"] == "UseAct":
                        key = (card["id"], action["linesHash"])
                        native[key] += 1
        elif event == "decision":
            if row["t"] != "main_action":
                continue
            decisions[decision_key(row)] = row
            actions = [action["ability"] for action in row["actions"] if action["kind"] == "use_act"]
            raw = Counter((item["card"]["template"], item["semantic"]["lines_sha256"]) for item in actions)
            wire.update(raw)
            if not raw:
                continue
            try:
                _checked_projection(row)
            except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                invalid_projections[str(exc)] += 1
            else:
                projectable.update(raw)
        elif event == "fallback":
            fallbacks[row["reason"]] += 1
            fallback_rows.append(row)
        elif event == "act_execution":
            key = decision_key(row)
            if row.get("stage") == "invoking_use_act":
                invocations.add(key)
            elif "evidence" in row:
                execution[key][row["evidence"]["outcome"]] += 1
            else:
                rejected[key] = row.get("stage")
        elif event == "act_recall_fixture":
            recall["fixtures"] += 1
            recall["verified"] += verified_recall(row)
        elif event == "execution" and "act_evidence" in row:
            key = decision_key(row)
            frame = decisions.get(key)
            outcome = _act_settlement(row)
            index = row["index"]
            if (frame is None or frame["p"] != row["seat"] or type(index) is not int
                    or not 0 <= index < len(frame["actions"]) or frame["actions"][index] != row["action"]):
                outcome = None
            receipts[key, index, outcome] += 1
            receipt_totals[key] += 1
    selections = {}
    requested_indices = {}
    for row in predictions:
        key = tuple(row.get("identity") or [])
        frame = decisions.get(key)
        if frame is None:
            continue
        index = row.get("fixture_index", row.get("index"))
        if type(index) is int and 0 <= index < len(frame["actions"]):
            action = frame["actions"][index]
            if action["kind"] == "use_act":
                ability = action["ability"]
                selections[key] = (ability["card"]["template"], ability["semantic"]["lines_sha256"])
                requested_indices[key] = index
    for key, count in native.items():
        by_ability[key]["native_candidates"] = count
    for key, count in wire.items():
        by_ability[key]["wire_candidates"] = count
    for key, count in projectable.items():
        by_ability[key]["projectable_candidates"] = count
    for decision, ability in selections.items():
        by_ability[ability]["selected"] += 1
        by_ability[ability]["invoked"] += decision in invocations
        by_ability[ability].update(execution.get(decision, {}))
    outcomes = Counter()
    for (decision, index, outcome), count in receipts.items():
        match = (decision in selections and decision in invocations and receipt_totals[decision] == 1
                 and not execution.get(decision) and index == requested_indices[decision])
        name = outcome if match and outcome else "invalid_receipt"
        outcomes[name] += count
        if decision in selections:
            by_ability[selections[decision]][name] += count

    report = audit(trace, predictions, model=model, policy_sha=policy_sha)
    manifest = json.loads((path / "summary.json").read_text(encoding="utf-8-sig"))
    withheld = fallbacks.pop("act_experiment_unverified", 0)
    teacher = [row for row in fallback_rows
               if row["reason"].startswith("teacher_") or row["reason"] == "bridge_or_reply"
               or row["reason"] == "act_experiment_rejected" and rejected.get(decision_key(row)) not in (
                   None, "active_execution", "stale_turn_or_phase")]
    decisions_count = sum(row["event"] == "decision" for row in trace)
    return {
        "run": path.name,
        "status": manifest["status"],
        "seconds": round(manifest["seconds"], 1),
        "decisions": decisions_count,
        "teacher_fallbacks": len(teacher),
        "teacher_opportunities": decisions_count + sum(row["decision"] == 0 for row in teacher),
        "native_candidates": sum(native.values()),
        "wire_candidates": sum(wire.values()),
        "projectable_candidates": sum(projectable.values()),
        "act_selections": len(selections),
        "act_invocation_requests": len(invocations),
        "candidate_projection_failures": dict(invalid_projections),
        "fallback_events": sum(fallbacks.values()),
        "fallback_reasons": dict(fallbacks),
        "post_start_isolations": withheld,
        "receipts": dict(outcomes),
        "recall": dict(recall),
        "revoke": revoke_evidence(trace),
        "training_eligible_transitions": sum(len(item["transitions"]) for item in report["episodes"]),
        "abilities": [{"card": card, "lines_sha256": sha, **counts}
                      for (card, sha), counts in sorted(by_ability.items())],
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load_policy(args.checkpoint)
    policy_sha = sha256(args.checkpoint.read_bytes()).hexdigest()
    for run in args.runs:
        print(json.dumps(summarize(run, model, policy_sha), ensure_ascii=False))


if __name__ == "__main__":
    main()
