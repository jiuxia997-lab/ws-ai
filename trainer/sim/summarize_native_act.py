"""Summarize local ACT experiment directories without exporting raw observations."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json

import torch

from native_arena import _act_settlement, _checked_projection, audit, load_policy, records


def decision_key(row):
    return row["session"], row["episode"], row["decision"]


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
        elif event == "act_execution":
            key = decision_key(row)
            if row.get("stage") == "invoking_use_act":
                invocations.add(key)
            elif "evidence" in row:
                execution[key][row["evidence"]["outcome"]] += 1
        elif event == "execution" and "act_evidence" in row:
            key = decision_key(row)
            frame = decisions.get(key)
            outcome = _act_settlement(row)
            index = row["index"]
            if (frame is None or frame["p"] != row["seat"] or type(index) is not int
                    or not 0 <= index < len(frame["actions"]) or frame["actions"][index] != row["action"]):
                outcome = None
            receipts[key, outcome] += 1
    selections = {}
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
    for (decision, outcome), count in receipts.items():
        match = (decision in selections and decision in invocations and count == 1
                 and not execution.get(decision)
                 and sum(n for (key, _), n in receipts.items() if key == decision) == 1)
        name = outcome if match and outcome else "invalid_receipt"
        outcomes[name] += count
        if decision in selections:
            by_ability[selections[decision]][name] += count

    report = audit(trace, predictions, model=model, policy_sha=policy_sha)
    manifest = json.loads((path / "summary.json").read_text(encoding="utf-8-sig"))
    withheld = fallbacks.pop("act_experiment_unverified", 0)
    return {
        "run": path.name,
        "status": manifest["status"],
        "seconds": round(manifest["seconds"], 1),
        "decisions": sum(row["event"] == "decision" for row in trace),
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
