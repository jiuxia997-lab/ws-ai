"""Check frozen Arena weights against the independently supported action pairs."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch

from arena import LIVE_DECISIONS
from eval_expert import load_policy


def audit(examples, checkpoint):
    model = load_policy(checkpoint)
    counts = Counter()
    decisions = []
    with torch.inference_mode():
        for example in examples:
            observation = example["observation"]
            preferred = example["preferred_index"]
            if preferred is None:
                counts["without_preference"] += 1
                continue
            if not observation["arena_encoded"]:
                counts["unsupported_by_arena"] += 1
                continue
            counts["compared"] += 1
            live = observation["decision"] in LIVE_DECISIONS
            counts["live_compared"] += live
            state = torch.tensor([observation["state_vector"]], dtype=torch.float32)
            candidates = torch.tensor([observation["action_vectors"]], dtype=torch.float32)
            ids = None
            if model.card_lookup:
                ids = torch.tensor([[model.card_lookup.get((option["card"] or {}).get("id"), 0)
                                     for option in observation["legal_actions"]]], dtype=torch.long)
            logits, _ = model(state, candidates, ids)
            indices = example["candidate_indices"]
            scores = [float(logits[0, index]) for index in indices]
            choice = max(range(len(indices)), key=scores.__getitem__)
            agreed = choice == preferred
            counts["pair_agreement"] += agreed
            counts["live_pair_agreement"] += live and agreed
            overall = int(logits[0].argmax())
            counts["overall_outside_pair"] += overall not in indices
            decisions.append({"position": example["position"], "deck": example["deck"],
                              "decision": observation["decision"], "current_bridge_support": live,
                              "compared_options": example["candidate_names"], "logits": scores,
                              "pair_choice": example["candidate_names"][choice],
                              "preferred": example["candidate_names"][preferred],
                              "overall_index": overall, "overall_is_compared": overall in indices})
    return {"path": str(checkpoint), "sha256": sha256(checkpoint.read_bytes()).hexdigest(),
            "counts": dict(counts), "decisions": decisions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    examples = [json.loads(line) for line in args.examples.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not examples:
        parser.error("no examples to audit")
    reports = [audit(examples, path) for path in args.checkpoint]
    result = {"scope": "frozen model ranking within each tested pair, on supported decisions with a reference",
              "examples": str(args.examples), "checkpoints": reports}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for report in reports:
        print(f"{report['path']}: {report['counts']}")


if __name__ == "__main__":
    main()
