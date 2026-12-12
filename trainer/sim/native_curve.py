"""Record one checkpoint's two screening results without mixing their denominators."""

from argparse import ArgumentParser
from pathlib import Path
import json

from native_arena import audit, records


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rate(wins, games):
    return wins / games if games else None


def native_result(path, checkpoint):
    summary = load(path / "summary.json")
    fingerprints = load(path / "fingerprints.json")
    seat = summary["seat"]
    if fingerprints["weights"].lower() != checkpoint or seat not in (1, 2):
        raise ValueError("screening requires the same weights and a single model seat")
    frames = records(path / "native_policy.jsonl")
    predictions = records(path / "predictions.jsonl")
    if any(row["policy_sha256"] != checkpoint for row in predictions if "error" not in row):
        raise ValueError("native predictions mix checkpoints")
    terminal = [row for row in frames if row["event"] == "terminal"]
    stats = audit(frames, predictions)
    # This is a screening denominator, based on structure and receipts alone.
    accepted = [row for row in stats["episodes"] if row["structural_model_actions"]]
    wins = sum(row["winner"] == f"p{seat}" for row in terminal)
    audited_wins = sum(row["winner"] == f"p{seat}" for row in accepted)
    return {"run": str(path), "model_seat": seat, "model_deck": summary[f"p{seat}_deck"],
            "opponent_deck": summary[f"p{3-seat}_deck"], "opponent_kind": "native_v6",
            "requested": summary["games_requested"], "terminal": len(terminal),
            "wins": wins, "win_rate_over_terminal": rate(wins, len(terminal)), "audited": len(accepted),
            "audit_scope": "structure_only",
            "audited_wins": audited_wins, "win_rate_over_audited": rate(audited_wins, len(accepted)),
            "quarantined": sum(row["status"] == "quarantined" for row in stats["episodes"]),
            "assembly": fingerprints["assembly"], "plugin": fingerprints["plugin"]}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--python-eval", type=Path, required=True)
    p.add_argument("--native-run", type=Path, action="append", required=True)
    p.add_argument("--screening-id", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    sim = load(args.python_eval)
    if len({path.resolve() for path in args.native_run}) != len(args.native_run):
        p.error("duplicate native input run")
    native = [native_result(path, sim["checkpoint_sha256"]) for path in args.native_run]
    for row in native:
        matchup = next((m for m in sim.get("matchups", [])
                        if m["learner_deck"] == row["model_deck"]
                        and m["opponent_deck"] == row["opponent_deck"]), None)
        if matchup is None:
            p.error("native deck matchup missing from Python evaluation")
        row["python_matchup"] = matchup
    result = {"split": "screening", "screening_id": args.screening_id,
              "checkpoint_sha256": sim["checkpoint_sha256"], "python": sim, "native_runs": native,
              "protocol": "same weights and matchup, different opponents and random streams"}
    with args.output.open("x", encoding="utf8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
