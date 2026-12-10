"""Evaluate preserved checkpoints against a frozen local engine baseline."""
import argparse
from hashlib import sha256
import json
import platform
from pathlib import Path
import shutil
import time

import torch
import arena
import cards


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deck", action="append")
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.pairs < 1 or args.workers < 1 or args.seed < 0:
        parser.error("require positive pairs/workers and a nonnegative seed")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    db = cards.CardDB(args.game_root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    source_hashes = {}
    source_dir = args.out / "source"
    for name in (*arena.ENGINE_FILES, "rebaseline.py", "test_recovery.py"):
        source = (arena.SIM / name).resolve()
        relative = Path("trainer") / "sim" / name
        target = source_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        source_hashes[str(relative)] = file_hash(source)
    native = args.game_root / "Weiss Schwarz_Data/Managed/Assembly-CSharp.dll"
    manifest = {"status": "running", "scope": "offline engine versus heuristic, paired seats",
                "seed": args.seed, "pairs_per_ordered_matchup": args.pairs, "workers": args.workers,
                "python": platform.python_version(), "torch": torch.__version__,
                "game_root": str(args.game_root.resolve()), "native_assembly_sha256": file_hash(native),
                "engine_signature": arena.engine_fingerprint(), "source_sha256": source_hashes, "runs": []}

    def save():
        (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    save()
    try:
        for index, path in enumerate(args.checkpoint):
            checkpoint = arena.load_checkpoint(path)
            selectors = args.deck or checkpoint.get("deck_pool", [arena.DECK_NAME])
            decks = arena.load_decks(db, args.game_root, selectors)
            signatures = [(name, arena.deck_fingerprint(db, deck)) for name, deck in decks.items()]
            legacy = signatures[0][1] if len(signatures) == 1 else sha256(repr(signatures).encode("utf-8")).hexdigest()
            semantics = arena.effect_fingerprint(db, decks)
            model = arena.ArenaNet(checkpoint.get("card_vocab", []),
                                   action_encoding=arena.checkpoint_action_encoding(checkpoint))
            model.load_state_dict(checkpoint["model"])
            model.eval()
            entry = {"checkpoint": str(path.resolve()), "checkpoint_sha256": file_hash(path),
                     "training_games": checkpoint.get("games"), "deck_pool": list(decks),
                     "training_deck_signature": checkpoint.get("deck_signature"), "deck_signature": legacy,
                     "training_pool_matches": checkpoint.get("deck_signature") == legacy,
                     "training_engine_signature": checkpoint.get("engine_signature"),
                     "training_engine_matches": (checkpoint["engine_signature"] == manifest["engine_signature"]
                                                  if checkpoint.get("engine_signature") else None),
                     "effect_signature_version": arena.EFFECT_SIGNATURE_VERSION, "effect_signature": semantics,
                     "training_effect_matches": arena.effect_signature_matches(checkpoint, semantics),
                     "decks": {name: {"ids": deck, "sha256": sha256(json.dumps(deck).encode()).hexdigest()}
                               for name, deck in decks.items()}}
            start = time.perf_counter()
            pool = arena.RolloutPool(args.workers, db, decks) if args.workers > 1 else None
            try:
                result = arena.evaluate(db, decks, model, None, args.seed, args.pairs,
                                        parallel=pool, audit_rules=True)
            finally:
                if pool is not None:
                    pool.executor.shutdown()
            entry["seconds"] = round(time.perf_counter() - start, 3)
            entry["result"] = result
            manifest["runs"].append(entry)
            save()
            print(json.dumps({"checkpoint": path.name, "games": result["games"],
                              "wins": result["learner_wins"], "losses": result["learner_losses"],
                              "timeouts": result["timeouts"], "win_rate": result["learner_win_rate"]}), flush=True)
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
