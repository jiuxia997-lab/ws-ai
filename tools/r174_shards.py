"""R171 observer v2. Bind resume records to local generation, code and bytes."""
from pathlib import Path
import hashlib
import io
import json


def producer():
    tools = Path(__file__).parent
    sim = tools.parent / "trainer/sim"
    files = [tools / "r171_overnight_alphazero.py", Path(__file__), sim / "live_search.py",
             sim / "effects.py", sim / "rules.py", sim / "state.py", sim / "quest_features.py",
             sim / "arena.py", sim / "training_gate.py", sim / "native_sync.py"]
    return hashlib.sha256(b"".join(hashlib.sha256(f.read_bytes()).digest() for f in files)).hexdigest()


def load(path, directory, generation, record, *, smoke=False):
    import torch
    tag = "SMOKE1" if smoke else f"AZS{generation}"
    expected = directory / f"{tag}_search_shard.pt"
    if (path != expected or path.resolve() != expected.absolute() or path.is_symlink()
            or record.get("gen") != generation or record.get("tag") != tag
            or record.get("producer") != producer() or record.get("observer_protocol") != 2):
        raise ValueError("invalid shard provenance")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record.get("shard_sha256"):
        raise ValueError("shard digest mismatch")
    rows = torch.load(io.BytesIO(data), weights_only=False)
    start = 197100000 + generation * 10000 + 1
    if (not rows or len(rows) != record["search_decisions"]
            or any(row.get("observer_protocol") != 2 for row in rows)
            or {row["game_id"] for row in rows} != set(range(start, start + record["search_games"]))):
        raise ValueError("invalid shard labels or game seeds")
    return rows


def verified(state, directory, *, latest=False):
    paths = state["shard_paths"]
    logs = state["gen_logs"]
    if not paths or len(paths) != len(logs):
        raise ValueError("incomplete shard provenance")
    for gen, (path, record) in enumerate(zip(paths, logs, strict=True), 1):
        rows = load(Path(path), directory, gen, record)
        if not latest or gen > len(paths)-2:
            yield from rows


def distillation_rows(directory):
    state = json.loads((directory.parent / "r171_overnight_state.json").read_text("utf8"))
    return list(verified(state, directory))
