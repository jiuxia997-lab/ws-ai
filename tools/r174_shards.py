"""R171 observer v3. Bind resume records to local generation, code and bytes."""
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


def inputs(model_path):
    import os
    import arena
    import cards
    from r174_protocol import DECKS
    root = Path(os.environ["WS_GAME_ROOT"])
    db = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    decks = arena.load_decks(db, root, DECKS)
    return dict(model=str(model_path.resolve()), model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                deck_cards_sha256=arena.effect_fingerprint(db, decks), engine=arena.engine_fingerprint())


def archive_uncommitted(path, directory):
    """Keep orphaned bytes for audit. Only the next unpublished generation is eligible."""
    from uuid import uuid4
    if path.parent != directory or path.resolve() != path.absolute() or path.is_symlink():
        raise ValueError("unexpected pending shard path")
    if path.exists():
        if not path.is_file():
            raise ValueError("invalid shard")
        path.rename(path.with_suffix(".orphan-" + uuid4().hex))


def search_config(k_det, games, gate_games, smoke):
    # Only wall-clock budget and generation limit may vary on resume.
    if (any(type(n) is not int or n < 1 for n in (k_det, games, gate_games))
            or type(smoke) is not bool):
        raise ValueError("invalid search configuration")
    config = dict(k_det=k_det, games=games, gate_games=gate_games, smoke=smoke, both_seats=True)
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(config=config, sha256=digest)


def verify_config(value, smoke=False):
    if not isinstance(value, dict) or not isinstance(value.get("config"), dict):
        raise ValueError("missing search configuration")
    c = value["config"]
    if value != search_config(c.get("k_det"), c.get("games"), c.get("gate_games"), smoke):
        raise ValueError("search configuration mismatch")
    return c


def validate_label(row, lookup):
    import arena
    import numpy as np
    required = {"observer_protocol", "game_id", "seat", "t", "state", "candidates", "categories",
                "card_ids", "yn_feat", "p_search", "p_ref", "v_root", "q_gap", "actions", "q_values", "z_term"}
    if (not isinstance(row, dict) or set(row) != required or row["observer_protocol"] != 3
            or type(row["z_term"]) is not float or row["z_term"] not in (-1.,1.)
            or type(row["game_id"]) is not int or type(row["seat"]) is not int or row["seat"] not in (1,2)
            or row["t"] not in {"main_action","clock","level","climax_play","attack_choice","choose","yesno"}
            or not isinstance(row["actions"], list) or len(row["actions"]) < 2):
        raise ValueError("invalid label schema")
    n = len(row["actions"])
    for key, shape, dtype in (("state", (arena.STATE_DIM_V3,), np.float16),
                              ("candidates", (n, arena.ACTION_DIM_V3), np.float16),
                              ("categories", (n,), np.int16), ("card_ids", (n,), np.int32),
                              ("p_search", (n,), np.float32), ("p_ref", (n,), np.float32)):
        arr = row[key]
        if (not isinstance(arr, np.ndarray) or arr.shape != shape or arr.dtype != dtype
                or not np.isfinite(arr).all()):
            raise ValueError("invalid label array " + key)
        if key.startswith("p_") and (arr.min() < 0 or arr.max() > 1 or abs(float(arr.sum())-1) > 1e-5):
            raise ValueError("invalid probability")
    for i, item in enumerate(row["actions"]):
        if not isinstance(item, tuple) or len(item) != 4:
            raise ValueError("invalid action descriptor")
        kind, skip, cid, digest = item
        if (type(skip) is not bool or not isinstance(cid, str) or (cid and cid not in lookup)
                or lookup.get(cid, 0) != row["card_ids"][i]
                or arena.action_category(row["t"], arena.Action(i, kind=kind, skip=skip)) != row["categories"][i]
                or hashlib.sha256(row["candidates"][i].tobytes()).hexdigest() != digest):
            raise ValueError("candidate identity mismatch")
    if row["t"] == "yesno":
        if ([(x[0], x[1], x[2]) for x in row["actions"]] != [("decline", True, ""), ("accept", False, "")]
                or row["categories"].tolist() != [arena.CATEGORY_INDEX["yesno_decline"],
                                                  arena.CATEGORY_INDEX["yesno_accept"]]):
            raise ValueError("noncanonical binary action order")
        arena.yn.validate(row["yn_feat"])
    elif row["yn_feat"] is not None:
        raise ValueError("unexpected binary features")
    q = row["q_values"]
    if (not isinstance(q, dict) or len(q) < 2
            or any(type(i) is not int or not 0 <= i < n or type(v) is not float
                   or not np.isfinite(v) for i,v in q.items())
            or row["v_root"] != max(q.values()) or row["q_gap"] != max(q.values()) - min(q.values())):
        raise ValueError("invalid search values")
    ref = row["p_ref"]
    idx = list(q)
    weights = np.exp([(q[i]-row["v_root"])/0.08 + 1e-3*float(ref[i]) for i in idx])
    target = np.zeros(n)
    target[idx] = weights / weights.sum()
    if row["q_gap"] < .015:
        target[idx] = .70*target[idx] + .30*ref[idx]/max(1e-6, float(ref[idx].sum()))
    if not np.allclose(row["p_search"], target, atol=1e-6, rtol=1e-5):
        raise ValueError("target disagrees with search values")


def load(path, directory, generation, record, *, smoke=False):
    import torch
    tag = "SMOKE1" if smoke else f"AZS{generation}"
    expected = directory / f"{tag}_search_shard.pt"
    if (path != expected or path.resolve() != expected.absolute() or path.is_symlink()
            or record.get("gen") != generation or record.get("tag") != tag
            or record.get("producer") != producer() or record.get("observer_protocol") != 3):
        raise ValueError("invalid shard provenance")
    import arena
    config = verify_config(record.get("search_config"), smoke)
    if config["games"] != record["search_games"]:
        raise ValueError("inconsistent generation size")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record.get("shard_sha256"):
        raise ValueError("shard digest mismatch")
    model = Path(record.get("inputs", {}).get("model", ""))
    if not model.is_file() or record["inputs"] != inputs(model):
        raise ValueError("invalid shard inputs")
    rows = torch.load(io.BytesIO(data), weights_only=False)
    start = 197100000 + generation * 10000 + 1
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty shard")
    lookup = arena.build_model_from_checkpoint(arena.load_checkpoint(model)).card_lookup
    winners = {}
    for row in rows:
        validate_label(row, lookup)
        winner = row["seat"] if row["z_term"] == 1 else 3 - row["seat"]
        if winners.setdefault(row["game_id"], winner) != winner:
            raise ValueError("inconsistent terminal label")
    if (len(rows) != record["search_decisions"]
            or {row["game_id"] for row in rows} != set(range(start, start + record["search_games"]))):
        raise ValueError("invalid shard labels or game seeds")
    return rows


def verified(state, directory, *, latest=False, expected=None):
    config = state.get("search_config")
    verify_config(config)
    if expected is not None and expected != config:
        raise ValueError("incompatible resume configuration")
    paths = state["shard_paths"]
    logs = state["gen_logs"]
    if not paths or len(paths) != len(logs):
        raise ValueError("incomplete shard provenance")
    for gen, (path, record) in enumerate(zip(paths, logs, strict=True), 1):
        if record.get("search_config") != config:
            raise ValueError("incompatible shard configuration")
        rows = load(Path(path), directory, gen, record)
        if not latest or gen > len(paths)-2:
            yield from rows


def distillation_rows(directory):
    state = json.loads((directory.parent / "r171_overnight_state.json").read_text("utf8"))
    return list(verified(state, directory))
