"""Frozen simulation protocol. This module never starts a game or loads a pickle."""
from collections import Counter
from itertools import product
from pathlib import Path
import hashlib
import pickletools
import zipfile

DECKS = tuple("tuizi xingta airen_v2 hyj mxd 8yfc 8ytjll gay".split())
BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
OUT = BASE / "r174/p0_protocol_v1"
SEEDS = {"raw": 1741000000, "v3": 1742000000}
SHARDS = BASE / "r171/overnight_alphazero/shards"


def game_ids(path):
    """Read the game_id scalar following its literal or memo reference (torch protocol 2)."""
    with zipfile.ZipFile(path) as archive:
        member, = [n for n in archive.namelist() if n.endswith("/data.pkl")]
        with archive.open(member) as data:
            ops = pickletools.genops(data)
            refs = set()
            counts = Counter()
            for op, arg, _ in ops:
                if op.name in ("BINUNICODE", "SHORT_BINUNICODE") and arg == "game_id":
                    memo, key, _ = next(ops)
                    if memo.name not in ("BINPUT", "LONG_BINPUT"):
                        raise ValueError("unrecognized game_id memo")
                    refs.add(key)
                elif op.name not in ("BINGET", "LONG_BINGET") or arg not in refs:
                    continue
                value, seed, _ = next(ops)
                if value.name != "BININT":
                    raise ValueError("unrecognized game_id scalar")
                counts[seed] += 1
    if not counts:
        raise ValueError(f"no training seeds in {path}")
    return counts


def schedule(opp):
    # A pair has identical physical decks, seed and first seat, swapping policies only.
    return [(SEEDS[opp] + i, a, b, first, seat, opp)
            for i, (a, b, first) in enumerate(product(DECKS, DECKS, (1, 2)))
            for seat in (1, 2)]


def validate(suites, training):
    used = set(training)
    for opp in SEEDS:
        rows = suites[opp]
        cells = Counter((a if seat == 1 else b, b if seat == 1 else a, seat, first == seat)
                        for _, a, b, first, seat, _ in rows)
        if cells != Counter(product(DECKS, DECKS, (1, 2), (False, True))):
            raise ValueError("unbalanced ordered decks, seats or initiative")
        seeds = Counter(row[0] for row in rows)
        if used.intersection(seeds):
            raise ValueError("seed overlap")
        if list(map(tuple, rows)) != schedule(opp) or set(seeds.values()) != {2}:
            raise ValueError("protocol drift")
        used.update(seeds)


def preflight():
    training = set()
    shards = {}
    required = {f"AZS{i}_search_shard.pt" for i in range(1, 11)}
    for path in sorted(SHARDS.glob("*_search_shard.pt")):
        counts = game_ids(path)
        if path.name in required:
            generation = int(path.name[3:].split("_")[0])
            start = 197100000 + generation * 10000 + 1
            if set(counts) != set(range(start, start + 128)):
                raise ValueError(f"unexpected R171 seed coverage: {path.name}")
        training.update(counts)
        shards[path.name] = dict(records=sum(counts.values()), seeds=sorted(counts),
                                 sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if not required.issubset(shards):
        raise ValueError("missing R171 shard")
    for path in sorted((BASE / "r174").glob("observer_sampling_v*/shards/*_search_shard.pt")):
        counts = game_ids(path)
        training.update(counts)
        shards[path.parent.parent.name + "/" + path.name] = dict(records=sum(counts.values()), seeds=sorted(counts),
                                                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    suites = {name: schedule(name) for name in SEEDS}
    validate(suites, training)
    return dict(protocol=1, suites=suites, training=shards, overlap=0,
                historical_overlap=len(training.intersection(range(197200001, 197200129))))


if __name__ == "__main__":
    import json
    data = preflight()
    print(json.dumps({k: (v["records"], len(v["seeds"])) for k,v in data["training"].items()}))
    print("R172 overlap", data["historical_overlap"], "new overlap", data["overlap"])
