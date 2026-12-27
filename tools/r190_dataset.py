"""C2 streaming adapter. Only certified x reaches the model or semantic module."""
import hashlib
import importlib
import json
from pathlib import Path
import random

import torch
from torch.nn.utils.rnn import pad_sequence

import arena
import training_cert as cert
from r190_model import SCHEMA

PARENT = "c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86"
SPLITS = ("train", "dev", "diagnostic")


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def semantic_api():
    try:
        return importlib.import_module("r190_semantics")
    except ModuleNotFoundError as e:
        raise RuntimeError("B/C require R190-A trainer/sim/r190_semantics.py; no mock fallback") from e


def validate_meta(meta):
    expected = dict(schema=SCHEMA, dense_dim=48, max_tokens=96, output_dim=64)
    if (any(meta.get(k) != v for k, v in expected.items()) or meta["vocab_size"] < 2
            or not meta["parser_version"]):
        raise ValueError("semantic architecture")
    for key in ("feature_sha256", "vocab_sha256"):
        if len(meta[key]) != 64 or len(bytes.fromhex(meta[key])) != 32:
            raise ValueError(key)


class Certified:
    def __init__(self, root, sha, lookup):
        self.root, self.sha = Path(root), sha
        path = self.root / "manifest.json"
        if cert.digest(path) != sha:
            raise ValueError("manifest pin")
        manifest = json.loads(path.read_text("utf8"))
        if manifest.get("quarantine") or "no R190 clearance" in manifest.get("scope", ""):
            raise ValueError("partial production is not cleared")
        plan = manifest["plan"]
        if (plan.get("dataset") != "R189-C2-v1" or plan["schema"] != 2 or plan["parent"] != PARENT
                or plan["rules"] != cert.RULES or plan["version"] != cert.VERSION):
            raise ValueError("C2 provenance")
        dictionary = self.root / "frozen/dictionary.json"
        if cert.digest(dictionary) != plan["dictionary"]:
            raise ValueError("dictionary")
        self.cards = {}
        for deck in json.loads(dictionary.read_text("utf8")).values():
            for cid, card in deck["cards"].items():
                if card["model_id"] != lookup.get(cid, 0):
                    raise ValueError("card vocabulary")
                self.cards[cid] = card
        self.decks = {}
        self.pool = plan["eligible"]
        if len(set(self.pool)) != 10:
            raise ValueError("C2 pool")
        shards = manifest["shards"]
        for item in shards:
            seed, a, b = item["spec"][:3]
            if item["split"] != plan["splits"][seed - cert.FIRST_SEED]:
                raise ValueError("split mismatch")
            self.decks[item["id"]] = (a, b)
        self.pins = dict(manifest=sha, dictionary=plan["dictionary"], version=cert.VERSION,
                         splits={s: fingerprint([i for i in shards if i["split"] == s]) for s in SPLITS})

    def stream(self, split, seed):
        if split not in SPLITS:
            raise ValueError("invalid split")
        rng = random.Random(seed)
        buf = []
        for x, y in cert.load(self.root, self.sha, split=split, filename="manifest.json"):
            item = (x, y, self.decks[y["game"]][y["seat"]-1])
            if split != "train":
                yield item
                continue
            buf.append(item)
            if len(buf) == 512:
                rng.shuffle(buf)
                yield from buf
                buf.clear()
        rng.shuffle(buf)
        yield from buf


def collate(rows, lookup, targets, semantic=None):
    xs, ys, decks = zip(*rows)
    ids, groups, worlds, coverage = [], [], [], []
    for x, y in zip(xs, ys):
        n = len(x["mask"])
        if (not any(x["mask"]) or len(x["state"]) != 128 or len(x["candidates"]) != n
                or any(len(v) != 120 for v in x["candidates"])
                or any(len(x[k]) != n for k in ("actions", "categories", "card_ids"))
                or any(not 0 <= k < arena.NUM_ACTION_CATEGORIES for k in x["categories"])):
            raise ValueError("input schema")
        numbers = [lookup.get(v, 0) if isinstance(v, str) else v for v in x["card_ids"]]
        if any(type(i) is not int or not 0 <= i <= len(lookup) for i in numbers):
            raise ValueError("card index")
        ids.append(numbers)
        group = {arena.DECISION_GROUP_FOR_CATEGORY[k] for k, valid in zip(x["categories"], x["mask"]) if valid}
        if len(group) != 1:
            raise ValueError("mixed decision groups")
        groups.append(arena.DECISION_GROUP_NAMES[group.pop()])
        evaluated = [v is not None for v in y["worlds"]]
        if (len(evaluated) != n or evaluated != y["evaluated"] or
                any(e and not m for e, m in zip(evaluated, x["mask"])) or
                any(v is not None and len(v) != 6 for v in y["worlds"])):
            raise ValueError("search coverage")
        coverage.append(evaluated)
        worlds.append([v if v is not None else [0.] * 6 for v in y["worlds"]])

    def pad(seq, dtype):
        return pad_sequence([torch.tensor(v, dtype=dtype) for v in seq], batch_first=True)

    inputs = dict(states=torch.tensor([x["state"] for x in xs], dtype=torch.float32),
                  candidates=pad([x["candidates"] for x in xs], torch.float32),
                  card_ids=pad(ids, torch.long), categories=pad([x["categories"] for x in xs], torch.long),
                  mask=pad([x["mask"] for x in xs], torch.bool))
    labels = dict(worlds=pad(worlds, torch.float32), searched=pad(coverage, torch.bool),
                  reliable=torch.tensor([y["tier"] == "reliable" for y in ys]),
                  target=torch.tensor([g in targets for g in groups]),
                  pick=torch.tensor([y["pick"] for y in ys]))
    if not all(torch.isfinite(t).all() for t in (inputs["states"], inputs["candidates"], labels["worlds"])):
        raise ValueError("nonfinite batch")
    sem = None
    if semantic is not None:
        api, index = semantic
        shape = inputs["mask"].shape
        sem = api.collate_semantics([api.encode_menu(x, index) for x in xs], max_candidates=shape[1])
        specs = dict(tokens=(torch.long, 96), token_mask=(torch.bool, 96),
                     dense=(torch.float32, 48), present=(torch.bool, None))
        if set(sem) != set(specs):
            raise ValueError("semantic keys")
        for k, (dtype, width) in specs.items():
            if sem[k].dtype != dtype or sem[k].shape != (shape if width is None else (*shape, width)):
                raise ValueError(k)
    return inputs, sem, labels, list(zip(groups, decks, ys))
