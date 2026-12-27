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
MANIFEST = "cf092a25c2f2cde38b61cfd007f178befd2dc3cab0e7a926c27bcff9de6f436f"
VERIFY = "9065964e1cd0839793e40a099027e80f35e7488da7c71c867a46882494697a1a"
COUNTS = dict(train=35110, dev=4096, diagnostic=4254)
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
        if sha != MANIFEST or cert.digest(path) != sha:
            raise ValueError("manifest pin")
        manifest = json.loads(path.read_text("utf8"))
        if manifest.get("scope") != "C2 complete pairs only, subject to independent verification":
            raise ValueError("partial production is not cleared")
        plan = manifest["plan"]
        if (plan.get("dataset") != "R189-C2-v1" or plan["schema"] != 2 or plan["parent"] != PARENT
                or plan["rules"] != cert.RULES or plan["version"] != cert.VERSION):
            raise ValueError("C2 provenance")
        validate_pairs(manifest)
        verify = self.root/"verification.json"
        if (cert.digest(verify) != VERIFY or cert.digest(self.root/"C-plan.json") != plan["original_plan"]
                or cert.digest(self.root/"frozen/controls.json") != plan["controls"]):
            raise ValueError("release provenance")
        self.verification = json.loads(verify.read_text("utf8"))
        expected = dict(sha=sha,planned=384,started=384,terminal=384,valid=372,pairs=186,
                        samples=sum(COUNTS.values()),split=COUNTS,cards=194,unknown=55,post_terminal_prohibited=0)
        if any(self.verification[k] != v for k,v in expected.items()):
            raise ValueError("verification mismatch")
        dictionary = self.root / "frozen/dictionary.json"
        if cert.digest(dictionary) != plan["dictionary"]:
            raise ValueError("dictionary")
        self.cards = {}
        for deck in json.loads(dictionary.read_text("utf8")).values():
            for cid, card in deck["cards"].items():
                if card["model_id"] != lookup.get(cid, 0):
                    raise ValueError("card vocabulary")
                self.cards[cid] = card
        if len(self.cards) != 194 or len(set(self.cards)-set(lookup)) != 55:
            raise ValueError("static dictionary coverage")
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
        rows = ((x,y,self.decks[y["game"]][y["seat"]-1])
                for x,y in cert.load(self.root, self.sha, split=split, filename="manifest.json"))
        yield from shuffled(rows,seed) if split == "train" else rows


def collate(rows, lookup, targets, semantic=None, windows=None, observe=None):
    xs, ys, decks = zip(*rows)
    ys = [dict(y, mechanisms=sorted({a["kind"] for a in x["actions"]}))
          for x,y in zip(xs,ys)]
    ids, groups, worlds, searched = [], [], [], []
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
        searched.append(evaluated)
        worlds.append([v if v is not None else [0.] * 6 for v in y["worlds"]])

    def pad(seq, dtype):
        return pad_sequence([torch.tensor(v, dtype=dtype) for v in seq], batch_first=True)

    inputs = dict(states=torch.tensor([x["state"] for x in xs], dtype=torch.float32),
                  candidates=pad([x["candidates"] for x in xs], torch.float32),
                  card_ids=pad(ids, torch.long), categories=pad([x["categories"] for x in xs], torch.long),
                  mask=pad([x["mask"] for x in xs], torch.bool))
    labels = dict(worlds=pad(worlds, torch.float32), searched=pad(searched, torch.bool),
                  reliable=torch.tensor([y["tier"] == "reliable" for y in ys]),
                  target=torch.tensor([g in targets and (windows is None or y["window"] in windows)
                                       for g,y in zip(groups,ys)]),
                  pick=torch.tensor([y["pick"] for y in ys]))
    if not all(torch.isfinite(t).all() for t in (inputs["states"], inputs["candidates"], labels["worlds"])):
        raise ValueError("nonfinite batch")
    sem = None
    if semantic is not None or observe is not None:
        api, index = semantic or observe
        shape = inputs["mask"].shape
        features = [api.encode_menu(x,index) for x in xs]
        if observe is not None:
            for x,item,y in zip(xs,features,ys):
                y["coverage"] = coverage(x,item,lookup,index["vocab"])
        if semantic is None:
            return inputs, None, labels, list(zip(groups, decks, ys))
        sem = api.collate_semantics(features, max_candidates=shape[1])
        specs = dict(tokens=(torch.long, 96), token_mask=(torch.bool, 96),
                     dense=(torch.float32, 48), present=(torch.bool, None))
        if set(sem) != set(specs):
            raise ValueError("semantic keys")
        for k, (dtype, width) in specs.items():
            if sem[k].dtype != dtype or sem[k].shape != (shape if width is None else (*shape, width)):
                raise ValueError(k)
    return inputs, sem, labels, list(zip(groups, decks, ys))

WINDOWS = dict(main_action="main_action", clock="clock", climax_play="climax",
               attack_choice="attack", attack_mode="attack")
DEVELOPMENT = "tuizi xingta airen_v2 hyj mxd 8ytjll gay jukufll tdc dct".split()


def validate_pairs(manifest):
    plan, items = manifest["plan"], manifest["shards"]
    if (plan.get("stage") != "C" or not plan.get("freeze") or plan.get("engineering_only")
            or manifest.get("engineering_only") or set(plan["eligible"]) != set(DEVELOPMENT)
            or len(plan["eligible"]) != 10 or len(plan["games"]) != 384
            or len(plan["splits"]) != 192 or set(plan["splits"]) != set(SPLITS)
            or len(items) != 372):
        raise ValueError("complete C2 production required")
    by_id = {item["id"]:item for item in items}
    isolated = manifest.get("quarantine", {})
    if (not isinstance(isolated,dict) or len(isolated) != 12 or not all(isolated.values())
            or len(by_id) != 372 or set(by_id) & set(isolated)
            or set(by_id) | set(isolated) != {f"C{i:04d}" for i in range(384)}):
        raise ValueError("partition mismatch")
    for i, split in enumerate(plan["splits"]):
        if (f"C{2*i:04d}" in isolated) != (f"C{2*i+1:04d}" in isolated):
            raise ValueError("unpaired isolation")
        seed = cert.FIRST_SEED+i
        a,b = plan["games"][2*i][1:3]
        if a == b or not {a,b} <= set(DEVELOPMENT):
            raise ValueError("out of pool")
        for j, left, right in ((2*i,a,b),(2*i+1,b,a)):
            item = by_id.get(f"C{j:04d}")
            expected = [seed,left,right,1,0,"v4"]
            if plan["games"][j] != expected or (item and (item["split"] != split or item["spec"] != expected)):
                raise ValueError("pair or seed split")


def load_index(path, cfg):
    api = semantic_api()
    if not path or cert.digest(path) != cfg["index_sha256"]:
        raise ValueError("frozen R190-A index required")
    index = api.load_semantic_index(path)
    meta = api.get_semantic_metadata(index)
    validate_meta(meta)
    if (meta != cfg["semantic"] or index["vocab"] != api.dsl.VOCAB
            or meta["vocab_size"] != 433 or not index["rows"]):
        raise ValueError("semantic pins")
    return api, index


def coverage(x, feature, lookup, vocab):
    """Overlapping action-level flags. No labels or identity keys returned."""
    flags = []
    for j, act in enumerate(x["actions"]):
        tags = []
        if not feature["present"][j]:
            tags.append("absent")
        else:
            unknown, long = feature["dense"][j,-2:].tolist()
            if unknown:
                tags.append("unknown")
            if long:
                tags.append("compressed")
            if not unknown and not long:
                tags.append("complete")
            if act.get("card") not in lookup:
                tags.append("unseen_id")
            for key in ("UNRESOLVED","MISSING"):
                if vocab[key] in feature["tokens"][j]:
                    tags.append(key.lower())
        flags.append(tags)
    return flags


def shuffled(rows, seed, size=512):
    rng = random.Random(seed)
    buf = []
    for item in rows:
        buf.append(item)
        if len(buf) == size:
            rng.shuffle(buf)
            yield from buf
            buf.clear()
    rng.shuffle(buf)
    yield from buf
