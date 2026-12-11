"""Evidence-backed native ACT identity map for Issue #29 phase 2.

Entries are keyed by the full semantic fingerprint captured from real CH-0.7
probes and separately pinned Python block fingerprints. The registered
block_index is the stable encoding identity consumed by arena.Action.
"""

from functools import lru_cache
from hashlib import sha256
import json

from python_acts import FINGERPRINTS


ACT_MAP_VERSION = "act_map_v1"
ENTRY_SCHEMA = 1


class MappingError(ValueError):
    """A native ACT candidate cannot be mapped without guessing."""


def _norm(value):
    return " ".join((value or "").split())


def semantic_key(ability):
    semantic = ability.get("semantic") or {}
    origin = ability.get("origin") or {}
    return (
        ability.get("category"),
        _norm(semantic.get("cost")),
        semantic.get("text_sha256"),
        semantic.get("lines_sha256"),
        semantic.get("requirement_sha256"),
        semantic.get("activation_limit"),
        bool(ability.get("granted")),
        origin.get("id"),
        origin.get("effectNumber"),
    )


# Captured from run 1/3/4/5/6 traces (act-evidence-20261210-*), not inferred
# from card names, costs, or list positions.
_RAW_ENTRIES = (
    # BRD/W139-001 native act#2 (cost 1 RestSelf) -> Python block 0.
    ("BRD/W139-001", ("Act", "1 RestSelf",
                      "7eba7310a6ba3d74207277a73504b04d8dfdd2bc180aad5e2cf1be2fe6c86ab4",
                      "f18292be4ece83a0461e5f1f148a0841f990cc73e06339bfa7b187e27637d0f8",
                      "565d240f5343e625ae579a4d45a770f1f02c6368b5ed4d06da4fbe6f47c28866",
                      0, False, None, None), 0,
     "2b72ab0a34792efd4d1c2a7cad4e66c200a96de69ed59f44a83aa3cb9de0bb70"),
    # BRD/W139-001 native act#1 (empty cost) -> Python block 1.
    ("BRD/W139-001", ("Act", "",
                      "afef94eb06a01a9bab5319c600f8c71f9e8d5c4783512bdb0101384978cfbc58",
                      "d664f7317b9005e6b3fa6dab0631839393b24cd52eb7b9dde2ff4efc9ea2f0a3",
                      "edc9879912e0b17d52f694630e065f0a5aa53d5535598d4959119c0ee5462e82",
                      0, False, None, None), 1,
     "9a535f3fd886e1e542941c37fc85445077470592470548df77703bf4880a3bd2"),
    # STS/W140-001 self-granted Act -> Python block 2.
    ("STS/W140-001", ("Act", "Send 1 Memory Other && With RECALL",
                      "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                      "3db35eac0bf6d872ae69b89d5858ab7e8a25bd865398e262be5b038d722bedd2",
                      "c97e0866c003f0f2ec3057c068e10d99f3a58f6d454deecc67f8ca2fb2a9876b",
                      0, True, "STS/W140-001", 0), 2,
     "a7eee03672b5af59f76bf1085b5cf85048f97b30c66be1da35e8828f5676892e"),
    ("STS/W140-008", ("Act", "1 RestSelf",
                      "d1637109a9460066fd29a40388b00b6c6bfcb5ba7543c4585963269a39f76574",
                      "66c59a837790d87faa5bc5ca8410f5b4555c9a598736a4be6bc0af4bb865eda4",
                      "565d240f5343e625ae579a4d45a770f1f02c6368b5ed4d06da4fbe6f47c28866",
                      0, False, None, None), 2,
     "50aef30e0df1e4000b50952082c7478a60bce44691fb404f369f147d360e3559"),
    ("STS/W140-013", ("Act", "SendSelf WaitingRoom",
                      "e97428f6bef56ff698a8c6363eef8de263ffc58631a8abfdf6de60848b81ea03",
                      "8ae6b1236e10a180c943935d4751c2a8b8f657f8d32891038485db38c8077314",
                      "565d240f5343e625ae579a4d45a770f1f02c6368b5ed4d06da4fbe6f47c28866",
                      0, False, None, None), 1,
     "fa872f41a77fd15124e3c0d0b74ccd16ab1bf1a7e7a1776f69629aba4bf203f5"),
    ("STS/W140-019", ("Act", "SendSelf WaitingRoom",
                      "c9371697f17528c0387d587e41c284dc021ade0bddeb6795cb0cbaaee9a48047",
                      "f58c1f340f5301d8443d15394439f6b971c39ab6db54d17f5355f81839063b04",
                      "565d240f5343e625ae579a4d45a770f1f02c6368b5ed4d06da4fbe6f47c28866",
                      0, False, None, None), 1,
     "c4f115b7f20c98a3ff011569a7a8e350c37ba2a0ee9088ef6c3ee26decd58fcd"),
    ("STS/W140-024", ("Act", "SendSelf Memory",
                      "0f49ae627ddbffbbd70de574358a953d8f25cabc0f3bd4576b68bd7ea55a3532",
                      "b92692f62405a3d77948a6edd2db5f443ed24cbb57c7cdb2efa59819576c448c",
                      "edc9879912e0b17d52f694630e065f0a5aa53d5535598d4959119c0ee5462e82",
                      0, False, None, None), 0,
     "1210e64a982f151bb12257801d8fbc4d05a5d458485b7bf23666390cf7ef6b3c"),
    ("STS/W140-077", ("Act", "Discard 1 Any &&& SendSelf WaitingRoom",
                      "6faa80441f0249870ca28cb508cd4799ece56722d556c2025af3013512daf830",
                      "651466f897f2a8065fcb4d3fa2811667118383db09e35ca2feb4ea49bd4220ef",
                      "edc9879912e0b17d52f694630e065f0a5aa53d5535598d4959119c0ee5462e82",
                      0, False, None, None), 0,
     "f8b405c1fcef57fd6cfff02a889239a094ae655f446c5e510579677cdb70729f"),
)

# Native projection eligibility. Python simulation binds its own ACT subset.
VERIFIED_BLOCKS = {
    ("BRD/W139-001", 0), ("BRD/W139-001", 1),
    ("STS/W140-008", 2), ("STS/W140-013", 1), ("STS/W140-019", 1),
    ("STS/W140-024", 0), ("STS/W140-077", 0),
}

ENTRIES = {}
for _card_id, _key, _block, _python_sha256 in _RAW_ENTRIES:
    if FINGERPRINTS.get(_card_id, {}).get(_block) != _python_sha256:
        raise MappingError(f"{_card_id} ability {_block}: native/Python semantic binding mismatch")
    _verified = (_card_id, _block) in VERIFIED_BLOCKS
    ENTRIES[(_card_id, _key)] = {
        "card_id": _card_id,
        "block_index": _block,
        "python_sha256": _python_sha256,
        "states": ["identified", "mapped"] + (["verified_executable"] if _verified else []),
        "status": "verified_executable" if _verified else "mapped",
        "schema": ENTRY_SCHEMA,
    }


@lru_cache(maxsize=1)
def supported_blocks():
    out = {}
    for (card_id, _), entry in ENTRIES.items():
        if entry["status"] == "verified_executable":
            out.setdefault(card_id, set()).add(entry["block_index"])
    return {card_id: tuple(sorted(blocks)) for card_id, blocks in out.items()}


@lru_cache(maxsize=1)
def mapped_blocks():
    out = {}
    for (card_id, _), entry in ENTRIES.items():
        out.setdefault(card_id, set()).add(entry["block_index"])
    return {card_id: tuple(sorted(blocks)) for card_id, blocks in out.items()}


def resolve(card_id, ability, *, card_instance=None, entries=None, require_verified=True):
    if not isinstance(ability, dict):
        raise MappingError("invalid_ability")
    if ability.get("schema") != ENTRY_SCHEMA or ability.get("kind") != "act":
        raise MappingError("invalid_ability")
    card = ability.get("card") or {}
    if card.get("template") != card_id:
        raise MappingError("ability_card_mismatch")
    if card_instance is not None and card.get("instance") != card_instance:
        raise MappingError("ability_instance_mismatch")
    if ability.get("map") != ACT_MAP_VERSION:
        raise MappingError("ability_map_version_mismatch")
    ordinal = ability.get("ordinal")
    if type(ordinal) is not int or ordinal <= 0:
        raise MappingError("invalid_ability_ordinal")
    key = semantic_key(ability)
    entry = (ENTRIES if entries is None else entries).get((card_id, key))
    if entry is None:
        raise MappingError("unmapped_act")
    if require_verified and entry["status"] != "verified_executable":
        raise MappingError("unverified_act")
    return entry["block_index"]


def assert_injective(entries=None):
    by_card = {}
    for (card_id, key), entry in (ENTRIES if entries is None else entries).items():
        by_card.setdefault(card_id, {}).setdefault(entry["block_index"], set()).add(key)
    for card_id, blocks in by_card.items():
        for block, keys in blocks.items():
            if len(keys) > 1:
                raise ValueError(f"{card_id}: distinct native abilities map to Python block {block}")


@lru_cache(maxsize=1)
def describe():
    # Wire v2 describes native projection. Local Python bindings are not wire fields.
    encoded = json.dumps(
        {"version": ACT_MAP_VERSION, "entries": [
            {"card_id": card_id, "semantic": list(key), "block_index": entry["block_index"],
             "status": entry["status"], "states": entry["states"]}
            for (card_id, key), entry in sorted(ENTRIES.items())]},
        sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    counts = {}
    for entry in ENTRIES.values():
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    return {"version": ACT_MAP_VERSION, "sha256": sha256(encoded).hexdigest(),
            "cards": len(supported_blocks()), "mapped_cards": len(mapped_blocks()),
            "entries": len(ENTRIES), "status_counts": counts}
