"""Semantic bindings for the Python main-phase ACT subset.

The registered ability indices are stable v2 encoding identities. CardData
block positions are used only to calibrate those identities on CH-0.7.
"""

from functools import lru_cache
from hashlib import sha256
import json


def _block_signature(block):
    return (
        block.label, block.arg, tuple(line.strip() for line in block.body), block.granted,
        block.uses_per_turn, block.alarm, block.activation_requirement,
        tuple((index, tuple(_block_signature(child) for child in children))
              for index, children in sorted(block.grants.items())),
    )


@lru_cache(maxsize=256)
def _digest(signature):
    return sha256(json.dumps(signature, ensure_ascii=True, separators=(",", ":")).encode("ascii")).hexdigest()


def fingerprint(card, block):
    """Include a granted ACT's source rule without depending on its list position."""
    origins = ()
    if block.granted:
        origins = tuple(sorted(
            _digest(_block_signature(parent)) for parent in card.blocks
            if any(child is block for children in parent.grants.values() for child in children)
        ))
    return _digest((_block_signature(block), origins))


# Calibrated against the supported ACT definitions in CH-0.7.
FINGERPRINTS = {
    "BRD/W139-001": {
        0: "2b72ab0a34792efd4d1c2a7cad4e66c200a96de69ed59f44a83aa3cb9de0bb70",
        1: "9a535f3fd886e1e542941c37fc85445077470592470548df77703bf4880a3bd2",
    },
    "OSK/S133-P01": {0: "2b72ab0a34792efd4d1c2a7cad4e66c200a96de69ed59f44a83aa3cb9de0bb70"},
    "RZ/S55-E065": {2: "a22bc74bfdaf06c098ffabb5e6dda7de6622afcc1115344159489d1c0599227c"},
    "RZ/SE35-E07": {1: "2b473a66f5bb84b923744f741869752a11e01c62b0e33a1847789455d299754b"},
    "RZ/SE35-E08": {1: "5ea175461929a689b784c93cfb7afa145de5b6217318d54a6522bf78a0006a12"},
    "SFN/S108-017": {2: "06825ac17bcff9524fcc6496a5f78e05e34a8b2428c60078c17d78d3dbe95d78"},
    "SFN/S136-001": {2: "e2e0c8fd148b127f0c7a98813911cb18de24354eeb7c50663bdafeaa9cd81132"},
    "SFN/S136-005": {2: "b5b3528215a20424e63b18e7295494136b03cf5778498840ed2aeafa7f718e45"},
    "STS/W140-001": {2: "a7eee03672b5af59f76bf1085b5cf85048f97b30c66be1da35e8828f5676892e"},
    "STS/W140-008": {2: "50aef30e0df1e4000b50952082c7478a60bce44691fb404f369f147d360e3559"},
    "STS/W140-013": {1: "fa872f41a77fd15124e3c0d0b74ccd16ab1bf1a7e7a1776f69629aba4bf203f5"},
    "STS/W140-019": {1: "c4f115b7f20c98a3ff011569a7a8e350c37ba2a0ee9088ef6c3ee26decd58fcd"},
    "STS/W140-024": {0: "1210e64a982f151bb12257801d8fbc4d05a5d458485b7bf23666390cf7ef6b3c"},
    "STS/W140-077": {0: "f8b405c1fcef57fd6cfff02a889239a094ae655f446c5e510579677cdb70729f"},
}


def bound_blocks(card):
    """Resolve stable indices to unique, current card blocks by their semantics."""
    registered = FINGERPRINTS.get(card.id)
    if not registered:
        return ()
    matches = {}
    for block in card.blocks:
        if block.label == "Act":
            matches.setdefault(fingerprint(card, block), []).append(block)
    return tuple((index, matches[digest][0]) for index, digest in registered.items()
                 if len(matches.get(digest, ())) == 1)
