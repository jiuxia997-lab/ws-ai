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
        block.uses_per_turn, block.alarm, block.activation_requirement, block.rules_text,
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
    "STS/W140-018": {1: "9643d44a0a1ee0877f51ddec8e1cb71dcef2de4a312bd00f7aeb64a9445479d3"},
    "OSK/S133-046": {1: "50835d1732fe2911843ae685a420db59be912d0946f318ca17fdb5fdcd5b9bb8"},
    "STS/W140-072": {1: "b30e573f410d02ecafd180424d8a6f641958f17d1b741541a34eb2193db394f5"},
    "OSK/S107-070": {1: "781bf2f605d859328246331f63dcbb0852d89c86f7b95df3ea42e4f50df31c66"},
    "OSK/S133-079": {1: "a5184ba0fa50c765ef6295428caf652fb9372429a63e6755442015860006ed53"},
    "BRD/W139-001": {
        0: "6bad7185288920e4a9e53c72e592264c3b17dd734cdaee0efe9d09b2230bdfb7",
        1: "0b451328fb806ef947db8d8d166983bf0d4ed54dbb9f7fc1f4949ce6152a3b2e",
    },
    "OSK/S133-P01": {0: "6bad7185288920e4a9e53c72e592264c3b17dd734cdaee0efe9d09b2230bdfb7"},
    "RZ/S55-E065": {2: "236beae4f275732f298192a51cee91f6b04479e2a6f2ccb0d7f7245288ae5f5c"},
    "RZ/SE35-E07": {1: "f1141e252c18271876838e76f10416ec69050ce20e0a9c174507db8cdadb3088"},
    "RZ/SE35-E08": {1: "9efc10bbd9f3913daa01eeba1907fc71a0bca389b70f7f74093e3762a5e4bfe0"},
    "SFN/S108-017": {2: "02d2a5e225455a3cdc283e8f98f250604150e732bd2acc8b5d699c9f944f7321"},
    "SFN/S136-001": {2: "477a773ac11dd8336636e9dfdba5d8f17c7143f0b414f542a6f74e52128f39d2"},
    "SFN/S136-005": {2: "94bec51789e0098eec3786ea599a9d4d97ccb80beab12a8f7dd895de5c0f1cef"},
    "STS/W140-001": {2: "4f40e07dbd85dd502c810134512ba291dab81a2f86c2dca4632844d3cb4b64f8"},
    "STS/W140-008": {2: "d3e7b02cd9b7a83ccfe91982a0a8a0fb91e307b0af93f9d5c6b7b78504fbf4d1"},
    "STS/W140-013": {1: "64231a4b66f25fe894a9f0792b1e593627867fdb447d3b49cededdff41489fa9"},
    "STS/W140-019": {1: "b487f9502c424684c52f0739f4cee81ecb1f6a0c3b5aed4df45556046fc5f633"},
    "STS/W140-024": {0: "eb2a9082e76117f16d33aa2e037a8b4b1dba615715ec2bd2abf4bd8a06ece616"},
    "STS/W140-077": {0: "67531b698324035c5091435ad5ea7edae13ebde60abfba5f022f41797a74ed79"},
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
