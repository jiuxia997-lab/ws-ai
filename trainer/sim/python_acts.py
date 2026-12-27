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


def legacy_blocks(card):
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


# The grammar describes executable compositions, not an opcode presence test.
# Keep names and traits as data, and never treat an unknown clause as a name.
import re

_VALUE = r'[^&|;{}\n]+(?:\s*\|(?!\|)\s*[^&|;{}\n]+)*'
_TRAIT = rf'HasTrait {_VALUE}'
_NAME = rf'NameEquals {_VALUE}'
_FILTER = rf'(?:IsCharacter|IsClimax|Any|{_TRAIT}|{_NAME})'
_RECOVER = rf'SearchWaitingRoom (?:{_FILTER}|IsCharacter && Compare ThatCardsLevel [0-9] OrMore)'
_STAGE = rf'TargetLocation Stage;(?:NarrowTargets (?:{_TRAIT}|{_NAME});)?ChooseCharacterFromTargets'
_PICK = r'ChooseCharacterFromTargets(?: [^;{}]+)?'
_GET = r'SearchLocationForTargets WaitingRoom 0 1 IsCharacter;Reveal;MoveCard Hand'
_HIT = r'If Compare BrainstormedClimax 1 OrMore;\{;SetXValue BrainstormedClimax;'
_END_PEEK = r'MoveCard Hand;PutTheRestIntoTheWaitingRoom'
_FORMS = tuple(map(re.compile, (
    rf'TargetTop Deck 1;Reveal;IfTarget {_TRAIT};\{{;TargetSelf;GainSpecialEffect CanAttackBackstage;\}}',
    rf'If Compare MyLevel [0-3] OrMore;\{{;If LocationContains Memory 1 {_NAME};\{{;SearchLocationForTargets Hand 0 1 {_NAME};Change;UntilEndOfOpponentsTurn;GainEffect;\{{;\}};\}};\}}',
    r'Brainstorm [1-6];PerClimax;\{;Question_Obvious [^;{}]+;If Yes;\{;DrawCard;\};\}',
    rf'Brainstorm [1-6];TargetBrainstormed;NarrowTargets (?P<hit>{_NAME});IfTarget (?P=hit);\{{;SetXValue TargetCount;SearchLocationForMultipleTargets WaitingRoom 0 X IsCharacter && {_TRAIT};RevealTargets;MoveCard Hand;\}}',
    rf'Brainstorm [1-6];{_HIT}Repeat X;\{{;AIChoice AddToHand;SearchLocationForTargets WaitingRoom 0 1 IsCharacter(?: && {_TRAIT})?;RevealTargets;MoveCards Hand;\}};\}}',
    r'DrawCard(?:;Discard 1 Any)?', r'Refresh', _RECOVER,
    rf'If Compare MyLevel [0-9] OrMore;\{{;{_RECOVER};\}}',
    rf'SearchLocationForTargets WaitingRoom [01] 1 {_FILTER};Reveal(?:Targets)?;MoveCard Hand',
    rf'TargetLocation OpponentStage;{_PICK};(?:Bounce|MoveCard OpponentMemory)',
    rf'(?:TargetSelf|{_STAGE});GainPower [1-9]\d*',
    rf'If Compare Experience [0-9] OrMore;\{{;{_STAGE};GainPower [1-9]\d*;\}}',
    rf'{_STAGE};(?:GainPower [1-9]\d*;)?GainEffect;\{{;\}}',
    r'Mill [1-6];SetXValue TotalLevel;SearchWaitingRoom IsCharacter && Compare ThatCardsLevel X OrLess',
    r'Message [^;{}]+;SearchLocationForTargets Clock 1 1 Any;MoveCard Hand',
    rf'SetXValue MyLevel;SearchLocationForTargets Hand 1 1 Compare ThatCardsLevel X OrLess && {_TRAIT};Change',
    rf'If Compare MyLevel [0-9] OrMore;\{{;SearchLocationForTargets WaitingRoom 1 1 {_NAME};Change;\}}',
    rf'SearchLocationForTargets Deck 0 1 {_TRAIT};If HasTarget;\{{;Reveal;MoveCard Hand;\}}',
    rf'Peek Deck [1-6];ChooseCardsFromTargets 0 1 {_TRAIT} \|\| IsEvent;If HasTarget;\{{;Reveal;MoveCard Hand;\}};PutTheRestIntoTheWaitingRoom',
    rf'RevealUpTo Deck [1-6];AIChoice AddToHand;ChooseCardsFromTargets 0 1 {_TRAIT} && IsCharacter;RevealTargets;{_END_PEEK}',
    rf'Brainstorm [1-6];PerClimax;\{{;Peek Deck [1-6];AIChoice AddToHand;ChooseCard [^;{{}}]+;{_END_PEEK};\}}',
    rf'Brainstorm [1-6];{_HIT}Repeat X;\{{;{_GET};\}};\}}(?:;Else;\{{;TargetTop Deck;Reveal;If Compare TargetCardsLevel 0 OrLess;\{{;TargetSelf;Stand;\}};\}})?',
    rf'Brainstorm [1-6];{_HIT}AIChoice AddToHand;SearchLocationForTargets WaitingRoom 0 X IsCharacter;RevealTargets;MoveCards Hand;\}}',
    rf'Brainstorm [1-6];TargetBrainstormed;NarrowTargets HasTrigger (?:Choice|Door);SetXValue TargetCount;Repeat X;\{{;Search(?:Deck|WaitingRoom) {_TRAIT};\}}',
    r'Brainstorm [1-6];SetXValue BrainstormedClimax;If Compare X 1 OrMore;\{;Repeat X;\{;Question [^;{}]+;If Yes;\{;DrawCard;\};\};\}',
)))
_COST = re.compile(
    rf'(?:[1-9] )?(?:RestSelf|SendSelf (?:WaitingRoom|Clock|Memory|Hand)|Clock|'
    rf'Discard 1 (?:Any|{_TRAIT}|{_NAME})|Discard 1 Any (?:&&& )?(?:RestSelf|SendSelf (?:WaitingRoom|BottomOfDeck))|'
    rf'SendSelf WaitingRoom &&& Send 1 WaitingRoom Other && {_TRAIT}|'
    rf'SendFromWaitingRoomToBottom 1 Clock {_TRAIT} &&& SendSelf WaitingRoom|'
    r'Send 1 Memory Not Other && CardPosition Stand)|[1-9]')


def unsupported(block):
    """Return the blocking reason before any cost or effect is committed."""
    if block.label != "Act" or block.alarm or type(block.uses_per_turn) is not int or block.uses_per_turn < 0:
        return "unsupported_context"
    if block.activation_requirement not in ("", "CardPosition Stand"):
        return "unsupported_condition"
    if not _COST.fullmatch(block.arg):
        return "unsupported_cost"
    lines = [s.strip() for s in block.body if s.strip()]
    body = ";".join(lines)
    if "Change" in lines and not block.arg.endswith("SendSelf WaitingRoom"):
        return "unsupported_target"
    if "Stand" in lines and not block.arg.endswith("RestSelf"):
        return "unsupported_context"
    if "GainEffect" in lines:
        children = block.grants.get(block.body.index(next(x for x in block.body if x.strip()=="GainEffect")), [])
        if len(children) != 1 or len(block.grants)!=1:
            return "unsupported_grant"
        child = children[0]
        if (child.grants or child.activation_requirement or child.alarm or
            (child.label, child.arg, tuple(s.strip() for s in child.body)) not in (
                ("Auto","OnReverseOpponent",("SearchWaitingRoom IsCharacter",)),
                ("Cont","GiveSelf",("GainSpecialEffect CannotBeChosen",)))):
            return "unsupported_grant"
    elif block.grants:
        return "unsupported_grant"
    if not any(form.fullmatch(body) for form in _FORMS):
        if any(l.startswith(("If ", "IfTarget ", "NarrowTargets ")) for l in lines):
            return "unsupported_condition" if "GainSpecialEffect" not in body else "unsupported_opcode"
        return "unsupported_target" if "Target" in body else "unsupported_opcode"
    return None


def describe(card, block):
    return dict(kind=block.label, timing="Main", cost=block.arg, limit=block.uses_per_turn,
                requirement=block.activation_requirement, digest=fingerprint(card,block),
                commands=[s.strip().split(maxsplit=1) for s in block.body if s.strip()],
                grants={i:[_block_signature(b) for b in children] for i,children in block.grants.items()})


def bound_blocks(card):
    # Registered prints remain fail-closed on changed semantics. New printed
    # identities use the same definition index as native_sync, never menu rank.
    if card.id in FINGERPRINTS:
        return legacy_blocks(card)
    if card.cat != "Character":
        return ()
    printed = [(i,b) for i,b in enumerate(card.blocks) if b.label=="Act" and not b.granted]
    keys = [(b.arg, tuple(s.strip() for s in b.body)) for _,b in printed]
    return tuple((i,b) for (i,b),key in zip(printed,keys)
                 if keys.count(key)==1 and not unsupported(b))


def active_grants(source, turn, printed):
    """Self grants keep their definition index. Foreign grants require a new wire identity."""
    taken = {i for i,_ in printed}
    active = list(source.static_grants)+[b for b,end in source.timed_grants if end>=turn]
    for block in active:
        if block.label!="Act" or unsupported(block):
            continue
        matches = [i for i,b in enumerate(source.card.blocks)
                   if b.granted and _block_signature(b)==_block_signature(block)]
        # Identical grants share a printed menu ID but have independent charges.
        if block.uses_per_turn:
            key = next((i for i,b in enumerate(source.usage_effects) if b is block), None)
            last,used = source.auto_uses.get(key,(turn,0))
            if last == turn and used >= block.uses_per_turn:
                continue
        if len(matches)==1 and matches[0] not in taken:
            taken.add(matches[0])
            yield matches[0],block

def resolution(block):
    """Lower printed mandatory recoveries and deck search to executor operations."""
    body = list(block.body)
    if any(s.strip().startswith("SearchLocationForTargets Deck ") for s in body):
        body.append("ShuffleLocation Deck")
    if (re.search(r"(?:休息室|控え室)[^。]*(?:回到|返回)手牌", block.rules_text)
            and not re.search(r"至多|最多|可以|可選", block.rules_text)):
        for i,line in enumerate(body):
            if line.strip().startswith("SearchWaitingRoom "):
                selector = line.strip().partition(" ")[2]
                if selector.startswith("HasTrait "):
                    selector += " && IsCharacter"
                body[i] = "SearchWaitingRoom WaitingRoom 1 1 " + selector
    return body
