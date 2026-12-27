"""Card database for the B-route simulator.

Parses the game's CardData.txt files (structure + effect blocks in the game's
declarative DSL) into plain Python objects. The DSL interpreter lives in
`dsl.py`; this module only loads data.

CardData syntax (per card):
    Character: RZ/S55-E061            (or Event:/Climax:)
    Name ...
    Color R|Y|G|B|...
    Level 0..3
    Cost 0..
    Power 500..
    Soul 1..2
    Trigger Soul|... (optional)
    Trait1 .. / Trait2 .. / Trait3 ..
    Combo <climax card name>          (optional)
    *Healer / *Soul / ...             (keyword flags)
    Text ...                          (rules text, one or more lines)
    Cont: <timing>
    {
        ...commands...
    }
    Auto: <trigger>
    { ... }
    EndCard
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path

EFFECT_LABELS = {
    "Cont", "Auto", "Act", "Effect", "Backup", "Counter", "Event", "InMemory",
    "Alarm", "HandAction", "Instant", "Quick", "ConditionalTrigger", "Act_Backup",
    "Slow", "If", "Else", "IfTarget", "IfOther", "Repeat", "GainEffect",
}

HEADER_RE = re.compile(r"^(Character|Event|Climax):\s*(\S+)\s*$")


@dataclass
class Block:
    """One effect block: label/timing + raw body lines (DSL commands)."""
    label: str
    arg: str
    body: list[str]
    grants: dict[int, list[Block]] = field(default_factory=dict)
    granted: bool = False
    uses_per_turn: int = 0
    alarm: bool = False
    activation_requirement: str = ""
    rules_text: str = ""

    def __repr__(self) -> str:
        return f"<{self.label}: {self.arg} ({len(self.body)} lines)>"


@dataclass
class Card:
    id: str
    cat: str = "Character"          # Character / Event / Climax
    name: str = ""
    color: str = ""
    level: int = 0
    cost: int = 0
    power: int = 0
    soul: int = 0
    trigger: str = ""
    traits: tuple[str, ...] = ()
    combo: str = ""
    kws: tuple[str, ...] = ()
    text: str = ""
    blocks: list[Block] = field(default_factory=list)
    backup_power: int = 0
    event_counter: bool = False
    play_requirement: str = ""

    @property
    def is_climax(self) -> bool:
        return self.cat == "Climax"

    def __repr__(self) -> str:
        return f"<{self.id} {self.name} L{self.level} C{self.cost} P{self.power} S{self.soul}>"


def _parse_block(lines: list[str], i: int) -> tuple[Block | None, int, str]:
    """Parse '<Label>: <arg>' at lines[i], then its { ... } body."""
    line = lines[i].strip()
    label, sep, arg = line.partition(":")
    if not sep and re.match(r"^Act\s+", line):
        label, arg = line.split(None, 1)
    label = label.strip()
    arg = arg.strip()
    j = i + 1
    # find opening brace (may be next line)
    while j < len(lines) and lines[j].strip() == "":
        j += 1
    if j >= len(lines) or lines[j].strip() != "{":
        return None, i, ""
    depth = 0
    body: list[str] = []
    k = j
    text = ""
    while k < len(lines):
        s = lines[k].strip()
        if s == "{":
            depth += 1
            if depth > 1:
                body.append("{" * 0 + " " * 0 + "{")
            k += 1
            continue
        if s == "}":
            depth -= 1
            if depth == 0:
                k += 1
                break
            body.append("}")
            k += 1
            continue
        if depth == 1:
            if s.startswith("Text "):
                text += s[5:]
            else:
                body.append(s)
        else:
            body.append(s)
        k += 1
    return Block(label=label, arg=arg, body=body), k, text


def parse_carddata(path: Path) -> list[Card]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    cards: list[Card] = []
    cur: Card | None = None
    i = 0
    while i < len(lines):
        raw = lines[i]
        s = raw.strip()
        if not s:
            i += 1
            continue
        m = HEADER_RE.match(s)
        if m:
            if cur is not None:
                cards.append(cur)
            # WeissCard initializes soul to 1 when the card data omits the field.
            cur = Card(id=m.group(2), cat=m.group(1), soul=1)
            i += 1
            continue
        if s == "EndCard":
            if cur is not None:
                cards.append(cur)
                cur = None
            i += 1
            continue
        if cur is None:
            i += 1
            continue
        label = s.split(None, 1)[0].rstrip(":")
        if label in EFFECT_LABELS and (s.split(None, 1)[0].endswith(":") or
                                       re.match(r"^Act\s+[^:]+$", s)):
            block, j, text = _parse_block(lines, i)
            if block is not None:
                cur.blocks.append(block)
                cur.text += text
                block.rules_text = text
                i = j
            else:
                i += 1
            continue
        key, _, val = s.partition(" ")
        val = val.strip()
        if key == "TimesPerTurn" and cur.blocks and val.isdecimal():
            cur.blocks[-1].uses_per_turn = int(val)
        elif key == "Alarm" and cur.blocks and cur.blocks[-1].label == "Auto":
            cur.blocks[-1].alarm = True
        elif key == "ActivationRequirement" and cur.blocks and cur.blocks[-1].label == "Act":
            cur.blocks[-1].activation_requirement = val
        elif key == "Name":
            cur.name = val
        elif key == "Color":
            cur.color = val
        elif key == "Level":
            cur.level = int(val) if val.isdigit() else 0
        elif key == "Cost":
            cur.cost = int(val) if val.isdigit() else 0
        elif key == "Power":
            cur.power = int(val) if val.lstrip("-").isdigit() else 0
        elif key == "Backup" and val.isdigit():
            cur.backup_power = int(val)
        elif cur.cat == "Event" and key == "Counter":
            cur.event_counter = True
        elif cur.cat == "Event" and key in ("Requirement", "ActivationRequirement") and (
                not cur.blocks or cur.blocks[-1].label in ("Effect", "Event")):
            cur.play_requirement = val
        elif key == "Soul":
            cur.soul = int(val) if val.isdigit() else 0
        elif key == "Trigger":
            cur.trigger = val
        elif key in ("Trait1", "Trait2", "Trait3"):
            cur.traits = cur.traits + (val,) if val else cur.traits
        elif key == "Combo":
            cur.combo = val
        elif s.startswith("*"):
            cur.kws = cur.kws + (s[1:],)
        elif key == "Text":
            cur.text += val
            if cur.blocks:
                cur.blocks[-1].rules_text += val
        i += 1
    if cur is not None:
        cards.append(cur)
    return cards


MACRO_RE = re.compile(r"^\*([A-Za-z_0-9]+)\s*(?:\((.*?)\))?\s*(.*)$")
TRIGGER_PREFIXES = ("Auto:", "Cont:", "Act:", "Event:")
NESTED_LABEL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$")
CLIMAX_MACROS = frozenset(("BookClimax", "DoorClimax", "GateClimax", "StandbyClimax",
                           "WindClimax", "YellowStockSoul", "BarClimax", "ChoiceClimax",
                           "FocusClimax"))
CHARACTER_MACROS = frozenset(("Healer", "GlobalPower", "OnPlayGainPower", "OnPlayGivePower",
                              "OnPlayGainPowerForEach", "ClimaxExchange", "DropSearch",
                              "Act1RestSelfCheck3Add1Brainstorm", "OnAttackPay1ToDoubleTrigger",
                              "MemoryBackup", "RedLevel0Bomb", "HexProof", "OnPlayFlicker",
                              "EarlyPlayInClock", "OnPlayCheck3", "EarlyPlay2OrLessClimax", "StockHealer",
                              "GainPowerForEachOther", "MoveOtherWithTraitToBackstageOnReverse"))
SOUL_ICONS = frozenset(("Soul", "DoubleSoul", "Gate", "Wind", "Standby", "Shot"))
MACROS_BY_CATEGORY = {"Climax": CLIMAX_MACROS, "Character": CHARACTER_MACROS}
DETACHED_GRANTS = {
    "SFN/S136-078": ("Auto", "OnPlay", "OnOpponentReverse"),
    "SFN/S136-001": ("Auto", "OnTriggerCheck", "OnReverseOpponent"),
    "SFN/S136-005": ("Cont", "GiveAll", "OnAttack"),
}


def effect_metadata(lines: list[str], index: int, block: Block) -> int:
    """Attach metadata following an effect body to that effect."""
    while index < len(lines):
        line = lines[index].strip()
        command, _, value = line.partition(" ")
        if command == "TimesPerTurn" and value.strip().isdecimal():
            block.uses_per_turn = int(value)
        elif command == "Alarm":
            block.alarm = True
        elif command == "ActivationRequirement" and block.label == "Act":
            block.activation_requirement = value.strip()
        elif line and command not in ("Quick", "Slow", "Text"):
            break
        index += 1
    return index


def extract_nested_blocks(card: Card) -> None:
    """Hoist effect blocks nested inside another block body (e.g. GainEffect)."""
    hoisted: list[Block] = []

    def walk(block: Block):
        body = block.body
        out: list[str] = []
        enclosing: list[int] = []
        i = 0
        while i < len(body):
            s = body[i].strip()
            m = NESTED_LABEL_RE.match(s)
            if (m and m.group(1) in EFFECT_LABELS and i + 1 < len(body)
                    and body[i + 1].strip() == "{"):
                depth = 0
                j = i + 1
                while j < len(body):
                    t = body[j].strip()
                    if t == "{":
                        depth += 1
                    elif t == "}":
                        depth -= 1
                        if depth == 0:
                            break
                    j += 1
                nested = Block(m.group(1), m.group(2).strip(), body[i + 2:j])
                walk(nested)
                i = effect_metadata(body, j + 1, nested)
                if enclosing and (out[enclosing[-1]].strip() == "GainEffect" or
                                  out[enclosing[-1]].strip().startswith("ScheduleEffectWithTargets ")):
                    nested.granted = True
                    block.grants.setdefault(enclosing[-1], []).append(nested)
                hoisted.append(nested)
                continue
            if s == "{" and out:
                enclosing.append(len(out) - 1)
            elif s == "}" and enclosing:
                enclosing.pop()
            out.append(body[i])
            i += 1
        block.body = out

    for b in list(card.blocks):
        walk(b)
    card.blocks.extend(hoisted)


def parse_macros(path: Path) -> dict:
    """Parse CommonEffects.txt 'Define: Name(P1, P2)' templates."""
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    macros: dict[str, tuple[list[str], list[str]]] = {}
    cur = None
    params: list[str] = []
    buf: list[str] = []

    def flush():
        if cur is not None:
            macros[cur] = (params, buf)

    for ln in lines:
        s = ln.strip()
        if s.startswith("Define:"):
            flush()
            head = s[len("Define:"):].strip()
            if "(" in head and head.endswith(")"):
                name, p = head.split("(", 1)
                params = [x.strip() for x in p[:-1].split(",") if x.strip()]
                cur = name.strip()
            else:
                cur, params = head, []
            buf = []
        elif cur is not None:
            buf.append(ln)
    flush()
    return macros


def _subst(lines: list[str], params: list[str], args: list[str]) -> list[str]:
    mapping = dict(zip(params, args))
    out = []
    for ln in lines:
        s = ln
        for k, v in mapping.items():
            s = re.sub(r"\b" + re.escape(k) + r"\b", lambda _m, _v=v: _v, s)
        out.append(s)
    return out


APPENDED_MACROS = frozenset({
    "Act1RestSelfDrawBrainstorm5", "EarlyPlay4OrMore", "GainPowerWhenAttackingLevel3",
    "PowerOnMyTurn", "OnPlayReorderTop2", "RedLevel1Bomb", "BlueEarlyPlayBomb",
    "BlueLevel0Bomb", "ScryBackup", "Act1RestSelfSalvageBrainstorm",
})


def appended_call(keyword, macros):
    name = keyword.partition("(")[0]
    if name not in APPENDED_MACROS or name not in macros:
        return False
    params, _ = macros[name]
    if not params:
        return keyword == name
    if len(params) != 1 or not keyword.endswith(")"):
        return False
    value = keyword[len(name)+1:-1].strip()
    return bool(re.fullmatch(r"[1-9]\d*" if params == ["POWER"] else r"[^,(){}&;|]+(?:\|[^,(){}&;|]+)*", value))


def lower_single_damage(block):
    """Recognize a complete manual one-card damage packet, never individual callbacks."""
    packet = [
        "TargetTop OpponentDeck 1", "RevealTargets", "IfTarget Not IsClimax", "{",
        "MoveCard OpponentRevealed", "SetXValue 0", "}", "Else", "{",
        "MoveCard OpponentRevealed", "SetXValue 1", "}", "ClearTargets",
        "TargetLocation OpponentRevealed", "If Compare X 1 OrMore", "{",
        "MoveCard OpponentWaitingRoom", "OpponentManualTimingTrigger OnDamageCancel",
        "ManualTimingTrigger OnOpponentReceiveDamage", "}", "Else", "{",
        "MoveCard OpponentClock", "OpponentManualTimingTrigger OnReceiveDamage",
        "ManualTimingTrigger OnOpponentCancel", "}",
    ]
    lines = [x.strip() for x in block.body]
    if block.label != "Auto" or block.grants or lines.count(packet[0]) != 1:
        return
    i = lines.index(packet[0])
    if (lines[i:i+len(packet)] == packet and all(x == "}" for x in lines[i+len(packet):])
            and lines[0].startswith("IfOther With ") and "造成1点伤害" in lines[0]):
        # Use the same refresh, cancellation, protection and level checks as Burn.
        block.body[i:i+len(packet)] = ["Burn 1"]


def close_private_selection(block):
    """Complete only a terminal deck selection with an explicit remainder destination."""
    # The two-card fork routes the other *chosen* card to stock. Both
    # branches own the same peek, including when no eligible card was found.
    lines = [line.strip() for line in block.body]
    if (not block.grants and sum(x.startswith("Peek ") for x in lines) == 1
            and lines.count("PutTheRestIntoTheWaitingRoom") == 1):
        i = lines.index("PutTheRestIntoTheWaitingRoom")
        ops = [x for x in lines[:i] if not x.startswith(("Message ", "Wait "))]
        if (len(ops) >= 12 and re.fullmatch(r"Peek Deck [1-9]", ops[-12])
                and ops[-11].startswith("ChooseCardsFromTargets 0 2 ")
                and ops[-10:] == ["SaveTargets", "RevealTargets", "SetXValue TargetCount",
                    "If Compare X 2 OrMore", "{", "ChooseCardsFromTargets 1 1 Any",
                    "MoveCard Hand", "TargetLocation Revealed", "NarrowTargets FaceUp",
                    "MoveCard Stock"]
                and lines[i+1:i+6] == ["}", "Else", "{", "MoveCard Hand", "}"]):
            block.body.insert(i+5, "PutTheRestIntoTheWaitingRoom")
            return
    if "其余的放置到休息室" not in block.rules_text or "PutTheRestIntoTheWaitingRoom" in block.body:
        return
    lines = [line.strip() for line in block.body]
    if sum(line.startswith("Peek ") for line in lines) != 1:
        return
    for i, line in enumerate(lines):
        if not re.fullmatch(r"Peek Deck [1-9]", line):
            continue
        j = i + 1
        if j < len(lines) and lines[j].startswith("Message "):
            j += 1
        if (lines[j:j+2] == ["ChooseCardsFromTargets 0 1 Any", "MoveCard Hand"]
                and (j+2 == len(lines) or lines[j+2] == "}")):
            block.body.insert(j+2, "PutTheRestIntoTheWaitingRoom")


def expand_card(card: Card, macros: dict, depth: int = 0, *, engine_v2=False) -> None:
    """Expand *Macro(...) calls inside every block body (in place)."""
    if depth > 5 or not macros:
        return
    new_blocks = []
    supported = MACROS_BY_CATEGORY.get(card.cat, ())
    calls = [f"*{keyword}" for keyword in card.kws
             if keyword.partition("(")[0] in supported and keyword.partition("(")[0] in macros]
    if calls:
        fields, blocks = _expand_body(calls, macros, depth)
        for line in fields:
            key, _, value = line.strip().partition(" ")
            if key == "Color" and not card.color:
                card.color = value
            elif key == "Trigger" and not card.trigger:
                card.trigger = value
        card.blocks[:0] = blocks
    # Append newly supported printed macros so prior action indices stay stable.
    for keyword in card.kws:
        if (card.cat == "Character" and (engine_v2 or keyword=="Act1RestSelfDrawBrainstorm5")
                and appended_call(keyword, macros)):
            _, blocks = _expand_body(["*" + keyword], macros, depth)
            for block in blocks:
                if keyword == "Act1RestSelfSalvageBrainstorm(Any)":
                    block.body = [s.replace("IsCharacter && HasTrait Any", "IsCharacter")
                                  for s in block.body]
            new_blocks.extend(blocks)
    for b in card.blocks:
        body, extra = _expand_body(b.body, macros, depth)
        b.body = body
        close_private_selection(b)
        lower_single_damage(b)
        new_blocks.extend(extra)
    card.blocks.extend(new_blocks)


def link_detached_grants(card: Card):
    """Link CH-0.7 effects whose granted Auto block follows the parent block."""
    # Some macro expansions append the granted Auto after unrelated printed
    # abilities. Bind only a unique, textless child with matching semantics.
    for parent in card.blocks:
        if parent.label != "Auto" or parent.granted:
            continue
        for index,line in enumerate(parent.body):
            if line.strip() != "GainEffect" or index in parent.grants:
                continue
            inner = [x.strip() for x in parent.body[index+1:index+4]]
            if inner == ["{","Tag EarlyPlayBomb","}"]:
                timing, signature = "OnReversed", ["TargetBattleOpponent", "SetXValue OpponentsLevel",
                                                   "AddToXValue 1"]
            elif (inner[:2] == ["{","}"] and "攻击时" in parent.rules_text
                  and "2次触发判定" in parent.rules_text):
                timing, signature = "OnAttack", ["PayCost 1","{","GainSpecialEffect DoubleTrigger","}"]
            else:
                continue
            candidates = [child for child in card.blocks if child is not parent and
                          child.label=="Auto" and child.arg==timing and not child.granted
                          and not child.rules_text and
                          [s.strip() for s in child.body[:len(signature)]]==signature]
            if len(candidates) != 1:
                parent.body[index] = "UnresolvedGrant " + timing
                for child in candidates:
                    child.granted = True
                continue
            candidates[0].granted = True
            parent.grants[index] = candidates
    link = DETACHED_GRANTS.get(card.id)
    if link is None:
        return
    label, timing, granted_timing = link
    granted = [block for block in card.blocks if block.label == "Auto" and block.arg == granted_timing
               and not block.granted]
    if len(granted) != 1:
        return
    for block in card.blocks:
        if block.label == label and block.arg == timing:
            for index, line in enumerate(block.body):
                if line.strip() == "GainEffect" and index not in block.grants:
                    granted[0].granted = True
                    block.grants[index] = granted
                    return


def _expand_body(body: list[str], macros: dict, depth: int) -> tuple[list[str], list[Block]]:
    if depth > 5:
        return body, []
    out: list[str] = []
    extra: list[Block] = []
    i = 0
    while i < len(body):
        line = body[i]
        m = MACRO_RE.match(line.strip())
        if not m:
            out.append(line)
            i += 1
            continue
        name = m.group(1)
        args = [a.strip() for a in (m.group(2) or "").split(",")] if (m.group(2) or "").strip() else []
        if name not in macros:
            out.append(line)
            i += 1
            continue
        params, tpl = macros[name]
        expanded = _subst(tpl, params, args)
        # Keep the macro inside its grant. Hoisting here turns a temporary
        # effect on a selected recipient into a permanent one on the source.
        if (name in ("HexProof", "HandEncore") and [x.strip() for x in out[-2:]] == ["GainEffect", "{"]
                and not args):
            out.extend(x for x in expanded if x.strip())
            i += 1
            continue
        # split embedded trigger blocks out of the expansion
        j = 0
        while j < len(expanded):
            s = expanded[j].strip()
            if s.startswith(TRIGGER_PREFIXES):
                label, _, arg = s.partition(":")
                k = j + 1
                while k < len(expanded) and expanded[k].strip() != "{":
                    k += 1
                if k >= len(expanded):
                    break
                depth_b = 0
                end = k
                for t in range(k, len(expanded)):
                    if expanded[t].strip() == "{":
                        depth_b += 1
                    elif expanded[t].strip() == "}":
                        depth_b -= 1
                        if depth_b == 0:
                            end = t
                            break
                inner = expanded[k + 1:end]
                sub_body, sub_extra = _expand_body(inner, macros, depth + 1)
                block = Block(label.split(":")[0].strip(), arg.strip(), sub_body)
                j = effect_metadata(expanded, end + 1, block)
                extra.append(block)
                extra.extend(sub_extra)
                continue
            sub_body, sub_extra = _expand_body([expanded[j]], macros, depth + 1)
            out.extend(sub_body)
            extra.extend(sub_extra)
            j += 1
        i += 1
    return out, extra


class CardDB:
    def __init__(self, cards_root: Path, *, engine_v2=False):
        self.engine_v2 = engine_v2
        self.cards: dict[str, Card] = {}
        self.macros = {}
        for cand in (cards_root.parent / "CommonEffects.txt",
                     cards_root / "CommonEffects.txt",
                     cards_root.parent / "CommonEffects(copy).txt",
                     cards_root / "CommonEffects(copy).txt"):
            if cand.exists():
                self.macros = parse_macros(cand)
                break
        self._artwork = cards_root.parent / "AlternateArtwork"
        self._prints: dict[str, Card] = {}
        self._load(cards_root)

    def _load(self, cards_root: Path) -> None:
        for series in sorted(p for p in cards_root.iterdir() if p.is_dir()):
            datas = []
            flat = series / "CardData.txt"
            if flat.exists():
                datas.append(flat)
            for sub in sorted(p for p in series.iterdir() if p.is_dir()):
                f = sub / "CardData.txt"
                if f.exists():
                    datas.append(f)
            for f in datas:
                for c in parse_carddata(f):
                    if c.id not in self.cards:
                        expand_card(c, self.macros, engine_v2=self.engine_v2)
                        extract_nested_blocks(c)
                        link_detached_grants(c)
                        # CH-0.7 also describes Backup as an executable Act_Backup.
                        # Bind only the reviewed simple stock/power contract.
                        if c.id == "STS/W140-011" and c.cost == 1 and not c.backup_power:
                            backups = [b for b in c.blocks if b.label == "Act_Backup"]
                            if (len(backups) == 1 and not backups[0].granted
                                    and not backups[0].activation_requirement and backups[0].arg == "1"
                                    and [s.strip() for s in backups[0].body] ==
                                    ["TargetMyCharacterInBattle", "GainPower 2000"]):
                                c.backup_power = 2000
                        self.cards[c.id] = c

    def __len__(self) -> int:
        return len(self.cards)

    def _build_index(self) -> None:
        # Normalized lookup: decks reference ids with case/serial-suffix variants
        # (RZ/SE35-E08f -> RZ/SE35-E08), so resolve those in O(1) instead of
        # scanning all 43k cards on every miss (that dominated GameState setup).
        self._by_norm: dict[str, Card] = {}
        self._by_base: dict[str, Card] = {}
        self._missing: dict[str, Card] = {}
        for k, v in self.cards.items():
            n = k.upper()
            self._by_norm.setdefault(n, v)
        for n, v in self._by_norm.items():
            self._by_base.setdefault(n.rstrip("SFR"), v)

    def get(self, cid: str) -> Card:
        c = self.cards.get(cid)
        if c is not None:
            return c
        if not hasattr(self, "_by_norm"):
            self._build_index()
        n = cid.upper()
        c = self._by_norm.get(n)
        if c is not None:
            return c
        # CardLibrary.ReadExtraRarities copies the definition but retains
        # the artwork suffix on the new ID. Never transfer an ACT binding.
        if cid in self._prints:
            return self._prints[cid]
        match = re.fullmatch(r"([A-Za-z0-9]+)/([A-Za-z0-9]+)-([A-Za-z]*[0-9]+)([a-z])", cid)
        if match:
            series, box, number, suffix = match.groups()
            base = self.cards.get(cid[:-1])
            if base is not None:
                stem = f"{series}_{box}_{number}".lower()
                folder = self._artwork / box
                # ReadExtraRarities removes all trailing letters for the base,
                # then appends only the final letter (e.g. 022ofr -> 022r).
                if any(path.is_file() and path.suffix in (".png", ".jpg")
                       and re.fullmatch(re.escape(stem) + r"[a-zA-Z]*" + suffix, path.stem)
                       for path in folder.glob(stem + "*" + suffix + ".*")):
                    self._prints[cid] = replace(base, id=cid)
                    return self._prints[cid]
        c = self._by_base.get(n.rstrip("SFR"))
        if c is not None:
            return c
        c = self._missing.get(cid)
        if c is None:
            c = Card(id=cid)
            self._missing[cid] = c
        return c

    def load_deck(self, deck_txt: Path) -> list[str]:
        return [ln.strip() for ln in deck_txt.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1])
    db = CardDB(root)
    print(f"cards parsed: {len(db)}")
    for cid in ["RZ/S55-E061", "RZ/S55-E062", "RZ/SE35-E02"]:
        c = db.get(cid)
        print(c, "blocks:", c.blocks[:3], "text:", c.text[:20])
    n_blocks = sum(len(c.blocks) for c in db.cards.values())
    print(f"total effect blocks: {n_blocks}")
