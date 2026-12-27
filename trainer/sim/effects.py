"""Effect DSL interpreter (subset).

Semantics are ported from Assets/Scripts/DeckCard_EffectResolution.cs.
Unknown commands are logged as unsupported rather than crashing.
"""
from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from operator import eq, ge, gt, le, lt

from cards import SOUL_ICONS

from state import CardInst, PlayerState, Pos, STAGE_ORDER, Zone


class CostStatus(Enum):
    VALID = "VALID"
    INSUFFICIENT = "INSUFFICIENT"
    UNSUPPORTED = "UNSUPPORTED"


@dataclass(frozen=True)
class CostPlanResult:
    status: CostStatus
    stock: int = 0
    plan: tuple = ()
    reason: str = ""

    @property
    def is_valid(self) -> bool:
        return self.status is CostStatus.VALID

LOCATIONS = {
    "deck": "deck", "hand": "hand", "clock": "clock", "level": "level",
    "stock": "stock", "waitingroom": "wr", "wr": "wr", "memory": "memory",
    "climax": "climax", "climaxzone": "climax", "stage": "stage",
    "centerstage": "center", "backstage": "back",
}
COMPARISONS = {"Exactly": eq, "Equal": eq, "OrMore": ge, "OrHigher": ge,
               "OrLess": le, "OrLower": le, "LessThan": lt, "GreaterThan": gt}
COUNT_ZONES = {"CardsInHand": "hand", "CardsInStock": "stock", "CardsInDeck": "deck",
               "CardsInMemory": "memory", "CardsInClock": "clock", "CardsInWaitingRoom": "wr"}
STATIC_FLAGS = {"CanAttackBackstage": "attack_backstage",
                "CannotStand": "cannot_stand", "CannotAttack": "cannot_attack",
                "IgnoreColorRequirement": "ignore_color", "NoBackupOnAttack": "no_backup",
                "NoEventsOnAttack": "no_events",
                "CannotBeChosen": "cannot_be_chosen", "ReceiveNoDamageFromAutoEffects": "no_auto_damage",
                "CannotMove": "cannot_move", "FreeSideAttack": "free_side_attack",
                "CannotSideAttack": "cannot_side_attack", "GreatPerformance": "great_performance",
                "CannotUseOwnAct": "cannot_use_own_act"}


class _UnknownCondition:
    """Sentinel for an unimplemented condition clause; never coerced to bool."""
    def __bool__(self):
        raise TypeError("UNKNOWN condition cannot be coerced to bool")

    def __repr__(self):
        return "UNKNOWN"


UNKNOWN = _UnknownCondition()


@lru_cache(maxsize=4096)
def condition_parts(clause: str):
    parts = []
    for part in map(str.strip, clause.split("&&")):
        selector = part.removeprefix("Not ").partition(" ")[0]
        if (parts and parts[-1].removeprefix("Not ").startswith("StageContains")
                and selector in ("NameContains", "NameEquals", "HasTrait", "HasCategory",
                                 "IsCharacter", "IsClimax", "HasTrigger", "Level")):
            parts[-1] += " && " + part
        elif part:
            parts.append(part)
    return tuple((part.startswith("Not "), plain, tuple(plain.split()))
                 for part in parts for plain in (part.removeprefix("Not ").strip(),))


@lru_cache(maxsize=1024)
def stage_condition(part: str):
    match = re.fullmatch(r"\S+ (\d+)( Other)?(?: (?:&& )?(.*))?", part)
    if match:
        amount, other, selector = match.groups()
        return int(amount), bool(other), selector or ""
    return None


def stage_only_condition(clause: str) -> bool:
    if any(separator in clause for separator in (" || ", " ||| ", " &&& ")):
        return False
    for _, part, words in condition_parts(clause):
        if not words:
            continue
        head = words[0]
        if head in ("StageContains", "StageContainsOrLess"):
            parsed = stage_condition(part)
            if parsed is None or not stage_only_condition(parsed[2]):
                return False
        elif head not in ("Other", "Self", "MyTurn", "OpponentsTurn", "HasTrait", "NameContains",
                          "NameEquals", "Climax", "IsCharacter", "IsClimax", "OnStage", "HasTrigger"):
            return False
    return True


@lru_cache(maxsize=4096)
def stage_only_continuous(body: tuple[str, ...]) -> bool:
    for line in body:
        cmd, _, rest = line.strip().partition(" ")
        if cmd in ("If", "IfOther", "IfSelf", "IfOwner", "IfTarget", "IfNot"):
            if not stage_only_condition(rest):
                return False
        elif cmd not in ("", "{", "}", "Text", "GainPower", "GainPowerAll", "GainSoul",
                         "GainLevel", "LoseLevel", "LoseSoul", "GainEffect", "GainSpecialEffect"):
            return False
    return True


def reorder_cards(cards, keys, targets, swaps):
    """Apply identity swaps in order on a copy. An empty list keeps the order."""
    if not isinstance(swaps, list):
        raise ValueError("invalid reorder request")
    order, result = list(keys), list(cards)
    for pair in swaps:
        if (not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
                or any(type(uid) is not int or uid not in targets for uid in pair)):
            raise ValueError("invalid reorder request")
        i, j = map(order.index, pair)
        order[i], order[j] = order[j], order[i]
        result[i], result[j] = result[j], result[i]
    return result


def bond_names(arg):
    names = tuple(name.strip() for name in arg.split("|"))
    return names if all(name and not re.search(r"[&;{}]", name) for name in names) else ()


class Ctx:
    def __init__(self, source: CardInst | None, owner: PlayerState):
        self.source = source
        self.owner = owner
        self.other = None
        self.grants = {}
        self.until_opponents_turn = False
        self._targets: list[CardInst] = []
        self.targets_assigned = False
        self.continuous_recipients: tuple[CardInst, ...] = ()
        self.resonated = False
        self.revealed: list[CardInst] = []
        # Only an explicitly located top/bottom can convey a deck offset.
        self.located = {}
        self.brainstormed: list[CardInst] = []
        self.saved: list[CardInst] = []
        self.payment_markers = []
        self.stage_departures: list[tuple[CardInst, Zone]] = []
        self.x = 0
        self.brainstormed_climaxes = 0
        self.answer = None
        self.yes_no = None  # CyberWS keeps yesNoAnswer separate from multipleChoiceAnswer.
        self.message = ""
        self.unsupported: list[str] = []
        self.unknown_conditions: list[str] = []
        self.unknown_control_flows: list[str] = []
        self.from_auto = False
        self.usage_key = None

    @property
    def targets(self) -> list[CardInst]:
        return self._targets

    @targets.setter
    def targets(self, value: list[CardInst]) -> None:
        self._targets = value
        self.targets_assigned = True


class EffectRuntime:
    def __init__(self, engine):
        self.eng = engine
        self.gs = engine.gs

    # ------------------------------------------------------------------
    def zone_of(self, owner: PlayerState, loc: str):
        loc = loc.lower()
        if loc.startswith("opponent") and loc.removeprefix("opponent") in LOCATIONS:
            owner = self.gs.players[1 - owner.idx]
            loc = loc.removeprefix("opponent")
        key = LOCATIONS.get(loc)
        if key is None:
            return None
        if key == "stage":
            return [c for c in owner.all_stage_cards()]
        if key == "level":
            return owner.level_zone
        if key == "center":
            return list(owner.center_stage())
        if key == "back":
            return list(owner.back_stage())
        if key == "deck":
            return owner.deck
        return getattr(owner, key, None)

    def owned_cards(self, owner: PlayerState, loc: str) -> list[CardInst]:
        if loc.lower() == "anystage":
            return [c for p in (owner, self.gs.players[1-owner.idx]) for c in p.all_stage_cards()]
        if loc.lower() == "inbattle":
            return [card for card in (self.eng.attacking, self.eng.battle_defender)
                    if card is not None and card.owner == owner.idx and card.on_stage]
        z = self.zone_of(owner, loc)
        if isinstance(z, list):
            return z
        if z is None:
            return []
        return z.cards

    # ------------------------------------------------------------------
    def _eval_and(self, parts, ctx: Ctx, target: CardInst | None):
        saw_unknown = False
        for part in parts:
            res = self.cond_eval(part, ctx, target)
            if res is False:
                return False
            if res is UNKNOWN:
                saw_unknown = True
        return UNKNOWN if saw_unknown else True

    def _eval_or(self, parts, ctx: Ctx, target: CardInst | None):
        saw_unknown = False
        for part in parts:
            res = self.cond_eval(part, ctx, target)
            if res is True:
                return True
            if res is UNKNOWN:
                saw_unknown = True
        return UNKNOWN if saw_unknown else False

    def cond_eval(self, clause: str, ctx: Ctx, target: CardInst | None = None):
        """Three-valued condition evaluator: returns True, False, or UNKNOWN."""
        clause = clause.strip()
        if not clause:
            return True
        if clause in ("Yes",):
            return bool(ctx.yes_no)
        if clause in ("No",):
            return not ctx.yes_no
        if clause.startswith("IfOwner "):
            return self.cond_eval(clause[8:], ctx, ctx.source)
        clause = clause.removeprefix("If ")
        if " &&& " in clause:
            return self._eval_and(clause.split(" &&& "), ctx, target)
        if " ||| " in clause:
            return self._eval_or(clause.split(" ||| "), ctx, target)
        if " || " in clause:
            return self._eval_or(clause.split(" || "), ctx, target)
        saw_unknown = False
        for neg, part, words in condition_parts(clause):
            if not words:
                continue
            ok = True
            head = words[0]
            if head in ("Other", "Self"):
                ok = (target is not None and (target is not ctx.source)) if head == "Other" else (target is ctx.source)
            elif head == "Any":
                ok = True
            elif head == "HasTarget":
                ok = bool(ctx.targets)
            elif head == "HasMarker":
                ok = target is not None and target.marker_count > 0
            elif head == "HasSpecificMarker":
                names = [n.strip() for n in part.partition(" ")[2].split("|") if n.strip()]
                ok = (target is not None and target.markers is not None
                      and any(m.card.name in names for m in target.markers.cards))
            elif head == "HasTempLabel":
                ok = target is not None and target.temp_labels.get(part.partition(" ")[2]) == self.gs.turn_no
            elif head == "Answer" and len(words) == 2:
                ok = ctx.answer is not None and int(ctx.answer) == self._int(words[1], -1)
            elif head == "With" and target is not None:
                tag = part.partition(" ")[2].casefold()
                text = re.sub(r'<[^>]+>|「[^」]*」|『[^』]*』|"[^"]*"', "", target.card.text)
                # Full printed clauses may themselves quote the affected names.
                # Keyword searches must still ignore incidental quoted text.
                if target.zone is ctx.owner.memory and not target.face_up:
                    ok = False
                elif "「" in tag and "」" in tag:
                    ok = tag in re.sub(r"<[^>]+>", "", target.card.text).casefold()
                else:
                    ok = bool(tag) and tag in text.casefold()
            elif head == "AllYourCharacters":
                stage = list(ctx.owner.all_stage_cards())
                if not stage:
                    ok = False
                else:
                    sub = part.partition(" ")[2]
                    sub_unk = False
                    ok = True
                    for card in stage:
                        r = self.cond_eval(sub, ctx, card)
                        if r is False:
                            ok = False
                            break
                        if r is UNKNOWN:
                            sub_unk = True
                    if ok is True and sub_unk:
                        ok = UNKNOWN
            elif head == "MyCard":
                ok = target is not None and target.owner == ctx.owner.idx
            elif head == "CardNamePlayedThisTurn":
                names = part.partition(" ")[2].split("|")
                ok = any(name.strip() in ctx.owner.played_names for name in names)
            elif head in ("LocationContains", "LocationContainsOrLess") and len(words) >= 3 and words[2].isdigit():
                loc, _, requirement = part.split(maxsplit=1)[1].partition(" ")
                _, _, selector = requirement.partition(" ")
                if selector.startswith("NameEquals ") and selector.endswith(" OrMore"):
                    selector = selector.removesuffix(" OrMore")
                matched_cards = 0
                sub_unk = False
                for c in self.owned_cards(ctx.owner, loc):
                    r = self.cond_eval(selector, ctx, c)
                    if r is True:
                        matched_cards += 1
                    elif r is UNKNOWN:
                        sub_unk = True
                if sub_unk:
                    ok = UNKNOWN
                else:
                    ok = matched_cards >= int(words[2]) if head == "LocationContains" else matched_cards <= int(words[2])
            elif head == "MyTurn":
                ok = self.gs.turn == ctx.owner.idx
            elif head == "OpponentsTurn":
                ok = self.gs.turn != ctx.owner.idx
            elif head == "PlayedThisTurn":
                ok = ctx.source is not None and ctx.source.played_from_hand_turn == self.gs.turn_no
            elif head == "InBattle":
                ok = (target is not None and target.on_stage and self.eng.attacking is not None
                      and target in (self.eng.attacking, self.eng.battle_defender))
            elif head == "Phase" and len(words) == 2:
                ok = self.gs.phase.casefold() == words[1].casefold()
            elif head == "HasTrait":
                traits = [t.strip() for t in part.partition(" ")[2].split("|") if t.strip()]
                ok = target is not None and any(t in target.card.traits for t in traits)
            elif head == "NameContains":
                names = [n.strip() for n in part.partition(" ")[2].split("|") if n.strip()]
                ok = target is not None and any(n in target.card.name for n in names)
            elif head == "NameEquals":
                names = part.partition(" ")[2].split("|")
                ok = target is not None and target.card.name in (name.strip() for name in names)
            elif head in ("StageContains", "StageContainsOrLess"):
                parsed = stage_condition(part)
                if parsed is None:
                    return False
                n, other, selector = parsed
                at_least = head == "StageContains"
                threshold = n if at_least else n + 1
                matched = 0
                sub_unk = False
                if threshold:
                    for c in ctx.owner.all_stage_cards():
                        if not other or c is not ctx.source:
                            r = self.cond_eval(selector, ctx, c)
                            if r is True:
                                matched += 1
                                if matched == threshold:
                                    break
                            elif r is UNKNOWN:
                                sub_unk = True
                if sub_unk and matched < threshold:
                    ok = UNKNOWN
                else:
                    reached = matched >= threshold
                    ok = reached if at_least else not reached
            elif head == "InSavedTargets":
                ok = target is not None and target in ctx.saved
            elif head == "TargetsContain" and len(words) >= 3 and words[1].isdecimal():
                need = int(words[1])
                sel = part.split(None, 2)[2]
                matched = 0
                sub_unk = False
                for c in ctx.targets:
                    r = self.cond_eval(sel, ctx, c)
                    if r is True:
                        matched += 1
                        if matched >= need:
                            break
                    elif r is UNKNOWN:
                        sub_unk = True
                ok = UNKNOWN if (sub_unk and matched < need) else (matched >= need)
            elif head == "Climax":
                cx = ctx.owner.climax.top
                ok = cx is not None and cx.card.name == part.partition(" ")[2]
            elif head in ("IsCharacter", "IsClimax", "IsEvent", "OnStage", "FaceUp"):
                ok = target is not None and {
                    "IsCharacter": target.is_character,
                    "IsClimax": target.is_climax,
                    "IsEvent": target.is_event,
                    "OnStage": target.on_stage,
                    "FaceUp": target.face_up,
                }[head]
            elif head == "InLocation":
                zone = self.zone_of(ctx.owner, words[1]) if len(words) > 1 else None
                ok = target is not None and (
                    target in zone if isinstance(zone, list) else zone is not None and target.zone is zone)
            elif head == "CardPosition" and len(words) == 2:
                ok = target is not None and target.on_stage and target.pos == words[1]
            elif head == "HasTrigger":
                trig = part.split()[1] if len(part.split()) > 1 else ""
                icons = self.eng.trigger_icons(target) if target is not None else []
                ok = (trig in icons
                      or (trig == "Soul" and any(icon in SOUL_ICONS for icon in icons))
                      or (trig == "DoubleSoul" and icons.count("Soul") >= 2))
            elif head == "CanBeChosen":
                ok = target is not None and (
                    target.owner == ctx.owner.idx or not target.on_stage or not target.bonus("cannot_be_chosen")
                )
            elif head == "ChoiceTarget":
                ok = target is not None and (target.static_bonus.get("choice_target", False)
                                             or target.is_character and self.cond("HasTrigger Soul", ctx, target))
            elif head == "Level":
                ok = target is not None and target.card.level == int(words[1])
            elif head == "HasCategory":
                ok = target is not None and target.card.cat == words[1]
            elif head in ("ColorIs", "IsColor") and len(words) >= 2:
                ok = target is not None and target.card.color[:1].upper() == words[1][:1].upper()
            elif head == "Compare" and len(words) == 4 and words[3] in COMPARISONS:
                lhs, rhs = (self._value(word, ctx, target) for word in words[1:3])
                missing_relative_target = target is None and any(word.startswith("ThatCards") for word in words[1:3])
                if lhs is None or rhs is None:
                    if missing_relative_target:
                        ok = False
                    else:
                        ok = UNKNOWN
                        ctx.unknown_conditions.append(part)
                        if self.eng.rule_audit is not None:
                            self.eng.rule_audit[f"{ctx.source.id if ctx.source else '?'} condition: {part}"] += 1
                else:
                    ok = COMPARISONS[words[3]](lhs, rhs)
            else:
                ok = UNKNOWN
                ctx.unknown_conditions.append(part)
                if self.eng.rule_audit is not None:
                    self.eng.rule_audit[f"{ctx.source.id if ctx.source else '?'} condition: {head}"] += 1
            if ok is UNKNOWN:
                saw_unknown = True
                continue
            if neg:
                ok = not ok
            if not ok:
                return False
        return UNKNOWN if saw_unknown else True

    def cond(self, clause: str, ctx: Ctx, target: CardInst | None = None) -> bool:
        """Boolean compatibility wrapper: UNKNOWN is never treated as True."""
        res = self.cond_eval(clause, ctx, target)
        self._last_cond_unknown = res is UNKNOWN
        return res is True

    def _value(self, word: str, ctx: Ctx, target: CardInst | None = None):
        if word.lstrip("-").isdigit():
            return int(word)
        if word in COUNT_ZONES:
            return ctx.owner.zones[COUNT_ZONES[word]].size
        # Archived simulator continuations predate the mill-level accumulator.
        if word == "TotalLevel" and getattr(self.eng, "general_acts", True):
            return sum(0 if c.is_climax else c.level() for c in ctx.targets)
        if word == "TurnNumber":
            return self.gs.turn_no
        if word == "Experience":
            return self.eng.experience_total(ctx.owner)
        if word == "TargetCardsLevel":
            return ctx.targets[0].level() if ctx.targets else 0
        if word in ("ThatCardsLevel", "ThatCardsCost", "ThatCardsPower") and target is not None:
            return {"ThatCardsLevel": target.level, "ThatCardsCost": target.cost,
                    "ThatCardsPower": target.power}[word]()
        if word == "MarkersUnderThis" and ctx.source is not None:
            return ctx.source.marker_count
        if word in ("ClimaxInWaitingRoom", "ClimaxesInWaitingRoom"):
            return ctx.owner.wr.count_climax()
        if word == "OpponentsLevel":
            return self.gs.players[1 - ctx.owner.idx].level
        if word == "CardsInOpponentsMemory":
            return self.gs.players[1 - ctx.owner.idx].memory.size
        if word == "CardsInOpponentsStock":
            return self.gs.players[1 - ctx.owner.idx].stock.size
        if word == "Answer":
            return ctx.answer
        return {"X": ctx.x, "TargetCount": len(ctx.targets), "MyLevel": ctx.owner.level,
                "BrainstormedClimax": ctx.brainstormed_climaxes}.get(word)

    # ------------------------------------------------------------------
    def run(self, body: list[str], source: CardInst | None, owner: PlayerState,
            targets: list[CardInst] | None = None, optional: bool = True,
            mode: str = "active", grants=None, other=None, from_auto=False, usage_key=None, payment=None,
            encore_queue=None):
        ctx = Ctx(source, owner)
        if any(line.strip().startswith("UnresolvedGrant ") for line in body):
            raise ValueError("unsupported_target: ambiguous detached Auto")
        # Validate selector syntax before any preceding optional payment.
        if any(line.strip().split(" ", 1)[0] == "Bond" and
               not bond_names(line.strip().partition(" ")[2]) for line in body):
            raise ValueError("unsupported_target: Bond")
        if any(line.strip().startswith(("ManualTimingTrigger ", "OpponentManualTimingTrigger "))
               for line in body):
            raise ValueError("unsupported_timing: unbound manual trigger")
        if payment is not None:
            ctx.stage_departures.extend(payment.stage_departures)
            ctx.payment_markers.extend(payment.payment_markers)
        ctx.from_auto = from_auto
        ctx.usage_key = usage_key
        if targets:
            ctx.targets = list(targets)
            if mode == "static":
                ctx.continuous_recipients = tuple(targets)
            if targets[0] is not source:
                ctx.other = targets[0]
        if other is not None:
            ctx.other = other
        if grants:
            ctx.grants = grants
        try:
            yield from self._exec(body, 0, len(body), ctx, mode)
        finally:
            # Release only this effect's unresolved scry cards. The enclosing
            # event, damage and trigger transactions manage their own zones.
            if self.gs.game_over:
                for card in reversed(ctx.revealed):
                    if card.zone is self.gs.effect_zone:
                        self.gs.move(card, self.gs.players[card.owner].wr, face_up=True)
                ctx.revealed.clear()
            elif (self.eng.rule_audit is not None and
                  any(card.zone is self.gs.effect_zone for card in ctx.revealed)):
                # This context has exited (including generator.close). Preserve
                # the unresolved cards as evidence instead of guessing a zone.
                self.eng.rule_audit["effect command: unresolved private selection"] += 1
            pending = getattr(self.gs, "free_targets", {})
            for card, (scope, _) in list(pending.items()):
                if scope is ctx:
                    del pending[card]
        if self.eng.rule_audit is not None:
            for line in ctx.unsupported:
                label = line if line.startswith("GainSpecialEffect ") else line.partition(" ")[0]
                self.eng.rule_audit[f"{source.id if source else '?'} command: {label}"] += 1
        # Finish the paying effect before resolving AUTO abilities of departing cards.
        self.gs.marker_departures.extend(ctx.payment_markers)
        for card, slot in ctx.stage_departures:
            if self.gs.game_over:
                break
            yield from self.eng.stage_waiting_triggers(card)
            if encore_queue is None:
                yield from self.eng.offer_encore(card, slot)
            else:
                encore_queue.append((card, slot))
        return ctx

    def _exec(self, lines, i, end, ctx: Ctx, mode):
        # Each command is a new operation. A running command (notably a
        # damage packet) owns its own settlement and cleanup before returning.
        while i < end and not self.gs.game_over:
            raw = lines[i]
            line = raw.strip()
            i += 1
            if not line or line in ("{", "}") or line.startswith("//"):
                continue
            if hasattr(self, "command"):
                self.command(i - 1)
            cmd, _, rest = line.partition(" ")
            rest = rest.strip()

            if cmd == "ChooseCardFromTargets" and rest == "0 1 Any":
                cmd = "ChooseCardsFromTargets"
            if cmd in ("If", "IfOther", "IfSelf", "IfTarget", "IfThatCard", "IfNot"):
                target = (ctx.source if cmd == "IfSelf" or (cmd == "If" and rest.startswith("InLocation "))
                          else (ctx.targets or [None])[0])
                if cmd == "IfOther":
                    target = ctx.other
                self._last_cond_unknown = False
                cond_ok = self.cond(rest, ctx, target)
                j = self._find_block_end(lines, i, end)
                if self._last_cond_unknown:
                    # Never execute either branch on an UNKNOWN condition.
                    i = j + 1
                    if i < end and lines[i].strip() == "Else":
                        j = self._find_block_end(lines, i + 1, end)
                        i = j + 1
                    continue
                ok = cond_ok if cmd != "IfNot" else not cond_ok
                if ok:
                    yield from self._exec(lines, i + 1, j, ctx, mode)
                i = j + 1
                if i < end and lines[i].strip() == "Else":
                    j = self._find_block_end(lines, i + 1, end)
                    if not ok and not self.gs.game_over:
                        yield from self._exec(lines, i + 2, j, ctx, mode)
                    i = j + 1
                continue

            if cmd == "Else":
                return

            if cmd == "Question" or cmd == "Question_Obvious":
                if mode == "static":
                    continue
                req = {"t": "yesno", "p": ctx.owner.idx + 1, "amt": 1,
                       "opt": 1, "meta": rest, "effect_source": ctx.source.uid if ctx.source else None}
                ans = yield from self.eng.ask(req)
                ctx.yes_no = bool(ans)
                continue

            if cmd == "AIChoice" and mode == "static":
                continue

            if cmd == "TargetLocation":
                loc = rest.split()[0] if rest else ""
                if loc.lower() in ("revealed","scryarea"):
                    ctx.targets = [c for c in ctx.revealed if c.zone is self.gs.effect_zone]
                elif loc.lower() == "marker":
                    ctx.targets = list(ctx.source.markers.cards) if ctx.source and ctx.source.marker_count else []
                else:
                    ctx.targets = list(self.owned_cards(ctx.owner, loc))
            elif cmd == "TargetMarkersUnderTargets":
                ctx.targets = [marker for host in ctx.targets if host.marker_count for marker in host.markers.cards]
            elif cmd == "TargetBrainstormed":
                ctx.targets = [card for card in ctx.brainstormed if card.zone is ctx.owner.wr]
            elif cmd == "FirstTarget":
                ctx.targets = ctx.targets[:1]
            elif cmd == "ClearTargets" and not rest:
                ctx.targets = []
            elif cmd == "TargetSelf":
                if ctx.source is not None:
                    ctx.targets = [ctx.source]
            elif cmd == "AddSelfToTargets":
                if ctx.source is not None and ctx.source not in ctx.targets:
                    ctx.targets.append(ctx.source)
            elif cmd == "TargetOther":
                ctx.targets = [ctx.other] if ctx.other is not None else []
            elif cmd == "TargetBattleOpponent":
                attacker, defender = self.eng.attacking, self.eng.battle_defender
                other = defender if ctx.source is attacker else attacker if ctx.source is defender else None
                ctx.targets = [other] if other is not None and other.on_stage else []
            elif cmd == "TargetFacing":
                slot = self.gs.stage_slot_of(ctx.source) if ctx.source is not None else None
                opp = self.gs.players[1 - ctx.owner.idx]
                opp_slot = {"left": "right", "mid": "mid", "right": "left"}.get(slot)
                facing = opp.stage[opp_slot].top if (opp_slot and opp.stage[opp_slot].size) else None
                ctx.targets = [facing] if facing is not None else []
            elif cmd == "TargetOpponent":
                if mode == "static":
                    continue
                opp = self.gs.players[1 - ctx.owner.idx]
                ctx.targets = list(opp.all_stage_cards())
            elif cmd == "TargetTop":
                parts = rest.split()
                loc = parts[0] if parts else ""
                n = (self._value(parts[1], ctx) or 0) if len(parts) > 1 else 1
                cards = self.owned_cards(ctx.owner, loc)
                ctx.targets = list(reversed(cards[-n:])) if n > 0 else []
                ctx.located = {c: -i for i, c in enumerate(ctx.targets, 1)}
            elif cmd == "TargetBottom":
                parts = rest.split()
                loc = parts[0] if parts else ""
                n = (self._value(parts[1], ctx) or 0) if len(parts) > 1 else 1
                cards = self.owned_cards(ctx.owner, loc)
                ctx.targets = cards[:n] if n > 0 else []
                ctx.located = {c: i for i, c in enumerate(ctx.targets)}
            elif cmd == "SaveTargets":
                ctx.saved = list(ctx.targets)
            elif cmd == "LoadTargets":
                ctx.targets = list(ctx.saved)
            elif cmd == "AddSavedToCurrentTargets":
                ctx.targets = list(ctx.targets) + [c for c in ctx.saved if c not in ctx.targets]
            elif cmd == "Exchange":
                if mode != "static" and len(ctx.targets) >= 2:
                    a, b = ctx.targets[0], ctx.targets[1]
                    za, zb = self.gs.zone_of(a), self.gs.zone_of(b)
                    if za is not None and zb is not None:
                        self.gs.move(a, zb)
                        self.gs.move(b, za)
            elif cmd == "IfOwner":
                res = self.cond_eval(rest, ctx, ctx.source) if ctx.source is not None else False
                j = self._find_block_end(lines, i, end)
                if res is True:
                    yield from self._exec(lines, i + 1, j, ctx, mode)
                elif res is UNKNOWN:
                    ctx.unknown_conditions.append(rest)
                i = j + 1
                continue
            elif cmd == "MultipleChoiceQuestion":
                if mode == "static":
                    continue
                question, *choices = rest.split("|")
                ans = yield from self.eng.ask({"t": "multi", "p": ctx.owner.idx + 1,
                                               "amt": 1, "meta": question[:60], "choices": choices,
                                               "ids": []})
                ctx.answer = ans[0] if ans else 0
            elif cmd == "ChooseNumber" and mode != "static":
                low, _, high = rest.partition(" ")
                minimum, maximum = self._int(low, 0), self._int(high, 0)
                answer = yield from self.eng.ask({"t": "number", "p": ctx.owner.idx + 1,
                                                  "minimum": minimum, "maximum": maximum})
                ctx.answer = min(maximum, max(minimum, answer)) if isinstance(answer, int) else minimum
            elif cmd == "TargetMyCharacterInBattle":
                ctx.targets = [c for c in (self.eng.attacking, self.gs.battle_opponent)
                               if c is not None and c.owner == ctx.owner.idx and c.on_stage]
            elif cmd == "NarrowTargets":
                target = ctx.targets[0] if ctx.targets else None
                kept = []
                for c in ctx.targets:
                    if self.cond(rest, ctx, c) or target is None:
                        kept.append(c)
                if mode != "static":
                    ctx.targets = kept
            elif cmd == "ReverseTargets":
                kept = set(ctx.targets)
                pool = ([c for c in ctx.revealed if c.zone is self.gs.effect_zone]
                        if rest.strip().lower() == "revealed" else self.owned_cards(ctx.owner, rest))
                ctx.targets = [card for card in pool if card not in kept]
            elif cmd in ("ChooseCharacterFromTargets", "ChooseCharactersFromTargets",
                         "ChooseCharacterFromTargets_Optional", "ChooseCardsFromTargets",
                         "OpponentChooseCardsFromTargets"):
                if mode == "static":
                    continue
                limits = re.match(r"^(\d+) (\d+)(?: (.*))?$", rest)
                lo, hi = (int(limits[1]), int(limits[2])) if limits else (int(not cmd.endswith("_Optional")), 1)
                opts = list(ctx.targets)
                if cmd in ("ChooseCardsFromTargets", "OpponentChooseCardsFromTargets") and limits:
                    opts = [c for c in opts if self.cond(limits[3] or "", ctx, c)]
                chooser = self.gs.players[1 - ctx.owner.idx] if cmd == "OpponentChooseCardsFromTargets" else ctx.owner
                if (cmd == "ChooseCharactersFromTargets" and ctx.source
                        and ctx.source.id == "OSK/S133-035" and (lo, hi) == (0, 2)):
                    ctx.targets = yield from self._optional_group(ctx, opts, hi, cmd)
                elif (cmd == "ChooseCardsFromTargets" and lo == 0 and hi > 1
                        and limits[3] in (None, "Any")):
                    # CyberWS passes a single optional selection with the full
                    # upper bound to ChooseEffectTargets, even with fewer choices.
                    ctx.targets = yield from self._optional_group(ctx, opts, hi, cmd)
                else:
                    ctx.targets = yield from self._choose(ctx, opts, lo, hi, cmd, chooser=chooser)
            elif cmd == "IncreaseMaxHandSize" and mode == "static" and rest.isdigit():
                for c in ctx.targets:
                    c.static_bonus["max_hand"] = c.static_bonus.get("max_hand", 0) + int(rest)
            elif cmd == "GainPower":
                self._numeric(cmd, rest, ctx, mode)
            elif cmd in ("GainLevel", "LoseLevel", "GainSoul", "LoseSoul", "GainPowerAll", "ChangeCost"):
                self._numeric(cmd, rest, ctx, mode)
            elif cmd == "CostOptions":
                if (i >= end or not lines[i].strip().startswith("PayCost ") or
                        len(rest.split("|")) != len(lines[i].strip()[8:].split(" OR "))):
                    ctx.unsupported.append(line)
            elif cmd == "PayCost":
                block = i < end and lines[i].strip() == "{"
                j = self._find_block_end(lines, i, end) if block else i
                paid = False
                if mode != "static":
                    paid = yield from self._pay_effect_cost(rest, ctx, optional=block, defer=True)
                if block:
                    if paid and not self.gs.game_over:
                        yield from self._exec(lines, i + 1, j, ctx, mode)
                    i = j + 1
            elif cmd == "TempLabel" and mode != "static":
                for card in ctx.targets:
                    card.temp_labels[rest] = self.gs.turn_no
            elif cmd == "DrawCard":
                if mode != "static":
                    n = self._int(rest, 1)
                    for _ in range(n):
                        yield from self.eng.draw(ctx.owner)
                        if self.gs.game_over:
                            return
            elif cmd in ("Mill", "MillBottom", "MillOpponent", "OpponentMill",
                         "MillOpponentBottom", "OpponentMillBottom") and mode != "static":
                player = self.gs.players[1 - ctx.owner.idx] if "Opponent" in cmd else ctx.owner
                amount = self._value(rest or "1", ctx)
                ctx.targets = []
                for _ in range(amount or 0):
                    if not player.deck.size:
                        yield from self.eng.refresh(player)
                    if self.gs.game_over or not player.deck.size:
                        return
                    card = player.deck.bottom if cmd.endswith("Bottom") else player.deck.top
                    self.gs.move(card, player.wr, face_up=True)
                    ctx.targets.append(card)
                    if not player.deck.size:
                        yield from self.eng.refresh(player)
                    if self.gs.game_over:
                        return
            elif cmd == "Discard":
                if mode != "static":
                    n = self._int(rest, 1)
                    requirement = rest.partition(" ")[2]
                    choices = [c for c in ctx.owner.hand.cards if self.cond(requirement, ctx, c)]
                    for card in (yield from self._choose(ctx, choices, n, n, "Discard")):
                        self.gs.move(card, ctx.owner.wr)
            elif cmd == "Burn":
                if mode != "static":
                    n = self._value(rest or "1", ctx)
                    opp = self.gs.players[1 - ctx.owner.idx]
                    if n is not None:
                        yield from self.eng.take_damage(opp, n, ctx.source, from_auto=ctx.from_auto)
            elif cmd == "Heal" and mode != "static":
                for _ in range(self._int(rest, 1)):
                    if ctx.owner.clock.size:
                        self.gs.move(ctx.owner.clock.top, ctx.owner.wr, face_up=True)
            elif cmd in ("Stand", "Rest", "Reverse") and mode != "static":
                position = Pos.STAND if cmd == "Stand" else (Pos.REST if cmd == "Rest" else Pos.REVERSE)
                if cmd == "Stand" and not ctx.targets_assigned:
                    pos_targets = [ctx.source] if (ctx.source is not None and ctx.source.on_stage) else []
                else:
                    pos_targets = ctx.targets
                for card in pos_targets:
                    if card.on_stage and card.pos != position:
                        card.pos = position
                        if position == Pos.REVERSE:
                            yield from self.eng.fire("OnReversed", self.gs.players[card.owner], source=card)
                            if self.gs.game_over:
                                return
                            # Reverse by effect has its own opponent timings,
                            # independent of the combat power comparison.
                            if card.owner != ctx.owner.idx and ctx.source is not None:
                                yield from self.eng.fire("OnReverseOpponent", ctx.owner,
                                                         targets=[card], source=ctx.source)
                                if self.gs.game_over:
                                    return
                                yield from self.eng.fire("OnOtherOpponentReversed", ctx.owner,
                                                         targets=[ctx.source], exclude=ctx.source)
                                if self.gs.game_over:
                                    return
            elif cmd == "MoveToOpenPosition" and mode != "static":
                yield from self._move_to_open_position(rest, ctx)
            elif cmd == "Flicker" and mode != "static":
                moved = [(card, card.zone) for card in ctx.targets if card.on_stage]
                for card, _ in moved:
                    self.gs.move(card, self.gs.players[card.owner].memory, face_up=True)
                yield from self.eng.marker_departure_triggers()
                for card, slot in moved:
                    owner = self.gs.players[card.owner]
                    if self.gs.game_over:
                        return
                    if card.zone is owner.memory:
                        incumbent = slot.top
                        if incumbent is not None:
                            self.gs.move(incumbent, owner.wr, face_up=True)
                        self.gs.move(card, slot, face_up=True)
                        card.pos = Pos.STAND
                        if incumbent is not None:
                            yield from self.eng.stage_waiting_triggers(incumbent)
                        if not self.gs.game_over:
                            self.eng.recompute_static()
                            yield from self.eng.stage_entry_triggers(owner, card)
            elif cmd in ("Marker_FaceUp", "Marker_FaceDown", "MarkerTargetsUnderSavedTarget_FaceUp",
                         "MarkerTargetsUnderSavedTarget_FaceDown") and mode != "static":
                host = (ctx.saved[0] if ctx.saved else None) if "SavedTarget" in cmd else ctx.source
                if host is not None and host.on_stage:
                    for marker in ctx.targets:
                        deck = self.gs.players[marker.owner].deck
                        taken_from_deck = marker.zone is deck
                        self.gs.attach_marker(marker, host, face_up=cmd.endswith("FaceUp"))
                        if taken_from_deck and not deck.size:
                            yield from self.eng.refresh(self.gs.players[marker.owner])
                        if self.gs.game_over:
                            return
                    yield from self.eng.marker_departure_triggers()
            elif cmd in ("MoveCard", "MoveCards", "MoveCardToBottom"):
                if mode != "static":
                    loc = rest.split()[0] if rest else "waitingroom"
                    zone = self.zone_of(ctx.owner, loc)
                    for c in list(ctx.targets):
                        owner = self.gs.players[c.owner]
                        destination = owner.wr if c.on_stage and loc.lower() in ("waitingroom", "wr") else zone
                        if isinstance(destination, list):
                            self.gs.move(c, ctx.owner.stage["mid"] if loc.lower() == "stage" else ctx.owner.wr)
                        elif destination is not None:
                            left_deck = c.zone is owner.deck and destination is not owner.deck
                            was_on_stage = c.on_stage
                            previous = c.zone
                            destination = self.gs.move(c, destination)
                            if cmd == "MoveCardToBottom":
                                self.gs.top_to_bottom(destination)
                            if was_on_stage and destination is owner.wr:
                                ctx.stage_departures.append((c, previous))
                                self.eng.recompute_static()
                            if left_deck and not owner.deck.size:
                                yield from self.eng.refresh(owner)
                                if self.gs.game_over:
                                    return
                    yield from self.eng.marker_departure_triggers()
            elif cmd == "SearchLocationForMultipleTargets" and mode != "static":
                if re.fullmatch(r"WaitingRoom 0 X IsCharacter && HasTrait [^&|;{}]+", rest):
                    yield from self._search_impl("SearchLocationForTargets", rest, ctx)
                else:
                    ctx.unsupported.append(line)
            elif cmd in ("SearchDeck", "SearchLocationForTargets", "OpponentSearchLocationForTargets"):
                if mode != "static":
                    yield from self._search_impl(cmd, rest, ctx)
            elif cmd == "PutTheRestIntoTheWaitingRoom":
                owners = {ctx.owner.idx}
                # CH-0.7 drains the scry/flipped stack from its top (last revealed first).
                for card in reversed(ctx.revealed):
                    owners.add(card.owner)
                    if card in self.gs.effect_zone.cards:
                        self.gs.move(card, self.gs.players[card.owner].wr)
                ctx.revealed.clear()
                if mode != "static":
                    for idx in sorted(owners):
                        owner = self.gs.players[idx]
                        if not owner.deck.size:
                            yield from self.eng.refresh(owner)
                        if self.gs.game_over:
                            return
            elif cmd == "RevealUpTo" and mode != "static":
                source, _, count = rest.partition(" ")
                if source.lower() != "deck":
                    continue
                ctx.revealed = []
                for _ in range(self._int(count, 0)):
                    # An open scry area delays refresh until the revealed cards leave it.
                    if ctx.revealed and not ctx.owner.deck.size:
                        break
                    proceed = yield from self.eng.ask({
                        "t": "yesno", "p": ctx.owner.idx + 1, "opt": 1,
                        "meta": "Reveal one more card from the deck?"})
                    if not proceed:
                        break
                    if ctx.owner.deck.size == 0:
                        yield from self.eng.refresh(ctx.owner)
                    if self.gs.game_over or ctx.owner.deck.size == 0:
                        break
                    card = ctx.owner.deck.top
                    self.gs.move(card, self.gs.effect_zone, face_up=True)
                    ctx.revealed.append(card)
                ctx.targets = list(ctx.revealed)
            elif cmd == "PlaceOnStage":
                if mode != "static":
                    yield from self._place_on_stage(rest, ctx)
            elif cmd == "MillUpTo":
                if mode != "static":
                    parts = rest.split()
                    loc = parts[0].lower() if parts and not parts[0].isdecimal() else "deck"
                    cnt_s = parts[1] if len(parts) > 1 else (parts[0] if parts else "0")
                    limit = self._value(cnt_s, ctx) or 0
                    owner = self.gs.players[1 - ctx.owner.idx] if "opponent" in loc else ctx.owner
                    milled = []
                    for _ in range(max(0, limit)):
                        if not owner.deck.size:
                            yield from self.eng.refresh(owner)
                        if not owner.deck.size or self.gs.game_over:
                            break
                        card = owner.deck.top
                        self.gs.move(card, owner.wr, face_up=True)
                        milled.append(card)
                        if not owner.deck.size:
                            yield from self.eng.refresh(owner)
                            if self.gs.game_over:
                                break
                    ctx.targets = milled
            elif cmd == "ForEachTarget":
                j = self._find_block_end(lines, i, end)
                if mode != "static":
                    saved_t = list(ctx.targets)
                    for c in saved_t:
                        if self.gs.game_over:
                            break
                        ctx.targets = [c]
                        yield from self._exec(lines, i + 1, j, ctx, mode)
                    ctx.targets = saved_t
                i = j + 1
            elif cmd == "Revive":
                if mode != "static":
                    yield from self._revive(ctx)
            elif cmd == "Brainstorm":
                if mode != "static":
                    yield from self._brainstorm(rest, ctx)
                    if self.gs.game_over:
                        return
            elif cmd in ("Peek", "PeekTop"):
                loc, _, count = rest.partition(" ")
                if mode != "static":
                    loc = loc.lower()
                    deck_loc = loc.removeprefix("bottomof").removeprefix("topof")
                    limit = self._int(count, 0) if cmd == "Peek" else 1
                    ctx.targets = []
                    if deck_loc not in ("deck", "opponentdeck", "stock", "opponentstock"):
                        ctx.unsupported.append(line)
                        continue
                    deck = self.zone_of(ctx.owner, deck_loc)
                    order = iter(deck.cards) if loc.startswith("bottomof") else reversed(deck.cards)
                    ctx.revealed = [card for _, card in zip(range(limit), order)]
                    for card in ctx.revealed:
                        self.gs.move(card, self.gs.effect_zone, face_up=False)
                        card.peek_viewer = ctx.owner.idx
                    ctx.targets = list(ctx.revealed)
            elif cmd == "EndPeek":
                if mode != "static":
                    for card in reversed(ctx.revealed):
                        if card.zone is self.gs.effect_zone:
                            self.gs.move(card, self.gs.players[card.owner].deck)
                    ctx.revealed.clear()
            elif cmd in ("Reveal", "RevealTargets", "View") and mode != "static":
                private = cmd == "View"
                for card in ctx.targets:
                    deck = self.gs.players[card.owner].deck
                    if card.zone is deck and card in ctx.located:
                        index = ctx.located[card]
                        if deck.cards[index] is not card:
                            raise ValueError("stale revealed deck position")
                        if hasattr(self.gs, "remember_position"):
                            self.gs.remember_position(card, index, ctx.owner.idx if private else None)
                    elif card.zone is self.gs.effect_zone:
                        if not private:
                            card.face_up = True
                        else:
                            card.peek_viewer = ctx.owner.idx
                    elif cmd == "RevealTargets" and (card.zone is deck or ctx.resonated):
                        # A free search exposes these objects, not where they
                        # occurred in the original deck. Keep all unchosen
                        # objects until the effect drains its own reveal pool.
                        self.gs.move(card, self.gs.effect_zone, face_up=True)
                        if card not in ctx.revealed:
                            ctx.revealed.append(card)
            elif cmd in ("Message", "OpponentMessage"):
                pass
            elif cmd == "DontStand":
                for c in ctx.targets:
                    c.dont_stand = True
            elif cmd == "SetXValue":
                ctx.x = self._value(rest, ctx, ctx.targets[0] if ctx.targets else None) or 0
            elif cmd in ("UntilEndOfOpponentsTurn", "UntilEndOfTurn"):
                ctx.until_opponents_turn = cmd == "UntilEndOfOpponentsTurn"
            elif cmd == "TimesPerTurn":
                pass
            elif cmd == "RefundTimesPerTurn":
                if ctx.source is not None and ctx.usage_key in ctx.source.auto_uses:
                    turn, used = ctx.source.auto_uses[ctx.usage_key]
                    ctx.source.auto_uses[ctx.usage_key] = (turn, max(0, used - 1))
            elif cmd == "GainEffect":
                expiry = self._expiry(ctx)
                for block in ctx.grants.get(i - 1, ()):
                    for c in ctx.targets:
                        if mode == "static":
                            granted = block
                            if block.uses_per_turn and ctx.source is not None:
                                granted = next((instance for source, generation, template, instance
                                                in c.static_grant_instances
                                                if source is ctx.source and generation == source.grant_generation
                                                and template is block), None)
                                if granted is None:
                                    granted = deepcopy(block)
                                    c.static_grant_instances.append((ctx.source, ctx.source.grant_generation,
                                                                     block, granted))
                            c.static_grants.append(granted)
                        else:
                            granted = deepcopy(block)
                            # Static definition and public slot only. Never export physical UIDs.
                            if ctx.source and ctx.source.on_stage:
                                granted.public_origin = (ctx.source.id, self.gs.stage_slot_of(ctx.source))
                            c.timed_grants.append((granted, expiry))
                            if getattr(self.eng, "ability_trace", None) is not None:
                                self.eng.ability_trace.append(dict(player=c.owner,card=c.id,uid=c.uid,
                                    grant=block.label,expiry=expiry,turn=self.gs.turn_no))
                            if block.label == "Cont":
                                self.eng._static_stamp = None
                j = self._find_block_end(lines, i, end)
                i = j + 1
            elif cmd == "GainSpecialEffect":
                if mode == "static" and rest in STATIC_FLAGS:
                    for c in ctx.targets:
                        c.static_bonus[STATIC_FLAGS[rest]] = True
                elif mode != "static" and rest in STATIC_FLAGS:
                    expiry = self._expiry(ctx)
                    for c in ctx.targets:
                        c.timed_bonuses.append((STATIC_FLAGS[rest], 1, expiry))
                elif mode != "static" and rest == "DoubleTrigger" and self.eng.attacking in ctx.targets:
                    self.eng.attack_trigger_checks = max(2, self.eng.attack_trigger_checks)
                else:
                    ctx.unsupported.append(line)
            elif cmd == "GainTriggerIcon" and mode == "static" and rest:
                for c in ctx.targets:
                    c.extra_triggers.append(rest)
            elif cmd == "SelectableWithTriggerIcon" and mode == "static" and rest == "Choice":
                for card in ctx.targets:
                    card.static_bonus["choice_target"] = True
            elif cmd in ("SearchWaitingRoom", "OpponentSearchWaitingRoom"):
                if mode != "static":
                    yield from self._search_impl(cmd, rest, ctx)
            elif cmd == "SearchWaitingRoomForTarget":
                if mode != "static":
                    yield from self._search_impl("SearchLocationForTargets", f"WaitingRoom 0 1 {rest}", ctx)
            elif cmd == "ForcePayCost":
                if mode != "static":
                    self.eng.pay_cost(ctx.owner, self._int(rest, 1))
            elif cmd == "Reorder":
                if mode != "static" and len(ctx.targets) > 1 and ctx.targets[0].zone is ctx.owner.deck:
                    reorder = self._deck_reorder(ctx)
                    if reorder is not None:
                        yield from reorder
            elif cmd in ("Reveal", "RevealTargets", "View", "AIChoice", "AiChoice", "Wait",
                         "Text", "MessageLine", "SetTargets"):
                pass
            elif cmd == "SetXToNumberOfCharacters":
                cnt = 0
                for c in ctx.owner.all_stage_cards():
                    if rest and not self.cond(rest, ctx, c):
                        continue
                    cnt += 1
                ctx.x = cnt
            elif cmd == "MultiplyXValue":
                ctx.x = int(ctx.x) * self._int(rest, 1)
            elif cmd == "ShuffleLocation":
                loc = rest.split()[0] if rest else ""
                z = self.zone_of(ctx.owner, loc)
                if isinstance(z, Zone):
                    self.gs.shuffle(z, self.gs.rng)
            elif cmd == "TriggerCustomEvent" and mode != "static" and rest:
                yield from self.eng.fire("OnCustomEvent " + rest, ctx.owner)
            elif cmd == "ScheduleEffectWithTargets":
                j = self._find_block_end(lines, i, end)
                children = ctx.grants.get(i - 1, ())
                if (mode != "static" and rest == "StartEncorePhase" and len(children) == 1
                        and children[0].label == "Effect" and
                        [s.strip() for s in children[0].body] == [
                            "If InLocation Memory", "{", "IfTarget OnStage", "{", "RememberSlot",
                            "MoveCard Memory", "TargetSelf", "PlaceOnRememberedSlot",
                            "TriggerCustomEvent exch", "}", "}"]):
                    for target in ctx.targets:
                        if target.on_stage and ctx.source.zone is ctx.owner.memory:
                            target.return_exchange = (ctx.source, ctx.source.grant_generation, self.gs.turn_no)
                else:
                    ctx.unsupported.append(line)
                i = j + 1
            elif cmd == "ScheduleEffectForTargets":
                timing = rest.split()[0] if rest else "EndOfMyTurn"
                block = i < end and lines[i].strip() == "{"
                j = self._find_block_end(lines, i, end) if block else i
                if mode != "static":
                    from cards import Block
                    expiry = self.gs.turn_no
                    inline_body = lines[i + 1:j] if block else []
                    granted_blocks = list(ctx.grants.get(i - 1, ()))
                    if not granted_blocks and inline_body:
                        granted_blocks = [Block("Auto", timing, inline_body)]
                    for gb in granted_blocks:
                        sched = Block("Auto", timing, gb.body, grants=gb.grants, granted=True)
                        for c in ctx.targets:
                            c.timed_grants.append((sched, expiry))
                if block:
                    i = j + 1
            elif cmd == "Sunder":
                if mode != "static" and ctx.source is not None and ctx.source.on_stage and ctx.source.markers is not None:
                    names = [n.strip() for n in rest.split("|") if n.strip()]
                    cand = next((m for m in ctx.source.markers.cards if m.card.name in names), None)
                    slot_z = self.gs.zone_of(ctx.source)
                    if cand is not None and slot_z is not None:
                        self.gs.move(cand, slot_z, face_up=True)
                        self.gs.attach_marker(ctx.source, cand, face_up=True)
            elif cmd == "Refresh":
                if mode != "static":
                    for card in list(ctx.owner.wr.cards):
                        self.gs.move(card, ctx.owner.deck)
                    self.gs.shuffle(ctx.owner.deck, self.gs.rng)
            elif cmd == "BlindStock":
                if mode != "static":
                    for _ in range(self._int(rest, 1)):
                        if ctx.owner.deck.size:
                            self.gs.move(ctx.owner.deck.top, ctx.owner.stock)
            elif cmd == "StockSwap":
                if mode != "static":
                    opp = self.gs.players[1 - ctx.owner.idx]
                    n = opp.stock.size
                    for card in list(opp.stock.cards):
                        self.gs.move(card, opp.wr, face_up=True)
                    for _ in range(n):
                        if not opp.deck.size:
                            yield from self.eng.refresh(opp)
                        if not opp.deck.size or self.gs.game_over:
                            break
                        self.gs.move(opp.deck.top, opp.stock, face_up=False)
                        if not opp.deck.size:
                            yield from self.eng.refresh(opp)
                            if self.gs.game_over:
                                break
            elif cmd in ("Repeat", "PerClimax"):
                n = ctx.brainstormed_climaxes if cmd == "PerClimax" else (self._value(rest or "X", ctx) or 0)
                j = self._find_block_end(lines, i, end)
                if n > 20 and self.eng.rule_audit is not None:
                    self.eng.rule_audit[f"safety limit: {cmd}"] += 1
                for _ in range(max(0, min(n, 20))):
                    if self.gs.game_over:
                        break
                    yield from self._exec(lines, i + 1, j, ctx, mode)
                i = j + 1
            elif cmd == "AddToXValue":
                ctx.x += self._value(rest, ctx) or 0
            elif cmd == "ChooseCard":
                if mode != "static" and ctx.targets:
                    ctx.targets = yield from self._choose(ctx, ctx.targets, 0, 1, rest or cmd)
            elif cmd in ("Change", "ChangeRested"):
                # CH-0.7 places the selected card standing in its source's stage slot
                # (or previous_stage_slot if source paid by leaving stage) without slot_place.
                if mode != "static" and ctx.source is not None and ctx.targets:
                    slot = (ctx.source.zone.name if ctx.source.on_stage
                            else ctx.source.previous_stage_slot)
                    if slot in ctx.owner.stage:
                        yield from self._put_on_stage(ctx.targets[0], ctx.owner, slot, rested=cmd=="ChangeRested")
            elif cmd == "BecomeNewBattleOpponent":
                if mode != "static" and ctx.targets:
                    defender = ctx.targets[0]
                    if (self.eng.attacking is None or not defender.on_stage or
                            defender.owner != ctx.owner.idx or ctx.source is None or
                            ctx.source.previous_stage_slot != defender.zone.name):
                        ctx.unsupported.append(line)
                    else:
                        self.eng.battle_defender = defender
            elif cmd == "Bond":
                if mode == "static":
                    raise ValueError("unsupported_timing: Bond")
                names = bond_names(rest)
                pool = [c for c in ctx.owner.wr.cards if c.card.name in names]
                ctx.targets = yield from self._choose(ctx, pool, 1, 1, "Bond")
                for card in ctx.targets:
                    if card.zone is not ctx.owner.wr:
                        raise ValueError("stale Bond target")
                    self.gs.move(card, ctx.owner.hand)
            elif cmd == "Bounce":
                if mode != "static":
                    for card in list(ctx.targets):
                        if card.on_stage:
                            self.gs.move(card, self.gs.players[card.owner].hand)
            else:
                if i < end and lines[i].strip() == "{":
                    ctx.unsupported.append(line)
                    ctx.unknown_control_flows.append(line)
                    if self.eng.rule_audit is not None:
                        self.eng.rule_audit[f"{ctx.source.id if ctx.source else '?'} unknown control flow: {cmd}"] += 1
                    j = self._find_block_end(lines, i, end)
                    i = j + 1
                    if i < end and lines[i].strip() == "Else":
                        j = self._find_block_end(lines, i + 1, end)
                        i = j + 1
                else:
                    ctx.unsupported.append(line)

    def _int(self, rest, default=0):
        try:
            return int(rest.split()[0])
        except (ValueError, IndexError):
            return default

    def _numeric(self, cmd, rest, ctx: Ctx, mode):
        val = self._value(rest.partition(" ")[0], ctx) or 0
        kind = {"GainPower": "power", "GainLevel": "level", "LoseLevel": "level",
                "GainSoul": "soul", "LoseSoul": "soul", "GainPowerAll": "power", "ChangeCost": "cost"}[cmd]
        if cmd.startswith("Lose"):
            val = -val
        if mode == "static":
            for c in ctx.continuous_recipients:
                c.static_bonus[kind] = c.static_bonus.get(kind, 0) + val
        elif mode == "counter" and kind == "power":
            for c in ctx.targets:
                c.counter_power += val
        else:
            expiry = self._expiry(ctx)
            for c in ctx.targets:
                c.timed_bonuses.append((kind, val, expiry))

    def _expiry(self, ctx: Ctx) -> int:
        extra_turn = ctx.until_opponents_turn and self.gs.turn == ctx.owner.idx
        ctx.until_opponents_turn = False
        return self.gs.turn_no + int(extra_turn)

    def _find_block_end(self, lines, i, end):
        depth = 0
        for j in range(i, end):
            s = lines[j].strip()
            if s == "{":
                depth += 1
            elif s == "}":
                depth -= 1
                if depth == 0:
                    return j
        return end - 1

    # ------------------------------------------------------------------
    def _deck_reorder(self, ctx):
        if not self.eng.deck_reorder:
            ctx.unsupported.append("Reorder")
            return
        cards = ctx.owner.deck.cards
        before = [c.uid for c in cards]
        targets = [c.uid for c in ctx.targets]
        n_t = len(targets)
        in_top = n_t > 0 and set(targets) == set(before[-n_t:])
        in_bot = n_t > 0 and set(targets) == set(before[:n_t])
        if len(set(targets)) != n_t or not (in_top or in_bot):
            raise ValueError("invalid reorder targets")
        pairs = [[a, b] for i, a in enumerate(targets) for b in targets[i+1:]]
        swaps = yield from self.eng.ask(dict(t="deck_reorder", p=ctx.owner.idx + 1,
            uids=targets.copy(), ids=[c.id for c in ctx.targets], pairs=pairs, opt=True))
        if self.gs.game_over or before != [c.uid for c in cards]:
            raise ValueError("stale reorder")
        cards[:] = reorder_cards(cards, before, targets, swaps)
        if hasattr(self.gs, "remember_reorder"):
            self.gs.remember_reorder(ctx.owner, targets)

    def _choose(self, ctx, options, minimum, maximum, label, *, chooser=None, refresh_options=None, replay_matches=None):
        chooser = ctx.owner if chooser is None else chooser

        def selectable(cards):
            return [card for card in cards
                    if card.owner == ctx.owner.idx or not card.on_stage or not card.bonus("cannot_be_chosen")]

        pool = selectable(options)
        picked = []
        retry = False
        while pool and len(picked) < maximum:
            optional = len(picked) >= minimum
            if len(pool) == 1 and not optional and not retry:
                picked.append(pool.pop())
                break
            # Keep private continuation metadata off the policy request.
            previous = getattr(self.eng, "_replay_choice", None)
            self.eng._replay_choice = (chooser.idx, tuple(picked), replay_matches, tuple(pool))
            try:
                ans = yield from self.eng.ask({
                    "t": "choose", "p": chooser.idx + 1, "amt": 1, "opt": optional,
                    "meta": label, "ids": [c.id for c in pool], "uids": [c.uid for c in pool],
                    **({"source_uid": ctx.source.uid} if label == "ChooseCardsFromTargets" and ctx.source
                       and (ctx.resonated or ctx.source.id == "BRD/W139-020") else {}),
                })
            finally:
                self.eng._replay_choice = previous
            if ans and (type(ans[0]) is not int or not 0 <= ans[0] < len(pool) or len(ans)!=1):
                raise ValueError("invalid effect target")
            if refresh_options is None:
                if not ans and optional:
                    break
                picked.append(pool.pop(ans[0] if ans else 0))
                continue

            index = ans[0] if ans else None
            selected = pool[index] if type(index) is int and 0 <= index < len(pool) else None
            live = selectable(refresh_options())
            picked = [card for card in picked if card in live]
            optional = len(picked) >= minimum
            current = [card for card in live if card not in picked]
            if selected is not None and selected not in current:
                # The answer refers to the offered instance, not the same index in the new list.
                pool = current
                retry = True
                continue
            retry = False
            if not current or (selected is None and optional):
                break
            selected = selected if selected is not None else current[0]
            picked.append(selected)
            pool = [card for card in current if card is not selected]
        return picked

    def cost_plan(self, spec, ctx) -> CostPlanResult:
        p = ctx.owner
        normalized = spec.replace("DisCard ", "Discard ").replace("Discard 1 Any Send 1", "Discard 1 Any &&& Send 1")
        first, _, rest = normalized.partition(" ")
        stock, extra = (int(first), rest) if first.isdecimal() else (0, normalized)
        # EffectCost.ParseCost consumes Discard 1 Any before a separate self cost.
        for suffix in ("RestSelf", "SendSelf WaitingRoom"):
            if extra == "Discard 1 Any " + suffix:
                extra = "Discard 1 Any &&& " + suffix
                break

        def _unsupported(reason: str) -> CostPlanResult:
            if self.eng.rule_audit is not None:
                key = ctx.source.id if ctx.source else "?"
                self.eng.rule_audit[f"{key} unsupported cost: {spec}"] += 1
            return CostPlanResult(CostStatus.UNSUPPORTED, stock=stock, reason=reason)

        insufficient = stock > p.stock.size
        plan = []
        parts = extra.split(" &&& ") if extra else []
        resonate_reserved = None
        for part in parts:
            if part.startswith("Resonate "):
                card_name = part.split(" ", 1)[1].strip()
                named = next((c for c in p.hand.cards if c.card.name == card_name), None)
                if named is None:
                    insufficient = True
                else:
                    resonate_reserved = named
                break
        for part in parts:
            if part == "Clock":
                if not (p.deck.size or p.wr.size or stock):
                    insufficient = True
                else:
                    plan.append(("clock", [], 0, p.clock))
            elif part == "FlipSelfFaceDown":
                if not ctx.source or ctx.source.zone is not p.memory or not ctx.source.face_up:
                    insufficient = True
                else:
                    plan.append(("flip_memory", [ctx.source], 1, None))
            elif part == "HandClock Any":
                if not p.hand.size:
                    insufficient = True
                else:
                    plan.append(("hand_clock", list(p.hand.cards), 1, p.clock))
            elif part == "RestSelf":
                if ctx.source is None or not ctx.source.on_stage or ctx.source.pos != Pos.STAND:
                    insufficient = True
                else:
                    plan.append(("rest", [ctx.source], 1, None))
            elif part in ("SendSelf Clock", "SendSelf BottomOfDeck"):
                if ctx.source is None or not ctx.source.on_stage:
                    insufficient = True
                elif part == "SendSelf Clock":
                    plan.append(("move", [ctx.source], 1, p.clock))
                else:
                    plan.append(("move_bottom", [ctx.source], 1, p.deck))
            elif part in ("SendSelf Memory", "SendSelf WaitingRoom", "SendSelf Hand", "SendSelf BottomOfStock"):
                if ctx.source is None or not ctx.source.on_stage:
                    insufficient = True
                elif part.endswith("BottomOfStock"):
                    plan.append(("move_bottom", [ctx.source], 1, p.stock))
                else:
                    dest = p.memory if part.endswith("Memory") else (p.hand if part.endswith("Hand") else p.wr)
                    plan.append(("move", [ctx.source], 1, dest))
            elif part == "ShuffleFromWaitingRoom 2 IsCharacter":
                options = [c for c in p.wr.cards if c.is_character]
                if len(options)<2:
                    insufficient = True
                else:
                    plan.append(("shuffle_back", options, 2, p.deck))
            elif part.startswith("SendClimax "):
                loc = part.split(" ", 1)[1].strip()
                destination = self.zone_of(p, loc)
                if not isinstance(destination, Zone):
                    return _unsupported(part)
                if not p.climax.size:
                    insufficient = True
                else:
                    plan.append(("move", [p.climax.top], 1, destination))
            elif part.startswith("Resonate "):
                if resonate_reserved is None:
                    insufficient = True
                else:
                    plan.append(("resonate", [resonate_reserved], 1, p.hand))
            else:
                cost, _, rest = part.partition(" ")
                count, _, selector = rest.partition(" ")
                if not count.isdecimal():
                    return _unsupported(part)
                amount = int(count)
                if cost == "Discard":
                    pool = [c for c in p.hand.cards if c is not resonate_reserved] if resonate_reserved is not None else p.hand.cards
                    destination = p.wr
                elif cost == "Rest":
                    pool = [c for c in p.all_stage_cards() if c.pos == Pos.STAND]
                    destination = None
                elif cost in ("Send", "SendToBottom", "SendFromWaitingRoomToBottom"):
                    loc, _, selector = selector.partition(" ")
                    destination = self.zone_of(p, loc)
                    if not isinstance(destination, Zone):
                        return _unsupported(part)
                    pool = p.wr.cards if cost == "SendFromWaitingRoomToBottom" else list(p.all_stage_cards())
                else:
                    return _unsupported(part)
                options = [card for card in pool if self.cond(selector, ctx, card)]
                if len(options) < amount:
                    insufficient = True
                elif cost == "SendFromWaitingRoomToBottom":
                    # Preflight checks the original pool. PayCost filters the
                    # live waiting room again after earlier costs have moved.
                    plan.append(("bottom", selector, amount, destination))
                elif cost == "Rest":
                    plan.append(("rest", options, amount, None))
                elif cost == "SendToBottom":
                    plan.append(("stage_send_bottom", options, amount, destination))
                else:
                    plan.append(("stage_send" if cost == "Send" else "move", options, amount, destination))
        if insufficient:
            return CostPlanResult(CostStatus.INSUFFICIENT, stock=stock, reason="insufficient_resources")
        return CostPlanResult(CostStatus.VALID, stock=stock, plan=tuple(plan))

    def _pay_effect_cost(self, spec, ctx, optional, *, defer=False):
        if self.gs.game_over:
            return False
        p = ctx.owner
        if " OR " in spec:
            # Only resource alternatives with a complete, distinct plan for each side.
            if spec != "1 OR Clock":
                if self.eng.rule_audit is not None:
                    self.eng.rule_audit[f"unsupported cost: {spec}"] += 1
                return False
            choices = [part for part in spec.split(" OR ") if self.cost_plan(part, ctx).is_valid]
            if not choices:
                return False
            if optional and not (yield from self.eng.ask(dict(t="yesno",p=p.idx+1,opt=1,
                    meta=f"Pay {spec}?",effect_source=ctx.source.uid if ctx.source else None))):
                return False
            selected = 0
            if len(choices)>1:
                answer = yield from self.eng.ask(dict(t="multi",p=p.idx+1,amt=1,
                                                       meta="Payment",choices=choices,ids=[]))
                if (not isinstance(answer,list) or len(answer)!=1 or type(answer[0]) is not int
                        or not 0<=answer[0]<len(choices)):
                    raise ValueError("invalid payment option")
                selected = answer[0]
            spec, optional = choices[selected], False
        costs = self.cost_plan(spec, ctx)
        if not costs.is_valid:
            return False
        if optional and not (yield from self.eng.ask({
            "t": "yesno", "p": p.idx + 1, "opt": 1, "meta": f"Pay {spec}?",
            "effect_source": ctx.source.uid if ctx.source else None,
        })):
            return False
        stock, plan = costs.stock, costs.plan
        self.eng.pay_cost(p, stock)
        reserved = set()
        marker_start = len(self.gs.marker_departures)
        sent_to_waiting = []
        for operation, pool, amount, destination in plan:
            if self.gs.game_over:
                break
            if operation == "resonate":
                self.gs.move(pool[0], self.gs.effect_zone, face_up=True)
                self.gs.move(pool[0], p.hand, face_up=False)
                ctx.resonated = True
                continue
            if operation == "bottom":
                selector = pool
                pool = [card for card in p.wr.cards if self.cond(selector, ctx, card)]
            label = {"hand_clock": "Pay: HandClock", "stage_send": "Pay: StageSend"}.get(
                operation, "Pay: select a card")
            chosen = yield from self._choose(ctx, [card for card in pool if card not in reserved],
                                            amount, amount, label)
            if len(chosen) != amount:
                if self.eng.rule_audit is not None:
                    self.eng.rule_audit[f"partial payment: {operation}"] += 1
                # Keep the transaction invalid in the audit and suppress the body.
                return False
            reserved.update(chosen)
            if operation == "flip_memory":
                chosen[0].face_up = False
                self.gs.stage_revision += 1
                self.eng.recompute_static()
            elif operation == "clock":
                if not p.deck.size:
                    yield from self.eng.refresh(p)
                if p.deck.size and not self.gs.game_over:
                    self.gs.move(p.deck.top, p.clock, face_up=True)
                    if not p.deck.size:
                        yield from self.eng.refresh(p)
            elif operation == "rest":
                for card in chosen:
                    card.pos = Pos.REST
            else:
                for card in chosen:
                    if card.on_stage and destination is p.wr:
                        if defer:
                            ctx.stage_departures.append((card, card.zone))
                        else:
                            sent_to_waiting.append(card)
                    self.gs.move(card, destination, face_up=destination is not p.deck)
                    if operation in ("bottom", "move_bottom", "stage_send_bottom"):
                        self.gs.top_to_bottom(destination)
                if operation == "shuffle_back":
                    self.gs.shuffle(destination, self.gs.rng)
            if self.gs.game_over:
                return True
        if any(destination is p.clock for _, _, _, destination in plan):
            yield from self.eng.level_check(p)
        if defer and ctx.stage_departures:
            # Marker cards leave immediately. Their AUTO waits for the paying effect.
            ctx.payment_markers.extend(self.gs.marker_departures[marker_start:])
            del self.gs.marker_departures[marker_start:]
            self.eng.recompute_static()
        for card in sent_to_waiting:
            if self.gs.game_over:
                break
            yield from self.eng.stage_waiting_triggers(card)
        yield from self.eng.marker_departure_triggers()
        return True

    def _optional_group(self, ctx, opts, hi, cmd, *, prompt_empty=False):
        if not opts and not prompt_empty:
            return []
        pool = [c for c in opts if c.owner == ctx.owner.idx or not c.bonus("cannot_be_chosen")]
        answer = yield from self.eng.ask({
            "t": "choose", "p": ctx.owner.idx + 1, "amt": hi, "opt": True,
            "meta": cmd, "source_uid": ctx.source.uid if ctx.source else None,
            "ids": [c.id for c in pool], "uids": [c.uid for c in pool],
        })
        if (not isinstance(answer, (tuple, list)) or len(answer) > hi
                or any(type(i) is not int or not 0 <= i < len(pool) for i in answer)
                or len(set(answer)) != len(answer)):
            raise ValueError("invalid optional target selection")
        return [pool[i] for i in answer]

    def _search_impl(self, cmd, rest, ctx: Ctx):
        chooser = self.gs.players[1 - ctx.owner.idx] if cmd.startswith("Opponent") else ctx.owner
        command = cmd.removeprefix("Opponent")
        parts = rest.split()
        loc = "deck" if command == "SearchDeck" else "waitingroom"
        if parts and (parts[0].lower() in LOCATIONS
                      or (parts[0].lower().startswith("opponent")
                          and parts[0].lower().removeprefix("opponent") in LOCATIONS)):
            loc = parts.pop(0)
        limits = []
        while parts and len(limits) < 2 and (parts[0].isdigit() or parts[0] == "X"):
            value = parts.pop(0)
            limits.append(max(0, ctx.x) if value == "X" else int(value))
        lo, hi = (limits[0], limits[-1]) if limits else (0, 1)
        req = " ".join(parts)
        def matches():
            eligible = [card for card in self.owned_cards(chooser, loc) if self.cond(req, ctx, card)]
            # Free deck search reveals membership, never physical offsets.
            # Do not sort ordered effects (TargetTop, Peek, Reorder).
            if any(zone is player.deck for player in self.gs.players):
                eligible.sort(key=lambda card: (card.id, card.uid))
            return eligible

        zone = self.zone_of(chooser, loc)
        ctx.located.clear()
        if (ctx.resonated and cmd == "SearchLocationForTargets"
                and rest == "WaitingRoom 0 2 HasTrait 芸能界"):
            ctx.targets = yield from self._optional_group(ctx, matches(), hi, cmd, prompt_empty=bool(chooser.wr.size))
            return
        refresh_options = matches if zone is chooser.wr else None
        replay = None
        if any(zone is p.deck for p in self.gs.players):
            replay = (matches, zone, lambda card: self.cond(req, ctx, card))
        ctx.targets = yield from self._choose(ctx, matches(), lo, hi, cmd, chooser=chooser,
                                             refresh_options=refresh_options, replay_matches=replay)
        if replay and hasattr(self.gs, "free_targets"):
            for card in ctx.targets:
                self.gs.free_targets[card] = (ctx, chooser.idx)
        if command != "SearchLocationForTargets":
            for card in ctx.targets:
                self.gs.move(card, chooser.hand)
        # SearchLocationForTargets only sets targets. Its caller can move
        # them before an explicit ShuffleLocation, unlike SearchDeck.
        if command == "SearchDeck" and loc.lower() == "deck":
            if ctx.targets and not chooser.deck.size:
                yield from self.eng.refresh(chooser)
                if self.gs.game_over:
                    return
            self.gs.shuffle(chooser.deck, self.gs.rng)

    def _place_on_stage(self, rest, ctx: Ctx):
        args = rest.lower().split()
        empty_only, center, back, rested = [
            args[i] == "true" if i < len(args) else default
            for i, default in enumerate((False, True, True, False))
        ]
        for c in ctx.targets[:1]:
            owner = self.gs.players[c.owner]
            slots = [s for i, s in enumerate(STAGE_ORDER)
                     if (center if i < 3 else back)
                     and (not empty_only or not owner.stage[s].size)]
            if not slots:
                continue
            if len(slots) > 1:
                ans = yield from self.eng.ask({
                    "t": "slot_place", "p": ctx.owner.idx + 1, "opt": 0,
                    "card": c.id, "uid": c.uid, "slots": slots,
                    "empty_slots": [s for s in slots if not owner.stage[s].size],
                })
                slot = ans if ans in slots else slots[0]
            else:
                slot = slots[0]
            yield from self._put_on_stage(c, owner, slot, rested=rested)
            if ctx.source and c.on_stage and not self.gs.game_over:
                timings = dict.fromkeys(b.arg for b in c.card.blocks if not b.granted
                    and b.label == "Auto" and b.arg.startswith("PlacedByIf "))
                for timing in timings:
                    if self.cond(timing.removeprefix("PlacedByIf "), ctx, ctx.source):
                        yield from self.eng.fire(timing,owner,source=c,other=ctx.source)

    def _put_on_stage(self, card, owner, slot, *, rested):
        from_memory = card.zone is owner.memory
        from_hand = card.zone is owner.hand
        incumbent = owner.stage[slot].top
        if incumbent is not None and incumbent is not card:
            self.gs.move(incumbent, owner.wr, face_up=True)
        self.gs.move(card, owner.stage[slot], face_up=True)
        card.pos = Pos.REST if rested else Pos.STAND
        if from_hand:
            owner.played_names.add(card.card.name)
        self.eng.recompute_static()
        if incumbent is not None and incumbent is not card:
            yield from self.eng.stage_waiting_triggers(incumbent)
        if from_memory and not self.gs.game_over:
            yield from self.eng.fire("OnPlacedOnStageFromMemory", owner, source=card)
        if from_hand and not self.gs.game_over:
            yield from self.eng.fire("OnPlay", owner, source=card)
        if card.on_stage and not self.gs.game_over:
            yield from self.eng.stage_entry_triggers(owner, card)

    def _move_to_open_position(self, rest, ctx: Ctx):
        if not ctx.targets or not ctx.targets[0].on_stage:
            return
        card = ctx.targets[0]
        if card.bonus("cannot_move"):
            return
        owner = self.gs.players[card.owner]
        flags = rest.lower().split()
        center = not flags or flags[0] == "true"
        back = len(flags) < 2 or flags[1] == "true"
        slots = [slot for i, slot in enumerate(STAGE_ORDER)
                 if (center if i < 3 else back) and not owner.stage[slot].size]
        if slots:
            choice = slots[0]
            if len(slots) > 1:
                reply = yield from self.eng.ask({"t": "slot_place", "p": ctx.owner.idx + 1, "opt": 0,
                                                  "card": card.id, "slots": slots, "empty_slots": slots})
                if reply in slots:
                    choice = reply
            self.eng.move_to_open_stage(card, owner.stage[choice])

    def _revive(self, ctx: Ctx):
        for card in ctx.targets:
            owner = self.gs.players[card.owner]
            slot = card.previous_stage_slot
            if card.zone is not owner.wr or slot is None:
                continue
            destination = owner.stage[slot]
            incumbent = destination.top
            if incumbent is not None:
                self.gs.move(incumbent, owner.wr, face_up=True)
            self.gs.move(card, destination, face_up=True)
            card.pos = Pos.REST
            self.eng.recompute_static()
            if incumbent is not None:
                yield from self.eng.stage_waiting_triggers(incumbent)
            if not self.gs.game_over:
                yield from self.eng.stage_entry_triggers(owner, card)

    def _brainstorm(self, rest, ctx: Ctx):
        n = self._int(rest, 1)
        p = ctx.owner
        revealed = []
        if not p.deck.size:
            yield from self.eng.refresh(p)
        for _ in range(n):
            if self.gs.game_over or not p.deck.size:
                break
            card = p.deck.top
            revealed.append(card)
            self.gs.move(card, self.gs.trigger_zone, face_up=True)
            if not p.deck.size:
                yield from self.eng.refresh(p)
        ctx.brainstormed_climaxes = sum(c.is_climax for c in revealed)
        ctx.brainstormed = revealed
        for card in revealed:
            self.gs.move(card, p.wr)
