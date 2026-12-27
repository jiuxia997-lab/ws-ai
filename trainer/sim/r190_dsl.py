"""Identity-free projection of expanded CardDB programs. No rule text or execution."""
from collections import Counter
import re

PARSER_VERSION = "1.1"
LIMIT = 96
# Fixed grammar, independent of deck membership. No free-form identifier tokens.
OPS = set("""
AddSavedToCurrentTargets AddSelfToTargets AddToXValue Bounce Brainstorm Burn Change ChangeCost
ChangeRested ChooseCard ChooseCardsFromTargets ChooseCharacterFromTargets
ChooseCharacterFromTargets_Optional ChooseCharactersFromTargets ClearTargets CostOptions Discard
DrawCard Else EndPeek Exchange FirstTarget Flicker GainEffect GainLevel GainPower GainSoul
GainSpecialEffect GainTriggerIcon Heal If IfOther IfOwner IfTarget IfThatCard InWaitingRoom
LoadTargets LoseLevel LoseSoul ManualTimingTrigger MarkerTargetsUnderSavedTarget_FaceUp
Marker_FaceDown Mill MillOpponent MillOpponentBottom MoveCard MoveCardToBottom MoveCards
MoveToOpenPosition MultipleChoiceQuestion MultiplyXValue NarrowTargets OpponentChooseCardsFromTargets
OpponentManualTimingTrigger OpponentSearchLocationForTargets PayCost Peek PeekTop PerClimax
PlaceOnRememberedSlot PlaceOnStage PutTheRestIntoTheWaitingRoom Question Question_Obvious
Refresh RefundTimesPerTurn RememberSlot Reorder Repeat Rest Reveal RevealTargets RevealUpTo
Reverse ReverseTargets SaveTargets ScheduleEffectForTargets ScheduleEffectWithTargets SearchDeck
SearchLocationForMultipleTargets SearchLocationForTargets SearchWaitingRoom SelectableWithTriggerIcon
SetXToNumberOfCharacters SetXValue ShuffleLocation Stand StockSwap Sunder TargetBattleOpponent
TargetBottom TargetBrainstormed TargetFacing TargetLocation TargetMarkersUnderTargets
TargetMyCharacterInBattle TargetOther TargetSelf TargetTop TempLabel TriggerCheck TriggerCustomEvent
UntilEndOfOpponentsTurn UntilEndOfTurn View { }
""".split())
WINDOWS = set("""
Assist GiveAll GiveAllYourCards GiveHand GiveSelf GiveSelfInLevel GiveSelfInWaitingRoom
GiveWaitingRoom InHand MarkerGiveOwner Memory MemoryGiveHand OnAttack OnCardEntersLocation
OnClimaxPlay OnCustomEvent OnDamageCancel OnEndOfAttack OnFrontalAttacked OnLevelUp
OnOpponentReverse OnOtherCharacterAttacks OnOtherFrontalAttacked OnOtherOpponentReversed
OnPlacedOnStageFromMemory OnPlay OnReverseOpponent OnReversed OnReversedInBattle OnSentFromAToB
OnSentFromStageToWaitingRoom OnSpecificClimaxPlay OnThisTriggerCheck OnTriggerCheck
OnTriggerCheckClimax OnUseEvent OnUseThisCardsBackup PlacedByIf StartAttackPhase StartClimaxPhase
StartDrawPhase StartEncoreStep StartMainPhase StartMyEncorePhase StartMyEncoreStep
OnDirectAttack OnOpponentSentFromStageToWaitingRoom OnOpponentTriggerCheck OnOpponentUseEvent
OnOtherAttacks OnOtherPlacedOnStageFromHand OnOtherSentFromStageToWaitingRoom StartOpponentAttackPhase
StartTurn EndTurn StartMyTurn EndMyTurn OnUseAct OnUseActAbility OnAct OnLeaveStage
StartEncorePhase EndOfMyTurn EndOfOpponentsTurn StartOfMyTurn EndOfTurn
""".split())
COSTS = set("""
Discard RestSelf SendSelf Send SendClimax Clock HandClock Rest ShuffleFromWaitingRoom
SendToBottom SendFromWaitingRoomToBottom RemoveMarker Marker FlipSelfFaceDown Resonate Stock
""".split())
ARGS = WINDOWS | COSTS | set("""
TurnNumber With RECALL X Any AnyStage Backstage BackStage Bar Blue Book BottomOfOpponentDeck BottomOfStock BottomOfDeck
BrainstormedClimax CanBeChosen CannotAttack CannotBeChosen CannotMove CannotSideAttack
CannotFrontAttack CannotUseOwnAct CardNamePlayedThisTurn CardPosition CardsInClock CardsInDeck
CardsInHand CardsInMemory CardsInOpponentsMemory CardsInOpponentsStock CardsInStock CenterStage
Choice Climax ClimaxInWaitingRoom Clock ColorIs Compare Deck DoubleTrigger Encore Exactly
Experience FaceUp False Focus GreatPerformance GreaterThan Hand HasMarker HasSpecificMarker
HasTarget HasTrait HasTrigger HasTempLabel IgnoreColorRequirement InBattle InLocation IsCharacter
IsClimax IsColor IsEvent Level LocationContains LocationContainsOrLess Marker Memory MyCard
MyLevel MyTurn NameContains NameEquals No NoBackupOnAttack NoEventsOnAttack Not OR OnOpponentCancel
OnOpponentReceiveDamage OnReceiveDamage OnStage OpponentBackStage OpponentCenterStage OpponentClock
OpponentDeck OpponentHand OpponentMemory OpponentRevealed OpponentStage OpponentStock
OpponentWaitingRoom OpponentsLevel OpponentsTurn OrHigher OrLess OrLower OrMore Other Phase
PlayedThisTurn ReceiveNoDamageFromAutoEffects Revealed Reverse ScryArea Soul Stage StageContains
Stand TargetCardsLevel TargetCount TargetsContain ThatCardsCost ThatCardsLevel TotalLevel True
WaitingRoom Yes Answer AllYourCharacters Self Opponent Front Back Facing Door Gate Standby Wind
Treasure Bag Shot Red Green Yellow Turn1 &&& && || | = < > <= >= !=
""".split())
LABELS = set("HandAction Act Act_Backup Auto Cont Effect Event".split())
SPECIAL = set("""
PAD UNK CARD ABILITY MISSING UNRESOLVED TRUNC BLOCK END BODY COST GRANT RETURN LIMIT ALARM
REQUIRE COMBO COUNTER Character Climax Event R G B Y NEG LARGE REL
""".split())
VOCAB = {w: i for i, w in enumerate(["PAD", "UNK"] + sorted(
    (OPS | ARGS | SPECIAL | LABELS | {str(i) for i in range(33)}
     | {str(i*500) for i in range(1, 41)}) - {"PAD", "UNK"}))}

# Each source is a static field, count or sum across the selected subtree.
SCALES = dict(level=4, cost=6, power=15000, soul=4, traits=4, counter=1, combo=1,
              blocks=6, Auto=4, Act=3, Cont=3, event=1, grants=3, uses=4,
              stock=8, discard_cost=5, rest_cost=4, self_exit=2, other_cost=4,
              clock_cost=3, marker_cost=4, joint=3, optional=6, choices=6,
              targets=8, opponent=6, draw=6, search=5, recover=5, discard=6,
              mill=12, top=6, damage=8, heal=4, power_delta=12000, soul_delta=5,
              special_play=4, move=8, marker=5, restrictions=4, conditions=10,
              depth=6, repeat=4, dynamic=6, delayed=4, windows=6, unknown=1, truncated=1)


def number(value):
    return int(value) if re.fullmatch(r"[-+]?\d{1,8}", value) else 0


def summarize(card, selected=None):
    tokens = ["CARD" if selected is None else "ABILITY"]
    f, unknown = Counter(), Counter()

    def bad(word):
        unknown[word[:64] or "<empty>"] += 1
        tokens.append("UNK")
        f["unknown"] = 1

    def arguments(words):
        relation = False
        for w in words:
            if w in ("&&", "||", "&&&"):
                relation = False
            if relation:
                continue
            if w in ARGS:
                tokens.append(w)
                f["dynamic"] += w == "X"
                f["opponent"] += w.startswith("Opponent")
                f["restrictions"] += w.startswith(("Cannot", "NoBackup", "NoEvents"))
                if w in ("NameEquals", "NameContains", "HasTrait", "HasSpecificMarker",
                         "HasTempLabel", "With", "OnSpecificClimaxPlay", "OnCustomEvent"):
                    tokens.append("REL")
                    relation = True
            elif re.fullmatch(r"[-+]?\d{1,8}", w):
                n = number(w)
                if n < 0:
                    tokens.append("NEG")
                tokens.append(str(abs(n)) if str(abs(n)) in VOCAB else "LARGE")
            elif w:
                bad("<argument>")

    def payment(words):
        tokens.append("COST")
        count = 0
        if words and (number(words[0]) or words[0] == "X"):
            tokens.append("Stock")
            f["stock"] += number(words[0])
            count += 1
        relation = False
        for i, w in enumerate(words):
            if w in ("NameContains", "NameEquals", "HasTrait", "With"):
                relation = True
            if w in ("&&", "||", "&&&"):
                relation = False
            if relation:
                continue
            qty = number(words[i+1]) if i+1 < len(words) else 0
            if w in COSTS and not (i and words[i-1] == "SendSelf"):
                count += 1
                key = {"Discard":"discard_cost", "Rest":"rest_cost", "RestSelf":"rest_cost",
                       "SendSelf":"self_exit", "Send":"other_cost", "Clock":"clock_cost",
                       "HandClock":"clock_cost", "Marker":"marker_cost", "RemoveMarker":"marker_cost",
                       "Stock":"stock"}.get(w)
                if key:
                    f[key] += qty or 1
        f["joint"] += count > 1 and "OR" not in words
        arguments(words)

    def block(b, depth):
        f["blocks"] += 1
        tokens.append("BLOCK")
        if b.label in LABELS:
            tokens.append(b.label)
            f[b.label] += 1
        else:
            bad(b.label)
        if b.label == "Act_Backup":
            f["counter"] = 1
        if b.granted:
            tokens.append("GRANT")
        if b.alarm:
            tokens.append("ALARM")
        if b.uses_per_turn:
            f["uses"] += b.uses_per_turn
            tokens.append("LIMIT")
            arguments([str(b.uses_per_turn)])
        if b.activation_requirement:
            tokens.append("REQUIRE")
            arguments(b.activation_requirement.split())
            f["conditions"] += 1
        if b.label in ("Act", "Act_Backup", "HandAction"):
            payment(b.arg.split())
        elif b.arg:
            for timing in re.split(r"(?<!\|)\|(?!\|)", b.arg) if b.label == "Auto" else [b.arg]:
                words = timing.split()
                if words and words[0] in WINDOWS:
                    f["windows"] += 1
                    arguments(words)
                else:
                    bad("<window>")
        tokens.append("BODY")
        start = depth
        for i, line in enumerate(b.body):
            words = line.split()
            if not words:
                continue
            op, a = words[0], words[1:]
            if op in ("AIChoice", "AiChoice", "Message", "OpponentMessage", "Wait", "Tag"):
                continue
            if op in OPS:
                tokens.append(op)
            else:
                bad(op)
            if op == "GainEffect" and not b.grants.get(i):
                bad("<grant>")
            if op == "PlaceOnStage":
                a = [w.capitalize() if w.lower() in ("true", "false") else w for w in a]
            if op == "PayCost":
                payment(a)
            elif op in ("TempLabel", "TriggerCustomEvent", "Sunder"):
                tokens.append("REL")
            elif op not in ("Question", "Question_Obvious", "MultipleChoiceQuestion", "ChooseCard", "CostOptions"):
                if op == "If" and a[:1] == ["Climax"]:
                    a = ["Climax", "NameEquals"]
                if op.startswith("ChooseCharacterFromTargets"):
                    a = []  # selection prompt
                elif op == "ChooseCharactersFromTargets":
                    a = a[:2] if a and (a[0].isdigit() or a[0] == "X") else []
                arguments(a)
            depth += (op == "{") - (op == "}")
            f["depth"] = max(depth, f["depth"])
            amount = number(a[0]) if a else 1
            for key, name in (("draw","DrawCard"), ("discard","Discard"), ("damage","Burn"),
                              ("heal","Heal"), ("power_delta","GainPower"), ("soul_delta","GainSoul"),
                              ("mill","Mill"), ("mill","Brainstorm")):
                if op == name:
                    f[key] += amount
            f["soul_delta"] -= amount if op == "LoseSoul" else 0
            f["conditions"] += op.startswith("If")
            f["optional"] += op.startswith("Question") or op in ("PayCost", "CostOptions", "ChooseCharacterFromTargets_Optional")
            if "Choose" in op or "Search" in op:
                f["choices"] += 1
                nums = []
                for w in a[1:] if "Location" in op else a:
                    if not w.isdigit() and w != "X":
                        break
                    nums.append(number(w))
                f["targets"] += nums[min(1, len(nums)-1)] if nums else 1
            f["search"] += "Search" in op and ("Deck" in a or op == "SearchDeck")
            f["recover"] += "Search" in op and ("WaitingRoom" in a or op == "SearchWaitingRoom")
            f["top"] += op.startswith(("Peek", "Reorder", "TargetTop", "RevealUpTo"))
            f["special_play"] += op in ("Change", "ChangeRested", "PlaceOnStage", "PlaceOnRememberedSlot", "Flicker")
            f["move"] += op.startswith(("Move", "Exchange", "Bounce", "StockSwap"))
            f["marker"] += "Marker" in op or "Marker" in a
            f["repeat"] += op in ("Repeat", "PerClimax")
            f["delayed"] += op.startswith(("Schedule", "Until"))
            f["grants"] += op in ("GainEffect", "GainSpecialEffect")
            for child in b.grants.get(i, ()):
                tokens.append("GRANT")
                block(child, depth+1)
                tokens.append("RETURN")
        if depth != start:
            bad("<scope>")
        tokens.append("END")

    for name in ("level", "cost", "power", "soul"):
        f[name] = getattr(card, name)
    f.update(traits=len(card.traits), counter=bool(card.backup_power or card.event_counter),
             combo=bool(card.combo), event=card.cat == "Event")
    for w in (card.cat, {"Blue":"B","Red":"R","Yellow":"Y","Green":"G"}.get(card.color, card.color),
              *card.trigger.split()):
        if w:
            if w in VOCAB and w not in ("PAD", "UNK"):
                tokens.append(w)
            else:
                bad("<property>")
    if selected is None and card.play_requirement:
        tokens.append("REQUIRE")
        arguments(card.play_requirement.split())
        f["conditions"] += 1
    for b in ([selected] if selected is not None else card.blocks):
        if selected is not None or not b.granted:
            block(b, 0)
    if selected is None and not f["blocks"] and (card.kws or card.cat == "Event"):
        bad("<unexpanded>")
    length = len(tokens)
    if length > LIMIT:
        # Keep header and tail, sample ordered spans across the entire middle.
        f["truncated"] = 1
        middle = tokens[16:-16]
        tokens = tokens[:16] + ["TRUNC"] + [middle[i*(len(middle)-1)//62] for i in range(63)] + tokens[-16:]
        if unknown and "UNK" not in tokens:
            tokens[17] = "UNK"
    return dict(words=tokens, dense=[max(-1., min(1., f[k]/v)) for k,v in SCALES.items()],
                length=length, unknown=dict(unknown))
