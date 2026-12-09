"""Effect coverage report for the three training decks."""
from __future__ import annotations

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import cards as cards_db

SUPPORTED = set("""
If IfOther IfSelf IfTarget IfNot Else Question Question_Obvious
TargetLocation TargetSelf AddSelfToTargets TargetOther TargetOpponent
TargetTop TargetMyCharacterInBattle NarrowTargets
ChooseCharacterFromTargets ChooseCharactersFromTargets ChooseCardsFromTargets
GainPower GainPowerAll GainLevel LoseLevel GainSoul LoseSoul GainPowerAll
PayCost ForcePayCost DrawCard Mill Discard Burn
MoveCard MoveCardToBottom MoveCardToOpenPosition
SearchDeck SearchLocationForTargets SearchWaitingRoom OpponentSearchLocationForTargets
PlaceOnStage Revive Brainstorm DontStand SetXValue SetXToNumberOfCharacters MultiplyXValue
GainEffect GainSpecialEffect Change MultipleChoiceQuestion
PutTheRestIntoTheWaitingRoom TimesPerTurn RefundTimesPerTurn
ScheduleEffect ScheduleEffectForTargets
AddSavedToCurrentTargets SaveTargets LoadTargets TargetBottom TargetMarkersUnderTargets
InWaitingRoom Stand Rest Exchange Bounce LosePower
ShuffleLocation BlindStock StockSwap
RevealUpTo RevealTargets Reorder View AIChoice Text MessageLine SetTargets Repeat AddToXValue ChooseCard
Peek EndPeek Message UntilEndOfOpponentsTurn UntilEndOfTurn IfOwner
""".split())

META = {"Auto:", "Cont:", "Act:", "Event:", "Text", "Message", "AIChoice", "View",
        "Reveal", "EndPeek"}

DB = cards_db.CardDB(Path("Weiss Schwarz_Data/StreamingAssets/Cards"))
DECKS = Path("train_client/Weiss Schwarz_Data/StreamingAssets/DefaultDecks")


def main():
    names = ["AI_Emilia Book", "AI_Mushoku", "AI_ShionAqua"]
    deck_ids = {}
    for n in names:
        p = DECKS / f"{n}.txt"
        deck_ids[n] = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    total = 0
    unsupported = collections.Counter()
    macro = 0
    for n, ids in deck_ids.items():
        for cid in ids:
            c = DB.get(cid)
            if not c:
                continue
            for b in c.blocks:
                for line in b.body:
                    s = line.strip()
                    if not s or s in ("{", "}"):
                        continue
                    tok = s.split()[0]
                    if tok in META:
                        continue
                    if tok.startswith("*"):
                        macro += 1
                        continue
                    total += 1
                    if tok not in SUPPORTED:
                        unsupported[tok] += 1
    bad = sum(unsupported.values())
    print(f"effect lines: {total}  macro defs: {macro}  unsupported: {bad} "
          f"({bad / max(1, total) * 100:.1f}%)")
    for t, v in unsupported.most_common(20):
        print(f"  {t:34s} {v}")


if __name__ == "__main__":
    main()
