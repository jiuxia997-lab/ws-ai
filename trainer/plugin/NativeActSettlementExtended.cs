using System;
using System.Collections.Generic;
using System.Linq;

namespace WsTrain
{
    internal sealed partial class NativeActSettlement
    {
        private enum Extended { None, Mill, Change, DiscardSearch }
        private readonly Extended extended;
        private readonly List<DeckCard> bounced = new List<DeckCard>();
        private DeckCard discardedForCost, sentToMemory, changed;
        private int ownMill, opponentMill, milledClimaxes;
        private bool gainedChangePower;
        private readonly List<int> extendedChoices = new List<int>();

        private static Extended ExtendedContract(DeckCard card, CardEffect effect)
        {
            if (card == null || effect == null || effect.originCard != null || effect.category.ToString() != "Act")
                return Extended.None;
            string hash = NativeActProbe.Hash(NativeActProbe.NormLines(effect.lines));
            return card.id switch
            {
                "STS/W140-013" when hash == "8ae6b1236e10a180c943935d4751c2a8b8f657f8d32891038485db38c8077314" => Extended.Mill,
                "STS/W140-019" when hash == "f58c1f340f5301d8443d15394439f6b971c39ab6db54d17f5355f81839063b04" => Extended.Change,
                "STS/W140-077" when hash == "651466f897f2a8065fcb4d3fa2811667118383db09e35ca2feb4ea49bd4220ef" => Extended.DiscardSearch,
                _ => Extended.None
            };
        }

        internal static bool IsDirectedSts(DeckCard card, CardEffect effect) =>
            IsRecovery(card, effect) || ExtendedContract(card, effect) != Extended.None;

        private bool VerifiedExtended()
        {
            if (costs.Count != 1 || optionalAnswer.HasValue || !sourceSent) return false;
            if (extended == Extended.Mill)
            {
                return ExactCost(costs[0], 0, 0, 1, "Stock", "SendSelf")
                    && ownMill == 2 && opponentMill == 2
                    && (milledClimaxes == 0 ? bounced.Count == 0 : bounced.Count is >= 1 and <= 2)
                    && bounced.All(card => card.location == player.opponent.hand)
                    && bounced.Select(LocalToken).SequenceEqual(extendedChoices);
            }
            if (extended == Extended.Change)
            {
                return ExactCost(costs[0], 0, 0, 1, "Stock", "SendSelf") && player.level >= 3
                    && changed != null && changed.location == recallStage && recallStage.topCard == changed
                    && changed.battlePosition == CardPosition.Stand && gainedChangePower
                    && extendedChoices.SequenceEqual(new[] { LocalToken(changed) });
            }
            return ExactCost(costs[0], 0, 0, 2, "Stock", "Stock", "Discard", "Stock", "SendSelf")
                && discardedForCost != null && discardedForCost != decision.Action.Card
                && recovered.Count == 1 && recovered[0] != discardedForCost && recovered[0].location == player.hand
                && recovered[0].IsCharacter() && recovered[0].GetLevel() >= 1
                && sentToMemory != null && sentToMemory.location == player.memory
                && extendedChoices.SequenceEqual(new[] { LocalToken(recovered[0]), LocalToken(sentToMemory) });
        }

        private void ExtendedCostMove(DeckCard card, CardZone origin, CardZone destination)
        {
            if (extended != Extended.DiscardSearch || origin != player.hand || destination != player.waitingRoom) return;
            if (discardedForCost != null) faulted = true;
            else discardedForCost = card;
        }

        private void ExtendedEffectMove(DeckCard card, CardZone origin, CardZone destination)
        {
            if (extended == Extended.Mill)
            {
                var op = player.opponent;
                if (origin == player.deck && destination == player.waitingRoom)
                {
                    ownMill++;
                    if (card.IsClimax()) milledClimaxes++;
                }
                else if (origin == op.deck && destination == op.waitingRoom)
                {
                    opponentMill++;
                    if (card.IsClimax()) milledClimaxes++;
                }
                else if (destination == op.hand && RemoteAI.Slots(op).Take(3).Contains(origin) && card.GetLevel() <= 3)
                    bounced.Add(card);
            }
            else if (extended == Extended.Change && origin == player.hand && destination == recallStage
                && card.name == "爽風の才媛 ナツカ")
            {
                changed = card;
            }
            else if (extended == Extended.DiscardSearch && destination == player.memory
                && card.name == "森のうっかりさん テレサ"
                && (origin == player.waitingRoom || stagedRecovery.TryGetValue(card, out var stage) && stage == origin))
            {
                sentToMemory = card;
            }
        }

        private static void ExtendedApplied(DeckCard __instance, AppliedEffect effect)
        {
            var run = current;
            if (run == null || segment != Segment.Effect || run.extended != Extended.Change
                || run.changed != __instance || effect.effectType != AppliedEffectType.ChangePower || effect.value != 2000)
                return;
            if (__instance.appliedEffects.Contains(effect)) run.gainedChangePower = true;
        }

        internal static bool ChooseStsFixtureTarget(DeckCard owner, List<DeckCard> options, Player chooser, int amount)
        {
            var run = current;
            if (run == null || !(run.recovery || run.extended != Extended.None) || !run.decision.FixtureAct
                || !run.effectStarted || run.effectFinished || owner != run.decision.Action.Card
                || chooser != run.player || amount < 1) return false;
            if (options.Count == 0 && run.directRecovery)
            {
                chooser.ClearSelectedCards();
                return true;
            }
            var target = options.FirstOrDefault(card => card.IsCharacter());
            if (target == null) return false;
            chooser.ClearSelectedCards();
            chooser.selectedCards.Add(target);
            return true;
        }

        internal static void ObserveExtendedChoice(DeckCard owner, List<DeckCard> options, Player chooser)
        {
            var run = current;
            if (run == null || run.extended == Extended.None || !run.effectStarted || run.effectFinished
                || owner != run.decision.Action.Card || chooser != run.player)
                return;
            try
            {
                foreach (var card in chooser.selectedCards)
                {
                    if (!options.Contains(card) || !card.IsCharacter()
                        || run.extended == Extended.DiscardSearch && card.GetLevel() < 1 && card.id != "STS/W140-077")
                        run.faulted = true;
                    else run.extendedChoices.Add(run.LocalToken(card));
                }
            }
            catch { run.faulted = true; }
        }

        private string ExtendedEvidence()
        {
            if (extended == Extended.None) return "";
            string ListJson(IEnumerable<DeckCard> cards) => "[" + string.Join(",", cards.Select(LocalToken)) + "]";
            int Token(DeckCard card) => card == null ? 0 : LocalToken(card);
            return ",\"sts\":{\"source_sent\":" + Bool(sourceSent)
                + ",\"choices\":[" + string.Join(",", extendedChoices) + "]"
                + ",\"own_mill\":" + ownMill + ",\"opponent_mill\":" + opponentMill + ",\"climaxes\":" + milledClimaxes
                + ",\"bounced\":" + ListJson(bounced.Where(card => card.location == player.opponent.hand))
                + ",\"changed_token\":" + Token(changed) + ",\"original_slot\":" + Array.IndexOf(slots, recallStage)
                + ",\"final_slot\":" + (changed == null ? -1 : Array.IndexOf(slots, changed.location))
                + ",\"level\":" + (extended == Extended.Change ? player.level : -1)
                + ",\"standing\":" + Bool(changed != null && changed.battlePosition == CardPosition.Stand)
                + ",\"power_2000\":" + Bool(gainedChangePower)
                + ",\"discarded_token\":" + Token(discardedForCost)
                + ",\"recovered\":" + ListJson(recovered.Where(card => card.location == player.hand))
                + ",\"memory_token\":" + Token(sentToMemory != null && sentToMemory.location == player.memory ? sentToMemory : null) + "}";
        }
    }
}
