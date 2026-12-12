using System;
using System.Collections;
using System.Linq;

namespace WsTrain
{
    public partial class RemoteAI
    {
        private int preparedRecallEpisode;
        private bool recallAttemptUnverified;

        // Position fixture only. The grant, offer, payment selection, and
        // same-turn lock all come from the frozen native client.
        private IEnumerator CheckRecallFixture()
        {
            int episode = Plugin.GameCount + 1;
            if (preparedRecallEpisode == episode) yield break;
            preparedRecallEpisode = episode;
            recallAttemptUnverified = false;
            var available = player.deck.GetContents().Concat(player.hand.GetContents()).ToArray();
            var source = available.FirstOrDefault(card => card.id == "STS/W140-001");
            var twin = available.FirstOrDefault(card => card.id == "STS/W140-001" && card != source);
            var nonRecall = available.FirstOrDefault(card => card.id == "STS/W140-008");
            var payment = available.FirstOrDefault(card => card.id == "STS/W140-024");
            var top = available.FirstOrDefault(card => card.id == "STS/W140-077");
            var secondPayment = available.FirstOrDefault(card => card.id == "STS/W140-024" && card != payment);
            var slots = Slots(player);
            var free = slots.Where(zone => zone != null && zone.topCard == null).ToArray();
            if (source == null || twin == null || nonRecall == null || payment == null || top == null
                || secondPayment == null || free.Length != 5)
            {
                Plugin.Log("ACT_RECALL_FIXTURE_NOT_PREPARED");
                yield break;
            }
            yield return StartCoroutine(player.PlaceCardOnStage(source, free[0]));
            yield return StartCoroutine(player.PlaceCardOnStage(nonRecall, free[1]));
            yield return StartCoroutine(player.PlaceCardOnStage(twin, free[2]));
            player.game.UpdateStageStats();
            CardEffect Offered(DeckCard card) => card.GetActionList(false, player)
                .FirstOrDefault(item => item.actionType == CardActionType.UseAct
                    && NativeActSettlement.IsRecall(card, item.actEffect))?.actEffect;
            bool rejectsWrongPayment = Offered(source) == null;
            yield return StartCoroutine(player.PlaceCardOnStage(payment, free[3]));
            var blockers = player.deck.GetContents().Where(card => card != top).Take(2).ToArray();
            foreach (var card in blockers)
                yield return StartCoroutine(CardZone.MoveCard(card, player.memory, forceFaceUp: true));
            player.game.UpdateStageStats();
            bool rejectsMemoryCap = Offered(source) == null;
            foreach (var card in blockers)
                yield return StartCoroutine(CardZone.MoveCard(card, player.waitingRoom, forceFaceUp: true));
            yield return StartCoroutine(CardZone.MoveCard(top, player.waitingRoom, forceFaceUp: true));
            yield return StartCoroutine(CardZone.MoveCard(top, player.deck, forceFaceDown: true));
            player.game.UpdateStageStats();

            var effect = Offered(source);
            var sibling = Offered(twin);
            if (effect == null || sibling == null)
            {
                Plugin.Log("ACT_RECALL_FIXTURE_NO_NATIVE_OFFER wrong_payment_rejected=" + rejectsWrongPayment
                    + " memory_cap_rejected=" + rejectsMemoryCap);
                yield break;
            }

            int slot = Array.IndexOf(slots, free[0]);
            var action = new NativeAction { Kind = "use_act", Card = source, Slot = slot,
                Source = NativeAbility.Slots[slot], Effect = effect,
                Ability = source.GetActEffects().FindIndex(item => ReferenceEquals(item, effect)) + 1 };
            var offer = new NativeActOffer(player, action);
            var wrong = (CardZone[])slots.Clone();
            wrong[slot] = free[2];
            bool rejectsTwin = offer.Revalidate(player, wrong, episode, Seat) == "stale_instance_or_slot";
            bool rejectsOldEpisode = offer.Revalidate(player, slots, episode + 1, Seat) == "stale_turn_or_phase";
            string rejection = offer.Revalidate(player, slots, episode, Seat);
            if (rejection != null)
            {
                Plugin.Log("ACT_RECALL_FIXTURE_REJECTED " + rejection);
                yield break;
            }
            var decision = new NativeDecision { Action = action, ActOffer = offer, Episode = episode,
                Seat = Seat, Id = NativeSession.NextDecision(), FixtureAct = true, ActAttempted = true };
            var run = new NativeActSettlement(player, decision, slots);
            recallAttemptUnverified = true;
            yield return StartCoroutine(run.Start());
            string result = run.Result();
            string evidence = run.Evidence(result);
            recallAttemptUnverified = result != "settled";
            bool replacementCanPay = false;
            bool sameTurnLock = false;
            bool staleAfterUse = false;
            if (!recallAttemptUnverified)
            {
                yield return StartCoroutine(player.PlaceCardOnStage(secondPayment, free[4]));
                player.game.UpdateStageStats();
                replacementCanPay = Offered(twin) != null;
                sameTurnLock = replacementCanPay && Offered(source) == null;
                string stale = offer.Revalidate(player, slots, episode, Seat);
                staleAfterUse = stale == "cannot_use_act" || stale == "stale_ability_or_grant" || stale == "act_not_offered";
            }
            Plugin.Log("ACT_RECALL_FIXTURE_RESULT wrong_payment_rejected=" + rejectsWrongPayment
                + " memory_cap_rejected=" + rejectsMemoryCap + " twin_rejected=" + rejectsTwin
                + " old_episode_rejected=" + rejectsOldEpisode + " same_turn_locked=" + sameTurnLock
                + " replacement_can_pay=" + replacementCanPay + " stale_after_use=" + staleAfterUse
                + " source_paid_other=" + (payment.location == player.memory && source.location == free[0])
                + " top_to_hand=" + (top.location == player.hand) + " contract=" + result);
            NativeSession.RecallFixture(decision, run.ActionJson, evidence, rejectsWrongPayment,
                rejectsMemoryCap, rejectsTwin, rejectsOldEpisode, sameTurnLock, replacementCanPay, staleAfterUse);
        }
    }
}
