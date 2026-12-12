using System;
using System.Collections;
using System.Linq;
using System.Reflection;

namespace WsTrain
{
    internal sealed class NativeActOffer
    {
        private static readonly MethodInfo CanUseAct = typeof(DeckCard).GetMethod("CanUseAct",
            BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public, null,
            new[] { typeof(CardEffect) }, null);

        private readonly Player owner;
        private readonly GameManager game;
        private readonly int turn;
        private readonly int instance;
        private readonly string identity;
        private readonly DeckCard card;
        private readonly CardEffect effect;
        private readonly DeckCard origin;
        private readonly int slot;
        private readonly int ordinal;

        internal NativeActOffer(Player player, NativeAction action)
        {
            owner = player;
            game = player.game;
            turn = game.turnCounter;
            card = action.Card;
            instance = card.cardInstanceID;
            effect = action.Effect;
            origin = effect.originCard;
            slot = action.Slot;
            ordinal = action.Ability;
            identity = NativeAbility.Json(card, slot, effect, ordinal, "");
        }

        internal string Revalidate(Player player, CardZone[] slots, int expectedEpisode, int expectedSeat)
        {
            if (!ReferenceEquals(player, owner) || !ReferenceEquals(player.game, game)
                || game.gameEnded || game.turnPlayer != player || game.phase.ToString() != "Main"
                || game.turnCounter != turn || Plugin.GameCount + 1 != expectedEpisode
                || (player.isPlayer2 ? 2 : 1) != expectedSeat)
                return "stale_turn_or_phase";
            if (card == null || card.Networkowner != player || card.cardInstanceID != instance
                || slot < 0 || slot >= slots.Length || slots[slot] == null
                || slots[slot].topCard != card || card.location != slots[slot])
                return "stale_instance_or_slot";

            var acts = card.GetActEffects();
            if (ordinal <= 0 || ordinal > acts.Count || !ReferenceEquals(acts[ordinal - 1], effect)
                || !ReferenceEquals(effect.originCard, origin)
                || NativeAbility.Json(card, slot, effect, ordinal, "") != identity)
                return "stale_ability_or_grant";

            // The frozen engine checks activation requirements, per-effect usage
            // and CanPayCost through CanUseAct. GetActionList also checks the
            // current action context and the effects actually offered for the card.
            if (CanUseAct == null || CanUseAct.ReturnType != typeof(bool)) return "can_use_act_unavailable";
            if (CanUseAct.Invoke(card, new object[] { effect }) is not true) return "cannot_use_act";
            if (card.GetActionList(false, player).Count(candidate =>
                candidate.actionType == CardActionType.UseAct && ReferenceEquals(candidate.actEffect, effect)) != 1)
                return "act_not_offered";
            return null;
        }
    }

    public partial class RemoteAI
    {
        private NativeDecision activeExperimentalAct;

        private string ValidateAct(NativeDecision decision)
        {
            if (decision.ActAttempted) return "duplicate_request";
            decision.ActAttempted = true;
            if (activeExperimentalAct != null && activeExperimentalAct.Episode == decision.Episode)
                return "active_execution";
            try
            {
                if (decision.ActOffer == null) return "missing_offer";
                if (decision.Action.Card.id != "BRD/W139-001"
                    && (!decision.FixtureAct || !NativeActSettlement.IsDirectedSts(decision.Action.Card, decision.Action.Effect)))
                    return "unsupported_settlement";
                string rejection = decision.ActOffer.Revalidate(player, Slots(player), decision.Episode, decision.Seat);
                if (rejection != null) return rejection;
                // The free activation is legal even when the internal cost cannot
                // be paid and the native interpreter skips the prompt. Without an
                // observed prompt, the experimental contract cannot attest settlement.
                if (decision.Action.Card.id == "BRD/W139-001" && decision.Action.Ability == 1
                    && player.stock.size == 0)
                    return "brd_optional_cost_unobserved_at_zero_stock";
                return null;
            }
            catch (Exception error)
            {
                NativeSession.ActObservation(decision, "preflight_" + error.GetType().Name);
                return "preflight_error";
            }
        }

        private IEnumerator ExecuteExperimentalAct(NativeDecision decision)
        {
            activeExperimentalAct = decision;
            try
            {
                var run = new NativeActSettlement(player, decision, Slots(player));
                NativeSession.ActObservation(decision, "invoking_use_act");
                yield return StartCoroutine(run.Start());
                string outcome = run.Result();
                if (!player.game.gameEnded && Plugin.GameCount + 1 == decision.Episode
                    && (outcome == "settled" || outcome == "declined"))
                {
                    NativeSession.ActSettlement(decision, run.ActionJson, run.Evidence(outcome));
                }
                else
                {
                    NativeSession.ActFailure(decision, run.Evidence(outcome));
                    if (!player.game.gameEnded && Plugin.GameCount + 1 == decision.Episode)
                        NativeSession.Fallback(decision.Episode, decision.Seat, "main_action",
                            "act_experiment_unverified", decision.Id);
                }
            }
            finally
            {
                if (ReferenceEquals(activeExperimentalAct, decision)) activeExperimentalAct = null;
            }
        }
    }
}
