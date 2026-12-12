using System.Collections;
using System.Linq;

namespace WsTrain
{
    public partial class RemoteAI
    {
        private int preparedRevokeEpisode;
        private DeckCard revokeAttacker, revokeDefender, revokeTarget, revokeClimax;

        private IEnumerator PrepareRevokeFixture()
        {
            preparedRevokeEpisode = Plugin.GameCount + 1;
            var own = player.deck.GetContents().Concat(player.hand.GetContents()).ToArray();
            var opponent = player.opponent;
            var other = opponent.deck.GetContents().Concat(opponent.hand.GetContents()).ToArray();
            revokeAttacker = own.FirstOrDefault(card => card.id == "ALL/S127-029");
            revokeClimax = own.FirstOrDefault(card => card.id == "ALL/S127-048");
            revokeTarget = other.FirstOrDefault(card => card.id == "BRD/W139-001");
            revokeDefender = other.FirstOrDefault(card => card != revokeTarget && card.IsCharacter() && card.GetPower() <= 1000);
            var supporters = own.Where(card => card != revokeAttacker && card.IsCharacter() && card.GetTraits().Contains("Lily"))
                .Take(2).ToArray();
            var ownSlots = Slots(player);
            var oppSlots = Slots(opponent);
            if (revokeAttacker == null || revokeClimax == null || revokeTarget == null || revokeDefender == null
                || supporters.Length != 2 || new[] { ownSlots[1], ownSlots[3], ownSlots[4], oppSlots[1], oppSlots[3] }
                    .Any(slot => slot == null || slot.topCard != null))
            {
                revokeAttacker = null;
                Plugin.Log("ACT_REVOKE_FIXTURE_NOT_PREPARED");
                yield break;
            }
            yield return StartCoroutine(player.PlaceCardOnStage(revokeAttacker, ownSlots[1]));
            yield return StartCoroutine(player.PlaceCardOnStage(supporters[0], ownSlots[3]));
            yield return StartCoroutine(player.PlaceCardOnStage(supporters[1], ownSlots[4]));
            yield return StartCoroutine(opponent.PlaceCardOnStage(revokeDefender, oppSlots[1]));
            yield return StartCoroutine(opponent.PlaceCardOnStage(revokeTarget, oppSlots[3]));
            if (revokeClimax.location != player.hand)
                yield return StartCoroutine(CardZone.MoveCard(revokeClimax, player.hand, forceFaceUp: true));
            // Another copy establishes the climax color through the ordinary clock zone.
            var color = own.FirstOrDefault(card => card != revokeClimax && card.id == "ALL/S127-048"
                && (card.location == player.deck || card.location == player.hand));
            if (color != null)
                yield return StartCoroutine(CardZone.MoveCard(color, player.clock, forceFaceUp: true));
        }

        private bool RunRevokeFixture => Plugin.ExperimentalActEnabled && Plugin.FixtureActRevoke.Value
            && Seat == 1 && preparedRevokeEpisode == Plugin.GameCount + 1 && revokeAttacker != null;

        private IEnumerator RevokeFixtureAttack()
        {
            var offer = revokeAttacker.GetActionList(false, player).FirstOrDefault(action =>
                action.actionType == CardActionType.FrontalAttack && action.attackTarget == revokeDefender);
            if (offer == null || revokeClimax.location != player.climax)
            {
                Plugin.Log("ACT_REVOKE_FIXTURE_NO_FRONTAL_OR_CLIMAX");
                revokeAttacker = null;
                yield break;
            }
            int ownActs = revokeTarget.GetActEffects().Count;
            bool hadEffect = RevokeApplied();
            yield return StartCoroutine(player.FrontalAttack(revokeAttacker, revokeDefender));
            Plugin.Log("ACT_REVOKE_FIXTURE_RESULT target_instance=" + revokeTarget.cardInstanceID
                + " had_effect=" + hadEffect + " has_effect=" + RevokeApplied()
                + " own_acts_before=" + ownActs + " own_acts_after=" + revokeTarget.GetActEffects().Count);
            revokeAttacker = null;
        }

        private bool RevokeApplied() => revokeTarget.appliedEffects.Any(effect =>
            effect.effectType.ToString() == "CannotUseOwnAct");

        private bool ChooseRevokeFixtureTarget(DeckCard owner, System.Collections.Generic.List<DeckCard> options)
        {
            if (!RunRevokeFixture || owner != revokeAttacker || !options.Contains(revokeTarget)) return false;
            player.ClearSelectedCards();
            player.selectedCards.Add(revokeTarget);
            return true;
        }
    }
}
