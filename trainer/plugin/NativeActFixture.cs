using System.Collections;
using System.Linq;

namespace WsTrain
{
    public partial class RemoteAI
    {
        private int preparedBrdFixture;
        private bool brdFixtureUsed;

        private IEnumerator PrepareRecoveryFixture()
        {
            int episode = Plugin.GameCount + 1;
            if (preparedBrdFixture == episode) yield break;
            preparedBrdFixture = episode;
            brdFixtureUsed = false;
            var available = player.deck.GetContents().Concat(player.hand.GetContents());
            var source = available.FirstOrDefault(card => card.id == Plugin.FixtureRecoveryCard.Value);
            var slot = Slots(player).FirstOrDefault(zone => zone != null && zone.topCard == null);
            var target = available.FirstOrDefault(card => card.id == "STS/W140-004")
                ?? available.FirstOrDefault(card => card != source && card.IsCharacter()
                    && card.GetTraits().Any(trait => trait == "巡遊者" || trait == "魔王"));
            bool emptyRecovery = Plugin.FixtureRecoveryEmpty.Value;
            if (source == null || slot == null || target == null
                || emptyRecovery && source.id != "STS/W140-024")
            {
                Plugin.Log("ACT_RECOVERY_FIXTURE_NOT_PREPARED");
                yield break;
            }
            yield return StartCoroutine(player.PlaceCardOnStage(source, slot));
            if (source.id == "STS/W140-019")
            {
                foreach (var level in player.deck.GetContents().Where(card => card != target).Take(3).ToArray())
                    yield return StartCoroutine(CardZone.MoveCard(level, player.levelZone, forceFaceUp: true));
                if (target.location != player.hand)
                    yield return StartCoroutine(CardZone.MoveCard(target, player.hand, forceFaceUp: true));
            }
            else if (source.id == "STS/W140-013")
            {
                var enemy = player.opponent;
                var opponentCard = enemy.deck.GetContents().Concat(enemy.hand.GetContents())
                    .FirstOrDefault(card => card.IsCharacter() && card.GetLevel() <= 3);
                var enemySlot = Slots(enemy).Take(3).FirstOrDefault(zone => zone != null && zone.topCard == null);
                if (opponentCard != null && enemySlot != null)
                    yield return StartCoroutine(enemy.PlaceCardOnStage(opponentCard, enemySlot));
                var climax = player.deck.GetContents().FirstOrDefault(card => card.IsClimax());
                if (climax != null)
                {
                    yield return StartCoroutine(CardZone.MoveCard(climax, player.waitingRoom, forceFaceUp: true));
                    yield return StartCoroutine(CardZone.MoveCard(climax, player.deck, forceFaceDown: true));
                }
            }
            else if (emptyRecovery)
            {
                foreach (var card in player.waitingRoom.GetContents().ToArray())
                    yield return StartCoroutine(CardZone.MoveCard(card, player.deck, forceFaceDown: true));
                Plugin.Log("ACT_RECOVERY_EMPTY_CONTROL waiting_room=" + player.waitingRoom.size);
            }
            else
            {
                yield return StartCoroutine(CardZone.MoveCard(target, player.waitingRoom, forceFaceUp: true));
            }
            if (source.id == "STS/W140-008")
            {
                bool noStock = player.stock.size == 0;
                bool rejection = noStock && !source.GetActionList(false, player).Any(action =>
                    action.actionType == CardActionType.UseAct && NativeActSettlement.IsRecovery(source, action.actEffect));
                if (noStock)
                    yield return StartCoroutine(CardZone.MoveCard(player.deck.topCard, player.stock, forceFaceDown: true));
                bool offered = source.GetActionList(false, player).Any(action =>
                    action.actionType == CardActionType.UseAct && NativeActSettlement.IsRecovery(source, action.actEffect));
                Plugin.Log("ACT_RECOVERY_STOCK_CONTROL no_stock=" + noStock + " rejected=" + rejection
                    + " after_filling=" + offered);
                var climax = player.deck.GetContents().FirstOrDefault(card => card.IsClimax());
                if (climax != null)
                {
                    yield return StartCoroutine(CardZone.MoveCard(climax, player.waitingRoom, forceFaceUp: true));
                    yield return StartCoroutine(CardZone.MoveCard(climax, player.deck, forceFaceDown: true));
                }
            }
            Plugin.Log("ACT_RECOVERY_FIXTURE_PREPARED " + source.id + " positioned=" + (source.location == slot));
        }

        // This opt-in fixture arranges a position with real cards from bd2.
        // The engine still enumerates and revalidates every action and pays all costs.
        private IEnumerator PrepareBrdFixture()
        {
            int episode = Plugin.GameCount + 1;
            if (preparedBrdFixture == episode) yield break;
            preparedBrdFixture = episode;
            brdFixtureUsed = false;

            var slots = Slots(player);
            var slot = slots.FirstOrDefault(zone => zone != null && zone.topCard == null);
            var source = player.deck.GetContents().Concat(player.hand.GetContents())
                .FirstOrDefault(card => card.id == "BRD/W139-001");
            var target = player.deck.GetContents().FirstOrDefault(card => card.id == "BRD/W139-054");
            if (source == null || target == null || slot == null)
            {
                Plugin.Log("ACT_FIXTURE_NOT_PREPARED missing_source_target_or_slot");
                yield break;
            }
            yield return StartCoroutine(player.PlaceCardOnStage(source, slot));
            yield return StartCoroutine(CardZone.MoveCard(target, player.waitingRoom, forceFaceUp: true));
            while (player.stock.size < 2 && player.deck.size > 8)
            {
                var filler = player.deck.topCard;
                yield return StartCoroutine(CardZone.MoveCard(filler, player.stock, forceFaceDown: true));
                if (filler.location != player.stock) break;
            }
            if (Plugin.FixtureBrdAct.Value == 2)
            {
                var climax = player.deck.GetContents().FirstOrDefault(card => card.IsClimax());
                if (climax != null)
                {
                    yield return StartCoroutine(CardZone.MoveCard(climax, player.waitingRoom, forceFaceUp: true));
                    yield return StartCoroutine(CardZone.MoveCard(climax, player.deck, forceFaceDown: true));
                }
            }
            Plugin.Log("ACT_FIXTURE_PREPARED ordinal=" + Plugin.FixtureBrdAct.Value
                + " positioned=" + (source.location == slot) + " stock=" + player.stock.size);
        }
    }
}
