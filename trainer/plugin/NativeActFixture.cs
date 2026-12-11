using System.Collections;
using System.Linq;

namespace WsTrain
{
    public partial class RemoteAI
    {
        private int preparedBrdFixture;
        private bool brdFixtureUsed;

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
