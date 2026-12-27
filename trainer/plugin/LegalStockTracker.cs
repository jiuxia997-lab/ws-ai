using System.Collections;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using HarmonyLib;

namespace WsTrain
{
    [HarmonyPatch]
    internal static class LegalStockTracker
    {
        private static readonly ConditionalWeakTable<CardZone, List<string>> Known =
            new ConditionalWeakTable<CardZone, List<string>>();

        internal static List<string> Snapshot(CardZone stock)
        {
            var stack = Known.GetOrCreateValue(stock);
            if (stack.Count != stock.size)
            {
                stack.Clear();
                for (int i = 0; i < stock.size; ++i) stack.Add(null);
            }
            return stack;
        }

        [HarmonyPatch(typeof(CardZone), nameof(CardZone.Shuffle))]
        [HarmonyPostfix]
        private static void Shuffle(CardZone __instance)
        {
            Known.Remove(__instance);
        }

        [HarmonyPatch(typeof(CardZone), nameof(CardZone.MoveCard))]
        [HarmonyPostfix]
        private static void Move(DeckCard card, CardZone destination, ref IEnumerator __result)
        {
            if (card == null || card.owner == null || __result == null) return;
            var stock = card.owner.stock;
            if (stock != null && (destination == stock || card.location == stock))
                __result = Observe(__result, card, destination, stock);
        }

        private static IEnumerator Observe(IEnumerator original, DeckCard card, CardZone dst, CardZone stock)
        {
            var p = card.owner;
            var src = card.location;
            bool entry = dst == stock && src != stock;
            bool payment = src == stock && dst != stock;
            bool top = payment && stock.topCard == card;
            bool visible = entry && src != null && (src == p.trigger || src == p.waitingRoom ||
                src == p.clock || src == p.climax || src == p.levelZone || card.onStage ||
                ((src == p.memory || src == p.eventResolution || src == p.flippedCards) && card.faceUp));
            string id = visible ? card.id : null;
            var stack = Snapshot(stock);
            int before = stack.Count;
            yield return original;
            if (card.location != dst || stack.Count != before) { Known.Remove(stock); yield break; }
            if (entry && stock.size == before + 1)
            {
                if (stock.topCard == card) stack.Add(id);
                else if (stock.bottomCard == card) stack.Insert(0, id);
                else Known.Remove(stock);
            }
            else if (top && stock.size == before - 1) stack.RemoveAt(before - 1);
            else Known.Remove(stock);
        }
    }
}
