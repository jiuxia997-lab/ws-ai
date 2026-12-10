using System.Collections;
using HarmonyLib;

namespace WsTrain
{
    [HarmonyPatch(typeof(CardZone), nameof(CardZone.MoveCard))]
    internal static class NativeActProbeMove
    {
        private static void Postfix(DeckCard card, CardZone destination, ref IEnumerator __result)
        {
            if (!NativeActProbe.Enabled || __result == null || card == null || destination == null) return;
            string before;
            try { before = NativeActProbe.StateJson(card); }
            catch (System.Exception error) { NativeActProbe.Fail(error); return; }
            string from = card.location == null ? "" : card.location.ToString();
            __result = Wrap(__result, card, destination, from, before);
        }

        private static IEnumerator Wrap(IEnumerator routine, DeckCard card, CardZone destination,
                                        string from, string before)
        {
            yield return routine;
            NativeActProbe.WriteMove(card, from, destination, before);
        }
    }
}
