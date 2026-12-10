using System.Collections;
using HarmonyLib;

namespace WsTrain
{
    [HarmonyPatch(typeof(Player), nameof(Player.PlaceCardOnStage))]
    internal static class NativeActProbePlace
    {
        private static void Postfix(DeckCard card, CardZone slot, ref IEnumerator __result)
        {
            if (!NativeActProbe.Enabled || __result == null || card == null || slot == null) return;
            string before;
            try { before = NativeActProbe.StateJson(card); }
            catch (System.Exception error) { NativeActProbe.Fail(error); return; }
            string from = card.location == null ? "" : card.location.ToString();
            __result = Wrap(__result, card, slot, from, before);
        }

        private static IEnumerator Wrap(IEnumerator routine, DeckCard card, CardZone slot,
                                        string from, string before)
        {
            yield return routine;
            NativeActProbe.WriteMove(card, from, slot, before);
        }
    }
}
