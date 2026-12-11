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
            try
            {
                string before = NativeActProbe.StateJson(card);
                string from = card.location == null ? "" : card.location.ToString();
                __result = Wrap(__result, card, slot, from, before);
            }
            catch (System.Exception error) { NativeActProbe.Fail(error); }
        }

        private static IEnumerator Wrap(IEnumerator routine, DeckCard card, CardZone slot,
                                        string from, string before)
        {
            yield return routine;
            if (NativeActProbe.Enabled) NativeActProbe.WriteMove(card, from, slot, before);
        }
    }
}
