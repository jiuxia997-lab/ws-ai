using System.Collections.Generic;
using HarmonyLib;

namespace WsTrain
{
    [HarmonyPatch(typeof(DeckCard), nameof(DeckCard.ApplyEffect))]
    internal static class NativeActProbeApply
    {
        private static readonly Dictionary<int, string> Before = new Dictionary<int, string>();

        private static void Prefix(DeckCard __instance)
        {
            if (!NativeActProbe.Enabled) return;
            try
            {
                lock (Before) Before[__instance.cardInstanceID] = NativeActProbe.StateJson(__instance);
            }
            catch (System.Exception error) { NativeActProbe.Fail(error); }
        }

        private static void Postfix(DeckCard __instance, AppliedEffect effect)
        {
            if (!NativeActProbe.Enabled) return;
            string before;
            lock (Before)
            {
                if (!Before.TryGetValue(__instance.cardInstanceID, out before)) return;
                Before.Remove(__instance.cardInstanceID);
            }
            NativeActProbe.WriteApply(__instance, effect, before);
        }
    }
}
