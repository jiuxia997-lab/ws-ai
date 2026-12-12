using HarmonyLib;

namespace WsTrain
{
    [HarmonyPatch(typeof(DeckCard), nameof(DeckCard.ApplyEffect))]
    internal static class NativeActProbeApply
    {
        private static void Prefix(DeckCard __instance, out string __state)
        {
            // Harmony keeps this snapshot on the current call, including reentrant calls.
            __state = null;
            if (!NativeActProbe.Enabled || __instance == null) return;
            try { __state = NativeActProbe.StateJson(__instance); }
            catch (System.Exception error) { NativeActProbe.Fail(error); }
        }

        private static void Postfix(DeckCard __instance, AppliedEffect effect, string __state)
        {
            if (!NativeActProbe.Enabled || __state == null) return;
            NativeActProbe.WriteApply(__instance, effect, __state);
        }
    }
}
