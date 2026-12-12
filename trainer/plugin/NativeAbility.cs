namespace WsTrain
{
    // Wire-level ACT identity shared by candidates, probes and receipts.
    internal static class NativeAbility
    {
        public static readonly string[] Slots = { "left", "mid", "right", "leftback", "rightback" };

        public static string Json(DeckCard card, int slot, CardEffect effect, int ordinal, string id)
        {
            string slotName = slot >= 0 && slot < Slots.Length ? Slots[slot] : null;
            return "{\"schema\":1,\"kind\":\"act\",\"id\":" + NativeActProbe.Q(id)
                + ",\"card\":{\"template\":" + NativeActProbe.Q(card.id)
                + ",\"instance\":" + card.cardInstanceID.ToString(System.Globalization.CultureInfo.InvariantCulture) + "}"
                + ",\"slot\":" + (slotName == null ? "null" : NativeActProbe.Q(slotName))
                + ",\"ordinal\":" + ordinal.ToString(System.Globalization.CultureInfo.InvariantCulture)
                + ",\"effect_number\":" + effect.number.ToString(System.Globalization.CultureInfo.InvariantCulture)
                + ",\"category\":" + NativeActProbe.Q(effect.category.ToString())
                + ",\"granted\":" + (effect.originCard != null ? "true" : "false")
                + ",\"origin\":" + OriginJson(effect)
                + ",\"semantic\":{\"cost\":" + NativeActProbe.Q(effect.stringParam)
                + ",\"text_sha256\":" + NativeActProbe.Q(NativeActProbe.Hash(effect.text))
                + ",\"lines_sha256\":" + NativeActProbe.Q(NativeActProbe.Hash(NativeActProbe.NormLines(effect.lines)))
                + ",\"requirement_sha256\":" + NativeActProbe.Q(
                    NativeActProbe.Hash(effect.activationRequirement + "||" + effect.activationRequirement_Other))
                + ",\"activation_limit\":" + effect.activationLimit.ToString(System.Globalization.CultureInfo.InvariantCulture)
                + "},\"map\":\"act_map_v1\"}";
        }

        internal static string OriginJson(CardEffect effect)
        {
            if (effect.originCard == null) return "null";
            DeckCard origin = effect.originCard;
            return "{\"id\":" + NativeActProbe.Q(origin.id)
                + ",\"instance\":" + origin.cardInstanceID.ToString(System.Globalization.CultureInfo.InvariantCulture)
                + ",\"effectNumber\":" + effect.originEffectNumber.ToString(System.Globalization.CultureInfo.InvariantCulture)
                + ",\"category\":" + NativeActProbe.Q(effect.originCategory.ToString()) + "}";
        }
    }
}
