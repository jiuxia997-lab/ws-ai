using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Security.Cryptography;
using System.Text;

namespace WsTrain
{
    // Phase-1 evidence only: records native ACT candidates and their identities.
    // It never changes the candidate list or the teacher fallback behavior.
    internal static class NativeActProbe
    {
        private static int nextFrame;
        private static bool faulted;

        internal static int NextFrame() => System.Threading.Interlocked.Increment(ref nextFrame);

        internal static void Fail(System.Exception error)
        {
            if (faulted) return;
            faulted = true;
            try { Plugin.Log("ACT_PROBE_ERROR " + error.GetType().Name); } catch { }
        }

        public static bool Enabled
        {
            get
            {
                if (faulted) return false;
                try { return Plugin.ActProbe != null && Plugin.ActProbe.Value; }
                catch { return false; }
            }
        }

        internal static Frame BeginFrame(Player player)
        {
            if (!Enabled) return null;
            try { return new Frame(player); }
            catch (Exception error) { Fail(error); return null; }
        }

        internal sealed class Frame
        {
            private readonly int frame = NextFrame();
            private readonly int episode;
            private readonly int seat;
            private readonly int turn;
            private readonly string phase;
            private readonly List<string> cards = new List<string>();
            private readonly List<string> unsupported = new List<string>();
            private readonly Dictionary<string, int> actionTypes = new Dictionary<string, int>(StringComparer.Ordinal);
            private bool relevant;

            public Frame(Player player)
            {
                episode = Plugin.GameCount + 1;
                seat = player.isPlayer2 ? 2 : 1;
                turn = player.game.turnCounter;
                phase = player.game.phase.ToString();
            }

            public void ObserveCard(DeckCard card, int slot, List<CardAction> actions)
            {
                try
                {
                    foreach (var action in actions)
                    {
                        string key = action.actionType.ToString();
                        actionTypes[key] = actionTypes.TryGetValue(key, out int count) ? count + 1 : 1;
                        if (action.actionType == CardActionType.UseAct) relevant = true;
                    }
                    cards.Add(CardJson(card, slot, actions, frame));
                }
                catch (System.Exception error) { Fail(error); }
            }

            public void UnsupportedAction(DeckCard card, int slot, CardAction action, string reason)
            {
                try
                {
                    relevant = true;
                    unsupported.Add("{\"instance\":" + card.cardInstanceID.ToString(CultureInfo.InvariantCulture)
                        + ",\"id\":" + Q(card.id)
                        + ",\"slot\":" + slot.ToString(CultureInfo.InvariantCulture)
                        + ",\"type\":" + Q(action.actionType.ToString())
                        + ",\"reason\":" + Q(reason) + "}");
                }
                catch (System.Exception error) { Fail(error); }
            }

            public void Finish()
            {
                if (faulted) return;
                if (!relevant && cards.Count == 0) return;
                try
                {
                    var sb = new StringBuilder(4096);
                    sb.Append("{\"event\":\"act_probe\",\"session\":").Append(Q(NativeSession.Id))
                        .Append(",\"episode\":").Append(episode.ToString(CultureInfo.InvariantCulture))
                        .Append(",\"seat\":").Append(seat.ToString(CultureInfo.InvariantCulture))
                        .Append(",\"turn\":").Append(turn.ToString(CultureInfo.InvariantCulture))
                        .Append(",\"frame\":").Append(frame.ToString(CultureInfo.InvariantCulture))
                        .Append(",\"relevant\":").Append(relevant ? "true" : "false")
                        .Append(",\"phase\":").Append(Q(phase))
                        .Append(",\"unsupported\":[").Append(string.Join(",", unsupported)).Append("]")
                        .Append(",\"actionTypes\":{");
                    bool firstType = true;
                    foreach (var pair in actionTypes.OrderBy(p => p.Key, StringComparer.Ordinal))
                    {
                        if (!firstType) sb.Append(',');
                        firstType = false;
                        sb.Append(Q(pair.Key)).Append(':').Append(pair.Value.ToString(CultureInfo.InvariantCulture));
                    }
                    sb.Append("},\"cards\":[").Append(string.Join(",", cards)).Append("]}");
                    NativeSession.Write(sb.ToString());
                }
                catch (Exception e) { Fail(e); }
            }

            private static string CardJson(DeckCard card, int slot, List<CardAction> actions, int frame)
            {
                var sb = new StringBuilder(1024);
                sb.Append("{\"instance\":").Append(card.cardInstanceID.ToString(CultureInfo.InvariantCulture))
                    .Append(",\"id\":").Append(Q(card.id))
                    .Append(",\"name\":").Append(Q(card.name))
                    .Append(",\"location\":").Append(Q(card.location.ToString()))
                    .Append(",\"slot\":").Append(slot.ToString(CultureInfo.InvariantCulture))
                    .Append(",\"position\":").Append(Q(card.battlePosition.ToString()))
                    .Append(",\"actions\":[");
                bool first = true;
                foreach (var action in actions)
                {
                    if (!first) sb.Append(',');
                    first = false;
                    sb.Append("{\"type\":").Append(Q(action.actionType.ToString()))
                        .Append(",\"actNumber\":").Append(action.actNumber.ToString(CultureInfo.InvariantCulture));
                    CardEffect effect = action.actEffect;
                    if (effect != null)
                    {
                        int ordinal = RuntimeOrdinal(card, effect);
                        sb.Append(",\"effectNumber\":").Append(effect.number.ToString(CultureInfo.InvariantCulture))
                            .Append(",\"category\":").Append(Q(effect.category.ToString()))
                            .Append(",\"cost\":").Append(Q(effect.stringParam))
                            .Append(",\"costNorm\":").Append(Q(Norm(effect.stringParam)))
                            .Append(",\"textHash\":").Append(Q(Hash(effect.text)))
                            .Append(",\"linesHash\":").Append(Q(Hash(NormLines(effect.lines))))
                            .Append(",\"requirementHash\":").Append(Q(Hash(effect.activationRequirement + "||" + effect.activationRequirement_Other)))
                            .Append(",\"activationLimit\":").Append(effect.activationLimit.ToString(CultureInfo.InvariantCulture))
                            .Append(",\"granted\":").Append(effect.originCard != null ? "true" : "false")
                            .Append(",\"runtimeOrdinal\":").Append(ordinal.ToString(CultureInfo.InvariantCulture))
                            .Append(",\"origin\":").Append(OriginJson(effect))
                            .Append(",\"abilityRef\":").Append(NativeAbility.Json(card, slot, effect, ordinal,
                                "probe:" + NativeSession.Id + ":" + frame.ToString(CultureInfo.InvariantCulture)
                                + ":" + card.cardInstanceID.ToString(CultureInfo.InvariantCulture)
                                + ":" + ordinal.ToString(CultureInfo.InvariantCulture)));
                    }
                    sb.Append('}');
                }
                sb.Append("],\"actEffects\":[");
                first = true;
                List<CardEffect> actEffects = card.GetActEffects();
                for (int i = 0; i < actEffects.Count; i++)
                {
                    CardEffect effect = actEffects[i];
                    if (!first) sb.Append(',');
                    first = false;
                    sb.Append("{\"runtimeOrdinal\":").Append((i + 1).ToString(CultureInfo.InvariantCulture))
                        .Append(",\"number\":").Append(effect.number.ToString(CultureInfo.InvariantCulture))
                        .Append(",\"category\":").Append(Q(effect.category.ToString()))
                        .Append(",\"cost\":").Append(Q(effect.stringParam))
                        .Append(",\"costNorm\":").Append(Q(Norm(effect.stringParam)))
                        .Append(",\"textHash\":").Append(Q(Hash(effect.text)))
                        .Append(",\"linesHash\":").Append(Q(Hash(NormLines(effect.lines))))
                        .Append(",\"requirementHash\":").Append(Q(Hash(effect.activationRequirement + "||" + effect.activationRequirement_Other)))
                        .Append(",\"activationLimit\":").Append(effect.activationLimit.ToString(CultureInfo.InvariantCulture))
                        .Append(",\"granted\":").Append(effect.originCard != null ? "true" : "false")
                        .Append(",\"origin\":").Append(OriginJson(effect))
                        .Append('}');
                }
                sb.Append("],\"applied\":[");
                first = true;
                foreach (AppliedEffect applied in card.appliedEffects)
                {
                    if (!first) sb.Append(',');
                    first = false;
                    sb.Append("{\"type\":").Append(Q(applied.effectType.ToString()))
                        .Append(",\"value\":").Append(applied.value.ToString(CultureInfo.InvariantCulture))
                        .Append(",\"until\":").Append(Q(applied.until.ToString()));
                    if (applied.givenEffect != null)
                    {
                        CardEffect given = applied.givenEffect;
                        sb.Append(",\"givenCategory\":").Append(Q(given.category.ToString()))
                            .Append(",\"givenNumber\":").Append(given.number.ToString(CultureInfo.InvariantCulture))
                            .Append(",\"givenCost\":").Append(Q(given.stringParam))
                            .Append(",\"givenOrigin\":").Append(OriginJson(given));
                    }
                    sb.Append('}');
                }
                sb.Append("]}");
                return sb.ToString();
            }

            private static int RuntimeOrdinal(DeckCard card, CardEffect effect)
            {
                int index = card.GetActEffects().IndexOf(effect);
                return index < 0 ? 0 : index + 1;
            }

            private static string OriginJson(CardEffect effect)
            {
                if (effect.originCard == null) return "null";
                DeckCard origin = effect.originCard;
                return "{\"id\":" + Q(origin.id)
                    + ",\"instance\":" + origin.cardInstanceID.ToString(CultureInfo.InvariantCulture)
                    + ",\"effectNumber\":" + effect.originEffectNumber.ToString(CultureInfo.InvariantCulture)
                    + ",\"category\":" + Q(effect.originCategory.ToString()) + "}";
            }
        }

        internal static string StateJson(DeckCard card)
        {
            var sb = new StringBuilder(256);
            sb.Append("{\"actEffects\":[");
            List<CardEffect> acts = card.GetActEffects();
            for (int i = 0; i < acts.Count; i++)
            {
                if (i != 0) sb.Append(',');
                CardEffect effect = acts[i];
                sb.Append("{\"runtimeOrdinal\":").Append((i + 1).ToString(CultureInfo.InvariantCulture))
                    .Append(",\"number\":").Append(effect.number.ToString(CultureInfo.InvariantCulture))
                    .Append(",\"cost\":").Append(Q(effect.stringParam))
                    .Append(",\"granted\":").Append(effect.originCard != null ? "true" : "false")
                    .Append(",\"origin\":").Append(OriginJson(effect)).Append('}');
            }
            sb.Append("],\"applied\":[");
            bool first = true;
            foreach (AppliedEffect applied in card.appliedEffects)
            {
                string type = applied.effectType.ToString();
                if (type != "GiveEffect" && type != "LoseAllAbilities"
                    && type != "CannotUseOwnAct" && type != "UsesPerTurnCounter") continue;
                if (!first) sb.Append(',');
                first = false;
                sb.Append("{\"type\":").Append(Q(type))
                    .Append(",\"givenCategory\":")
                    .Append(applied.givenEffect == null ? "null" : Q(applied.givenEffect.category.ToString()))
                    .Append(",\"givenOrigin\":").Append(applied.givenEffect == null ? "null" : OriginJson(applied.givenEffect))
                    .Append('}');
            }
            sb.Append("]}");
            return sb.ToString();
        }

        internal static void WriteApply(DeckCard card, AppliedEffect effect, string before)
        {
            try
            {
                Player owner = card.Networkowner;
                string given = effect.givenEffect == null ? "null" : "{\"category\":"
                    + Q(effect.givenEffect.category.ToString()) + ",\"cost\":"
                    + Q(effect.givenEffect.stringParam) + ",\"origin\":"
                    + OriginJson(effect.givenEffect) + "}";
                string json = "{\"event\":\"act_apply\",\"session\":" + Q(NativeSession.Id)
                    + ",\"episode\":" + (Plugin.GameCount + 1).ToString(CultureInfo.InvariantCulture)
                    + ",\"seat\":" + (owner != null && owner.isPlayer2 ? "2" : "1")
                    + ",\"frame\":" + NextFrame().ToString(CultureInfo.InvariantCulture)
                    + ",\"card_id\":" + Q(card.id)
                    + ",\"card_instance\":" + card.cardInstanceID.ToString(CultureInfo.InvariantCulture)
                    + ",\"effect_type\":" + Q(effect.effectType.ToString())
                    + ",\"given\":" + given
                    + ",\"before\":" + before
                    + ",\"after\":" + StateJson(card) + "}";
                NativeSession.Write(json);
            }
            catch (System.Exception error) { Fail(error); }
        }

        internal static void WriteMove(DeckCard card, string from, CardZone destination, string before)
        {
            try
            {
                Player owner = card.Networkowner;
                string json = "{\"event\":\"act_move\",\"session\":" + Q(NativeSession.Id)
                    + ",\"episode\":" + (Plugin.GameCount + 1).ToString(CultureInfo.InvariantCulture)
                    + ",\"seat\":" + (owner != null && owner.isPlayer2 ? "2" : "1")
                    + ",\"frame\":" + NextFrame().ToString(CultureInfo.InvariantCulture)
                    + ",\"card_id\":" + Q(card.id)
                    + ",\"card_instance\":" + card.cardInstanceID.ToString(CultureInfo.InvariantCulture)
                    + ",\"from\":" + Q(from)
                    + ",\"to\":" + Q(destination == null ? "" : destination.ToString())
                    + ",\"before\":" + before
                    + ",\"after\":" + StateJson(card) + "}";
                NativeSession.Write(json);
            }
            catch (System.Exception error) { Fail(error); }
        }

        private static string OriginJson(CardEffect effect)
        {
            if (effect.originCard == null) return "null";
            DeckCard origin = effect.originCard;
            return "{\"id\":" + Q(origin.id)
                + ",\"instance\":" + origin.cardInstanceID.ToString(CultureInfo.InvariantCulture)
                + ",\"effectNumber\":" + effect.originEffectNumber.ToString(CultureInfo.InvariantCulture)
                + ",\"category\":" + Q(effect.originCategory.ToString()) + "}";
        }

        internal static string Norm(string value)
        {
            return string.Join(" ", (value ?? "").Split((char[])null, StringSplitOptions.RemoveEmptyEntries));
        }

        internal static string NormLines(IEnumerable<string> lines)
        {
            return string.Join("\n", lines.Select(line => Norm(line ?? "")).Where(line => line.Length != 0));
        }

        internal static string Hash(string value)
        {
            using (var sha = SHA256.Create())
            {
                byte[] bytes = sha.ComputeHash(Encoding.UTF8.GetBytes(value ?? ""));
                return BitConverter.ToString(bytes).Replace("-", "").ToLowerInvariant();
            }
        }

        internal static string Q(string value)
        {
            return "\"" + Escape(value) + "\"";
        }

        private static string Escape(string value)
        {
            if (value == null) return "";
            var sb = new StringBuilder(value.Length + 8);
            foreach (char c in value)
            {
                switch (c)
                {
                    case '\\': sb.Append("\\\\"); break;
                    case '"': sb.Append("\\\""); break;
                    case '\n': sb.Append("\\n"); break;
                    case '\r': sb.Append("\\r"); break;
                    case '\t': sb.Append("\\t"); break;
                    default:
                        if (c < 0x20) sb.Append("\\u").Append(((int)c).ToString("x4"));
                        else sb.Append(c);
                        break;
                }
            }
            return sb.ToString();
        }
    }
}
