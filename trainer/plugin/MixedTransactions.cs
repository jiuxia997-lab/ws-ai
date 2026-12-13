using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using HarmonyLib;

namespace WsTrain
{
    // Scope exists only while the original iterator is running, never across a yield.
    internal static class MixedTransactions
    {
        private sealed class Call
        {
            public int Id;
            public string Key;
            public IEnumerator Inner;
            public Func<int> Line;
            public Func<string> End;
        }

        internal static bool InMain;
        private static void Dispatch(Player p, DeckCard card, CardEffect effect, CardActionType action,
                                     CardZone slot, ref IEnumerator inner)
        {
            if (!InMain || card == null || p == null || !Plugin.ControlsSeat(p.isPlayer2 ? 2 : 1)) return;
            var options = card.GetActionList(false, p).ToArray();
            int[] matches = options.Select((a, i) => a.actionType == action &&
                (effect == null || ReferenceEquals(a.actEffect, effect)) ? i : -1).Where(i => i >= 0).ToArray();
            bool slotOk = slot == null || p.GetStageSlots(false, true, true, false).Contains(slot);
            string menu = "[" + string.Join(",", options.Select(a => Q(a.actionType + ":" + Token(a.actEffect)))) + "]";
            inner = Track(inner, p, card, "dispatch", ",\"action\":" + Q(action.ToString()) + ",\"ability\":" + Token(effect)
                + ",\"options\":" + menu + ",\"slot\":" + Token(slot) + ",\"slot_ok\":" + (slotOk ? "true" : "false")
                + ",\"matches\":[" + string.Join(",", matches) + "]", () => -1,
                () => ",\"placed\":" + (slot != null && card.location == slot ? "true" : "false"));
        }

        [HarmonyPostfix, HarmonyPatch(typeof(Player), nameof(Player.UseAct))]
        private static void Act(Player __instance, DeckCard card, CardEffect effect, ref IEnumerator __result) =>
            Dispatch(__instance, card, effect, CardActionType.UseAct, null, ref __result);

        [HarmonyPostfix, HarmonyPatch(typeof(Player), nameof(Player.UseHandAction))]
        private static void Hand(Player __instance, DeckCard card, CardEffect effect, ref IEnumerator __result) =>
            Dispatch(__instance, card, effect, CardActionType.HandAction, null, ref __result);

        [HarmonyPostfix, HarmonyPatch(typeof(Player), nameof(Player.PlayEvent))]
        private static void Event(Player __instance, DeckCard card, ref IEnumerator __result) =>
            Dispatch(__instance, card, null, CardActionType.PlayEvent, null, ref __result);

        [HarmonyPostfix, HarmonyPatch(typeof(Player), nameof(Player.PlaceCardOnStage))]
        private static void Place(Player __instance, DeckCard card, CardZone slot, ref IEnumerator __result) =>
            Dispatch(__instance, card, null, CardActionType.PlayFromHand, slot, ref __result);

        private static Call current;
        private static int serial, sequence, pending;
        private static readonly List<object> refs = new List<object>();
        private static int Token(object value)
        {
            if (ReferenceEquals(value, null)) return 0;
            int index = refs.FindIndex(x => ReferenceEquals(x, value));
            if (index >= 0) return index + 1;
            refs.Add(value);
            return refs.Count;
        }

        private static string Q(string s) => ReplayTrace.Q(s);
        private static string Tokens(IEnumerable<DeckCard> cards) =>
            "[" + string.Join(",", cards.Select(c => Token(c))) + "]";
        private static string State(Player p) =>
            "{\"hand\":" + Tokens(p.hand.GetContents()) + ",\"waiting\":" + Tokens(p.waitingRoom.GetContents())
            + ",\"deck\":" + Tokens(p.deck.GetContents()) + ",\"stock\":" + Tokens(p.stock.GetContents())
            + ",\"scry\":" + Tokens(p.scryArea.GetContents()) + ",\"clock\":" + Tokens(p.clock.GetContents())
            + ",\"stage\":" + Tokens(p.GetCardsInLocation(GameLocation.Stage)) + "}";
        private static string Zone(Player p, CardZone z) =>
            z == p.hand ? "hand" : z == p.waitingRoom ? "waiting" : z == p.deck ? "deck" :
            z == p.scryArea ? "scry" : z == p.stock ? "stock" : z == p.clock ? "clock" :
            z == p.memory ? "memory" : z == p.flippedCards ? "flipped" : "other";

        private static string Header(Player p) =>
            "{\"session\":\"" + NativeSession.Id + "\",\"episode\":" + (Plugin.GameCount + 1)
            + ",\"seat\":" + (p.isPlayer2 ? 2 : 1) + ",\"turn\":" + p.game.turnCounter
            + ",\"phase\":" + Q(p.game.phase.ToString());
        private static void Emit(string prefix, string kind, string data) =>
            Plugin.Log("TX " + prefix + ",\"event\":" + Q(kind) + ",\"seq\":" + (++sequence)
                + ",\"offset\":" + NativeSession.Offset + data + "}");

        internal static void Reset()
        {
            if (pending != 0 || current != null) Plugin.Log("MIXED_REJECT residual_tx");
            InMain = false;
            refs.Clear();
            current = null;
            pending = serial = sequence = 0;
        }

        internal static void Seal() =>
            Plugin.Log("TX_END events=" + sequence + " pending=" + pending);

        private static string Source(DeckCard c) =>
            ",\"source\":" + Token(c) + ",\"template\":" + Q(c == null ? null : c.id)
            + ",\"uid\":" + (c == null ? "-1" : c.cardInstanceID.ToString());

        private static IEnumerator Track(IEnumerator inner, Player p, DeckCard source, string kind,
                                         string data, Func<int> line, Func<string> end)
        {
            var parent = current;
            var call = new Call { Id = ++serial, Inner = inner, Line = line, End = end };
            call.Key = Header(p) + ",\"id\":" + call.Id + ",\"parent\":" + (parent?.Id ?? 0)
                + ",\"at\":" + (parent?.Line() ?? -1) + ",\"kind\":" + Q(kind) + Source(source);
            pending++;
            Emit(call.Key, "begin", data + ",\"state\":" + State(p));
            return Drive(call, p);
        }

        private static IEnumerator Drive(Call call, Player p)
        {
            bool returned = false;
            try
            {
                while (true)
                {
                    var previous = current;
                    bool more;
                    object yielded;
                    current = call;
                    try
                    {
                        more = call.Inner.MoveNext();
                        yielded = more ? call.Inner.Current : null;
                    }
                    finally { current = previous; }
                    if (!more) break;
                    yield return yielded;
                }
                Emit(call.Key, "return", ",\"line\":" + call.Line() + call.End() + ",\"state\":" + State(p));
                returned = true;
            }
            finally
            {
                pending--;
                if (!returned) Emit(call.Key, "interrupted", "");
            }
        }

        [HarmonyPostfix, HarmonyPatch(typeof(DeckCard), nameof(DeckCard.DoEffect))]
        private static void Effect(DeckCard __instance, CardEffect effect, int effectNumber,
                                   CardEffectCategory cardEffectCategory, ref IEnumerator __result)
        {
            var p = __instance.owner;
            if (p == null || !Plugin.ControlsSeat(p.isPlayer2 ? 2 : 1) || effect == null) return;
            var inner = __result;
            var field = AccessTools.Field(inner.GetType(), "<lineNum>5__26");
            if (field == null) { Plugin.Log("MIXED_REJECT unknown_interpreter"); return; }
            string lines = "[" + string.Join(",", effect.lines.Select(Q)) + "]";
            string hash;
            using (var h = SHA256.Create())
                hash = BitConverter.ToString(h.ComputeHash(Encoding.UTF8.GetBytes(lines))).Replace("-", "").ToLowerInvariant();
            __result = Track(inner, p, __instance, "effect", ",\"ability\":" + Token(effect)
                + ",\"ordinal\":" + effectNumber + ",\"category\":" + Q(cardEffectCategory.ToString())
                + ",\"hash\":" + Q(hash) + ",\"lines\":" + lines, () => (int)field.GetValue(inner),
                () => ",\"unchanged\":" + (lines == "[" + string.Join(",", effect.lines.Select(Q)) + "]" ? "true" : "false"));
        }

        // Wrap the raw PayCost iterator before the existing discard observation wraps it.
        internal static void Payment(Player p, EffectCost cost, DeckCard source, ref IEnumerator inner)
        {
            if (current == null || cost == null || p == null || !Plugin.ControlsSeat(p.isPlayer2 ? 2 : 1)) return;
            var raw = inner;
            var done = AccessTools.Field(raw.GetType(), "<done>5__2");
            inner = Track(raw, p, source, "pay", ",\"cost\":" + Q(cost.costType.ToString())
                + ",\"amount\":" + cost.value1 + ",\"simple\":" + (cost.and == null && cost.orOptions.Count == 0 ? "true" : "false"),
                () => -1, () => ",\"paid\":" + Tokens(p.cardsSentToPayTheCost)
                + ",\"done\":" + (done != null && (bool)done.GetValue(raw) ? "true" : "false"));
        }

        internal static void Move(DeckCard card, CardZone destination, ref IEnumerator inner)
        {
            if (current == null || card == null || card.owner == null) return;
            var p = card.owner;
            if (!Plugin.ControlsSeat(p.isPlayer2 ? 2 : 1)) return;
            inner = Track(inner, p, card, "move", ",\"from\":" + Q(Zone(p, card.location))
                + ",\"to\":" + Q(Zone(p, destination)), () => -1,
                () => ",\"located\":" + (card.location == destination ? "true" : "false"));
        }

        internal static void Choice(Player p, string kind, DeckCard source, List<DeckCard> options,
                                    IEnumerable<DeckCard> selected, int amount, bool optional, int window)
        {
            Emit(Header(p), "choice", ",\"id\":" + (current?.Id ?? 0) + ",\"at\":" + (current?.Line() ?? -1)
                + ",\"kind\":" + Q(kind) + Source(source) + ",\"window\":" + window
                + ",\"options\":" + Tokens(options) + ",\"selected\":" + Tokens(selected)
                + ",\"amount\":" + amount + ",\"optional\":" + (optional ? "true" : "false"));
        }
    }
}
