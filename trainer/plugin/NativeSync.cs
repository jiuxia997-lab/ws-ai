using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using HarmonyLib;

namespace WsTrain
{
    // Isolated one-episode extension. No changes to V6 menus or the original iterators.
    internal static class NativeSync
    {
        internal static bool Enabled => Plugin.SyncA2 != null && Plugin.SyncA2.Value;
        private static int turn = -1, main, moves;
        private static string last = "null";
        private static bool aborted;
        [HarmonyPrefix, HarmonyPatch(typeof(GameManager), "BeginGame")]
        private static void StartFrozen()
        {
            if (!int.TryParse(Environment.GetEnvironmentVariable("WS_V6_GAME_SEED"), out int seed) || seed <= 0)
                throw Fail("missing frozen seed");
            UnityEngine.Random.InitState(seed);
            Plugin.Log("SYNC_SEED " + seed);
        }
        internal static Exception Fail(string why)
        {
            if (!aborted)
            {
                aborted = true;
                Plugin.Log("SYNC_ABORT " + why);
                NativeSession.Write("{\"event\":\"sync_abort\",\"reason\":" + ReplayTrace.Q(why) + "}");
                UnityEngine.Application.Quit(1);
            }
            return new InvalidOperationException("sync: " + why);
        }

        private static void Advance(Player p)
        {
            if (aborted) throw Fail("already aborted");
            if (turn == p.game.turnCounter) return;
            if (turn > p.game.turnCounter || Plugin.GameCount != 0) throw Fail("turn reset");
            main = moves = 0;
            last = "null";
            turn = p.game.turnCounter;
        }

        private static string Id(DeckCard c) => c == null ? "null" : c.cardInstanceID.ToString();
        internal static string Snapshot(Player p, string effect)
        {
            Advance(p);
            return ",\"sync\":{\"version\":\"a2_sync_v1\",\"turn\":" + turn
                + ",\"main\":" + main + ",\"moves\":" + moves + ",\"last\":"
                + (p.game.turnPlayer == p ? last : "null") + ",\"stage\":["
                + string.Join(",", RemoteAI.Slots(p).Select(z => Id(z.topCard))) + "],\"effect\":" + effect + "}";
        }

        private static bool Main(Player p) => p != null && p.game.turnPlayer == p && p.game.phase.ToString() == "Main";
        private static void Count(Player p, string kind, string swap = "null")
        {
            Advance(p);
            main++;
            if (kind == "move") moves++;
            last = swap;
            Plugin.Log("SYNC_COUNT " + turn + " " + main + " " + moves + " " + kind + " " + swap);
        }

        // V6 as well as the model can be the turn player when an effect asks the model.
        [HarmonyPostfix, HarmonyPatch(typeof(AIVersion6), "PlayCharacterFromHand")]
        private static void Character(DeckCard card, CardZone destination, ref IEnumerator __result)
        {
            if (Main(card.owner)) __result = WatchPlay(__result, card.owner, card, destination);
        }

        private static DeckCard playing;
        private static CardZone slot;
        private static IEnumerator WatchPlay(IEnumerator inner, Player p, DeckCard card, CardZone destination)
        {
            bool counted = false;
            while (true)
            {
                if (playing != null) throw Fail("overlapping play");
                playing = counted ? null : card;
                slot = destination;
                bool more;
                try { more = inner.MoveNext(); counted |= playing == null; }
                finally { playing = null; slot = null; }
                if (!more) break;
                yield return inner.Current;
            }
            if (!counted && !p.game.gameEnded) throw Fail("unconfirmed play");
        }

        [HarmonyPrefix, HarmonyPatch(typeof(Player), nameof(Player.PlaceCardOnStage))]
        private static void Place(Player __instance, DeckCard __0, CardZone __1)
        {
            if (playing != null && playing == __0 && slot == __1 && Main(__instance))
            {
                Count(__instance, "play_char");
                playing = null;
            }
        }

        [HarmonyPostfix, HarmonyPatch(typeof(Player), nameof(Player.PlayEvent))]
        private static void Event(Player __instance, DeckCard card, ref IEnumerator __result)
        {
            if (Main(__instance)) __result = AfterEvent(__result, __instance, card);
        }

        private static IEnumerator AfterEvent(IEnumerator inner, Player p, DeckCard card)
        {
            yield return inner;
            if (card.location == p.hand) throw Fail("event unverified");
            Count(p, "play_event");
        }

        [HarmonyPrefix, HarmonyPatch(typeof(DeckCard), nameof(DeckCard.DoEffect))]
        private static void Act(DeckCard __instance, CardEffectCategory cardEffectCategory)
        {
            if (cardEffectCategory == CardEffectCategory.Act && Main(__instance.owner))
                Count(__instance.owner, "use_act");
        }

        [HarmonyPostfix, HarmonyPatch(typeof(CardZone), nameof(CardZone.SwapContents))]
        private static void Swap(CardZone zone1, CardZone zone2, ref IEnumerator __result)
        {
            var p = zone1.owner;
            if (!Main(p) || zone2.owner != p || MixedTransactions.InTransaction) return;
            var slots = RemoteAI.Slots(p);
            int a = Array.IndexOf(slots, zone1), b = Array.IndexOf(slots, zone2);
            if (a < 0 || b < 0) return;
            if (zone1.topCard == null)
                __result = AfterSwap(__result, p, zone2, zone1, b, a);
            else __result = AfterSwap(__result, p, zone1, zone2, a, b);
        }

        private static IEnumerator AfterSwap(IEnumerator inner, Player p, CardZone a, CardZone b, int from, int to)
        {
            var first = a.topCard;
            var second = b.topCard;
            string pair = Id(first) + (second == null ? "" : "," + Id(second));
            yield return inner;
            if (first == null || a.topCard != second || b.topCard != first ||
                pair != Id(first) + (second == null ? "" : "," + Id(second))) throw Fail("swap identity");
            Count(p, "move", "{\"from\":" + from + ",\"to\":" + to + ",\"pair\":[" + pair + "]}");
        }
    }

    public partial class RemoteAI
    {
        private bool SyncBinary(DeckCard card, CardEffect effect, string route)
        {
            var ctx = MixedTransactions.SyncContext(card, effect, route);
            var decision = Decide("yesno", new List<NativeAction> {
                Skip("decline"), new NativeAction { Kind = "accept" }
            }, true, 1, ctx);
            MixedTransactions.Bind(decision);
            NativeSession.Receipt(decision, decision.Action);
            return decision.Index == 1;
        }

        private void SyncTarget(DeckCard source, List<DeckCard> pool, bool optional)
        {
            if (pool.Count == 0)
            {
                player.ClearSelectedCards();
                Plugin.Log("SYNC_EMPTY target");
                return;
            }
            if (pool.Any(c => c == null) || pool.Distinct().Count() != pool.Count)
                throw NativeSync.Fail("target pool");
            var tokens = MixedTransactions.SearchTokens(pool);
            var ctx = MixedTransactions.SyncContext(source, null, "target", pool, optional, tokens);
            var identities = pool.Select(c => c.cardInstanceID).ToArray();
            var choices = pool.Select((c, i) => new NativeAction { Kind = "choose", Target = c, SearchToken = tokens?[i] }).ToList();
            if (optional) choices.Add(Skip());
            var decision = Decide("choose", choices, optional, 1, ctx);
            if (!pool.Select(c => c.cardInstanceID).SequenceEqual(identities)
                || (tokens != null && (!tokens.SequenceEqual(MixedTransactions.SearchTokens(pool))
                    || pool.Any(c => c.location != player.deck))))
                throw NativeSync.Fail("changed target pool");
            player.ClearSelectedCards();
            if (!decision.Action.Skip) player.selectedCards.Add(decision.Action.Target);
            if (decision.Action.Skip ? player.selectedCards.Count != 0 :
                player.selectedCards.Count != 1 || player.selectedCards[0] != pool[decision.Index])
                throw NativeSync.Fail("selected cards");
            MixedTransactions.Bind(decision);
            MixedTransactions.Choice(player, "target", source, pool, player.selectedCards, 1, optional, decision.Id);
            NativeSession.Receipt(decision, decision.Action);
        }
    }
}
