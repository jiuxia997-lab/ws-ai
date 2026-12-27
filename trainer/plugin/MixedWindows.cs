using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.IO;
using System.Security.Cryptography;
using HarmonyLib;

namespace WsTrain
{
    // Installed only in the isolated mixed probe.
    internal static class MixedWindows
    {
        private const string Build = "ad39bf8ea8c4c05fae8708b22f35247b1c741e77076945f9fa0db7a1276f6bd7";
        private static bool guarded;
        private static int serial;
        private static DeckCard peek, returning;
        private static string returnKey;

        private static string Key(Player p, string kind) =>
            "{\"session\":\"" + NativeSession.Id + "\",\"episode\":" + (Plugin.GameCount + 1)
            + ",\"seat\":" + (p.isPlayer2 ? 2 : 1) + ",\"window\":" + (++serial)
            + ",\"kind\":\"" + kind + "\",\"offset\":" + NativeSession.Offset;

        private static void Record(string key, string phase, string detail) =>
            Plugin.Log("WINDOW " + key + ",\"phase\":\"" + phase + "\",\"cursor\":" + NativeSession.Offset + detail + "}");

        private static string Board(Player p) =>
            string.Join("/", new[] { p, p.opponent }.Select(x =>
                string.Join(":", new[] { x.hand, x.deck, x.waitingRoom, x.stock, x.clock, x.levelZone, x.scryArea }
                    .Select(z => z == null ? "-" : string.Join(",", z.GetContents().Select(c => c.cardInstanceID))))
                + ":" + string.Join(",", x.GetCardsInLocation(GameLocation.Stage)
                    .Select(c => c.cardInstanceID + "." + c.battlePosition))));

        [HarmonyPrefix, HarmonyPatch(typeof(DebugConsole), "Close")]
        private static bool Guard(DebugConsole __instance, ref bool ___isOpen, List<DebugConsoleButton> ___buttons)
        {
            var p = __instance.player;
            if (guarded || Plugin.GameCount != 0 || p == null || p.isAI || p.ai != null ||
                p.opponent == null || !p.opponent.isAI || p.opponent.ai != null ||
                !new System.Diagnostics.StackTrace().GetFrames().Any(f =>
                    f.GetMethod().DeclaringType == typeof(DebugConsole) && f.GetMethod().Name == "Start"))
                return true;
            using (var hash = SHA256.Create())
            using (var file = File.OpenRead(typeof(DebugConsole).Assembly.Location))
                if (BitConverter.ToString(hash.ComputeHash(file)).Replace("-", "").ToLowerInvariant() != Build)
                    return true;
            // Preserve Close's UI effects. No AI exists to receive printAIMessages.
            guarded = true;
            // No changes to the frozen AI.
            var before = p.ai == null && p.opponent.ai == null && !p.isAI && p.opponent.isAI;
            ___isOpen = false;
            foreach (var button in ___buttons) button.gameObject.SetActive(false);
            Plugin.Log("MIXED_GUARD display_only unchanged=" +
                (before && p.ai == null && p.opponent.ai == null && !p.isAI && p.opponent.isAI));
            return false;
        }

        internal static void Ready(Player p)
        {
            Plugin.Log("MIXED_READY controlled=" + (p.ai is RemoteAI) + " opponent=" +
                (p.opponent.ai == null ? "missing" : p.opponent.ai.GetType().Name) +
                " hand=" + p.hand.size + " deck=" + p.deck.size);
        }

        internal static void Reset()
        {
            if (returning != null) Plugin.Log("MIXED_REJECT incomplete_scry");
            peek = returning = null;
            if (payer != null) Plugin.Log("MIXED_REJECT pending_payment");
            payer = null;
            paid = null;
            cost = null;
            if (reorderKey != null) Plugin.Log("MIXED_REJECT pending_reorder");
            reorderKey = null;
            if (responding != null) Plugin.Log("MIXED_REJECT pending_counter");
            responding = null;
            if (mainKey != null) Plugin.Log("MIXED_REJECT pending_main");
            mainKey = null;
            serial = 0;
            MixedTransactions.Reset();
        }

        internal static void Move(DeckCard c, CardZone destination, ref IEnumerator routine)
        {
            MixedTransactions.Move(c, destination, ref routine);
            MainCall("move", c);
            var p = c?.owner;
            if (p == null || !Plugin.ControlsSeat(p.isPlayer2 ? 2 : 1)) return;
            if (c == returning && returning != null && c.location == p.scryArea && destination == p.deck)
                routine = Return(routine, p, c, returnKey);
            else if (c.location == p.deck && destination == p.scryArea)
                peek = p.deck.size == 1 && c == p.deck.topCard && p.scryArea.size == 0 ? c : null;
            else if (c == peek) peek = null;
        }

        internal static bool KeepSoleCard(Player p)
        {
            if (peek == null || returning != null || p.deck.size != 0 || p.scryArea.size != 1 ||
                peek != p.scryArea.topCard || peek.location != p.scryArea || peek.owner != p) return false;
            returning = peek;
            peek = null;
            returnKey = Key(p, "sole_return");
            Record(returnKey, "enter", ",\"instance\":" + returning.cardInstanceID + ",\"deck\":0,\"scry\":1");
            return true;
        }

        private static IEnumerator Return(IEnumerator inner, Player p, DeckCard card, string key)
        {
            yield return inner;
            if (returning != card || card.location != p.deck || p.deck.topCard != card ||
                p.deck.size != 1 || p.scryArea.size != 0) Plugin.Log("MIXED_REJECT scry_return");
            else Record(key, "return", ",\"instance\":" + card.cardInstanceID + ",\"deck\":1,\"scry\":0");
            returning = null;
        }

        private static string Ids(IEnumerable<DeckCard> cards) =>
            "[" + string.Join(",", cards.Select(c => c.cardInstanceID.ToString())) + "]";

        private static Player payer;
        private static EffectCost cost;
        private static DeckCard[] paid;
        private static string paymentKey;

        [HarmonyPostfix, HarmonyPatch(typeof(Player), nameof(Player.PayCost))]
        private static void Payment(Player __instance, EffectCost cost, DeckCard effectOwner, ref IEnumerator __result)
        {
            MixedTransactions.Payment(__instance, cost, effectOwner, ref __result);
            // Sync uses the active PayCost iterator, never a global window across yields.
            if (!NativeSync.Enabled && Plugin.ControlsSeat(__instance.isPlayer2 ? 2 : 1) && cost != null && cost.costType == CostType.Discard
                && cost.and == null && cost.orOptions.Count == 0)
                __result = WatchPayment(__result, __instance, cost);
        }

        private static IEnumerator WatchPayment(IEnumerator inner, Player p, EffectCost item)
        {
            if (payer != null)
            {
                Plugin.Log("MIXED_REJECT overlapping_payment");
                yield return inner;
                yield break;
            }
            payer = p;
            cost = item;
            yield return inner;
            if (paid != null)
            {
                bool matched = p.cardsSentToPayTheCost.SequenceEqual(paid)
                    && paid.All(c => c.location == p.waitingRoom && !p.hand.GetContents().Contains(c));
                Record(paymentKey, "return", ",\"paid\":" + Ids(p.cardsSentToPayTheCost)
                    + ",\"matched\":" + (matched ? "true" : "false") + ",\"hand\":" + Ids(p.hand.GetContents())
                    + ",\"waiting\":" + Ids(p.waitingRoom.GetContents()));
                // This receipt proves payment only. The enclosing effect still needs its own contract.
                Plugin.Log("MIXED_REJECT payment_effect_unverified");
            }
            paid = null;
            payer = null;
            cost = null;
        }

        internal static bool ObserveDiscard(Player p, int amount, List<DeckCard> options, List<DeckCard> selected)
        {
            if (payer != p || paid != null || amount != cost.value1 || amount <= 0 ||
                selected.Count != amount || selected.Distinct().Count() != amount ||
                options.Any(c => c.location != p.hand) || selected.Any(c => !options.Contains(c))) return false;
            paid = selected.ToArray();
            paymentKey = Key(p, "discard_cost");
            MixedTransactions.Choice(p, "discard", null, options, selected, amount, false, serial);
            Record(paymentKey, "enter", ",\"options\":" + Ids(options) + ",\"selected\":" + Ids(paid)
                + ",\"hand\":" + Ids(p.hand.GetContents()) + ",\"amount\":" + amount);
            return true;
        }

        internal static void Target(Player p, List<DeckCard> options, bool optional, int amount,
                                    DeckCard source, Action choose)
        {
            var key = Key(p, "target");
            int window = serial;
            var original = options.ToArray();
            Record(key, "enter", ",\"options\":" + Ids(options) + ",\"amount\":" + amount
                + ",\"optional\":" + (optional ? "true" : "false") + ",\"source\":" + (source == null ? "-1" : source.cardInstanceID.ToString()));
            MixedTransactions.Choose(window, choose);
            MixedTransactions.Choice(p, "target", source, options, p.selectedCards, amount, optional, window);
            var indices = p.selectedCards.Select(c => Array.FindIndex(original, x => ReferenceEquals(x, c))).ToArray();
            bool valid = original.Distinct().Count() == original.Length && indices.All(i => i >= 0)
                && indices.Length == indices.Distinct().Count() && indices.Length <= amount
                && (optional || indices.Length == Math.Min(amount, original.Length));
            Record(key, "return", ",\"selected\":" + Ids(p.selectedCards)
                + ",\"indices\":[" + string.Join(",", indices) + "],\"valid\":" + (valid ? "true" : "false"));
            if (!valid) Plugin.Log("MIXED_REJECT invalid_target_selection");
            if (NativeSync.Enabled && valid && original.Length == 0 && amount >= 0 && p.selectedCards.Count == 0
                && MixedTransactions.BindEmptyTarget(p, source, window, optional))
                return;
            if (NativeSync.Enabled && valid && MixedTransactions.InPayment
                && MixedTransactions.BindCostTarget(p, source, window, optional, amount, original, p.selectedCards))
                return;
            if (NativeSync.Enabled && valid && amount > 1 && original.Length > 0
                && MixedTransactions.BindTeacherMultiTarget(p, source, window, optional, amount, original, p.selectedCards))
                return;
            if (NativeSync.Enabled && valid && amount == 1 && original.Length > 0
                && source != null && source.owner != p && !MixedTransactions.InEffectBody)
                return;
            Plugin.Log("MIXED_REJECT target_effect_unverified");
        }

        private static string reorderKey;
        private static DeckCard[] domain;
        private static List<DeckCard> expected;

        [HarmonyPrefix, HarmonyPatch(typeof(CardZone), nameof(CardZone.SwapIndividualCards))]
        private static void Swap(DeckCard __0, DeckCard __1)
        {
            MainCall("swap_cards", __0);
            if (reorderKey == null) return;
            int a = expected.IndexOf(__0), b = expected.IndexOf(__1);
            if (a < 0 || b < 0 || a == b || !domain.Contains(__0) || !domain.Contains(__1))
            {
                Plugin.Log("MIXED_REJECT reorder_domain");
                return;
            }
            Record(reorderKey, "swap", ",\"a\":" + a + ",\"b\":" + b);
            expected[a] = __1;
            expected[b] = __0;
        }

        [HarmonyPrefix, HarmonyPatch(typeof(AIVersion6), nameof(AIVersion6.ReorderTopCardsOfDeck))]
        private static bool ReplaceOrder(AIVersion6 __instance,List<DeckCard> __0,ref IEnumerator __result)
        {
            if (__instance is RemoteAI remote && remote.MixedControlled)
            {
                Plugin.Log("ORDER_INTERCEPT "+NativeSession.Id);
                __result=Order(remote,remote.MixedPlayer,__0.ToArray());
                return false;
            }
            if (__instance.GetComponent<Player>()?.isPlayer2==true) ProbeDispatch.Reject("foreign reorder");
            return true;
        }

        private static IEnumerator Order(RemoteAI bot,Player p,DeckCard[] cards)
        {
            var deck=p.deck.GetContents().ToList();
            var top=deck.AsEnumerable().Reverse().Take(cards.Length).ToArray();
            if (reorderKey!=null || cards.Length<1 || cards.Length>2 || top.Length!=cards.Length ||
                cards.Distinct().Count()!=cards.Length || !top.All(cards.Contains))
                throw NativeSync.Fail("unsupported reorder");
            reorderKey=Key(p,"reorder");
            expected=deck;
            domain=top;
            string Detail() {
                var visible=p.deck.GetContents().AsEnumerable().Reverse().Take(cards.Length).ToArray();
                return ",\"uids\":["+string.Join(",",visible.Select(c=>c.cardInstanceID))+
                       "],\"ids\":["+string.Join(",",visible.Select(c=>ReplayTrace.Q(c.id)))+"]";
            }
            Record(reorderKey,"enter",",\"count\":"+cards.Length+",\"size\":"+deck.Count+Detail());
            var d=bot.OrderChoice(top);
            if(d.Index==1) yield return p.StartCoroutine(CardZone.SwapIndividualCards(top[0],top[1]));
            var actual=p.deck.GetContents().ToList();
            if(!expected.SequenceEqual(actual) || actual.Last()!=top[d.Index]) throw NativeSync.Fail("order result");
            Record(reorderKey,"return",",\"decision\":"+d.Id+",\"index\":"+d.Index+Detail());
            NativeSession.Receipt(d,d.Action);
            reorderKey=null;
            expected=null;
            domain=null;
        }

        internal static void Finish()
        {
            if(slotCard!=null || counterCard!=null) throw NativeSync.Fail("unbound call");
            MixedTransactions.Seal();
            Plugin.Log("MIXED_END windows=" + serial + " pending=" + (returning != null || payer != null || reorderKey != null || responding != null || mainKey != null));
        }

        private static string mainKey;
        private static List<string> mainCalls;

        internal static void Main(Player p, bool enter)
        {
            if (enter)
            {
                if (mainKey != null) Plugin.Log("MIXED_REJECT overlapping_main");
                mainKey = Key(p, "teacher_main");
                mainCalls = new List<string>();
            }
            if (mainKey == null)
            {
                Plugin.Log("MIXED_REJECT missing_main");
                return;
            }
            Record(mainKey, enter ? "enter" : "return", ",\"turn\":" + p.game.turnCounter
                + ",\"board\":\"" + Board(p) + "\",\"calls\":[" + string.Join(",", mainCalls) + "]");
            if (enter) MixedTransactions.MainWindow = serial;
            else MixedTransactions.MainWindow = 0;
            MixedTransactions.InMain = enter;
            if (!enter) mainKey = null;
        }

        private static void MainCall(string action, DeckCard card)
        {
            if (mainKey != null)
                mainCalls.Add("\"" + action + ":" + (card == null ? "-" : card.cardInstanceID.ToString()) + "\"");
        }

        [HarmonyPrefix, HarmonyPatch(typeof(Player), nameof(Player.UseAct))]
        private static void Act(DeckCard __0) => MainCall("act", __0);

        [HarmonyPrefix, HarmonyPatch(typeof(Player), nameof(Player.UseHandAction))]
        private static void Hand(DeckCard __0) => MainCall("hand", __0);

        [HarmonyPrefix, HarmonyPatch(typeof(Player), nameof(Player.PlaceCardOnStage))]
        private static void Stage(DeckCard __0,CardZone __1)
        {
            MainCall("place", __0);
            if(slotCard==null || __0.owner!=slotCard.owner) return;
            if(__0!=slotCard || __1!=slotZone) throw NativeSync.Fail("wrong placement");
            Plugin.Log("BOUND slot_place "+slotId+" "+slotUid+" "+__0.id+" "+Array.IndexOf(RemoteAI.Slots(__0.owner),__1));
            slotCard=null;
        }
        static DeckCard slotCard,counterCard;
        static CardZone slotZone;
        static int slotId,slotUid,counterId;
        internal static CardZone ExpectSlot(DeckCard c,CardZone z,int id)
        {
            if(slotCard!=null) throw NativeSync.Fail("pending placement");
            slotCard=c;slotUid=c.cardInstanceID;slotZone=z;slotId=id;
            return z;
        }
        static CardActionType counterKind;
        internal static void ExpectCounter(DeckCard c,int id,CardActionType kind)
        {
            if(counterCard!=null) throw NativeSync.Fail("pending counter");
            counterCard=c;counterId=id;counterKind=kind;
        }
        static void CounterCall(DeckCard c,string kind)
        {
            if(counterCard==null) return;
            if(counterCard!=c || kind!=counterKind.ToString()) throw NativeSync.Fail("wrong counter");
            Plugin.Log("BOUND counter "+counterId+" "+c.cardInstanceID+" "+c.id+" "+kind);
            counterCard=null;
        }

        [HarmonyPrefix, HarmonyPatch(typeof(CardZone), nameof(CardZone.SwapContents))]
        private static void Exchange(CardZone __0, CardZone __1)
        {
            if (mainKey == null) return;
            MainCall("swap_from", __0?.topCard);
            MainCall("swap_to", __1?.topCard);
        }

        private static Player responding;
        private static List<string> calls;

        [HarmonyPrefix, HarmonyPatch(typeof(Player), nameof(Player.UseBackup))]
        private static void Backup(Player __instance, DeckCard __0)
        {
            CounterCall(__0,"UseBackup");
            if (responding == __instance) calls.Add("\"" + __0.cardInstanceID + ":UseBackup\"");
        }

        [HarmonyPrefix, HarmonyPatch(typeof(Player), nameof(Player.PlayEvent))]
        private static void Event(Player __instance, DeckCard __0)
        {
            MainCall("event", __0);
            CounterCall(__0,"PlayEvent");
            if (responding == __instance) calls.Add("\"" + __0.cardInstanceID + ":PlayEvent\"");
        }

        private static string[] Options(Player p) => p.hand.GetContents().SelectMany(c =>
            c.GetActionList(false, p).Where(a => a.actionType == CardActionType.UseBackup ||
                a.actionType == CardActionType.PlayEvent).Select(a => "\"" + c.cardInstanceID + ":" + a.actionType + "\"")).ToArray();

        internal static IEnumerator Counter(IEnumerator inner, Player p, DeckCard attacker, DeckCard defender)
        {
            if (responding != null)
            {
                Plugin.Log("MIXED_REJECT overlapping_counter");
                yield return inner;
                yield break;
            }
            responding = p;
            calls = new List<string>();
            var key = Key(p, "counter");
            var opts = Options(p);
            var before = Board(p);
            var turn = p.game.turnCounter;
            string Detail() => ",\"turn\":" + p.game.turnCounter + ",\"attacker\":" + attacker.cardInstanceID
                + ",\"defender\":" + defender.cardInstanceID + ",\"board\":\"" + Board(p) + "\"";
            Record(key, "enter", ",\"options\":[" + string.Join(",", opts) + "]" + Detail());
            yield return inner;
            responding = null;
            var after = Options(p);
            Record(key, "dispatch", ",\"calls\":[" + string.Join(",", calls) + "]");
            Record(key, "return", ",\"options\":[" + string.Join(",", after) + "]" + Detail());
            if (NativeSync.Enabled && calls.Count == 1 && opts.Contains(calls[0]) && turn == p.game.turnCounter)
            {
                MixedTransactions.LogTeacherCounter(p, calls[0], attacker, defender);
                yield break;
            }
            if (calls.Count != 0 || !opts.SequenceEqual(after) || before != Board(p) || turn != p.game.turnCounter)
                Plugin.Log("MIXED_REJECT nonempty_or_changed_counter");
        }
    }
}
