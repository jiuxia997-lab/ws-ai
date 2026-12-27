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
    internal static partial class MixedTransactions
    {
        private sealed class Call
        {
            public int Id;
            public DeckCard Moving;
            public DeckCard PublicReveal;
            public DeckCard SourceCard;
            public CardEffect Effect;
            public string Route;
            public NativeDecision Charge;
            public bool Paid;
            public Call PaymentOwner;
            public Call MandatoryEffectOwner;
            public Call ActOwner;
            public EffectCost Cost;
            public Player Payer;
            public Call Debit;
            public readonly List<DeckCard> Discards = new List<DeckCard>();
            public readonly List<DeckCard> Sends = new List<DeckCard>();
            public readonly HashSet<int> Picks = new HashSet<int>();
            public readonly List<DeckCard> Arrived = new List<DeckCard>();
            public readonly List<DeckCard> SendArrived = new List<DeckCard>();
            public readonly List<EmptyTargetCheck> EmptyTargets = new List<EmptyTargetCheck>();
            public readonly List<int> TeacherMultiTargetWindows = new List<int>();
            public Func<bool> Done;
            public readonly List<NativeDecision> Answers = new List<NativeDecision>();
            public CardZone Destination;
            public string Key;
            public IEnumerator Inner;
            public Func<int> Line;
            public Func<string> End;
        }

        private sealed class EmptyTargetCheck
        {
            public int Window;
            public int Line;
            public string Command;
            public bool Optional;
            public int LevelBefore;
            public string StateBefore;
            public int MoveCountBefore;
        }

        internal static bool InMain;
        private static void Dispatch(Player p, DeckCard card, CardEffect effect, CardActionType action,
                                     CardZone slot, ref IEnumerator inner)
        {
            if ((!InMain && issuing == null) || card == null || p == null || !Plugin.ControlsSeat(p.isPlayer2 ? 2 : 1)) return;
            if (issuing != null && (action != CardActionType.UseAct || effect != issuing.Request.Action.Effect))
                throw NativeSync.Fail("ACT dispatch identity");
            var options = card.GetActionList(false, p).ToArray();
            int[] matches = options.Select((a, i) => a.actionType == action &&
                (effect == null || ReferenceEquals(a.actEffect, effect)) ? i : -1).Where(i => i >= 0).ToArray();
            if (issuing != null && matches.Length != 1) throw NativeSync.Fail("ACT dispatch menu");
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

        // Side ledger: schedulers are not synchronous DoEffect children.
        private static int relations;
        private static int targetWindow;
        private static GameManager.QueuedAction resolving;
        private static string Relation(Player p, string kind) => Header(p)
            + ",\"seq\":" + (++relations) + ",\"offset\":" + NativeSession.Offset
            + ",\"call\":" + (current?.Id ?? 0) + ",\"line\":" + (current?.Line() ?? -1)
            + ",\"kind\":" + Q(kind);

        private static void Log(string key, string data) => Plugin.Log("REL " + key + data + "}");

        private static string Nodes(EffectCost head)
        {
            var nodes = new List<string>();
            var seen = new HashSet<EffectCost>();
            for (var c = head; c != null && seen.Add(c); c = c.and)
                nodes.Add("{\"ref\":" + Token(c) + ",\"type\":" + Q(c.costType.ToString()) +
                    ",\"amount\":" + c.value1 + ",\"and\":" + Token(c.and) + ",\"or\":["
                    + string.Join(",", c.orOptions.Select(x => Token(x))) + "]}");
            return "[" + string.Join(",", nodes) + "]";
        }

        [HarmonyPostfix, HarmonyPatch(typeof(Player), nameof(Player.CanPayCost))]
        private static void Check(Player __instance, EffectCost __0, DeckCard __1, bool __result)
        {
            if (current == null || !Plugin.ControlsSeat(__instance.isPlayer2 ? 2 : 1)) return;
            Log(Relation(__instance, "check"), Source(__1) + ",\"nodes\":" + Nodes(__0)
                + ",\"ok\":" + (__result ? "true" : "false"));
        }

        private static int PayingNode()
        {
            if (current == null) return 0;
            var field = AccessTools.Field(current.Inner.GetType(), "cost");
            return field == null ? 0 : Token(field.GetValue(current.Inner));
        }

        [HarmonyPostfix, HarmonyPatch(typeof(Player), nameof(Player.PayStock))]
        private static void Stock(Player __instance, int __0, ref IEnumerator __result)
        {
            if (current == null || !Plugin.ControlsSeat(__instance.isPlayer2 ? 2 : 1)) return;
            var p = __instance;
            var node = PayingNode();
            Log(Relation(p, "stock"), ",\"node\":" + node + ",\"amount\":" + __0 + ",\"stock\":" + Tokens(p.stock.GetContents()));
            __result = StockReturn(__result, p, node, current.Id);
        }

        private static IEnumerator StockReturn(IEnumerator inner, Player p, int node, int id)
        {
            yield return inner;
            Log(Relation(p, "stock_return"), ",\"node\":" + node + ",\"payment\":" + id + ",\"stock\":" + Tokens(p.stock.GetContents()));
        }

        internal static void Discard(Player p, List<DeckCard> options, List<DeckCard> selected)
        {
            if (current == null || selected == null) return;
            Log(Relation(p, "discard"), ",\"node\":" + PayingNode() + ",\"options\":" + Tokens(options)
                + ",\"selected\":" + Tokens(selected) + ",\"uids\":[" + string.Join(",", selected.Select(c => c.cardInstanceID)) + "]");
        }

        // Only entered synchronously during MoveNext of this exact payment.
        internal static void BindDiscard(Player p, int seat, int amount,
            List<DeckCard> options, List<DeckCard> selected)
        {
            var pay = current;
            int node = PayingNode();
            var owner = pay?.PaymentOwner;
            var mandatory = pay?.MandatoryEffectOwner;
            bool validOwner = pay?.ActOwner != null
                || (owner?.Effect != null && owner.SourceCard == pay.SourceCard && owner.Charge.Index == 1
                    && owner.Charge.Seat == seat && owner.Charge.Episode == Plugin.GameCount + 1)
                || (mandatory?.Effect != null && mandatory.SourceCard == pay.SourceCard && mandatory.Payer == p);
            if (pay?.Cost == null || pay.Payer != p || !validOwner || seat != (p.isPlayer2 ? 2 : 1) || node == 0)
                throw NativeSync.Fail("discard parent");
            var visited = new HashSet<int>();
            EffectCost match = null;
            for (var n = pay.Cost; n != null; n = n.and)
            {
                if (!visited.Add(Token(n)) || n.orOptions.Count != 0)
                    throw NativeSync.Fail("ambiguous payment chain");
                if (Token(n) == node) match = n;
            }
            if (match == null || match.costType != CostType.Discard || amount <= 0 ||
                match.value1 != amount || selected.Count != amount || !pay.Picks.Add(node) ||
                options.Select(x => x.cardInstanceID).Distinct().Count() != options.Count ||
                options.Any(x => x.location != p.hand || !p.hand.GetContents().Contains(x)) ||
                selected.Any(x => !options.Contains(x) || pay.Discards.Contains(x)))
                throw NativeSync.Fail("invalid discard node");
            pay.Discards.AddRange(selected);
            Choice(p, "discard", pay.SourceCard, options, selected, amount, false, node);
        }

        // Only entered synchronously during MoveNext of this exact payment for Send costs.
        internal static void BindSacrifice(Player p, int seat, int amount,
            List<DeckCard> options, List<DeckCard> selected)
        {
            var pay = current;
            int node = PayingNode();
            var owner = pay?.PaymentOwner;
            var mandatory = pay?.MandatoryEffectOwner;
            bool validOwner = pay?.ActOwner != null
                || (owner?.Effect != null && owner.SourceCard == pay.SourceCard && owner.Charge.Index == 1
                    && owner.Charge.Seat == seat && owner.Charge.Episode == Plugin.GameCount + 1)
                || (mandatory?.Effect != null && mandatory.SourceCard == pay.SourceCard && mandatory.Payer == p);
            if (pay?.Cost == null || pay.Payer != p || !validOwner || seat != (p.isPlayer2 ? 2 : 1) || node == 0)
                throw NativeSync.Fail("send parent");
            var visited = new HashSet<int>();
            EffectCost match = null;
            for (var n = pay.Cost; n != null; n = n.and)
            {
                if (!visited.Add(Token(n)) || n.orOptions.Count != 0)
                    throw NativeSync.Fail("ambiguous payment chain");
                if (Token(n) == node) match = n;
            }
            if (match == null || (match.costType != CostType.Send && match.costType != CostType.SendToBottom) || amount <= 0 ||
                match.value1 != amount || selected == null || selected.Count != amount || !pay.Picks.Add(node) ||
                options.Select(x => x.cardInstanceID).Distinct().Count() != options.Count ||
                selected.Any(x => !options.Contains(x) || pay.Sends.Contains(x)))
                throw NativeSync.Fail("invalid send node");
            pay.Sends.AddRange(selected);
            Log(Relation(p, "send"), ",\"node\":" + node + ",\"options\":" + Tokens(options)
                + ",\"selected\":" + Tokens(selected) + ",\"uids\":[" + string.Join(",", selected.Select(c => c.cardInstanceID)) + "]");
            Choice(p, "send", pay.SourceCard, options, selected, amount, false, node);
        }

        internal static bool BindEmptyTarget(Player p, DeckCard source, int window, bool optional)
        {
            var call = current;
            if (call?.Effect == null || p == null || source == null || call.SourceCard != source ||
                call.Payer != p || !Plugin.ControlsSeat(p.isPlayer2 ? 2 : 1))
                return false;
            int pc = call.Line();
            var lines = call.Effect.lines;
            if (lines == null || pc < 0 || pc >= lines.Count) return false;
            string cmd = (lines[pc] ?? "").Split(' ')[0];
            if (cmd != "SearchLocationForTargets" && cmd != "SearchDeck" && cmd != "SearchWaitingRoom"
                && !cmd.StartsWith("Choose"))
                return false;
            string snap = State(p);
            call.EmptyTargets.Add(new EmptyTargetCheck
            {
                Window = window,
                Line = pc,
                Command = cmd,
                Optional = optional,
                LevelBefore = p.level,
                StateBefore = snap,
                MoveCountBefore = sequence,
            });
            Log(Relation(p, "empty_target"), Source(source) + ",\"window\":" + window
                + ",\"command\":" + Q(cmd) + ",\"optional\":" + (optional ? "true" : "false")
                + ",\"level\":" + p.level + ",\"state\":" + snap);
            return true;
        }

        internal static bool BindTeacherMultiTarget(Player p, DeckCard source, int window, bool optional,
            int amount, DeckCard[] options, IEnumerable<DeckCard> selected)
        {
            var call = current;
            if (call?.Effect == null || p == null || source == null || call.SourceCard != source ||
                call.Payer != p || !Plugin.ControlsSeat(p.isPlayer2 ? 2 : 1) || amount <= 1 ||
                options == null || options.Length == 0 || selected == null)
                return false;
            int pc = call.Line();
            var lines = call.Effect.lines;
            if (lines == null || pc < 0 || pc >= lines.Count) return false;
            string cmd = (lines[pc] ?? "").Split(' ')[0];
            if (cmd != "SearchLocationForTargets" && cmd != "SearchDeck" && cmd != "SearchWaitingRoom"
                && !cmd.StartsWith("Choose"))
                return false;
            call.TeacherMultiTargetWindows.Add(window);
            Log(Relation(p, "teacher_multi_target"), Source(source) + ",\"window\":" + window
                + ",\"command\":" + Q(cmd) + ",\"amount\":" + amount
                + ",\"optional\":" + (optional ? "true" : "false")
                + ",\"options\":" + Tokens(options) + ",\"selected\":" + Tokens(selected));
            return true;
        }

        internal static void LogTeacherCounter(Player p, string callItem, DeckCard attacker, DeckCard defender)
        {
            if (p == null || !Plugin.ControlsSeat(p.isPlayer2 ? 2 : 1)) return;
            Log(Relation(p, "teacher_counter"), ",\"action\":" + callItem
                + ",\"attacker\":" + (attacker == null ? "-1" : attacker.cardInstanceID.ToString())
                + ",\"defender\":" + (defender == null ? "-1" : defender.cardInstanceID.ToString()));
        }

        internal static bool BindCostTarget(Player p, DeckCard source, int window, bool optional,
            int amount, DeckCard[] options, IEnumerable<DeckCard> selected)
        {
            var pay = current;
            if (pay?.Cost == null || p == null || pay.Payer != p || !Plugin.ControlsSeat(p.isPlayer2 ? 2 : 1)
                || options == null || selected == null)
                return false;
            Log(Relation(p, "cost_target"), Source(source) + ",\"window\":" + window
                + ",\"node\":" + PayingNode() + ",\"amount\":" + amount
                + ",\"optional\":" + (optional ? "true" : "false")
                + ",\"options\":" + Tokens(options) + ",\"selected\":" + Tokens(selected));
            return true;
        }

        internal static bool Use(Player p, DeckCard source, CardEffect effect, bool answer)
        {
            Log(Relation(p, "use_effect"), Source(source) + ",\"ability\":" + Token(effect)
                + ",\"yes\":" + (answer ? "true" : "false"));
            return answer;
        }

        internal static void Choose(int window, Action choose)
        {
            var previous = targetWindow;
            targetWindow = window;
            try { choose(); }
            finally { targetWindow = previous; }
        }

        internal static DeckCard Add(Player p, List<DeckCard> options, DeckCard card)
        {
            Log(Relation(p, "add_hand"), ",\"window\":" + targetWindow + ",\"options\":" + Tokens(options)
                + ",\"selected\":" + Token(card));
            return card;
        }

        private static string Location(DeckCard card)
        {
            var pl=card.owner;
            if(card.location==pl.waitingRoom) return "wr";
            if(RemoteAI.Slots(pl).Any(z=>z.topCard==card)) return "stage";
            throw NativeSync.Fail("unbound queue location");
        }
        internal static string Details(List<GameManager.QueuedAction> items) =>
            "["+string.Join(",",items.Select(a=>Queue(a).TrimEnd('}')+",\"uid\":"+a.card.cardInstanceID+
                  ",\"template\":"+Q(a.card.id)+",\"zone\":"+Q(Location(a.card))+
                  ",\"lines\":["+string.Join(",",a.autoEffect.lines.Select(Q))+"]}"))+"]";
        private static string Queue(GameManager.QueuedAction a) =>
            "{\"ref\":" + Token(a) + ",\"source\":" + Token(a.card) + ",\"ability\":" + Token(a.autoEffect) + "}";
        private static string Pool(Player p)
        {
            var list = (List<GameManager.QueuedAction>)AccessTools.Field(typeof(GameManager), "actionPool").GetValue(p.game);
            return "[" + string.Join(",", list.Select(a => Token(a))) + "]";
        }

        internal static GameManager.QueuedAction Order(Player p, List<GameManager.QueuedAction> options, GameManager.QueuedAction selected)
        {
            Log(Relation(p, "order"), ",\"pool\":" + Pool(p) + ",\"options\":[" + string.Join(",", options.Select(Queue))
                + "],\"selected\":" + Token(selected));
            return selected;
        }

        [HarmonyPostfix, HarmonyPatch(typeof(GameManager), "ResolveQueueAction")]
        private static void Resolve(GameManager.QueuedAction act, ref IEnumerator __result)
        {
            if (act?.card != null && act.autoEffect != null && Plugin.ControlsSeat(act.card.owner.isPlayer2 ? 2 : 1))
                __result = ResolveInner(__result, act, act.card.owner);
        }

        private static IEnumerator ResolveInner(IEnumerator inner, GameManager.QueuedAction a, Player p)
        {
            Log(Relation(p, "resolve"), ",\"item\":" + Queue(a) + ",\"pool\":" + Pool(p)
                + ",\"chosen\":" + Token(p.game.selectedAction));
            while (true)
            {
                var prior = resolving;
                bool more;
                resolving = a;
                try { more = inner.MoveNext(); }
                finally { resolving = prior; }
                if (!more) break;
                yield return inner.Current;
            }
            Log(Relation(p, "resolved"), ",\"item\":" + Queue(a));
        }

        [HarmonyPostfix, HarmonyPatch(typeof(GameManager), nameof(GameManager.CheckQueue))]
        private static void Drain(GameManager __instance, ref IEnumerator __result)
        {
            __result = AfterQueue(__result, __instance, current);
        }

        private static IEnumerator AfterQueue(IEnumerator inner, GameManager game, Call caller)
        {
            yield return inner;
            var p = game.turnPlayer;
            if (p == null) yield break;
            if (!Plugin.ControlsSeat(p.isPlayer2 ? 2 : 1)) p = p.opponent;
            if (activeAct != null && caller == activeAct.Root && activeAct.EffectDone && !activeAct.Returned &&
                game == activeAct.Player.game) activeAct.Queue = true;
            if (p != null) Log(Relation(p, "after_queue"), ",\"pool\":" + Pool(p));
        }

        private static string Place(Player p, CardZone z) =>
            Q(ReferenceEquals(z,p.leftBackstage) ? "LB" : ReferenceEquals(z,p.rightBackstage) ? "RB" :
              ReferenceEquals(z,p.leftCenterStage) ? "LC" : ReferenceEquals(z,p.middleCenterStage) ? "MC" :
              ReferenceEquals(z,p.rightCenterStage) ? "RC" : "?");

        // Only the synchronous creation of the iterator is tagged. Never hold
        // model authority across a yield or infer it from the resulting board.
        private static int swapDecision;
        internal static int MainWindow;
        internal static IEnumerator RequestedSwap(CardZone a, CardZone b, int decision)
        {
            int prior = swapDecision;
            try { swapDecision = decision; return CardZone.SwapContents(a,b); }
            finally { swapDecision = prior; }
        }

        private static string Side(CardZone zone)
        {
            var c = zone.topCard;
            if (c == null) return "null";
            return "{" + Source(c).Substring(1) + ",\"located\":" +
                (ReferenceEquals(c.location,zone) ? "true" : "false") + "}";
        }

        private static string Pair(Player p, CardZone a, CardZone b) =>
            ",\"slots\":[" + Place(p,a) + "," + Place(p,b) + "],\"cards\":[" + Token(a.topCard) + "," + Token(b.topCard) +
            "],\"objects\":[" + Side(a) + "," + Side(b) + "],\"own\":" + (p.game.turnPlayer==p ? "true":"false");

        [HarmonyPostfix, HarmonyPatch(typeof(CardZone), nameof(CardZone.SwapContents))]
        private static void Swap(CardZone __0, CardZone __1, ref IEnumerator __result)
        {
            // The game has already built the iterator. Do not evaluate card rules
            // again here. Null means no independent mobility evidence.
            try
            {
                if (__0?.owner == null || __0.owner != __1?.owner) return;
                var p = __0.owner;
                if (!Plugin.MixedProbe.Value || !Plugin.IsolatedEpisode.Value ||
                    !Plugin.ControlsSeat(p.isPlayer2 ? 2 : 1)) return;
                if (Place(p,__0) == Q("?") || Place(p,__1) == Q("?"))
                {
                    SwapGap("nonstage");
                    return;
                }
                var origin = current != null ? "transaction" : swapDecision > 0 ? "model" :
                    swapDecision < 0 ? "fixture" : InMain ? "teacher_window" : "unknown";
                var caller = new System.Diagnostics.StackTrace(false).GetFrames()?
                    .Select(f => f.GetMethod()?.DeclaringType).FirstOrDefault(t =>
                        t?.DeclaringType == typeof(AIVersion6) || t?.DeclaringType == typeof(DeckCard));
                Log(Relation(p,"swap"), Pair(p,__0,__1) + ",\"origin\":" + Q(origin) +
                    ",\"decision\":" + swapDecision + ",\"window\":" + MainWindow +
                    ",\"caller\":" + Q(caller?.Name ?? "unknown") + ",\"can\":[" +
                    "null,null],\"legal\":null");
                __result = SwapReturn(__result,p,__0,__1,relations);
            }
            catch (Exception) { SwapGap("request"); }
        }

        private static bool swapGap;
        private static void SwapGap(string phase)
        {
            swapGap = true;
            try { Plugin.Log("MIXED_REJECT swap_observer_" + phase); }
            catch (Exception) { /* Seal repeats the veto if logging failed. */ }
        }

#if R25_SWAP_PROBE
        private static bool swapped;
        internal static IEnumerator ProbeSwap(Player p)
        {
            if (swapped || !Plugin.MixedProbe.Value || !Plugin.IsolatedEpisode.Value ||
                !Plugin.ControlsSeat(p.isPlayer2 ? 2 : 1)) yield break;
            swapped = true;
            Plugin.Log("MIXED_REJECT directed_swap_probe");
            var a = p.leftCenterStage;
            var b = p.middleCenterStage;
            var c = p.rightCenterStage;
            if (a.topCard != null || b.topCard != null || c.topCard != null) yield break;
            foreach (var z in new[] {a,c})
            {
                var card = p.deck.GetContents().First(x => x.IsCharacter() && x.GetIdentity().level==0);
                yield return p.StartCoroutine(CardZone.MoveCard(card,z));
            }
            p.game.UpdateStageStats();
            int request = 0;
            foreach (var dst in new[] {b,c})
            {
                var from = request==0 ? a : b;
                var card = from.topCard;
                if (card == null || !card.CanMove() || (dst.topCard!=null && !dst.topCard.CanMove())
                    || !card.GetActionList(false,p).Any(x => x.actionType==CardActionType.MoveCard)
                    || !p.GetStageSlots(false,true,true,false).Contains(dst)) yield break;
                Log(Relation(p,"fixture_request"), Pair(p,from,dst) + ",\"decision\":" + (--request)
                    + ",\"menu\":true,\"destination\":true");
                yield return p.StartCoroutine(RequestedSwap(from,dst,request));
                p.game.UpdateStageStats();
            }
        }
#endif

        private static IEnumerator SwapReturn(IEnumerator inner, Player p, CardZone a, CardZone b, int id)
        {
            yield return inner;
            // Keep the native coroutine outside observer exception handling.
            try { Log(Relation(p,"swap_return"), Pair(p,a,b) + ",\"request\":" + id); }
            catch (Exception) { SwapGap("return"); }
        }

        private static Call current;
        internal static bool InTransaction => current != null;
        internal static bool InEffectBody => current?.Effect != null;
        internal static bool InPayment => current?.Cost != null;
        internal static string SyncContext(DeckCard source, CardEffect effect, string route,
            List<DeckCard> pool = null, bool optional = false, int[] searchTokens = null)
        {
            var call = current;
            if (call?.Effect == null || source == null || call.SourceCard != source ||
                (effect != null && effect != call.Effect)) throw NativeSync.Fail("effect parent");
            int pc = call.Line();
            var lines = call.Effect.lines.ToArray();
            if (pc < 0 || pc >= lines.Length) throw NativeSync.Fail("effect pc");
            string command = lines[pc].Split(' ')[0];
            if (route == "auto" && command == "PayCost") route = "payment";
            if (route == "payment" && effect == null) throw NativeSync.Fail("unknown payment");
            if (route == "payment" && call.Charge != null) throw NativeSync.Fail("duplicate payment");
            var data = "{\"parent\":" + call.Id + ",\"uid\":" + source.cardInstanceID
                + ",\"source\":" + Q(source.id) + ",\"route\":" + Q(route)
                + ",\"pc\":" + pc + ",\"command\":" + Q(command)
                + ",\"lines\":[" + string.Join(",", lines.Select(Q)) + "]";
            if (source.id=="OSK/S107-035" && route=="payment" && pc==3 && lines[1]=="IfOther HasTrait 芸能界")
            {
                var defender=source.owner.opponent.battleOpponent;
                if (defender==null || defender==source || defender.owner!=source.owner ||
                    !RemoteAI.Slots(source.owner).Take(3).Any(z=>z.topCard==defender) ||
                    !defender.GetTraits().Contains("芸能界")) throw NativeSync.Fail("battle defender");
                data+=",\"defender\":"+defender.cardInstanceID+",\"battle\":"+BattleEvidence.Bind(source,call.Id);
            }
            if (source.id=="OSK/S133-043" && command=="SearchWaitingRoom" && pc==6)
            {
                var card=call.PublicReveal;
                if(card==null || card.location!=source.owner.deck || card!=source.owner.deck.topCard)
                    throw NativeSync.Fail("missing public reveal");
                data+=",\"revealed\":"+Q(card.id)+",\"reveal_token\":"+Token(card);
            }
            if (pool != null)
            {
                if (pc>0 && lines[pc-1]=="Peek Deck 4" && command=="ChooseCardsFromTargets" &&
                    source.owner.isPlayer2 && pool.Count>0 && pool.All(c=>c.location==source.owner.scryArea))
                {
                    var seen=source.owner.scryArea.GetContents().ToArray();
                    if (seen.Length!=4 || seen.Any(c=>c.owner!=source.owner)) throw NativeSync.Fail("peek scope");
                    data+=",\"peek_ids\":["+string.Join(",",seen.Select(c=>Q(c.id)))+"],\"peek_uids\":["+string.Join(",",seen.Select(c=>c.cardInstanceID))+"]";
                }
                bool search = IsDeckSearch(lines, pc);
                if (search && pool.Any(c => c.location != source.owner.deck)) throw NativeSync.Fail("search zone");
                if (search)
                {
                    if (searchTokens == null || searchTokens.Length != pool.Count ||
                        !searchTokens.SequenceEqual(pool.Select(c => Token(c))) ||
                        searchTokens.Distinct().Count() != pool.Count)
                        throw NativeSync.Fail("search object identity");
                    data += ",\"identity\":\"tx_token_v1\",\"uids\":[" + string.Join(",", pool.Select(c => c.cardInstanceID)) + "]"
                        + ",\"tokens\":" + Tokens(pool);
                }
                data += ",\"min\":" + (optional ? 0 : 1) + ",\"max\":1,\"zone\":" + Q(search ? "deck" : "other")
                    + ",\"pool\":[" + string.Join(",", search ? searchTokens : pool.Select(c => c.cardInstanceID).ToArray()) + "]"
                    + ",\"ids\":[" + string.Join(",", pool.Select(c => Q(c.id))) + "]";
            }
            call.Route = route;
            return data + "}";
        }

        internal static void Bind(NativeDecision decision)
        {
            if (current == null) throw NativeSync.Fail("lost parent");
            current.Answers.Add(decision);
            if (current.Route == "payment") current.Charge = decision;
        }

        private static void CloseSync(Call call, Player p)
        {
            if (call.Debit != null && call.Debit.Discards.Contains(call.Moving))
            {
                if (call.Destination != p.waitingRoom || call.Moving.location != p.waitingRoom ||
                    p != call.Debit.Payer || call.Debit.Arrived.Contains(call.Moving))
                    throw NativeSync.Fail("discard move");
                call.Debit.Arrived.Add(call.Moving);
            }
            if (call.Debit != null && call.Debit.Sends.Contains(call.Moving))
            {
                if ((call.Destination != p.waitingRoom && call.Destination != p.memory && call.Destination != p.clock)
                    || call.Moving.location != call.Destination
                    || p != call.Debit.Payer || call.Debit.SendArrived.Contains(call.Moving))
                    throw NativeSync.Fail("send move");
                call.Debit.SendArrived.Add(call.Moving);
            }
            if (call.Cost != null)
            {
                var visited = new HashSet<int>();
                for (var n = call.Cost; n != null; n = n.and)
                {
                    if (!visited.Add(Token(n)) || (n.costType == CostType.Discard && !call.Picks.Contains(Token(n)))
                        || ((n.costType == CostType.Send || n.costType == CostType.SendToBottom) && !call.Picks.Contains(Token(n))))
                        throw NativeSync.Fail("missing cost choice");
                }
                if (!call.Arrived.SequenceEqual(call.Discards) || call.Discards.Any(x =>
                    x.location != p.waitingRoom || !p.cardsSentToPayTheCost.Contains(x) || p.hand.GetContents().Contains(x)))
                    throw NativeSync.Fail("discard receipt");
                if (call.Sends.Any(x =>
                    !p.cardsSentToPayTheCost.Contains(x)
                    || (x.location != p.waitingRoom && x.location != p.memory && x.location != p.clock && x.location != p.deck)
                    || p.GetCardsInLocation(GameLocation.Stage).Contains(x)))
                    throw NativeSync.Fail("send receipt");
            }
            if (call.EmptyTargets.Count > 0 || call.TeacherMultiTargetWindows.Count > 0)
            {
                var prev = current;
                current = call;
                try
                {
                    if (call.EmptyTargets.Count > 0)
                    {
                        string afterState = State(p);
                        foreach (var et in call.EmptyTargets)
                        {
                            if (p.level != et.LevelBefore || afterState != et.StateBefore)
                                throw NativeSync.Fail("empty target mutated state");
                            Log(Relation(p, "empty_target_return"), Source(call.SourceCard) + ",\"window\":" + et.Window
                                + ",\"command\":" + Q(et.Command) + ",\"clean\":true,\"level\":" + p.level
                                + ",\"state\":" + afterState);
                        }
                    }
                    if (call.TeacherMultiTargetWindows.Count > 0)
                    {
                        foreach (int wid in call.TeacherMultiTargetWindows)
                        {
                            Log(Relation(p, "teacher_multi_target_return"), Source(call.SourceCard) + ",\"window\":" + wid
                                + ",\"clean\":true,\"state\":" + State(p));
                        }
                    }
                }
                finally { current = prev; }
            }
            if (call.ActOwner != null) CloseActChild(call, p);
            if (call.PaymentOwner != null)
            {
                if (call.PaymentOwner.Paid || call.PaymentOwner.Charge.Index != 1)
                    throw NativeSync.Fail("unexpected payment");
                if (call.Done == null || !call.Done()) throw NativeSync.Fail("payment unconfirmed");
                call.PaymentOwner.Paid = true;
            }
            foreach (var d in call.Answers)
            {
                bool payment = call.Charge == d;
                if (payment && call.Paid != (d.Index == 1)) throw NativeSync.Fail("payment mismatch");
                NativeSession.Write("{\"event\":\"sync_return\",\"session\":\"" + NativeSession.Id
                    + "\",\"episode\":" + d.Episode + ",\"decision\":" + d.Id + ",\"seat\":" + d.Seat
                    + ",\"index\":" + d.Index + ",\"parent\":" + call.Id
                    + ",\"paid\":" + (payment ? (call.Paid ? "true" : "false") : "null")
                    + ",\"state\":[" + p.level + "," + p.clock.size + "," + p.hand.size + ","
                    + p.stock.size + "," + p.deck.size + "," + p.waitingRoom.size + "]}");
            }
        }

        private static int serial, sequence, pending, arrivals;
        private static readonly List<object> refs = new List<object>();
        private static bool IsDeckSearch(string[] lines, int pc)
        {
            if (pc < 0 || pc >= lines.Length) return false;
            var parts = lines[pc].Split(' ');
            return parts[0] == "SearchDeck"
                || (parts[0] == "SearchLocationForTargets" && parts.Length > 1 && parts[1] == "Deck");
        }

        // Reuse the TX reference registry. Never substitute a card number or menu index.
        internal static int[] SearchTokens(List<DeckCard> pool)
        {
            var call = current;
            if (call?.Effect == null) throw NativeSync.Fail("missing search parent");
            var lines = call.Effect.lines.ToArray();
            int pc = call.Line();
            return IsDeckSearch(lines, pc)
                ? pool.Select(c => Token(c)).ToArray() : null;
        }

        internal static int Token(object value)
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
            + ",\"stage\":" + Tokens(p.GetCardsInLocation(GameLocation.Stage))
            + ",\"memory\":" + Tokens(p.memory.GetContents())
            + ",\"stage_slots\":" + Tokens(RemoteAI.Slots(p).Select(z=>z.topCard)) + "}";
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
            swapGap = false;
            MainWindow = swapDecision = 0;
            InMain = false;
            refs.Clear();
            current = null;
            resolving = null;
            relations = targetWindow = 0;
            pending = serial = sequence = arrivals = 0;
        }

        internal static void Seal()
        {
            if (swapGap) Plugin.Log("MIXED_REJECT swap_observer_gap");
            Plugin.Log("TX_END events=" + sequence + " pending=" + pending);
            Plugin.Log("REL_END events=" + relations);
            Plugin.Log("TX_ARRIVAL_END events=" + arrivals);
        }

        private static string Source(DeckCard c) =>
            ",\"source\":" + Token(c) + ",\"template\":" + Q(c == null ? null : c.id)
            + ",\"uid\":" + (c == null ? "-1" : c.cardInstanceID.ToString());

        private static IEnumerator Track(IEnumerator inner, Player p, DeckCard source, string kind,
                                         string data, Func<int> line, Func<string> end, CardZone destination = null, CardEffect program = null, Func<bool> paymentDone = null, EffectCost costRoot = null)
        {
            var parent = current;
            bool isPayCharge = kind == "pay" && parent?.Charge != null && !parent.Paid;
            Call mandatoryOwner = null;
            if (kind == "pay" && parent?.Effect != null && !isPayCharge)
            {
                int pc = parent.Line();
                if (pc >= 0 && pc < parent.Effect.lines.Count)
                {
                    string pcmd = (parent.Effect.lines[pc] ?? "").Split(' ')[0];
                    if (pcmd == "Discard" || pcmd == "Send") mandatoryOwner = parent;
                }
            }
            var call = new Call { Id = ++serial, Inner = inner, Line = line, End = end,
                SourceCard = source, Effect = program, Done = paymentDone,
                Cost = costRoot, Payer = p,
                Debit = kind == "move" && parent?.Cost != null ? parent : null,
                PaymentOwner = isPayCharge ? parent : null,
                MandatoryEffectOwner = mandatoryOwner,
                Moving = destination == null ? null : source, Destination = destination };
            if (NativeSync.Enabled) BindAct(call, parent, kind, p);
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
                if (NativeSync.Enabled)
                {
                    CloseSync(call, p);
                    if (activeAct?.Root == call) activeAct.Returned = true;
                }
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
            if (resolving != null)
                Log(Relation(p,"effect_entry"), ",\"item\":" + Queue(resolving) + ",\"effect\":" + (serial + 1));
            __result = Track(inner, p, __instance, "effect", ",\"ability\":" + Token(effect)
                + ",\"ordinal\":" + effectNumber + ",\"category\":" + Q(cardEffectCategory.ToString())
                + ",\"hash\":" + Q(hash) + ",\"lines\":" + lines, () => (int)field.GetValue(inner),
                () => ",\"unchanged\":" + (lines == "[" + string.Join(",", effect.lines.Select(Q)) + "]" ? "true" : "false"), program: effect);
        }

        // Wrap the raw PayCost iterator before the existing discard observation wraps it.
        internal static void Payment(Player p, EffectCost cost, DeckCard source, ref IEnumerator inner)
        {
            if (current == null || cost == null || p == null || !Plugin.ControlsSeat(p.isPlayer2 ? 2 : 1)) return;
            Log(Relation(p,"payment"), Source(source) + ",\"nodes\":" + Nodes(cost) + ",\"payment\":" + (serial + 1));
            var raw = inner;
            var done = AccessTools.Field(raw.GetType(), "<done>5__2");
            inner = Track(raw, p, source, "pay", ",\"cost\":" + Q(cost.costType.ToString())
                + ",\"amount\":" + cost.value1 + ",\"simple\":" + (cost.and == null && cost.orOptions.Count == 0 ? "true" : "false"),
                () => -1, () => ",\"paid\":" + Tokens(p.cardsSentToPayTheCost)
                + ",\"done\":" + (done != null && (bool)done.GetValue(raw) ? "true" : "false"),
                paymentDone: () => done != null && (bool)done.GetValue(raw), costRoot: cost);
        }

#if R24_REFRESH_PROBE
        private static bool refreshProbed;
        internal static IEnumerator ProbeRefresh(Player p)
        {
            if (refreshProbed || !Plugin.MixedProbe.Value || !Plugin.IsolatedEpisode.Value ||
                !Plugin.ControlsSeat(p.isPlayer2 ? 2 : 1)) yield break;
            refreshProbed = true;
            Plugin.Log("MIXED_REJECT directed_refresh_probe");
            yield return Track(RefreshSteps(p), p, p.deck.topCard, "fixture", "", () => -1, () => "");
        }

        private static IEnumerator RefreshSteps(Player p)
        {
            yield return p.StartCoroutine(CardZone.MoveCard(p.deck.topCard, p.waitingRoom));
            var card = p.deck.topCard;
            yield return p.StartCoroutine(CardZone.MoveCard(card, p.scryArea));
            yield return p.StartCoroutine(CardZone.MoveAllCards(p.deck, p.waitingRoom));
            yield return p.StartCoroutine(CardZone.MoveCard(card, p.waitingRoom));
        }
#endif
        // Observe the intermediate arrival before MoveCard yields CheckForEmptyDeck.
        // Do not replace the iterator or alter the final located flag.
        [HarmonyPrefix, HarmonyPatch(typeof(Player), nameof(Player.CheckForEmptyDeck))]
        private static void ObserveEmptyDeck(Player __instance)
        {
            var call = current;
            if (call?.Moving == null || call.Moving.owner != __instance
                || call.Destination != __instance.waitingRoom || __instance.deck.size != 0) return;
            Plugin.Log("TX_ARRIVAL " + call.Key + ",\"current_uid\":" + call.Moving.cardInstanceID
                + ",\"seq\":" + (++arrivals) + ",\"tx_seq\":" + sequence + ",\"offset\":" + NativeSession.Offset
                + ",\"reference\":" + Token(call.Moving) + ",\"live\":" + Header(__instance) + "}"
                + ",\"in_waiting\":" + (call.Moving.location == call.Destination ? "true" : "false")
                + ",\"state\":" + State(__instance) + "}");
        }

        internal static void Move(DeckCard card, CardZone destination, ref IEnumerator inner)
        {
            if (current == null || card == null || card.owner == null) return;
            var p = card.owner;
            if (!Plugin.ControlsSeat(p.isPlayer2 ? 2 : 1)) return;
            if(current.SourceCard?.id=="OSK/S133-043" && current.Effect!=null &&
                current.Line()==4 && current.Effect.lines.Count>6 && current.Effect.lines[3]=="TargetTop Deck 1" &&
                current.Effect.lines[4]=="Reveal" && card.location==p.scryArea && destination==p.deck)
            {
                if(current.PublicReveal!=null) throw NativeSync.Fail("duplicate reveal");
                current.PublicReveal=card;
            }
            inner = Track(inner, p, card, "move", ",\"from\":" + Q(Zone(p, card.location))
                + ",\"to\":" + Q(Zone(p, destination)), () => -1,
                () => ",\"located\":" + (card.location == destination ? "true" : "false")
                    + ",\"final_zone\":" + Q(Zone(p,card.location)) + ",\"final_uid\":" + card.cardInstanceID, destination);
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
