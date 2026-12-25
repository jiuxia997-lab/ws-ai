using System;
using System.Collections;
using System.Linq;
using System.Text.RegularExpressions;
using HarmonyLib;

namespace WsTrain
{
    internal static partial class MixedTransactions
    {
        private sealed class ActWindow
        {
            public Player Player;
            public NativeDecision Request;
            public Call Root, Payment, Body;
            public int Before, After, Stock, Discard, Send, Count = -1, Hits = -1;
            public bool Rest, SendSelf, Paid, EffectDone, Queue, Returned;
            public string Zone;
            public DeckCard[] StockCards;
        }

        private static ActWindow issuing, activeAct;

        internal static IEnumerator SyncAct(Player p, NativeDecision d)
        {
            if (!NativeSync.Enabled || activeAct != null || d.ActAttempted || d.ActOffer == null)
                throw NativeSync.Fail("ACT reentry or missing offer");
            d.ActAttempted = true;
            var a = d.Action;
            var reason = d.ActOffer.Revalidate(p, RemoteAI.Slots(p), d.Episode, d.Seat);
            if (reason != null) throw NativeSync.Fail(reason);
            string cost = NativeActProbe.Norm(a.Effect.stringParam);
            var sigStd = Regex.Match(cost,
                @"^(?:([1-9]\d*) )?(Discard 1 Any (?:&&& )?)?(RestSelf|SendSelf (Memory|WaitingRoom|Clock))$");
            var sigSend = Regex.Match(cost,
                @"^(?:([1-9]\d*) )?Send 1 (Memory|WaitingRoom) Other(?: && [^&]+)?(?: &&& SendSelf (Memory|WaitingRoom|Clock))?$");
            var sigSelfSend = Regex.Match(cost,
                @"^(?:([1-9]\d*) )?SendSelf (Memory|WaitingRoom|Clock) &&& Send 1 (Memory|WaitingRoom) Other(?: && [^&]+)?$");
            bool selfGranted = a.Effect.originCard != null && ReferenceEquals(a.Effect.originCard, a.Card);
            if ((!sigStd.Success && !sigSend.Success && !sigSelfSend.Success) || (a.Effect.originCard != null && !selfGranted))
                throw NativeSync.Fail("ACT cost or grant unsupported");
            var w = sigStd.Success ? new ActWindow {
                Request = d, Player = p, Before = p.stock.size, StockCards = p.stock.GetContents().ToArray(),
                Stock = sigStd.Groups[1].Success ? int.Parse(sigStd.Groups[1].Value) : 0,
                Rest = sigStd.Groups[3].Value == "RestSelf", SendSelf = sigStd.Groups[4].Success,
                Discard = sigStd.Groups[2].Success ? 1 : 0, Send = 0,
                Zone = sigStd.Groups[4].Success ? sigStd.Groups[4].Value : "stage"
            } : sigSend.Success ? new ActWindow {
                Request = d, Player = p, Before = p.stock.size, StockCards = p.stock.GetContents().ToArray(),
                Stock = sigSend.Groups[1].Success ? int.Parse(sigSend.Groups[1].Value) : 0,
                Rest = false, SendSelf = sigSend.Groups[3].Success, Discard = 0, Send = 1,
                Zone = sigSend.Groups[3].Success ? sigSend.Groups[3].Value : "stage"
            } : new ActWindow {
                Request = d, Player = p, Before = p.stock.size, StockCards = p.stock.GetContents().ToArray(),
                Stock = sigSelfSend.Groups[1].Success ? int.Parse(sigSelfSend.Groups[1].Value) : 0,
                Rest = false, SendSelf = true, Discard = 0, Send = 1,
                Zone = sigSelfSend.Groups[2].Value
            };
            if (w.Before < w.Stock || (w.Rest && a.Card.battlePosition == CardPosition.Rest))
                throw NativeSync.Fail("ACT unavailable resources");
            string id = "nact:" + NativeSession.Id + ":" + d.Episode + ":" + d.Id + ":" +
                a.Card.cardInstanceID + ":" + a.Ability;
            activeAct = w;
            try
            {
                IEnumerator routine;
                issuing = w;
                try { routine = p.UseAct(a.Card, a.Effect); }
                finally { issuing = null; }
                if (w.Root == null) throw NativeSync.Fail("missing UseAct dispatch");
                Plugin.Log("SYNC_ACT revalidated " + id + " dispatch=" + w.Root.Id);
                yield return p.StartCoroutine(routine);
                if (!w.Paid || !w.EffectDone || !w.Queue || !w.Returned || w.Count >= 0 && w.Hits < 0)
                    throw NativeSync.Fail("ACT incomplete return");
                NativeSession.Receipt(d, a);
                NativeSession.Write("{\"event\":\"sync_return\",\"session\":" + Q(NativeSession.Id)
                    + ",\"episode\":" + d.Episode + ",\"decision\":" + d.Id + ",\"seat\":" + d.Seat
                    + ",\"index\":" + d.Index + ",\"parent\":" + d.Id + ",\"paid\":true"
                    + ",\"act\":{\"identity\":" + Q(id) + ",\"dispatch\":" + w.Root.Id
                    + ",\"payment\":" + w.Payment.Id + ",\"effect\":" + w.Body.Id
                    + ",\"before\":" + w.Before + ",\"after\":" + w.After
                    + ",\"rest\":" + (w.Rest ? "true" : "false") + ",\"zone\":" + Q(w.Zone)
                    + ",\"discard\":" + w.Discard + ",\"send\":" + w.Send + ",\"done\":true,\"queue\":true"
                    + ",\"brainstorm\":" + w.Count + ",\"hits\":" + w.Hits
                    + "},\"state\":[" + p.level + "," + p.clock.size + "," + p.hand.size
                    + "," + p.stock.size + "," + p.deck.size + "," + p.waitingRoom.size + "]}");
            }
            finally { activeAct = null; }
        }

        private static void BindAct(Call call, Call parent, string kind, Player p)
        {
            var w = activeAct;
            if (w == null) return;
            var a = w.Request.Action;
            if (issuing == w && kind == "dispatch")
            {
                if (w.Root != null || parent != null || p != w.Player || call.SourceCard != a.Card)
                    throw NativeSync.Fail("ACT dispatch mismatch");
                w.Root = call;
            }
            else if (parent != null && parent == w.Root && (kind == "pay" || kind == "effect"))
            {
                if (p != w.Player || call.SourceCard != a.Card) throw NativeSync.Fail("ACT caller");
                call.ActOwner = parent;
                if (kind == "pay" && w.Payment == null && w.Body == null) w.Payment = call;
                else if (kind == "effect" && w.Paid && w.Body == null && call.Effect == a.Effect) w.Body = call;
                else throw NativeSync.Fail("ACT call order");
            }
        }

        private static void CloseActChild(Call call, Player p)
        {
            var w = activeAct;
            if (w == null || w.Root != call.ActOwner || w.Player != p) throw NativeSync.Fail("ACT orphan");
            if (call == w.Body)
            {
                if (w.Body.Effect.lines.Any(l => l.TrimStart().StartsWith("Brainstorm ")) && w.Hits < 0)
                    throw NativeSync.Fail("ACT missing brainstorm");
                w.EffectDone = true;
                return;
            }
            var card = w.Request.Action.Card;
            w.After = p.stock.size;
            if (call != w.Payment || !call.Done() || p.currentlyPayingCost ||
                w.After != w.Before - w.Stock || !p.stock.GetContents().SequenceEqual(w.StockCards.Take(w.After)) ||
                w.StockCards.Skip(w.After).Any(x => x.location != p.waitingRoom) ||
                call.Discards.Count != w.Discard ||
                call.Sends.Count != w.Send ||
                p.cardsSentToPayTheCost.Count != w.Discard + w.Send + (w.SendSelf ? 1 : 0) ||
                (w.Rest ? card.battlePosition != CardPosition.Rest ||
                    !p.cardsRestedToPayTheCost.Contains(card) || RemoteAI.Slots(p)[w.Request.Action.Slot].topCard != card
                    : w.SendSelf ? card.location != (w.Zone == "Memory" ? p.memory : w.Zone == "Clock" ? p.clock : p.waitingRoom) ||
                      !p.cardsSentToPayTheCost.Contains(card)
                    : RemoteAI.Slots(p)[w.Request.Action.Slot].topCard != card))
                throw NativeSync.Fail("ACT payment delta");
            w.Paid = true;
        }

        [HarmonyPostfix, HarmonyPatch(typeof(Player), nameof(Player.Brainstorm))]
        private static void SyncBrainstorm(Player __instance, int __0, ref IEnumerator __result)
        {
            var w = activeAct;
            if (w == null || current == null || current != w.Body || w.Player != __instance) return;
            if (w.Count >= 0 || __0 <= 0) throw NativeSync.Fail("ACT brainstorm count");
            w.Count = __0;
            __result = RecordBrainstorm(w, __result);
        }

        private static IEnumerator RecordBrainstorm(ActWindow w, IEnumerator inner)
        {
            yield return inner;
            w.Hits = w.Player.brainstormedClimaxes;
            Plugin.Log("SYNC_ACT brainstorm=" + w.Count + " hits=" + w.Hits);
        }
    }
}
