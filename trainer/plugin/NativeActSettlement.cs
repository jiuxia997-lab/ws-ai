using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using HarmonyLib;

namespace WsTrain
{
    // A scope is active only while advancing its own native iterator. A queued
    // trigger or a different Unity coroutine cannot borrow the ACT's identity.
    internal sealed class NativeActSettlement
    {
        private enum Segment { Calling, Use, Cost, Effect, Queue, Child }
        [ThreadStatic] private static NativeActSettlement current;
        [ThreadStatic] private static Segment segment;

        private readonly Player player;
        private readonly NativeDecision decision;
        private readonly CardZone[] slots;
        private readonly List<CostEvidence> costs = new List<CostEvidence>();
        private readonly List<int[]> selected = new List<int[]>();
        private readonly List<int> movedByEffect = new List<int>();
        private readonly List<DeckCard> localIdentities = new List<DeckCard>();
        private int slotChoices;
        private int pendingIterators;
        private int brdOrdinal;
        private int[] placementTargets;
        private DeckCard placedCard;
        private CardZone placedSlot;
        private bool movedFromWaitingRoom;
        private bool sourceSent, sourceRested;
        private int brainstormCount = -1, brainstormHits = -1, brainstormFlips;
        private int peeked, kept, discarded;
        private static FieldInfo effectState, effectLine, paymentState, paymentDone;
        private bool effectStarted, effectFinished, queueStarted, queueFinished, faulted;
        private bool? optionalAnswer;
        private string actual;

        private sealed class CostEvidence
        {
            public string[] Parts;
            public bool Nested, Supported, Committed, Finished;
            public int StockBefore, StockPaid, Rested, Sent, Moves;
            public int ExpectedStock, ExpectedRest, ExpectedSent;

            public CostEvidence(EffectCost cost, bool nested, int stock)
            {
                Nested = nested;
                StockBefore = stock;
                Supported = cost != null;
                var parts = new List<string>();
                for (var part = cost; part != null && parts.Count < 32; part = part.and)
                {
                    parts.Add(part.costType.ToString());
                    if (part.orOptions?.Count > 0) Supported = false;
                    switch (part.costType.ToString())
                    {
                        case "Undefined": break;
                        case "Stock": ExpectedStock += part.value1; break;
                        case "RestSelf": ExpectedRest++; break;
                        case "Rest": ExpectedRest += part.value1; break;
                        case "SendSelf": ExpectedSent++; break;
                        case "Discard":
                        case "Send":
                        case "SendFromLocationToLocation":
                            ExpectedSent += part.value1;
                            break;
                        default: Supported = false; break;
                    }
                    if (part.and != null && parts.Count == 32) Supported = false;
                }
                Parts = parts.ToArray();
            }

            public bool Paid => StockPaid > 0 || Rested > 0 || Sent > 0 || Moves > 0;
            public bool Verified => Supported && Committed && Finished
                && StockPaid == ExpectedStock && Rested == ExpectedRest && Sent == ExpectedSent;

            public string Json() => "{\"scope\":" + NativeActProbe.Q(Nested ? "effect" : "activation")
                + ",\"parts\":[" + string.Join(",", Parts.Select(NativeActProbe.Q)) + "]"
                + ",\"stock_paid\":" + StockPaid + ",\"rested\":" + Rested + ",\"sent\":" + Sent
                + ",\"expected_stock\":" + ExpectedStock + ",\"expected_rested\":" + ExpectedRest
                + ",\"expected_sent\":" + ExpectedSent
                + ",\"moves\":" + Moves + ",\"engine_committed\":" + Bool(Committed)
                + ",\"verified\":" + Bool(Verified) + "}";
        }

        private CostEvidence costScope;
        private static bool ready;

        internal NativeActSettlement(Player player, NativeDecision decision, CardZone[] slots)
        {
            this.player = player;
            this.decision = decision;
            this.slots = slots;
        }

        private static string Bool(bool value) => value ? "true" : "false";

        internal IEnumerator Start()
        {
            if (!ready) yield break;
            // The patched factory observes independently the arguments actually
            // sent to the engine, before a cost can move or replace the card.
            IEnumerator routine;
            current = this;
            segment = Segment.Calling;
            try { routine = player.UseAct(decision.Action.Card, decision.Action.Effect); }
            finally { current = null; }
            if (actual != null && !faulted) yield return routine;
        }

        internal string Result()
        {
            bool paid = costs.Any(item => item.Paid);
            if (faulted || costs.Any(item => item.Paid && !item.Committed))
                return paid ? "failed_after_payment" : "evidence_missing";
            if (pendingIterators != 0 || actual == null || !effectFinished || !queueFinished
                || costs.Count(item => !item.Nested) != 1 || costs.Any(item => !item.Verified))
                return "evidence_missing";

            bool hasOptionalCost = decision.Action.Effect.lines.Any(line =>
                (line ?? "").TrimStart().StartsWith("PayCost ", StringComparison.Ordinal));
            int nested = costs.Count(item => item.Nested);
            if (hasOptionalCost && optionalAnswer == false && nested == 0)
                return brdOrdinal == 1
                    && ExactCost(costs[0], 0, 0, 0, "Stock") && selected.All(choice => choice.Length == 0)
                    && placedCard == null && movedByEffect.Count == 0 ? "declined" : "evidence_missing";
            if ((hasOptionalCost && optionalAnswer != true && nested == 0)
                || (optionalAnswer == true && nested == 0) || optionalAnswer == false)
                return "evidence_missing";
            return VerifiedBrdEffect() ? "settled" : "evidence_missing";
        }

        private bool VerifiedBrdEffect()
        {
            if (brdOrdinal == 1)
            {
                if (optionalAnswer != true || costs.Count != 2 || !sourceSent
                    || !ExactCost(costs[0], 0, 0, 0, "Stock")
                    || !ExactCost(costs[1], 1, 0, 1, "Stock", "SendSelf")
                    || placementTargets == null || placementTargets.Length > 1)
                    return false;
                if (placementTargets.Length == 0)
                    return placedCard == null && selected.All(choice => choice.Length == 0);
                return movedFromWaitingRoom && FinalPlacementSlot() >= 0 && placementTargets[0] == LocalToken(placedCard);
            }
            return brdOrdinal == 2 && costs.Count == 1 && ExactCost(costs[0], 1, 1, 0, "Stock", "RestSelf")
                && sourceRested && brainstormCount == 4 && brainstormFlips == 4 && brainstormHits >= 0
                && brainstormHits <= brainstormFlips && peeked == 3 * brainstormHits
                && kept == brainstormHits && discarded == 2 * brainstormHits;
        }

        private static bool ExactCost(CostEvidence cost, int stock, int rest, int sent, params string[] parts) =>
            cost.Parts != null && cost.Parts.SequenceEqual(parts)
            && cost.StockPaid == stock && cost.Rested == rest && cost.Sent == sent;

        private int FinalPlacementSlot() => placedCard == null || placedSlot == null
            || placedCard.location != placedSlot || placedSlot.topCard != placedCard
            ? -1 : Array.IndexOf(slots, placedSlot);

        internal string ActionJson => actual;

        internal string Evidence(string outcome) => "{\"schema\":2,\"outcome\":" + NativeActProbe.Q(outcome)
            + ",\"effect_completed\":" + Bool(effectFinished) + ",\"queue_completed\":" + Bool(queueFinished)
            + ",\"optional_answer\":" + (optionalAnswer.HasValue ? Bool(optionalAnswer.Value) : "null")
            + ",\"costs\":[" + string.Join(",", costs.Select(item => item.Json())) + "]"
            + ",\"target_counts\":[" + string.Join(",", selected.Select(choice => choice.Length)) + "]"
            + ",\"targets\":[" + string.Join(",", selected.Select(choice => "[" + string.Join(",", choice) + "]")) + "]"
            + ",\"slot_choices\":" + slotChoices + ",\"effect_moves\":" + movedByEffect.Count
            + ",\"effect_move_tokens\":[" + string.Join(",", movedByEffect) + "]"
            + ",\"brd\":{\"source_sent\":" + Bool(sourceSent) + ",\"source_rested\":" + Bool(sourceRested)
            + ",\"placement_targets\":" + (placementTargets == null ? "null" : "[" + string.Join(",", placementTargets) + "]")
            + ",\"placed_token\":" + (placedCard == null ? 0 : LocalToken(placedCard))
            + ",\"moved_from_waiting_room\":" + Bool(movedFromWaitingRoom)
            + ",\"entered_slot\":" + (placedSlot == null ? -1 : Array.IndexOf(slots, placedSlot))
            + ",\"final_slot\":" + FinalPlacementSlot()
            + ",\"brainstorm_count\":" + brainstormCount + ",\"flips\":" + brainstormFlips
            + ",\"hits\":" + brainstormHits + ",\"peeked\":" + peeked
            + ",\"kept\":" + kept + ",\"discarded\":" + discarded + "}}";

        private int LocalToken(DeckCard card)
        {
            int index = localIdentities.FindIndex(other => ReferenceEquals(other, card));
            if (index >= 0) return index + 1;
            localIdentities.Add(card);
            return localIdentities.Count;
        }

        private IEnumerator Wrap(IEnumerator routine, Segment kind, Action complete = null, CostEvidence payment = null)
        {
            bool ended = false;
            pendingIterators++;
            try
            {
                while (true)
                {
                    var prior = current;
                    var priorSegment = segment;
                    var priorPayment = costScope;
                    bool next;
                    object value;
                    current = this;
                    segment = kind;
                    costScope = payment;
                    try
                    {
                        if (kind == Segment.Effect && routine.GetType() == effectState.DeclaringType
                            && brdOrdinal == 1 && (int)effectState.GetValue(routine) is 38 or 39)
                        {
                            // The frozen SearchLocationForTargets resumes here
                            // and copies this native choice into its effect targets.
                            placementTargets = player.selectedCards.Select(LocalToken).ToArray();
                        }
                        next = routine.MoveNext();
                        value = next ? routine.Current : null;
                        // CH-0.7 exposes state 96 only after the payment loop
                        // commits, clears currentlyPayingCost, and starts refresh.
                        if (next && payment != null && !payment.Committed)
                        {
                            try
                            {
                                if ((int)paymentState.GetValue(routine) == 96
                                    && (bool)paymentDone.GetValue(routine) && !player.currentlyPayingCost)
                                    CostCommitted();
                            }
                            catch { faulted = true; }
                        }
                    }
                    catch { faulted = true; throw; }
                    finally { current = prior; segment = priorSegment; costScope = priorPayment; }
                    if (!next)
                    {
                        ended = true;
                        try { complete?.Invoke(); }
                        catch { faulted = true; }
                        yield break;
                    }
                    yield return value;
                }
            }
            finally
            {
                pendingIterators--;
                if (!ended)
                {
                    faulted = true;
                }
                if (payment != null && !payment.Committed)
                {
                    try
                    {
                        payment.StockPaid = payment.StockBefore - player.stock.size;
                        payment.Rested = player.cardsRestedToPayTheCost.Count;
                        payment.Sent = player.cardsSentToPayTheCost.Count;
                    }
                    catch { faulted = true; }
                }
                (routine as IDisposable)?.Dispose();
            }
        }

        private static void Use(Player __instance, DeckCard card, CardEffect effect, ref IEnumerator __result)
        {
            var run = current;
            if (run == null || segment != Segment.Calling) return;
            try
            {
                var offered = run.decision.Action;
                int slot = Array.IndexOf(run.slots, card.location);
                int ordinal = card.GetActEffects().FindIndex(item => ReferenceEquals(item, effect)) + 1;
                if (!ReferenceEquals(__instance, run.player) || !ReferenceEquals(card, offered.Card)
                    || !ReferenceEquals(effect, offered.Effect) || slot != offered.Slot || ordinal != offered.Ability)
                    return;
                var observed = new NativeAction { Kind = "use_act", Card = card, Slot = slot,
                    Source = NativeAbility.Slots[slot], Effect = effect, Ability = ordinal };
                string json = observed.Json(run.decision);
                if (json != offered.Json(run.decision)) return;
                run.actual = json;
                if (card.id == "BRD/W139-001") run.brdOrdinal = ordinal;
                __result = run.Wrap(__result, Segment.Use);
            }
            catch { run.faulted = true; }
        }

        private static void Pay(Player __instance, EffectCost cost, DeckCard effectOwner, ref IEnumerator __result)
        {
            var run = current;
            if (run == null) return;
            if ((segment != Segment.Use && segment != Segment.Effect)
                || !ReferenceEquals(__instance, run.player) || !ReferenceEquals(effectOwner, run.decision.Action.Card))
            {
                __result = run.Wrap(__result, Segment.Child);
                return;
            }
            try
            {
                var proof = new CostEvidence(cost, segment == Segment.Effect, __instance.stock.size);
                run.costs.Add(proof);
                __result = run.Wrap(__result, Segment.Cost, () => proof.Finished = true, proof);
            }
            catch { run.faulted = true; }
        }

        private static void CostCommitted()
        {
            var run = current;
            if (run == null || segment != Segment.Cost || run.costScope == null) return;
            try
            {
                var proof = run.costScope;
                proof.StockPaid = proof.StockBefore - run.player.stock.size;
                proof.Rested = run.player.cardsRestedToPayTheCost.Count;
                proof.Sent = run.player.cardsSentToPayTheCost.Count;
                proof.Committed = true;
                var source = run.decision.Action.Card;
                if (proof.Nested) run.sourceSent = source.location == run.player.waitingRoom;
                else run.sourceRested = source.battlePosition == CardPosition.Rest;
            }
            catch { run.faulted = true; }
        }

        private static void Effect(DeckCard __instance, CardEffect effect, ref IEnumerator __result)
        {
            var run = current;
            if (run == null) return;
            if (segment != Segment.Use)
            {
                __result = run.Wrap(__result, Segment.Child);
                return;
            }
            if (run.effectStarted || !ReferenceEquals(__instance, run.decision.Action.Card)
                || !ReferenceEquals(effect, run.decision.Action.Effect))
            {
                run.faulted = true;
                return;
            }
            run.effectStarted = true;
            var interpreter = __result;
            __result = run.Wrap(interpreter, Segment.Effect, () => run.effectFinished =
                (int)effectLine.GetValue(interpreter) >= effect.lines.Count());
        }

        internal static bool ObserveBrdPaymentAnswer(DeckCard card, CardEffect effect,
                                                     AIChoiceSettings settings, bool answer)
        {
            if (current == null || segment != Segment.Effect || current.brdOrdinal != 1
                || !ReferenceEquals(card, current.decision.Action.Card)
                || !ReferenceEquals(effect, current.decision.Action.Effect)
                || settings == null || (int)settings.context != 34) return answer;
            if (current.decision.FixtureAct && current.decision.Action.Ability == 1)
            {
                if (Plugin.FixtureBrdAnswer.Value == "accept") answer = true;
                if (Plugin.FixtureBrdAnswer.Value == "decline") answer = false;
            }
            if (current.optionalAnswer.HasValue) current.faulted = true;
            else current.optionalAnswer = answer;
            return answer;
        }

        private static void Queue(GameManager __instance, ref IEnumerator __result)
        {
            var run = current;
            if (run == null) return;
            if (segment != Segment.Use || !ReferenceEquals(__instance, run.player.game))
            {
                __result = run.Wrap(__result, Segment.Child);
                return;
            }
            if (run.queueStarted)
            {
                run.faulted = true;
                return;
            }
            run.queueStarted = true;
            __result = run.Wrap(__result, Segment.Queue, () => run.queueFinished = true);
        }

        private static void Selected(Player __instance, ref IEnumerator __result)
        {
            var run = current;
            if (run == null || (segment != Segment.Effect && segment != Segment.Cost)) return;
            __result = run.Wrap(__result, Segment.Child, () =>
                run.selected.Add(__instance.selectedCards.Select(run.LocalToken).ToArray()));
        }

        private static void SelectedSlot(Player __instance, ref IEnumerator __result)
        {
            var run = current;
            if (run == null || segment != Segment.Effect) return;
            __result = run.Wrap(__result, Segment.Child, () =>
            {
                if (__instance.chosenSlot != null) run.slotChoices++;
            });
        }

        private static void Moved(DeckCard card, CardZone destination, ref IEnumerator __result)
        {
            var run = current;
            if (run == null || card == null || destination == null || __result == null) return;
            if (segment != Segment.Cost && segment != Segment.Effect)
            {
                __result = run.Wrap(__result, Segment.Child);
                return;
            }
            var origin = card.location;
            var payment = run.costScope;
            __result = run.Wrap(__result, Segment.Child, () =>
            {
                if (card.location != origin && card.location == destination)
                {
                    if (payment != null) payment.Moves++;
                    else
                    {
                        run.movedByEffect.Add(run.LocalToken(card));
                        if (origin == run.player.deck && destination == run.player.flippedCards)
                            run.brainstormFlips++;
                        if (origin == run.player.deck && destination.ToString().StartsWith("FaceDownCheckedCards"))
                            run.peeked++;
                        if (origin != null && origin.ToString().StartsWith("FaceDownCheckedCards"))
                        {
                            if (destination == run.player.hand) run.kept++;
                            if (destination == run.player.waitingRoom) run.discarded++;
                        }
                    }
                }
            });
        }

        private static void Placed(DeckCard card, CardZone slot, ref IEnumerator __result)
        {
            var run = current;
            if (run == null || segment != Segment.Effect || card == null || slot == null) return;
            // Capture the native placement's source, observed entry, and the
            // final slot after queued effects as three distinct observations.
            bool fromWaitingRoom = card.location == run.player.waitingRoom;
            __result = run.Wrap(__result, Segment.Effect, () =>
            {
                if (card.location == slot && slot.topCard == card)
                {
                    run.movedFromWaitingRoom = fromWaitingRoom;
                    run.placedCard = card;
                    run.placedSlot = slot;
                }
            });
        }

        private static void Brainstorm(Player __instance, int __0, ref IEnumerator __result)
        {
            var run = current;
            if (run == null || segment != Segment.Effect || !ReferenceEquals(run.player, __instance)) return;
            if (run.brainstormCount >= 0) run.faulted = true;
            run.brainstormCount = __0;
            __result = run.Wrap(__result, Segment.Effect, () => run.brainstormHits = __instance.brainstormedClimaxes);
        }

        internal static bool ChooseBrdFixtureTarget(DeckCard effectOwner, List<DeckCard> options, Player chooser)
        {
            var run = current;
            if (run == null || !run.effectStarted || run.effectFinished || run.brdOrdinal != 1
                || !run.decision.FixtureAct || Plugin.FixtureBrdAnswer.Value != "accept"
                || !ReferenceEquals(run.player, chooser) || !ReferenceEquals(run.decision.Action.Card, effectOwner))
                return false;
            var target = options.FirstOrDefault(card => card.id == "BRD/W139-054");
            if (target == null) return false;
            chooser.ClearSelectedCards();
            chooser.selectedCards.Add(target);
            return true;
        }

        private static MethodInfo Iterator(Type owner, string nested, string sha)
        {
            var method = AccessTools.Method(owner.GetNestedType(nested, BindingFlags.NonPublic), "MoveNext");
            using (var hash = SHA256.Create())
            {
                var body = method?.GetMethodBody()?.GetILAsByteArray();
                if (body == null || BitConverter.ToString(hash.ComputeHash(body)).Replace("-", "") != sha)
                    throw new InvalidOperationException("Frozen ACT iterator fingerprint mismatch");
            }
            return method;
        }

        internal static void Install()
        {
            var harmony = new Harmony("com.ws.train.act-settlement");
            HarmonyMethod Hook(string name) => new HarmonyMethod(typeof(NativeActSettlement), name);
            void Observe(Type type, string name, string hook)
            {
                var methods = AccessTools.GetDeclaredMethods(type).Where(method => method.Name == name
                    && typeof(IEnumerator).IsAssignableFrom(method.ReturnType)).ToArray();
                if (methods.Length == 0) throw new MissingMethodException(type.Name, name);
                foreach (var method in methods) harmony.Patch(method, postfix: Hook(hook));
            }

            try
            {
                var cost = Iterator(typeof(Player), "<PayCost>d__193",
                    "A00FF97BB6E98DE167C44F162EED0C42D0B89DB0590269B2E64A44F480A838AE");
                var effect = Iterator(typeof(DeckCard), "<DoEffect>d__170",
                    "5EBBDD953D084109A8EC578F1332C0710F282567E1F2A0F2C06A79CAFFBDCFE1");
                effectState = AccessTools.Field(effect.DeclaringType, "<>1__state");
                effectLine = AccessTools.Field(effect.DeclaringType, "<lineNum>5__26");
                if (effectState == null || effectLine == null) throw new MissingFieldException("DoEffect state");
                paymentState = AccessTools.Field(cost.DeclaringType, "<>1__state");
                paymentDone = AccessTools.Field(cost.DeclaringType, "<done>5__2");
                if (paymentState == null || paymentDone == null) throw new MissingFieldException("PayCost state");
                Observe(typeof(Player), "UseAct", "Use");
                Observe(typeof(Player), "PayCost", "Pay");
                Observe(typeof(DeckCard), "DoEffect", "Effect");
                Observe(typeof(GameManager), "CheckQueue", "Queue");
                Observe(typeof(Player), "ChooseCards", "Selected");
                Observe(typeof(Player), "ChooseCardsWithViewer", "Selected");
                Observe(typeof(Player), "ChooseCardsFromListWithDeckViewer", "Selected");
                Observe(typeof(Player), "ChooseSlot", "SelectedSlot");
                Observe(typeof(CardZone), "MoveCard", "Moved");
                Observe(typeof(Player), "PlaceCardOnStage", "Placed");
                Observe(typeof(Player), "Brainstorm", "Brainstorm");
                ready = true;
                Plugin.Log("ACT_SETTLEMENT_READY");
            }
            catch (Exception error)
            {
                ready = false;
                harmony.UnpatchSelf();
                Plugin.Log("ACT_SETTLEMENT_UNAVAILABLE " + error);
            }
        }
    }
}
