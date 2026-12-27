using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using HarmonyLib;

namespace WsTrain
{
    internal static class NativeSession
    {
        public static readonly string Id = Guid.NewGuid().ToString("N");
        private static int nextDecision;
        private static readonly string Trace = Path.Combine(BepInEx.Paths.GameRootPath, "native_policy.jsonl");

        public static int NextDecision() => ++nextDecision;

        public static int Offset { get; private set; } = -1;

        public static void Write(string json)
        {
            File.AppendAllText(Trace, json + Environment.NewLine);
            if (Plugin.IsolatedEpisode.Value &&
                (json.StartsWith("{\"event\":\"fallback\"") ||
                 json.StartsWith("{\"event\":\"execution\"")))
                Plugin.Log("POLICY_SOURCE " + json);
            Offset++;
        }

        private static string Event(string kind, int episode) =>
            "{\"event\":\"" + kind + "\",\"session\":\"" + Id + "\",\"episode\":" + episode;

        public static void Reset(int episode) { ProbeDispatch.Open(); Write(Event("reset", episode)
            + (Plugin.IsolatedEpisode.Value ? ",\"isolated_probe\":true,\"controlled_seat\":" + Plugin.ArenaSeat.Value : "")
            + (NativeSync.Enabled ? ",\"sync\":\"a2_sync_v1\"" : "")
            + (Plugin.ExperimentalActEnabled ? ",\"act_experiment\":true" : "") + "}");

        }
        public static void Teacher(int episode, int seat, int turn, string phase)
        {
            if (Plugin.IsolatedEpisode.Value)
                Write(Event("teacher_main", episode) + ",\"seat\":" + seat + ",\"turn\":" + turn
                    + ",\"phase\":\"" + phase + "\"}");
        }

        public static void ActObservation(NativeDecision decision, string stage)
        {
            try
            {
                Write(Event("act_execution", decision.Episode) + ",\"decision\":" + decision.Id
                    + ",\"seat\":" + decision.Seat + ",\"stage\":" + NativeActProbe.Q(stage) + "}");
            }
            catch (Exception error)
            {
                try { Plugin.Log("ACT_OBSERVATION_ERROR " + error.GetType().Name); } catch { }
            }
        }

        public static void ActSettlement(NativeDecision decision, string action, string evidence)
        {
            Write(Event("execution", decision.Episode) + ",\"seat\":" + decision.Seat
                + ",\"decision\":" + decision.Id + ",\"index\":" + decision.Index
                + ",\"source\":" + NativeActProbe.Q(decision.Source) + ",\"action\":" + action
                + ",\"act_evidence\":" + evidence + "}");
            decision.Confirmed = true;
        }

        public static void RecallFixture(NativeDecision decision, string nativeAction, string evidence,
                                         bool wrongPayment, bool memoryCap, bool sameName, bool oldEpisode, bool sameTurn,
                                         bool replacementCanPay, bool staleAfterUse)
        {
            string JsonBool(bool value) => value ? "true" : "false";
            Write(Event("act_recall_fixture", decision.Episode) + ",\"seat\":" + decision.Seat
                + ",\"decision\":" + decision.Id + ",\"action\":" + (nativeAction ?? "null") + ",\"evidence\":" + evidence
                + ",\"wrong_payment_rejected\":" + JsonBool(wrongPayment)
                + ",\"memory_cap_rejected\":" + JsonBool(memoryCap)
                + ",\"same_name_rejected\":" + JsonBool(sameName) + ",\"old_episode_rejected\":" + JsonBool(oldEpisode)
                + ",\"same_turn_locked\":" + JsonBool(sameTurn)
                + ",\"replacement_can_pay\":" + JsonBool(replacementCanPay)
                + ",\"stale_after_use\":" + JsonBool(staleAfterUse) + "}");
        }

        public static void ActFailure(NativeDecision decision, string evidence)
        {
            Write(Event("act_execution", decision.Episode) + ",\"decision\":" + decision.Id
                + ",\"seat\":" + decision.Seat + ",\"evidence\":" + evidence + "}");
        }

        public static void Finish(int episode, string winner) { ProbeDispatch.Close();
            Write(Event("terminal", episode) + ",\"winner\":\"" + winner + "\"}");

        }
        public static void Fallback(int episode, int seat, string kind, string reason, int decision = 0)
        {
            ProbeDispatch.Reject(kind);
            bool allowedReason = reason == "teacher_unsupported"
                || (kind == "counter" && (reason == "isolated_counter_pass" || reason == "invalid_counter_participants"))
                || (kind == "scry" && reason == "null_scry_argument")
                || (kind == "slot_place" && reason == "teacher_offline_slot_patch");
            if (NativeSync.Enabled && (decision != 0 || !allowedReason ||
                kind == "yesno" || kind == "use_effect" || kind == "main_action"))
                throw NativeSync.Fail(kind + " " + reason);
            Write(Event("fallback", episode) + ",\"seat\":" + seat + ",\"kind\":\"" +
                kind + "\",\"reason\":\"" + reason + "\",\"decision\":" + decision + "}");
        }

        public static void LegacyFallback(int episode, string json)
        {
            // Only persist the decision type and seat from legacy requests.
            var match = System.Text.RegularExpressions.Regex.Match(json, "^\\{\"t\":\"([a-z_]+)\",\"p\":([12])");
            if (match.Success)
                Fallback(episode, int.Parse(match.Groups[2].Value), match.Groups[1].Value, "teacher_unsupported");
        }

        public static void Receipt(NativeDecision decision, NativeAction actual)
        {
            decision.Confirmed = true;
            Write(Event("execution", decision.Episode) + ",\"seat\":" + decision.Seat +
                ",\"decision\":" + decision.Id + ",\"index\":" + decision.Index +
                ",\"source\":\"" + decision.Source + "\",\"action\":" + actual.Json(decision) + "}");
        }
    }

    internal sealed class NativeAction
    {
        public string Kind;
        public DeckCard Card;
        public CardZone MoveTo;
        public DeckCard Target;
        public int? SearchToken;
        public int Slot = -1;
        public int Destination = -1;
        public string Source;
        public bool Skip;
        public CardEffect Effect;
        public int Ability;

        private static string Key(DeckCard card) =>
            card == null ? "null" : card.cardInstanceID.ToString(CultureInfo.InvariantCulture);

        // Capture the action identity before the coroutine runs; card instance
        // IDs can change while a card moves between zones.
        private string json;
        public string Json(NativeDecision decision = null)
        {
            if (json != null) return json;
            string ability = Kind == "hand_action" ? ReplayTrace.HandIdentity(Card, Effect, Ability)
                : Effect != null && decision != null
                ? NativeAbility.Json(Card, Slot, Effect, Ability,
                    "nact:" + NativeSession.Id + ":" + decision.Episode + ":" + decision.Id
                    + ":" + Card.cardInstanceID + ":" + Ability)
                : "null";
            json = "{\"kind\":\"" + Kind + "\",\"instance\":" + Key(Card) +
                ",\"source\":" + (Source == null ? "null" : "\"" + Source + "\"") +
                ",\"slot\":" + Slot + ",\"destination\":" + Destination +
                ",\"ability\":" + ability +
                ",\"target\":" + (SearchToken?.ToString(CultureInfo.InvariantCulture) ?? Key(Target)) + ",\"amount\":" + (Skip ? 0 : 1) +
                ",\"skip\":" + (Skip ? "true" : "false") + "}";
            return json;
        }
    }

    internal sealed class NativeDecision
    {
        public int Episode;
        public int Seat;
        public int Id;
        public int Index;
        public string Source;
        public NativeAction Action;
        public bool Confirmed;
        public NativeActOffer ActOffer;
        public bool ActAttempted;
        public bool FixtureAct;
    }

    public partial class RemoteAI
    {
        internal bool MixedControlled => UsesArena;
        internal Player MixedPlayer => player;
        private static readonly string[] NativeSlots = { "left", "mid", "right", "leftback", "rightback" };
        private const string ActMapSha256 = "a231a0ceed0e3d220c9df42bbc2ce11cd16854321508cf5f9e988ed98ba13bde";
        private int Seat => player.isPlayer2 ? 2 : 1;

        private NativeDecision Decide(string kind, List<NativeAction> actions, bool optional, int amount, string context = "null")
        {
            var decision = new NativeDecision { Episode = Plugin.GameCount + 1, Seat = Seat,
                Id = NativeSession.NextDecision(), Index = -1 };
            NativeActOffer[] actOffers = null;
            if (Plugin.ExperimentalActEnabled || NativeSync.Enabled)
            {
                try
                {
                    actOffers = actions.Select(action => action.Kind == "use_act"
                        ? new NativeActOffer(player, action) : null).ToArray();
                }
                catch (Exception error)
                {
                    if (NativeSync.Enabled) throw NativeSync.Fail("ACT offer");
                    NativeSession.ActObservation(decision, "offer_" + error.GetType().Name);
                    return null;
                }
            }
            bool hasAct = actions.Any(a => a.Kind == "use_act");
            int protocol = hasAct ? 2 : 1;
            _sb.Length = 0;
            _sb.Append("{\"event\":\"decision\",\"protocol\":").Append(protocol)
                .Append(",\"encoding\":2,\"session\":\"")
                .Append(NativeSession.Id).Append("\",\"episode\":").Append(decision.Episode)
                .Append(",\"decision\":").Append(decision.Id).Append(",\"p\":").Append(Seat)
                .Append(",\"turn\":").Append(player.game.turnCounter)
                .Append(",\"t\":\"").Append(kind).Append("\",\"amt\":").Append(amount)
                .Append(",\"opt\":").Append(optional ? 1 : 0);
            if (optionData!=null) _sb.Append(",\"option_data\":").Append(optionData);
            if (hasAct)
                _sb.Append(",\"contract\":\"act_v1\",\"act_map\":\"act_map_v1\"")
                    .Append(",\"map_sha256\":\"").Append(ActMapSha256).Append('"');
            _sb.Append(",\"scope\":\"native_rule_candidates\",\"teacher_candidates\":null,\"actions\":[");
            for (int i = 0; i < actions.Count; i++)
            {
                if (i != 0) _sb.Append(',');
                _sb.Append(actions[i].Json(decision));
            }
            _sb.Append("],\"cards\":[");
            for (int i = 0; i < actions.Count; i++)
            {
                if (i != 0) _sb.Append(',');
                var candidate = actions[i].Card ?? (actions[i].Skip ? null : actions[i].Target);
                if (candidate == null) _sb.Append("null");
                else CardJson(candidate, i);
            }
            _sb.Append("],");
            ZonesJson(player);
            _sb.Append(',');
            ArenaJson(null, null);
            if (NativeSync.Enabled) _sb.Append(NativeSync.Snapshot(player, context));
            _sb.Append('}');
            var frame = _sb.ToString();
            ProbeDispatch.Enter(kind,decision,actions);
            NativeSession.Write(frame);
            string reply;
            try { reply = Bridge.Ask(frame); }
            catch (Exception) when (NativeSync.Enabled) { throw NativeSync.Fail("bridge transport"); }
            if (Plugin.IsolatedEpisode.Value && reply == "reject " + NativeSession.Id + " " + decision.Episode + " " + decision.Id)
            {
                if (NativeSync.Enabled) throw NativeSync.Fail("policy rejected");
                NativeSession.Fallback(decision.Episode, Seat, kind, "policy_rejected", decision.Id);
                return null;
            }
            var expected = (NativeSync.Enabled ? "pick_a2_sync_v1 " : "pick ") + NativeSession.Id + " " + decision.Episode + " " + decision.Id + " ";
            if (reply == null || !reply.StartsWith(expected, StringComparison.Ordinal)
                || !int.TryParse(reply.Substring(expected.Length), out var index)
                || index < 0 || index >= actions.Count || (actions.Count == 1 && index != 0))
            {
                if (NativeSync.Enabled) throw NativeSync.Fail("invalid bridge response");
                NativeSession.Fallback(decision.Episode, Seat, kind, "bridge_or_reply", decision.Id);
                return null;
            }
            decision.Index = index;
            decision.Action = actions[index];
            decision.ActOffer = actOffers?[index];
            decision.FixtureAct = preparedBrdFixture == decision.Episode && decision.Action.Kind == "use_act"
                && !brdFixtureUsed
                && ((decision.Action.Card.id == "BRD/W139-001" && decision.Action.Ability == Plugin.FixtureBrdAct.Value)
                    || decision.Action.Card.id == Plugin.FixtureRecoveryCard.Value);
            if (decision.FixtureAct) brdFixtureUsed = true;
            decision.Source = actions.Count == 1 ? "forced" : "model";
            ProbeDispatch.Return(kind,decision);
            return decision;
        }

        // Private replay only. Build V6's rule menu without a bridge request or a policy receipt.
        internal static string ReplayCards(Player p, List<DeckCard> cards, string uids)
        {
            var sb = new System.Text.StringBuilder();
            sb.Append("{\"uids\":").Append(uids).Append(",\"cards\":[");
            for (int i = 0; i < cards.Count; i++)
            {
                if (i != 0) sb.Append(',');
                CardJson(sb, cards[i], i);
            }
            sb.Append("],");
            ArenaJson(sb, p, cards, null);
            return sb.Append('}').ToString();
        }

        internal static string ReplayMenu(Player p, List<NativeAction> actions, int seq)
        {
            var decision = new NativeDecision { Episode = Plugin.GameCount + 1, Id = seq };
            var sb = new System.Text.StringBuilder();
            for (int i = 0; i < actions.Count; ++i)
            {
                if (i > 0) sb.Append(',');
                if (actions[i].Card == null) sb.Append("null");
                else CardJson(sb, actions[i].Card, i);
            }
            sb.Append("],");
            ArenaJson(sb, p, null, null);
            bool hand = actions.Any(a => a.Kind == "hand_action");
            bool act = actions.Any(a => a.Effect != null);
            return "{\"session\":\"" + NativeSession.Id + "\",\"episode\":" + decision.Episode
                + ",\"decision\":" + seq + ",\"encoding\":" + (hand ? 3 : 2) + ",\"scope\":\"native_rule_candidates\""
                + ",\"t\":\"main_action\",\"p\":" + (p.isPlayer2 ? 2 : 1)
                + (hand ? ",\"protocol\":3,\"contract\":\"replay_hand_v1\",\"act_map\":\"act_map_v1\",\"map_sha256\":\"" + ActMapSha256 + "\""
                       : act ? ",\"protocol\":2,\"contract\":\"act_v1\",\"act_map\":\"act_map_v1\",\"map_sha256\":\"" + ActMapSha256 + "\""
                       : ",\"protocol\":1")
                + ",\"actions\":[" + string.Join(",", actions.Select(a => a.Json(decision)))
                + "],\"cards\":[" + sb + "}";
        }

        private static NativeAction Skip(string kind = "skip") => new NativeAction { Kind = kind, Skip = true };

        private void Unsupported(string kind, string reason) =>
            NativeSession.Fallback(Plugin.GameCount + 1, Seat, kind, reason);

        private DeckCard SemanticCardChoice(string kind, List<DeckCard> options, bool optional,
                                           Func<DeckCard> teacher)
        {
            var actions = options.Select(card => new NativeAction {
                Kind = kind, Target = card, Source = kind == "clock" ? "hand" : "clock"
            }).ToList();
            if (optional) actions.Add(Skip());
            if (actions.Count == 0)
            {
                Unsupported(kind, "empty_mandatory");
                return teacher();
            }
            var decision = Decide(kind, actions, optional, 1);
            if (decision == null) return teacher();
            if (decision.Action.Skip)
            {
                NativeSession.Receipt(decision, decision.Action);
                return null;
            }
            NativeExecution.ExpectMove(decision, kind == "clock" ? player.clock : player.levelZone);
            return decision.Action.Target;
        }

        private List<NativeAction> MainActions() => EnumerateMain(player, NativeActProbe.BeginFrame(player));

        internal static List<NativeAction> EnumerateMain(Player player, NativeActProbe.Frame probe,
            Action<string> onUnsupported = null, bool replayHand = false)
        {
            var actions = new List<NativeAction>();
            var slots = Slots(player);
            bool unsupported = false;
            var visible = player.hand.GetContents().Concat(player.GetCardsInLocation(GameLocation.Stage))
                .Concat(player.clock.GetContents()).Concat(player.levelZone.GetContents())
                .Concat(player.waitingRoom.GetContents()).Concat(player.memory.GetContents().Where(c => c.faceUp));
            foreach (var card in visible.Distinct())
            {
                int slot = Array.IndexOf(slots, card.location);
                var cardActions = card.GetActionList(false, player);
                if (probe != null) probe.ObserveCard(card, slot, cardActions);
                foreach (var action in cardActions)
                {
                    switch (action.actionType)
                    {
                        case CardActionType.Search:
                            continue;
                        case CardActionType.PlayFromHand:
                            foreach (var zone in player.GetStageSlots(false, true, true, true))
                            {
                                int destination = Array.IndexOf(slots, zone);
                                actions.Add(new NativeAction { Kind = "play_char", Card = card, Source = "hand",
                                    Slot = destination, Destination = destination, MoveTo = zone });
                            }
                            break;
                        case CardActionType.PlayEvent:
                            if (card.location != player.hand)
                            {
                                onUnsupported?.Invoke("play_event_not_in_hand:" + action.actionType);
                                if (probe == null) return null;
                                unsupported = true;
                                probe.UnsupportedAction(card, slot, action, "play_event_not_in_hand");
                                continue;
                            }
                            if (!actions.Any(a => a.Kind == "play_event" && a.Card == card))
                                actions.Add(new NativeAction { Kind = "play_event", Card = card, Source = "hand" });
                            break;
                        case CardActionType.MoveCard:
                            if (slot < 0)
                            {
                                onUnsupported?.Invoke("move_card_slot_invalid:" + action.actionType);
                                if (probe == null) return null;
                                unsupported = true;
                                probe.UnsupportedAction(card, slot, action, "move_card_slot_invalid");
                                continue;
                            }
                            foreach (var zone in player.GetStageSlots(false, true, true, false))
                            {
                                int destination = Array.IndexOf(slots, zone);
                                if (destination == slot) continue;
                                actions.Add(new NativeAction { Kind = "move", Card = card, Slot = slot,
                                    Source = NativeSlots[slot], Destination = destination, MoveTo = zone });
                            }
                            break;
                        case CardActionType.UseAct:
                            if (slot < 0 || slot >= NativeSlots.Length)
                            {
                                onUnsupported?.Invoke("act_slot_invalid:" + action.actionType);
                                if (probe == null) return null;
                                unsupported = true;
                                probe.UnsupportedAction(card, slot, action, "act_slot_invalid");
                                continue;
                            }
                            if (!Plugin.ActEnumerate.Value)
                            {
                                onUnsupported?.Invoke("act_candidate:" + action.actionType);
                                if (probe == null) return null;
                                unsupported = true;
                                probe.UnsupportedAction(card, slot, action, "act_candidate");
                                continue;
                            }
                            int ordinal = action.actEffect == null ? 0
                                : card.GetActEffects().IndexOf(action.actEffect) + 1;
                            if (ordinal <= 0)
                            {
                                onUnsupported?.Invoke("act_identity_missing:" + action.actionType);
                                if (probe == null) return null;
                                unsupported = true;
                                probe.UnsupportedAction(card, slot, action, "act_identity_missing");
                                continue;
                            }
                            actions.Add(new NativeAction { Kind = "use_act", Card = card, Slot = slot,
                                Source = NativeSlots[slot], Effect = action.actEffect, Ability = ordinal });
                            break;
                        // ACT numbers in C# and Python block indices are not interchangeable.
                        // HandAction and other unmapped commands also delegate the entire frame.
                        default:
                            if (replayHand && action.actionType == CardActionType.HandAction
                                && card.location == player.hand && action.actEffect != null)
                            {
                                actions.Add(new NativeAction { Kind = "hand_action", Card = card,
                                    Source = "hand", Effect = action.actEffect,
                                    Ability = 1 + actions.Count(a => a.Card == card && a.Kind == "hand_action") });
                                break;
                            }
                            onUnsupported?.Invoke("unsupported_action:" + action.actionType);
                            if (probe == null) return null;
                            unsupported = true;
                            probe.UnsupportedAction(card, slot, action, "unsupported_action");
                            continue;
                    }
                }
            }
            probe?.Finish();
            if (unsupported) return null;
            actions.Add(Skip("pass"));
            return actions;
        }

        private IEnumerator TeacherMain()
        {
            if (NativeSync.Enabled) throw NativeSync.Fail("unrepresented main");
            int episode = Plugin.GameCount + 1;
            string tag = " episode=" + episode + " seat=" + Seat + " turn=" + player.game.turnCounter;
            NativeSession.Teacher(episode, Seat, player.game.turnCounter, "enter");
            Plugin.Log("TEACHER_MAIN_ENTER" + tag + " hand=" + player.hand.size);
            bool observe = Plugin.MixedProbe.Value && Plugin.IsolatedEpisode.Value;
            if (observe) MixedWindows.Main(player, true);
            yield return base.AIMainPhase();
            if (observe) MixedWindows.Main(player, false);
            NativeSession.Teacher(episode, Seat, player.game.turnCounter, "return");
            Plugin.Log("TEACHER_MAIN_RETURN" + tag + " hand=" + player.hand.size);
        }

        private bool counterBoardPrepared;

        private IEnumerator SemanticMain()
        {
#if R25_SWAP_PROBE
            yield return MixedTransactions.ProbeSwap(player);
#endif
#if R24_REFRESH_PROBE
            yield return MixedTransactions.ProbeRefresh(player);
#endif
            if (!counterBoardPrepared && Plugin.CounterDepartureFixture.Value && Plugin.IsolatedEpisode.Value
                && Plugin.ArenaSeat.Value == Seat && !ReplayTrace.Enabled)
            {
                counterBoardPrepared = true;
                foreach (var zone in Slots(player).Where(z => z.topCard == null).ToArray())
                {
                    var ally = player.deck.GetContents().FirstOrDefault(c => c.IsCharacter()
                        && c.GetTraits().Contains("RPG") && c.GetIdentity().level == 0);
                    if (ally == null) break;
                    yield return StartCoroutine(player.PlaceCardOnStage(ally, zone));
                }
                Plugin.Log("COUNTER_FIXTURE_BOARD seat=" + Seat);
                // The setup phase belongs to the fixture, not a model or teacher decision.
                // Tag the entire episode as a fixture for the independent audit.
                NativeSession.Fallback(Plugin.GameCount + 1, Seat, "main_action", "counter_fixture_setup");
                yield break;
            }
            if (Plugin.ExperimentalActEnabled && Seat == 1)
            {
                if (Plugin.FixtureBrdAct.Value != 0) yield return StartCoroutine(PrepareBrdFixture());
                else if (!string.IsNullOrEmpty(Plugin.FixtureRecoveryCard.Value))
                    yield return StartCoroutine(PrepareRecoveryFixture());
                else if (Plugin.FixtureRecall.Value)
                {
                    yield return StartCoroutine(CheckRecallFixture());
                    if (recallAttemptUnverified) yield break;
                }
                else if (Plugin.FixtureActRevoke.Value && preparedRevokeEpisode != Plugin.GameCount + 1)
                {
                    yield return StartCoroutine(PrepareRevokeFixture());
                    if (RunRevokeFixture) yield break;
                }
            }
            for (int step = 0; step < 60 && !player.game.gameEnded; step++)
            {
                var actions = MainActions();
                if (actions == null || PlayToSlot == null)
                {
                    Unsupported("main_action", "teacher_unrepresented_native_action");
                    yield return TeacherMain();
                    yield break;
                }
                var decision = Decide("main_action", actions, true, 0);
                if (decision == null)
                {
                    yield return TeacherMain();
                    yield break;
                }
                var action = decision.Action;
                if (action.Skip)
                {
                    NativeSession.Receipt(decision, action);
                    yield break;
                }
                if (action.Kind == "use_act")
                {
                    if (NativeSync.Enabled)
                    {
                        yield return StartCoroutine(MixedTransactions.SyncAct(player, decision));
                        if (!decision.Confirmed) throw NativeSync.Fail("missing ACT return");
                        continue;
                    }
                    if (!Plugin.ExperimentalActEnabled)
                    {
                        NativeSession.Fallback(decision.Episode, Seat, "main_action",
                            "teacher_act_execution_disabled", decision.Id);
                        yield return TeacherMain();
                        yield break;
                    }

                    string rejection = ValidateAct(decision);
                    if (rejection == "duplicate_request") yield break;
                    if (rejection != null)
                    {
                        NativeSession.Fallback(decision.Episode, Seat, "main_action",
                            "act_experiment_rejected", decision.Id);
                        NativeSession.ActObservation(decision, rejection);
                        // Duplicate/reentrant requests may overlap a call already in progress.
                        if (rejection != "active_execution" && rejection != "stale_turn_or_phase"
                            && !player.game.gameEnded && player.game.turnPlayer == player
                            && player.game.phase.ToString() == "Main")
                            yield return TeacherMain();
                        yield break;
                    }

                    yield return StartCoroutine(ExecuteExperimentalAct(decision));
                    if (!decision.Confirmed || player.game.gameEnded || player.game.turnPlayer != player
                        || player.game.phase.ToString() != "Main" || Plugin.GameCount + 1 != decision.Episode)
                        yield break;
                    continue;
                }
                if (action.Kind == "move")
                {
                    yield return StartCoroutine(MixedTransactions.RequestedSwap(action.Card.location, action.MoveTo, decision.Id));
                    player.game.UpdateStageStats();
                    if (action.MoveTo.topCard == action.Card) NativeSession.Receipt(decision, action);
                    else Unsupported("main_action", "execution_mismatch");
                }
                else
                {
                    NativeExecution.ExpectMove(decision, action.Kind == "play_char" ? action.MoveTo : player.eventResolution);
                    if (action.Kind == "play_char")
                        yield return StartCoroutine((IEnumerator)PlayToSlot.Invoke(this,
                            new object[] { action.Card, action.MoveTo, false }));
                    else
                        yield return StartCoroutine(player.PlayEvent(action.Card));
                    if (!decision.Confirmed)
                    {
                        NativeExecution.CancelMove(decision);
                        NativeSession.Fallback(decision.Episode, Seat, "main_action", "execution_unverified", decision.Id);
                        yield break;
                    }
                }
            }
            if (!player.game.gameEnded)
            {
                Unsupported("main_action", "action_limit");
                yield return TeacherMain();
            }
        }

        private IEnumerator SemanticClimax()
        {
            if (RunRevokeFixture && revokeClimax.GetActionList(false, player)
                .Any(action => action.actionType == CardActionType.PlayClimax))
            {
                yield return StartCoroutine(player.PlayClimax(revokeClimax, false));
                yield break;
            }
            var actions = player.hand.GetContents()
                .Where(c => c.IsClimax() && c.GetActionList(false, player).Any(a => a.actionType == CardActionType.PlayClimax))
                .Select(c => new NativeAction { Kind = "climax_play", Target = c, Source = "hand" }).ToList();
            actions.Add(Skip());
            var decision = Decide("climax_play", actions, true, 1);
            if (decision == null)
            {
                yield return base.AIClimaxPhase();
                yield break;
            }
            if (!decision.Action.Skip)
            {
                NativeExecution.ExpectMove(decision, player.climax);
                yield return StartCoroutine(player.PlayClimax(decision.Action.Target, false));
                if (!decision.Confirmed)
                {
                    NativeExecution.CancelMove(decision);
                    NativeSession.Fallback(decision.Episode, Seat, "climax_play", "execution_unverified", decision.Id);
                }
            }
            else NativeSession.Receipt(decision, decision.Action);
        }

        private IEnumerator SemanticAttack()
        {
            if (RunRevokeFixture)
            {
                yield return StartCoroutine(RevokeFixtureAttack());
                if (player.game.firstTurn) yield break;
            }
            var slots = Slots(player);
            for (int step = 0; step < 20 && !player.game.gameEnded; step++)
            {
                var choices = new List<(NativeAction attacker, List<NativeAction> modes)>();
                bool unsupported = false;
                for (int slot = 0; slot < slots.Length; slot++)
                {
                    var card = slots[slot]?.topCard;
                    if (card == null || card.battlePosition != CardPosition.Stand) continue;
                    var modes = new List<NativeAction>();
                    foreach (var a in card.GetActionList(false, player))
                    {
                        string kind;
                        switch (a.actionType)
                        {
                            case CardActionType.DirectAttack: kind = "direct"; break;
                            case CardActionType.SideAttack: kind = "side"; break;
                            case CardActionType.FrontalAttack: kind = "frontal"; break;
                            default:
                                if (a.actionType.ToString().StartsWith("FrontalAttack", StringComparison.Ordinal))
                                    unsupported = true;
                                continue;
                        }
                        modes.Add(new NativeAction { Kind = kind, Card = card, Slot = slot,
                            Source = NativeSlots[slot], Target = a.attackTarget });
                    }
                    if (modes.Count > 0)
                        choices.Add((new NativeAction { Kind = "attack_choice", Card = card, Slot = slot,
                            Source = NativeSlots[slot] }, modes));
                }
                if (unsupported)
                {
                    Unsupported("attack_choice", "teacher_unrepresented_attack_target");
                    yield return base.AIAttackPhase();
                    yield break;
                }
                var candidates = choices.Select(c => c.attacker).ToList();
                candidates.Add(Skip());
                var decision = Decide("attack_choice", candidates, true, 0);
                if (decision == null)
                {
                    yield return base.AIAttackPhase();
                    yield break;
                }
                if (decision.Action.Skip)
                {
                    NativeSession.Receipt(decision, decision.Action);
                    yield break;
                }
                var mode = Decide("attack_mode", choices[decision.Index].modes, false, 0);
                if (mode == null)
                {
                    Unsupported("attack_mode", "teacher_after_incomplete_attack");
                    yield return base.AIAttackPhase();
                    yield break;
                }
                var action = mode.Action;
                NativeAttackExecution.Expect(player, decision, mode);
                switch (action.Kind)
                {
                    case "direct": yield return StartCoroutine(player.DirectAttack(action.Card)); break;
                    case "side": yield return StartCoroutine(player.SideAttack(action.Card, action.Target)); break;
                    case "frontal": yield return StartCoroutine(player.FrontalAttack(action.Card, action.Target)); break;
                }
                if (!mode.Confirmed)
                {
                    NativeAttackExecution.Cancel(player);
                    NativeSession.Fallback(mode.Episode, Seat, "attack_mode", "execution_unverified", mode.Id);
                    yield break;
                }
                if (player.game.firstTurn) yield break;
            }
            if (!player.game.gameEnded) Unsupported("attack_choice", "action_limit");
        }
    }

    // Observation only. A destination alone does not establish the rule for a discard.
    internal static class MixedEvidence
    {
        private static int serial;
        private static readonly Dictionary<DeckCard, Func<IEnumerator, CardZone, IEnumerator>> Pending = new Dictionary<DeckCard, Func<IEnumerator, CardZone, IEnumerator>>();
        private static string active;
        private static Player owner;
        private static bool opening;
        private static int episode;

        public static void Clear()
        {
            if (active != null || Pending.Count != 0) Plugin.Log("MIXED_REJECT stale_episode");
            Pending.Clear();
            active = null;
            owner = null;
            serial = 0;
        }

        private static string Ids(IEnumerable<DeckCard> cards) =>
            "[" + string.Join(",", cards.Select(c => c.cardInstanceID.ToString())) + "]";

        public static List<DeckCard> Observe(Player p, int seat, string kind, int amount,
                                             List<DeckCard> options, List<DeckCard> selected)
        {
            if (active != null || Pending.Count != 0 || selected == null ||
                selected.Distinct().Count() != selected.Count || selected.Any(c => !options.Contains(c)))
            {
                Plugin.Log("MIXED_REJECT overlapping_or_invalid");
                return selected;
            }
            opening = kind == "mulligan";
            if (!opening) MixedTransactions.Discard(p, options, selected);
            string method = opening ? "FirstTurnDiscardStep" : "EndPhase";
            var caller = new System.Diagnostics.StackTrace().GetFrames()
                .Select(f => f.GetMethod().DeclaringType).FirstOrDefault(t => t != null && t.DeclaringType == typeof(Player));
            bool valid = caller != null && caller.Name.StartsWith("<" + method + ">");
            if (NativeSync.Enabled && MixedTransactions.InTransaction)
            {
                if (opening || kind != "discard" || caller == null || !caller.Name.StartsWith("<PayCost>"))
                    throw NativeSync.Fail("unsupported_caller");
                MixedTransactions.BindDiscard(p, seat, amount, options, selected);
                return selected;
            }
            if (!opening && caller != null && caller.Name.StartsWith("<PayCost>") &&
                MixedWindows.ObserveDiscard(p, amount, options, selected)) return selected;
            episode = Plugin.GameCount + 1;
            owner = p;
            if (opening) MixedWindows.Ready(p);
            string key = active = "{\"session\":\"" + NativeSession.Id + "\",\"episode\":" + episode
                + ",\"seat\":" + seat + ",\"kind\":\"" + kind + "\",\"request\":" + (++serial)
                + ",\"offset\":" + NativeSession.Offset;
            Plugin.Log("MIXED " + key + ",\"stage\":\"choice\",\"amount\":" + amount
                + ",\"caller\":\"" + (valid ? method : "unknown") + "\",\"limit\":" + (opening ? -1 : p.GetMaxHandSize())
                + ",\"deck\":" + p.deck.size + ",\"options\":" + Ids(options) + ",\"hand\":" + Ids(p.hand.GetContents())
                + ",\"selected\":" + Ids(selected) + "}");
            if (!valid)
            {
                Plugin.Log("MIXED_REJECT unsupported_caller");
                owner = null;
                active = null;
                return selected;
            }
            foreach (var card in selected) Pending.Add(card, (routine, dest) =>
                After(routine, card, dest, key + ",\"origin_uid\":" + card.cardInstanceID, p, card.location == p.hand));
            return selected;
        }

        public static IEnumerator Watch(IEnumerator routine, DeckCard card, CardZone destination)
        {
            if (active == null || card == null) return routine;
            if (episode != Plugin.GameCount + 1)
            {
                Clear();
                return routine;
            }
            if (opening && destination == owner.hand && card.location == owner.deck)
                return Draw(routine, owner, card, active, card == owner.deck.topCard, card.cardInstanceID.ToString());
            if (!Pending.TryGetValue(card, out var key)) return routine;
            Pending.Remove(card);
            return key(routine, destination);
        }

        private static IEnumerator Draw(IEnumerator routine, Player p, DeckCard card, string key, bool top, string old)
        {
            yield return routine;
            Plugin.Log("MIXED " + key + ",\"stage\":\"draw\",\"origin_uid\":" + old + ",\"uid\":" + card.cardInstanceID
                + ",\"top\":" + (top ? "true" : "false") + ",\"deck\":" + p.deck.size
                + ",\"hand\":" + Ids(p.hand.GetContents()) + ",\"located\":" + (card.location == p.hand ? "true" : "false") + "}");
        }

        [HarmonyPostfix, HarmonyPatch(typeof(Player), nameof(Player.FirstTurnDiscardStep))]
        private static void Opening(Player __instance, ref IEnumerator __result) => Wrap(__instance, ref __result);

        [HarmonyPostfix, HarmonyPatch(typeof(Player), nameof(Player.EndPhase))]
        private static void Wrap(Player __instance, ref IEnumerator __result)
        {
            if (Plugin.ControlsSeat(__instance.isPlayer2 ? 2 : 1))
                __result = Finish(__result, __instance, Plugin.GameCount + 1);
        }

        private static IEnumerator Finish(IEnumerator inner, Player p, int game)
        {
            yield return inner;
            if (active == null || owner != p || game != episode) yield break;
            Plugin.Log("MIXED " + active + ",\"stage\":\"return\",\"hand\":" + Ids(p.hand.GetContents())
                + ",\"deck\":" + p.deck.size + ",\"pending\":" + Pending.Count + ",\"end_offset\":" + NativeSession.Offset + "}");
            active = null;
            owner = null;
            ClearPending();
        }

        private static void ClearPending()
        {
            if (Pending.Count != 0) Plugin.Log("MIXED_REJECT incomplete");
            Pending.Clear();
        }

        [HarmonyPrefix, HarmonyPatch(typeof(DebugConsole), "Start")]
        private static void Startup(DebugConsole __instance)
        {
            var p = __instance.player;
            if (p != null && p.opponent != null)
                Plugin.Log("MIXED_DIAG playerAI=" + p.isAI + " missing=" + (p.ai == null)
                    + " opponentAI=" + p.opponent.isAI + " missing=" + (p.opponent.ai == null));
        }

        private static IEnumerator After(IEnumerator routine, DeckCard card, CardZone dest, string key, Player p, bool fromHand)
        {
            yield return routine;
            Plugin.Log("MIXED " + key + ",\"stage\":\"move\",\"uid\":" + card.cardInstanceID
                + ",\"from_hand\":" + (fromHand ? "true" : "false")
                + ",\"waiting\":" + (dest == p.waitingRoom ? "true" : "false")
                + ",\"hand\":" + Ids(p.hand.GetContents()) + ",\"after\":" + Ids(dest.GetContents())
                + ",\"located\":" + (card.location == dest ? "true" : "false") + "}");
        }
    }

    [HarmonyPatch(typeof(CardZone), nameof(CardZone.MoveCard))]
    internal static class NativeExecution
    {
        private static readonly Dictionary<CardZone, NativeDecision> pending = new Dictionary<CardZone, NativeDecision>();

        public static void ExpectMove(NativeDecision decision, CardZone destination)
        {
            if (pending.TryGetValue(destination, out var previous))
                NativeSession.Fallback(previous.Episode, previous.Seat, previous.Action.Kind,
                                       "execution_missing", previous.Id);
            pending[destination] = decision;
        }

        public static void Clear() { pending.Clear(); MixedEvidence.Clear(); MixedWindows.Reset(); }

        public static void CancelMove(NativeDecision decision)
        {
            foreach (var slot in pending.Where(item => item.Value == decision).Select(item => item.Key).ToArray())
                pending.Remove(slot);
        }

        private static void Postfix(DeckCard card, CardZone destination, ref IEnumerator __result)
        {
            if (Plugin.MixedProbe.Value && Plugin.IsolatedEpisode.Value)
            {
                MixedWindows.Move(card, destination, ref __result);
                __result = MixedEvidence.Watch(__result, card, destination);
            }
            if (!pending.TryGetValue(destination, out var decision)
                || card != (decision.Action.Card ?? decision.Action.Target)) return;
            pending.Remove(destination);
            __result = CheckMove(__result, card, destination, decision);
        }

        private static IEnumerator CheckMove(IEnumerator routine, DeckCard card, CardZone destination,
                                             NativeDecision decision)
        {
            yield return routine;
            if (card.location == destination)
                NativeSession.Receipt(decision, decision.Action);
            else
                NativeSession.Fallback(decision.Episode, decision.Seat, decision.Action.Kind,
                                       "execution_mismatch", decision.Id);
        }
    }

    [HarmonyPatch]
    internal static class NativeAttackExecution
    {
        private static readonly Dictionary<Player, (NativeDecision Attack, NativeDecision Mode)> pending
            = new Dictionary<Player, (NativeDecision, NativeDecision)>();

        public static void Expect(Player player, NativeDecision attack, NativeDecision mode) =>
            pending[player] = (attack, mode);
        public static void Cancel(Player player) => pending.Remove(player);
        public static void Clear() => pending.Clear();

        private static IEnumerable<System.Reflection.MethodBase> TargetMethods() => new[] {
            AccessTools.Method(typeof(Player), nameof(Player.DirectAttack)),
            AccessTools.Method(typeof(Player), nameof(Player.SideAttack)),
            AccessTools.Method(typeof(Player), nameof(Player.FrontalAttack))
        };

        private static void Postfix(Player __instance, System.Reflection.MethodBase __originalMethod,
                                    object[] __args, ref IEnumerator __result)
        {
            if (!pending.TryGetValue(__instance, out var expected)) return;
            pending.Remove(__instance);
            var selected = expected.Mode.Action;
            var card = (DeckCard)__args[0];
            var target = __args.Length > 1 ? (DeckCard)__args[1] : null;
            var kind = __originalMethod.Name.Replace("Attack", "").ToLowerInvariant();
            if (selected.Card != card || selected.Target != target || selected.Kind != kind)
            {
                NativeSession.Fallback(expected.Mode.Episode, expected.Mode.Seat, "attack_mode",
                                       "execution_mismatch", expected.Mode.Id);
                return;
            }
            __result = CheckDeclaration(__result, __instance, expected.Attack, expected.Mode);
        }

        private static IEnumerator CheckDeclaration(IEnumerator routine, Player player,
                                                    NativeDecision attack, NativeDecision mode)
        {
            var count = player.attacksThisTurn;
            try
            {
                if (!routine.MoveNext()) yield break;
                if (player.attacksThisTurn == count + 1 && player.attackingCharacter == mode.Action.Card)
                {
                    NativeSession.Receipt(attack, attack.Action);
                    NativeSession.Receipt(mode, mode.Action);
                }
                do { yield return routine.Current; } while (routine.MoveNext());
            }
            finally { (routine as IDisposable)?.Dispose(); }
        }
    }
}
