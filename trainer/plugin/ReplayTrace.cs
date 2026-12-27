using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using HarmonyLib;

namespace WsTrain
{
    // The offline tape contains hidden cards. It is written directly to disk, outside the policy bridge.
    internal static class ReplayTrace
    {
        // Explicit one-game replay only. Seed installation is separate from observation.
        private static int teacherSeed;
        private static bool observeTeacher;
        private static Player planning;
        private static int window, ticket;

        internal static void InstallTeacher(Harmony h)
        {
            if (Plugin.ArenaSeat.Value != 0 || !Plugin.OfflineDeckV6.Value || Plugin.StopAfterGames.Value != 1 ||
                !int.TryParse(Environment.GetEnvironmentVariable("WS_V6_GAME_SEED"), out teacherSeed) ||
                teacherSeed <= 0) return;
            h.Patch(AccessTools.Method(typeof(GameManager), "BeginGame"),
                prefix: new HarmonyMethod(typeof(ReplayTrace), nameof(SeedGame)));
            observeTeacher = Environment.GetEnvironmentVariable("WS_V6_PATH") == "1";
            if (!observeTeacher) return;
            foreach (var name in new[] { "GetPossibleAttackers", "ListEasilyAccessableCards", "PositionCardAsAttacker" })
                h.Patch(AccessTools.Method(typeof(AIVersion6), name),
                    prefix: new HarmonyMethod(typeof(ReplayTrace), nameof(PlanCall)));
            h.Patch(AccessTools.Method(typeof(CardZone), "GetContents"),
                prefix: new HarmonyMethod(typeof(ReplayTrace), nameof(ZoneRead)));
        }

        private static void SeedGame()
        {
            UnityEngine.Random.InitState(teacherSeed);
            Plugin.Log("TEACHER_SEED " + teacherSeed);
        }

        private static void PathEvent(string kind, string detail = "")
        {
            if (!observeTeacher || ReferenceEquals(planning, null)) return;
            try
            {
                Plugin.Log("V6PATH " + teacherSeed + " " + startedGame + " " + window + " " +
                    (++ticket) + " " + Seat(planning) + " " + sequence + " " + kind + " " + detail);
            }
            catch (Exception) { Plugin.Log("REPLAY_INVALID teacher_path"); }
        }

        private static void PlanCall(System.Reflection.MethodBase __originalMethod)
        {
            PathEvent(__originalMethod.Name);
        }

        // No card data or calls back into the game. Snapshot reads by the recorder are not teacher reads.
        private static void ZoneRead(CardZone __instance)
        {
            var p = planning;
            if (ReferenceEquals(p, null)) return;
            try
            {
                string area = ReferenceEquals(__instance, p.hand) ? "hand" :
                    ReferenceEquals(__instance, p.deck) ? "deck" :
                    ReferenceEquals(__instance, p.stock) ? "stock" :
                    ReferenceEquals(__instance, p.waitingRoom) ? "wr" :
                    ReferenceEquals(__instance, p.opponent.hand) ? "otherHand" :
                    ReferenceEquals(__instance, p.opponent.deck) ? "otherDeck" :
                    ReferenceEquals(__instance, p.opponent.stock) ? "otherStock" : null;
                if (area == null) return;
                foreach (var frame in new System.Diagnostics.StackTrace(false).GetFrames())
                {
                    var t = frame.GetMethod()?.DeclaringType;
                    if (t == typeof(ReplayTrace)) continue;
                    if (t == typeof(AIVersion6) || t?.DeclaringType == typeof(AIVersion6) || t == typeof(AI))
                    {
                        PathEvent("read", area + " " + t.Name + "." + frame.GetMethod().Name);
                        return;
                    }
                    if (t != null && t.Assembly == typeof(ReplayTrace).Assembly) return;
                    if (t == typeof(DeckCard) || t == typeof(GameManager)) return;
                }
            }
            catch (Exception) { PathEvent("unknown"); }
        }

        private static bool Directed => Active && Plugin.ArenaSeat.Value == 0 && Plugin.ReplayPhaseProbe.Value;
        private static bool usedCounter, usedClimax, usedReorder;
        private static int startedGame;
        private static int sequence;
        private static readonly object WriteLock = new object();
        public static bool Enabled => Plugin.RecordReplay != null && Plugin.RecordReplay.Value;
        private static bool Active => Enabled && startedGame == Plugin.GameCount + 1;

        private sealed class Choice
        {
            public string Kind;
            public string State;
            public string Options;
            public string Detail;
            public string Menu;
            public string MenuFailure;
        }

        private static readonly string[] SlotNames = { "left", "mid", "right", "leftback", "rightback" };

        private static CardZone[] Slots(Player p) => new[] { p.leftCenterStage, p.middleCenterStage,
            p.rightCenterStage, p.leftBackstage, p.rightBackstage };

        internal static string Q(string value)
        {
            if (value == null) return "null";
            return "\"" + string.Concat(value.Select(c => c == '"' ? "\\\"" : c == '\\' ? "\\\\"
                : c < 32 ? "\\u" + ((int)c).ToString("x4", CultureInfo.InvariantCulture) : c.ToString())) + "\"";
        }

        private static string Key(DeckCard card) => card == null ? "null" : card.GetInstanceID().ToString(CultureInfo.InvariantCulture);
        private static string Keys(IEnumerable<DeckCard> cards) => Arr(cards.Select(Key));
        private static string Arr(IEnumerable<string> values) => "[" + string.Join(",", values) + "]";
        private static string Obj(IEnumerable<string> values) => "{" + string.Join(",", values) + "}";
        private static string Field(string name, string value) => Q(name) + ":" + value;
        private static int Seat(Player p) => p.isPlayer2 ? 2 : 1;
        private static string Slot(Player p, CardZone zone)
        {
            int i = Array.IndexOf(Slots(p), zone);
            return i < 0 ? null : SlotNames[i];
        }

        private static string Zone(CardZone zone) => zone == null ? "[]" : Keys(zone.GetContents());

        private static string Inventory(Player p)
        {
            var zones = new[] { p.deck, p.hand, p.stock, p.clock, p.levelZone, p.waitingRoom,
                p.memory, p.climax, p.trigger, p.damageZone, p.scryArea, p.flippedCards, p.eventResolution };
            var names = new[] { "deck", "hand", "stock", "clock", "level", "wr", "memory", "climax",
                "trigger", "damage", "scry", "flipped", "effect" };
            var values = names.Zip(zones, (name, zone) => Field(name, Zone(zone))).ToList();
            values.Add(Field("seat", Seat(p).ToString()));
            values.Add(Field("lv", p.level.ToString()));
            values.Add(Field("stage", Obj(SlotNames.Zip(Slots(p), (name, zone) => Field(name, Obj(new[] {
                Field("cards", Zone(zone)), Field("pos", zone?.topCard == null ? "null" : ((int)zone.topCard.battlePosition).ToString())
            }))))));
            return Obj(values);
        }

        private static string Snapshot(Player p) => Arr(new[] { p, p.opponent }.OrderBy(Seat).Select(Inventory));

        private static void Write(string type, Player p, params string[] fields)
        {
            if (p == null || p.game == null || p.opponent == null) return;
            try
            {
                lock (WriteLock)
                {
                    var common = new[] { Field("schema", "1"), Field("seq", (++sequence).ToString()),
                        Field("game", (Plugin.GameCount + 1).ToString()), Field("type", Q(type)),
                        Field("seat", Seat(p).ToString()), Field("turn", p.game.turnCounter.ToString()),
                        Field("phase", Q(p.game.phase.ToString())) };
                    var path = Path.Combine(BepInEx.Paths.GameRootPath, "native_replay.jsonl");
                    File.AppendAllText(path, Obj(common.Concat(fields)) + "\n");
                }
            }
            catch (Exception ex) { Plugin.Log("REPLAY_WRITE_FAIL " + ex.GetType().Name); }
        }

        internal static string HandIdentity(DeckCard card, CardEffect effect, int ordinal) =>
            Obj(new[] { Field("category", Q(effect.category.ToString())), Field("source", Key(card)),
                Field("instance", card.cardInstanceID.ToString()), Field("template", Q(card.id)),
                Field("ordinal", ordinal.ToString()), Field("origin", NativeAbility.OriginJson(effect)),
                Field("cost", Q(effect.stringParam)), Field("limit", effect.activationLimit.ToString()),
                Field("lines", Q(NativeActProbe.Hash(NativeActProbe.NormLines(effect.lines)))),
                Field("requirement", Q(NativeActProbe.Hash(effect.activationRequirement + "||"
                    + effect.activationRequirement_Other))) });

        private static Choice Before(Player p, string kind, string options, string detail = null)
        {
            if (!Active || p == null || p.opponent == null || p.game.gameEnded) return null;
            var choice = new Choice { Kind = kind, State = Snapshot(p), Options = options, Detail = detail };
            if (kind == "main_action" && Plugin.ActEnumerate.Value)
            {
                try
                {
                    var actions = RemoteAI.EnumerateMain(p, null, reason => choice.MenuFailure = reason,
                        replayHand: true);
                    if (actions != null)
                    {
                        var hand = actions.Where(a => a.Kind == "hand_action").ToList();
                        if (hand.Count > 0)
                            choice.Options = options.Substring(0, options.Length - 1) + ","
                                + string.Join(",", hand.Select(a => Action("hand_action", a.Card))) + "]";
                        choice.Menu = Obj(new[] {
                            Field("wire", RemoteAI.ReplayMenu(p, actions, sequence + 1)),
                            Field("uids", Keys(actions.Select(a => a.Card)))
                        });
                    }
                }
                catch (Exception ex)
                {
                    choice.MenuFailure = "capture_error:" + ex.GetType().Name;
                    Plugin.Log("REPLAY_MENU_FAIL " + ex.GetType().Name);
                }
            }
            return choice;
        }

        private static void Answer(Player p, Choice choice, string answer)
        {
            if (choice == null) return;
            Write("decision", p, Field("decision", Q(choice.Kind)), Field("state", choice.State),
                Field("options", choice.Options), Field("answer", answer), Field("detail", choice.Detail ?? "null"),
                Field("menu", choice.Menu ?? "null"),
                Field("menu_failure", choice.MenuFailure == null ? "null" : Q(choice.MenuFailure)));
        }

        private static void Mark(Player p, string kind) => Write("boundary", p, Field("name", Q(kind)), Field("state", Snapshot(p)));

        private static Player Of(AI ai) => ai.GetComponent<Player>();

        [HarmonyPatch(typeof(Player), nameof(Player.DrawCard))]
        [HarmonyPrefix]
        private static void BeforeFirstDraw(Player __instance)
        {
            if (!Enabled || Active || __instance.game == null || __instance.opponent == null
                || __instance.game.phase.ToString() != "StartingHand") return;
            pendingSend = null;
            startedGame = Plugin.GameCount + 1;
            Write("initial", __instance, Field("phaseMenus", "true"), Field("transferEvidence", "1"),
                Field("directed", Directed || Plugin.ReplayHandProbe.Value ? "true" : "false"), Field("first", Seat(__instance.game.turnPlayer).ToString()),
                Field("state", Snapshot(__instance)), Field("cards", Arr(new[] { __instance, __instance.opponent }
                    .SelectMany(p => p.deck.GetContents().Select(card => Obj(new[] {
                        Field("uid", Key(card)), Field("id", Q(card.id)), Field("owner", Seat(p).ToString()) }))))));
        }

        [HarmonyPatch(typeof(CardZone), nameof(CardZone.Shuffle))]
        [HarmonyPostfix]
        private static void AfterShuffle(CardZone __instance)
        {
            if (Active && __instance.owner != null && __instance == __instance.owner.deck)
                Write("shuffle", __instance.owner, Field("order", Zone(__instance)));
        }

        [HarmonyPatch(typeof(Player), nameof(Player.StandPhase))]
        [HarmonyPrefix]
        private static void StartTurn(Player __instance)
        {
            if (Active) Mark(__instance, "start_turn");
        }

        internal static void Winner(Player winner)
        {
            if (Active) Write("winner", winner, Field("winner", Seat(winner).ToString()), Field("state", Snapshot(winner)));
        }

        [HarmonyPatch(typeof(AIVersion6), nameof(AIVersion6.ChooseCardsToDiscardAtStart))]
        private static class Mulligan
        {
            private static void Prefix(AIVersion6 __instance, List<DeckCard> options, out Choice __state)
            {
                __state = Active ? Before(Of(__instance), "mulligan", Keys(options)) : null;
            }

            private static void Postfix(AIVersion6 __instance, List<DeckCard> __result, Choice __state)
            {
                if (__state != null) Answer(Of(__instance), __state, Keys(__result));
            }
        }

        [HarmonyPatch(typeof(AIVersion6), nameof(AIVersion6.ChooseCardToClock))]
        private static class Clock
        {
            private static void Prefix(AIVersion6 __instance, List<DeckCard> options, bool clockPhase, out Choice __state)
            {
                __state = null;
                if (!Active) return;
                __state = clockPhase
                    ? CardChoice(Of(__instance), "clock", options)
                    : CardChoice(Of(__instance), "choose", options,
                        Obj(new[] { Field("optional", "false"), Field("amount", "1"),
                            Field("cost", Q("HandClock")) }));
            }

            private static void Postfix(AIVersion6 __instance, DeckCard __result, Choice __state)
            {
                if (__state != null) Answer(Of(__instance), __state, __result == null ? "[]" : Keys(new[] { __result }));
            }
        }

        [HarmonyPatch(typeof(AIVersion6), nameof(AIVersion6.ChooseCardToLevel))]
        private static class Level
        {
            private static void Prefix(AIVersion6 __instance, List<DeckCard> options, out Choice __state)
            {
                __state = Active ? CardChoice(Of(__instance), "level", options) : null;
            }

            private static void Postfix(AIVersion6 __instance, DeckCard __result, Choice __state)
            {
                if (__state != null) Answer(Of(__instance), __state, __result == null ? "[]" : Keys(new[] { __result }));
            }
        }

        // Observe only swap requests issued synchronously by this V6 iterator.
        // Never reconstruct a policy action from the resulting hidden deck.
        [ThreadStatic] private static List<string> reorderRequests;

        [HarmonyPatch(typeof(CardZone), nameof(CardZone.SwapIndividualCards))]
        [HarmonyPrefix]
        private static void ObserveSwap(DeckCard __0, DeckCard __1)
        {
            reorderRequests?.Add(Keys(new[] { __0, __1 }));
        }

        [HarmonyPatch(typeof(AIVersion6), nameof(AIVersion6.ReorderTopCardsOfDeck))]
        [HarmonyPostfix]
        private static void Reorder(AIVersion6 __instance, List<DeckCard> __0, ref IEnumerator __result)
        {
            if (Active) __result = RecordReorder(__result, Of(__instance), __0);
        }

        private static IEnumerator RecordReorder(IEnumerator inner, Player player, List<DeckCard> targets)
        {
            var choice = Before(player, "deck_reorder", Keys(targets));
            var requests = new List<string>();
            while (true)
            {
                var previous = reorderRequests;
                bool more;
                try
                {
                    reorderRequests = requests;
                    more = inner.MoveNext();
                }
                finally { reorderRequests = previous; }
                if (!more) break;
                yield return inner.Current;
            }
            if (choice == null) yield break;
            // One deliberate request on an actual two-card reorder menu. Never
            // infer a swap from deck_after, or override a non-empty V6 action.
            if (Directed && !usedReorder && requests.Count == 0 && targets.Count == 2
                && targets[0] != targets[1] && player.deck.size >= 2
                && targets.All(c => c.location == player.deck
                    && player.deck.GetContents().Skip(player.deck.size - 2).Contains(c)))
            {
                usedReorder = true;
                var previous = reorderRequests;
                IEnumerator swap;
                try
                {
                    reorderRequests = requests;
                    swap = CardZone.SwapIndividualCards(targets[0], targets[1]);
                }
                finally { reorderRequests = previous; }
                yield return player.StartCoroutine(swap);
            }
            choice.Detail = Obj(new[] { Field("deck_after", Zone(player.deck)) });
            Answer(player, choice, Arr(requests));
        }

        [HarmonyPatch(typeof(AIVersion6), nameof(AIVersion6.ChooseEffectTargets))]
        private static class SelectTargets
        {
            private static void Prefix(AIVersion6 __instance, List<DeckCard> options, bool optional, int amount, DeckCard effectOwner, out Choice __state)
            {
                __state = Active ? CardChoice(Of(__instance), "choose", options, Obj(new[] {
                    Field("optional", optional ? "true" : "false"), Field("amount", amount.ToString()), Field("source", Key(effectOwner))
                })) : null;
            }

            private static void Postfix(AIVersion6 __instance, Choice __state)
            {
                if (__state != null) Answer(Of(__instance), __state, Keys(Of(__instance).selectedCards));
            }
        }

        [HarmonyPatch(typeof(AIVersion6), nameof(AIVersion6.ChooseCardsToDiscard))]
        private static class Discard
        {
            private static void Prefix(AIVersion6 __instance, List<DeckCard> options, int amount, out Choice __state)
            {
                __state = null;
                if (!Active || options.Count <= amount) return;
                var player = Of(__instance);
                bool handLimit = player.game.phase.ToString() == "End" && player.hand.size - 7 == amount;
                __state = CardChoice(player, handLimit ? "end_discard" : "choose", options, Obj(new[] {
                    Field("optional", "false"), Field("amount", amount.ToString()), Field("prompt", Q("Discard"))
                }));
            }

            private static void Postfix(AIVersion6 __instance, List<DeckCard> __result, Choice __state)
            {
                if (__state != null) Answer(Of(__instance), __state, Keys(__result));
            }
        }

        // AIChoiceContext.Scry bypasses Player.AskYesNoQuestion in CH-0.7.
        [HarmonyPatch(typeof(AIVersion6), nameof(AIVersion6.ScryQuestion))]
        private static class Scry
        {
            private static void Prefix(AIVersion6 __instance, DeckCard card, out Choice __state)
            {
                __state = null;
                if (!Active) return;
                try
                {
                    __state = Before(Of(__instance), "yesno", "[false,true]",
                        Obj(new[] { Field("scry", Key(card)) }));
                }
                catch (Exception ex) { Plugin.Log("REPLAY_SCRY_FAIL " + ex.GetType().Name); }
            }

            private static void Postfix(AIVersion6 __instance, bool __result, Choice __state)
            {
                if (__state != null) Answer(Of(__instance), __state, __result ? "true" : "false");
            }
        }

        [HarmonyPatch(typeof(AIVersion6), nameof(AIVersion6.ChooseCardsToSacrifice))]
        private static class Sacrifice
        {
            private static void Prefix(AIVersion6 __instance, List<DeckCard> __0, int __1, out Choice __state)
            {
                __state = Active ? CardChoice(Of(__instance), "choose", __0, Obj(new[] {
                    Field("optional", "false"), Field("amount", __1.ToString()), Field("cost", Q("StageSend"))
                })) : null;
            }

            private static void Postfix(AIVersion6 __instance, List<DeckCard> __result, Choice __state)
            {
                if (__state == null) return;
                Answer(Of(__instance), __state, Keys(__result));
                pendingSend = __result.Count == 1 ? __result[0] : null;
                sendSeq = sequence;
            }
        }

        private static DeckCard pendingSend;
        private static int sendSeq;

        [HarmonyPatch(typeof(Player), nameof(Player.SendCharacterFromStageToWaitingRoom))]
        [HarmonyPostfix]
        private static void StagePayment(Player __instance, DeckCard card, ref IEnumerator __result)
        {
            if (!Active || pendingSend == null || pendingSend != card || sequence != sendSeq) return;
            pendingSend = null;
            __result = ObserveTransfer(__result, __instance, card, sendSeq);
        }

        private static IEnumerator ObserveTransfer(IEnumerator inner, Player p, DeckCard card, int decision)
        {
            while (inner.MoveNext()) yield return inner.Current;
            if (Active && card.location == p.waitingRoom)
                Write("boundary", p, Field("name", Q("stage_payment")), Field("actor", Key(card)),
                      Field("request", decision.ToString()), Field("state", Snapshot(p)));
        }

        // Do not patch the large MoveNext method. Observe the existing
        // post-CanPayCost log only during this exact Encore3 iterator step.
        [HarmonyPatch(typeof(DeckCard), nameof(DeckCard.DoEffect))]
        [HarmonyPostfix]
        private static void TraceAutoEncore(DeckCard __instance, CardEffect effect, ref IEnumerator __result)
        {
            if (Active && effect != null && effect == CardLibrary.encore3 && __instance.owner.isAI)
                __result = ObserveEncore(__instance, __result);
        }

        private static IEnumerator ObserveEncore(DeckCard card, IEnumerator inner)
        {
            var player = card.owner;
            int checks = 0;
            UnityEngine.Application.LogCallback observe = (text, stack, type) =>
            {
                if (type == UnityEngine.LogType.Log && text == "using encore") checks++;
            };
            while (true)
            {
                checks = 0;
                int stock = player.stock.size;
                bool more;
                UnityEngine.Application.logMessageReceived += observe;
                try { more = inner.MoveNext(); }
                finally { UnityEngine.Application.logMessageReceived -= observe; }
                if (checks == 1 && Active && player.isAI && !player.yesNoAnswer
                    && stock >= 3 && player.stock.size == stock && card.location == player.waitingRoom)
                    Write("auto_decline", player, Field("cost", Q("Encore3")), Field("source", Key(card)),
                          Field("evidence", Q("payable_ai_false")), Field("state", Snapshot(player)));
                if (!more) break;
                yield return inner.Current;
            }
        }

        [HarmonyPatch(typeof(AIVersion6), nameof(AIVersion6.ShouldUseEncore))]
        private static class Encore
        {
            private static void Prefix(AIVersion6 __instance, DeckCard card, CardEffect effect, out Choice __state)
            {
                __state = null;
                if (!Active || effect.stringParam.Trim() != "3") return;
                var player = Of(__instance);
                if (card.location == player.waitingRoom && player.stock.size >= 3)
                    __state = Before(player, "encore", "[false,true]", Obj(new[] { Field("source", Key(card)) }));
            }

            private static void Postfix(AIVersion6 __instance, bool __result, Choice __state)
            {
                if (__state != null) Answer(Of(__instance), __state, __result ? "true" : "false");
            }
        }

        [HarmonyPatch(typeof(AIVersion6), nameof(AIVersion6.ShouldUseAutoEffect))]
        private static class UseOptionalEffect
        {
            private static void Prefix(AIVersion6 __instance, DeckCard card, CardEffect effect, out Choice __state)
            {
                __state = Active ? Before(Of(__instance), "yesno", "[false,true]", Obj(new[] {
                    Field("source", Key(card)), Field("effect", effect.number.ToString()),
                    Field("prompt", Q(effect.text))
                })) : null;
            }

            private static void Postfix(AIVersion6 __instance, bool __result, Choice __state)
            {
                if (__state != null) Answer(Of(__instance), __state, __result ? "true" : "false");
            }
        }

        [HarmonyPatch(typeof(AIVersion6), nameof(AIVersion6.ChooseSlotToPlaceCard))]
        private static class PlaceSlot
        {
            private static void Prefix(AIVersion6 __instance, DeckCard card, List<CardZone> choices, out Choice __state)
            {
                __state = null;
                if (!Active || choices.Count < 2) return;
                var player = Of(__instance);
                __state = Before(player, "slot_place", Arr(choices.Select(zone => Q(Slot(player, zone)))),
                    Obj(new[] { Field("source", Key(card)) }));
            }

            private static void Postfix(AIVersion6 __instance, CardZone __result, Choice __state)
            {
                if (__state == null) return;
                var p = Of(__instance);
                Answer(p, __state, Q(Slot(p, __result)));
            }
        }

        [HarmonyPatch(typeof(Player), nameof(Player.AskYesNoQuestion))]
        [HarmonyPostfix]
        private static void Question(Player __instance, string question, DeckCard card, ref IEnumerator __result)
        {
            if (Active && __result != null) __result = RecordQuestion(__result, __instance, "yesno", "[false,true]", question, card);
        }

        [HarmonyPatch(typeof(Player), nameof(Player.AskMultipleChoiceQuestion))]
        [HarmonyPostfix]
        private static void MultipleChoice(Player __instance, string question, string[] choices, DeckCard card, ref IEnumerator __result)
        {
            if (Active && __result != null) __result = RecordQuestion(__result, __instance, "multi", Arr(choices.Select(Q)), question, card);
        }

        private static IEnumerator RecordQuestion(IEnumerator inner, Player player, string kind, string choices, string text, DeckCard card)
        {
            var choice = Before(player, kind, choices, Obj(new[] { Field("prompt", Q(text)), Field("source", Key(card)) }));
            while (inner.MoveNext()) yield return inner.Current;
            Answer(player, choice, kind == "yesno" ? (player.yesNoAnswer ? "true" : "false") : player.multipleChoiceAnswer.ToString());
        }

        private static string Action(string kind, DeckCard card = null, string slot = null, string destination = null) => Obj(new[] {
            Field("kind", Q(kind)), Field("card", Key(card)), Field("slot", Q(slot)), Field("destination", Q(destination))
        });

        private static IEnumerable<string> MainOptions(Player p)
        {
            foreach (var card in p.hand.GetContents())
            {
                if (!card.CanPlayFromHand()) continue;
                if (card.IsEvent()) yield return Action("play_event", card);
                else if (card.IsCharacter())
                    foreach (string slot in SlotNames) yield return Action("play_char", card, slot);
            }
            foreach (var zone in Slots(p))
            {
                var card = zone.topCard;
                if (card == null) continue;
                var native = card.GetActionList(searchOnly: false, p);
                if (native == null) continue;
                if (native.Any(action => action.actionType == CardActionType.UseAct))
                    yield return Action("use_act", card, Slot(p, zone));
                if (native.Any(action => action.actionType == CardActionType.MoveCard))
                    foreach (var dest in SlotNames.Where(name => name != Slot(p, zone)))
                        yield return Action("move", card, Slot(p, zone), dest);
            }
            yield return Action("pass");
        }

        private static void Main(Player p, string answer)
        {
            if (!Active || p.game.gameEnded) return;
            Answer(p, Before(p, "main_action", Arr(MainOptions(p))), answer);
        }

        // V6 can swap before committing to a play. Observe the actual payment or
        // zero-cost placement call, never the earlier coroutine construction.
        private sealed class PlayWindow
        {
            public Player Owner;
            public DeckCard Card;
            public CardZone Destination;
            public bool Recorded;
        }
        [ThreadStatic] private static PlayWindow currentPlay;

        [HarmonyPatch(typeof(AIVersion6), "PlayCharacterFromHand")]
        [HarmonyPostfix]
        private static void PlayCharacter(AIVersion6 __instance, DeckCard card, CardZone destination,
                                          ref IEnumerator __result)
        {
            if (Active && __result != null)
                __result = ObservePlay(__result, new PlayWindow {
                    Owner = Of(__instance), Card = card, Destination = destination });
        }

        private static IEnumerator ObservePlay(IEnumerator inner, PlayWindow play)
        {
            try
            {
                while (true)
                {
                    var previous = currentPlay;
                    bool more;
                    try { currentPlay = play; more = inner.MoveNext(); }
                    finally { currentPlay = previous; }
                    if (!more) break;
                    yield return inner.Current;
                }
            }
            finally { (inner as IDisposable)?.Dispose(); }
            if (observeTeacher) PathEvent("return", Key(play.Card));
            if (!play.Recorded && Active) Plugin.Log("REPLAY_INVALID play_not_observed");
        }

        [HarmonyPatch(typeof(Player), nameof(Player.PayStock))]
        [HarmonyPrefix]
        private static void BeforePlayPayment(Player __instance, int __0)
        {
            if (currentPlay != null) PathEvent("pay", __0.ToString());
            RecordPlay(__instance);
        }

        [HarmonyPatch(typeof(Player), nameof(Player.PlaceCardOnStage))]
        [HarmonyPrefix]
        private static void BeforePlacement(Player __instance, DeckCard __0, CardZone __1)
        {
            if (currentPlay?.Card == __0 && currentPlay?.Destination == __1)
            {
                RecordPlay(__instance);
                if (observeTeacher) PathEvent("place", Key(__0) + " " + Slot(__instance, __1));
            }
        }

        private static void RecordPlay(Player p)
        {
            var play = currentPlay;
            if (!Active || play == null || play.Recorded || play.Owner != p) return;
            play.Recorded = true;
            try { Main(p, Action("play_char", play.Card, Slot(p, play.Destination))); }
            catch (Exception ex) { Plugin.Log("REPLAY_PLAY_FAIL " + ex.GetType().Name); }
        }

        [HarmonyPatch(typeof(Player), nameof(Player.PlayEvent))]
        [HarmonyPrefix]
        private static void PlayEvent(Player __instance, DeckCard card)
        {
            CounterCall(__instance, card, "PlayEvent");
            if (Active && __instance.game.phase.ToString() == "Main") Main(__instance, Action("play_event", card));
        }

        [HarmonyPatch(typeof(Player), nameof(Player.UseAct))]
        [HarmonyPrefix]
        private static void UseAct(Player __instance, DeckCard card, CardEffect effect)
        {
            if (Active && __instance.game.phase.ToString() == "Main")
            {
                var detail = Obj(new[] { Field("cost", Q(effect.stringParam)), Field("effect", effect.number.ToString()) });
                Answer(__instance, Before(__instance, "main_action", Arr(MainOptions(__instance)), detail),
                    Action("use_act", card, Slot(__instance, card.location)));
            }
        }

        [HarmonyPatch(typeof(AIVersion6), nameof(AIVersion6.AIMainPhase))]
        [HarmonyPostfix]
        private static void EndMain(AIVersion6 __instance, ref IEnumerator __result)
        {
            if (Active && __result != null) __result = FinishMain(__result, Of(__instance));
        }

        // Isolated replay only. This never asks a policy or changes the V6 answer.
        private static Choice CardChoice(Player p, string kind, IEnumerable<DeckCard> cards, string detail = null)
        {
            var list = cards.ToList();
            var choice = Before(p, kind, Keys(list), detail);
            if (choice == null) return null;
            try
            {
                choice.Menu = RemoteAI.ReplayCards(p, list, Keys(list));
            }
            catch (Exception ex) { choice.MenuFailure = "card_capture:" + ex.GetType().Name; }
            return choice;
        }

        private sealed class CounterWindow
        {
            internal Player Owner;
            internal Choice Request;
            internal int Calls;
        }

        [ThreadStatic] private static CounterWindow currentCounter;

        // Online seats need observation even without replay capture. Only isolated fixtures may intervene.
        internal static void InstallSafety(Harmony harmony)
        {
            harmony.Patch(AccessTools.Method(typeof(AIVersion6), nameof(AIVersion6.AICounterStep)),
                postfix: new HarmonyMethod(typeof(ReplayTrace), nameof(CounterStep)));
            harmony.Patch(AccessTools.Method(typeof(AIVersion6), nameof(AIVersion6.ScryQuestion)),
                prefix: new HarmonyMethod(typeof(ReplayTrace), nameof(CheckScryArgument)));
            harmony.Patch(AccessTools.Method(typeof(CardZone), nameof(CardZone.SwapContents)),
                prefix: new HarmonyMethod(typeof(ReplayTrace), nameof(StageSwap)));
            if (Plugin.IsolatedEpisode.Value && Plugin.CounterDepartureFixture.Value)
                harmony.Patch(AccessTools.Method(typeof(Player), nameof(Player.CounterStep)),
                    postfix: new HarmonyMethod(typeof(ReplayTrace), nameof(DirectedDeparture)));
        }

        private static void CheckScryArgument(AIVersion6 __instance, DeckCard card)
        {
            // A replay may verify the physical return independently. A null policy
            // input is never a valid model observation or a teacher handoff.
            if (card == null)
                NativeSession.Fallback(Plugin.GameCount + 1, Seat(Of(__instance)), "scry", "null_scry_argument");
        }

        private static int guardEpisode, guardCount;
        internal static bool GuardCounter(bool enabled, bool isolatedSync, bool stockV6,
            int learner, int seat, bool hasAttacker, bool hasDefender) =>
            enabled && isolatedSync && stockV6 && (learner == 1 || learner == 2)
            && seat == 3 - learner && hasAttacker && !hasDefender;

        private static IEnumerator EmptyCounter() { yield break; }

        [HarmonyPatch(typeof(AIVersion6), nameof(AIVersion6.AICounterStep))]
        [HarmonyPostfix]
        private static void CounterStep(AIVersion6 __instance, DeckCard attacker, DeckCard defender,
                                        ref IEnumerator __result)
        {
            if (__instance is RemoteAI controlled && controlled.MixedControlled && NativeSync.Enabled && !Enabled)
            {
                (__result as IDisposable)?.Dispose();
                __result=controlled.ProbeCounter();
                return;
            }
            // Postfix runs after CheckQueue, before the first MoveNext (V6 reads defender power).
            if (defender == null && Plugin.V6NullDefenderCounterGuard?.Value == true)
            {
                var p = Of(__instance);
                if (p != null && GuardCounter(Plugin.V6NullDefenderCounterGuard.Value,
                    Plugin.NativeProtocol.Value && Plugin.IsolatedEpisode.Value && NativeSync.Enabled && !Enabled,
                    __instance.GetType() == typeof(AIVersion6) && p.ai == __instance,
                    Plugin.ArenaSeat.Value, Seat(p), attacker != null, defender != null))
                {
                    int episode = Plugin.GameCount + 1;
                    if (episode != guardEpisode) { guardEpisode = episode; guardCount = 0; }
                    Plugin.Log("v6_null_defender_counter_guard episode=" + episode + " turn=" + p.game.turnCounter
                        + " seat=" + Seat(p) + " reason=null_defender count=" + (++guardCount));
                    __result = EmptyCounter();
                    return;
                }
            }
            // Existing controlled-seat safety policy remains separate.
            if (attacker != null && defender == null && __instance is RemoteAI
                && Plugin.NativeProtocol.Value && Plugin.IsolatedEpisode.Value && !Enabled
                && Plugin.ArenaSeat.Value == Seat(Of(__instance)))
            {
                __result = SafetyCounter(Of(__instance));
                return;
            }
            if (attacker == null || defender == null)
            {
                Plugin.Log("COUNTER_NULL attacker=" + (attacker == null) + " defender=" + (defender == null));
                // Fail the entire online episode before V6 dereferences a missing participant.
                // No bridge request, fabricated decline or replacement of the V6 coroutine.
                if (Plugin.NativeProtocol.Value && Plugin.ArenaSeat.Value != 0)
                    NativeSession.Fallback(Plugin.GameCount + 1, Seat(Of(__instance)), "counter",
                                           "invalid_counter_participants");
                return;
            }
            if (__instance is RemoteAI remote && remote.MixedControlled && Plugin.NativeProtocol.Value
                && Plugin.MixedProbe.Value && Plugin.IsolatedEpisode.Value && !Enabled && __result != null)
                __result = MixedWindows.Counter(__result, Of(__instance), attacker, defender);
            if (Active && __result != null)
                __result = ObserveCounter(__result, Of(__instance), attacker, defender);
        }

        private static bool departureAttempted;

        private static void DirectedDeparture(Player __instance, DeckCard attacker, DeckCard defender,
                                              ref IEnumerator __result)
        {
            var p = __instance;
            if (!Plugin.CounterDepartureFixture.Value || !Plugin.IsolatedEpisode.Value || Enabled
                || !Plugin.NativeProtocol.Value || Plugin.ArenaSeat.Value != Seat(p) || departureAttempted
                || attacker == null || defender == null || !defender.onStage || defender.owner != p
                || p.opponent.battleOpponent != defender) return;

            var card = p.hand.GetContents().Concat(p.deck.GetContents())
                .FirstOrDefault(c => c.id == "BRD/W139-020");
            if (card == null) return;
            departureAttempted = true;
            (__result as IDisposable)?.Dispose();
            __result = DepartAndCounter(p, attacker, defender, card);
        }

        private static IEnumerator DepartAndCounter(Player p, DeckCard attacker, DeckCard defender, DeckCard card)
        {
            // Fixture setup only. Re-enter the real CounterStep with the actual battle reference.
            if (card.location != p.hand)
                yield return p.StartCoroutine(CardZone.MoveCard(card, p.hand, forceFaceUp: true));
            var yellow = p.deck.GetContents().FirstOrDefault(c => c.GetColor() == card.GetColor());
            if (yellow != null && p.level < 3)
                yield return p.StartCoroutine(CardZone.MoveCard(yellow, p.levelZone, forceFaceUp: true));
            int missing = 2 - p.GetCardsInLocation(GameLocation.Stage).Count(c => c != defender
                && c.GetTraits().Contains("RPG"));
            foreach (var zone in p.GetStageSlots(true, true, true, true).Take(missing).ToArray())
            {
                var ally = p.deck.GetContents().FirstOrDefault(c => c.IsCharacter() && c.GetTraits().Contains("RPG"));
                if (ally == null) break;
                yield return p.StartCoroutine(p.PlaceCardOnStage(ally, zone));
            }
            yield return p.StartCoroutine(p.SendCharacterFromStageToWaitingRoom(defender));
            Plugin.Log("COUNTER_CONDITIONS level=" + p.level + " color=" + p.HasMatchingColor(card)
                + " allies=" + p.GetCardsInLocation(GameLocation.Stage).Count(c => c.GetTraits().Contains("RPG"))
                + " eventsBlocked=" + p.eventsBlocked + " inHand=" + (card.location == p.hand));
            Plugin.Log("COUNTER_FIXTURE departed=" + (defender.location == p.waitingRoom)
                + " defenderNull=" + (p.opponent.battleOpponent == null) + " event=" + card.cardInstanceID);
            yield return p.StartCoroutine(p.CounterStep(attacker, p.opponent.battleOpponent));
            Plugin.Log("COUNTER_FIXTURE_RETURN inHand=" + (card.location == p.hand));
        }

        private static IEnumerator SafetyCounter(Player p)
        {
            // CounterStep already checked the queue. The alternate teacher explicitly
            // chooses the optional pass, even if there are playable events. This is
            // never a V6 answer, model execution receipt or training transition.
            int episode = Plugin.GameCount + 1;
            var legal = p.hand.GetContents().SelectMany(c => c.GetActionList(false, p)
                .Where(a => a.actionType == CardActionType.UseBackup || a.actionType == CardActionType.PlayEvent)
                .Select(a => c.cardInstanceID + ":" + a.actionType)).ToArray();
            int turn = p.game.turnCounter;
            string window = "{\"event\":\"teacher_counter\",\"session\":" + Q(NativeSession.Id)
                + ",\"episode\":" + episode + ",\"seat\":" + Seat(p) + ",\"turn\":" + turn
                + ",\"options\":" + Arr(legal.Select(Q));
            NativeSession.Write(window + ",\"phase\":\"enter\"}");
            NativeSession.Fallback(episode, Seat(p), "counter", "isolated_counter_pass");
            Plugin.Log("SAFETY_COUNTER_PASS episode=" + episode + " seat=" + Seat(p) + " options=" + legal.Length);
            NativeSession.Write(window + ",\"phase\":\"return\"}");
            yield break;
        }

        private static IEnumerator ObserveCounter(IEnumerator inner, Player p, DeckCard attacker, DeckCard defender)
        {
            CounterWindow window = null;
            try
            {
                var options = p.hand.GetContents().Where(c => c.GetActionList(false, p).Any(a =>
                    a.actionType == CardActionType.UseBackup || a.actionType == CardActionType.PlayEvent)).ToList();
                if (options.Count > 0)
                {
                    var detail = Obj(new[] { Field("attacker", Key(attacker)), Field("defender", Key(defender)),
                        Field("reversed", defender.battlePosition == CardPosition.Reverse ? "true" : "false"),
                        Field("stock", p.stock.size.ToString()) });
                    window = new CounterWindow { Owner = p, Request = CardChoice(p, "counter", options, detail) };
                }
            }
            catch (Exception ex) { Plugin.Log("REPLAY_COUNTER_FAIL " + ex.GetType().Name); }

            if (Directed && !usedCounter && window?.Request?.Menu != null && attacker != null
                && defender != null && defender.onStage && defender.battlePosition != CardPosition.Reverse)
            {
                var card = p.hand.GetContents().FirstOrDefault(c =>
                    (c.id == "BRD/W139-020" || c.id == "OSK/S133-035" || c.id == "STS/W140-011")
                    && c.GetActionList(false, p).Any(a => a.actionType ==
                        (c.IsEvent() ? CardActionType.PlayEvent : CardActionType.UseBackup)));
                if (card != null)
                {
                    usedCounter = true;
                    int power = defender.GetPower(), stock = p.stock.size;
                    var previous = currentCounter;
                    IEnumerator call;
                    try
                    {
                        currentCounter = window;
                        call = card.IsEvent() ? p.PlayEvent(card) : p.UseBackup(card);
                    }
                    finally { currentCounter = previous; (inner as IDisposable)?.Dispose(); }
                    yield return p.StartCoroutine(call);
                    if (window.Calls != 1 || card.location != p.waitingRoom)
                        Plugin.Log("REPLAY_INVALID counter_call");
                    Plugin.Log("DIRECTED_COUNTER " + card.id + " stock=" + stock + "/" + p.stock.size
                        + " power=" + power + "/" + defender.GetPower());
                    if (Active) Mark(p, "counter_return");
                    yield break;
                }
            }
            // Scope capture to the synchronous iterator step, never across a nested coroutine.
            bool yielded = false;
            try
            {
                while (true)
                {
                    var previous = currentCounter;
                    bool more;
                    try { currentCounter = window; more = inner.MoveNext(); }
                    finally { currentCounter = previous; }
                    if (!more) break;
                    yielded = true;
                    yield return inner.Current;
                }
            }
            finally { (inner as IDisposable)?.Dispose(); }
            if (window?.Request == null || !Active) yield break;
            if (window.Calls == 0 && !yielded && window.Request.State == Snapshot(p))
            {
                window.Request.Detail = window.Request.Detail.TrimEnd('}') + ",\"path\":\"v6_decline\"}";
                Answer(p, window.Request, "[]");
            }
            else if (window.Calls != 1)
            {
                Mark(p, "invalid_counter_window");
                yield break;
            }
            Mark(p, "counter_return");
        }

        [HarmonyPatch(typeof(Player), nameof(Player.UseBackup))]
        [HarmonyPrefix]
        private static void BackupCall(Player __instance, DeckCard card) => CounterCall(__instance, card, "UseBackup");

        private static void CounterCall(Player __instance, DeckCard card, string path)
        {
            var window = currentCounter;
            if (window?.Request == null || window.Owner != __instance || ++window.Calls != 1) return;
            window.Request.Detail = window.Request.Detail.TrimEnd('}') + ",\"path\":" + Q(path) + "}";
            Answer(__instance, window.Request, Keys(new[] { card }));
        }

        // Observe a genuine V6 invocation if it occurs. The directed probe records its own pair.
        [HarmonyPatch(typeof(Player), nameof(Player.UseHandAction))]
        [HarmonyPostfix]
        private static void NaturalHand(Player __instance, DeckCard __0, CardEffect __1, ref IEnumerator __result)
        {
            if (!Active || Plugin.ReplayHandProbe.Value || __result == null) return;
            var p = __instance;
            try
            {
                var hand = __0.GetActionList(false, p).Where(a => a.actionType == CardActionType.HandAction).ToList();
                if (hand.Count != 1 || hand[0].actEffect != __1) { Mark(p, "ambiguous_hand"); return; }
                var choice = Before(p, "main_action", Arr(MainOptions(p)),
                    Obj(new[] { Field("directed", "false"), Field("ordinal", "1") }));
                Answer(p, choice, Action("hand_action", __0));
                __result = HandReturn(__result, p);
            }
            catch (Exception ex) { Plugin.Log("REPLAY_HAND_FAIL " + ex.GetType().Name); }
        }

        private static IEnumerator HandReturn(IEnumerator inner, Player p)
        {
            try { while (inner.MoveNext()) yield return inner.Current; }
            finally { (inner as IDisposable)?.Dispose(); }
            if (Active) Mark(p, "hand_action_return");
        }

        private static bool attemptedHand;

        // A directed probe calls the original coroutine once, before V6 plans.
        // No model, replay inference or production action runner can opt into it.
        private static IEnumerator FinishMain(IEnumerator inner, Player p)
        {
            if (Active && Plugin.ReplayHandProbe.Value && Plugin.ArenaSeat.Value == 0 && !attemptedHand
                && p.game.turnPlayer == p && p.game.phase.ToString() == "Main" && p.hand.size >= 2)
            {
                var menu = RemoteAI.EnumerateMain(p, null, replayHand: true);
                var a = menu?.FirstOrDefault(x => x.Kind == "hand_action"
                    && x.Effect.stringParam.StartsWith("Discard 1 NameEquals ", StringComparison.Ordinal)
                    && NativeActProbe.Hash(NativeActProbe.NormLines(x.Effect.lines))
                        == "a1cfa39739e37bb4d14120e78ce0742e05dddb9870af1f9f0bcd367460ed43b5");
                if (a != null && menu.Count(x => x.Kind == a.Kind && x.Card.id == a.Card.id) == 1)
                {
                    attemptedHand = true;
                    var current = a.Card.GetActionList(false, p)
                        .Where(x => x.actionType == CardActionType.HandAction).ToList();
                    if (a.Card.location == p.hand && current.Count == 1
                        && HandIdentity(a.Card, current[0].actEffect, 1) == HandIdentity(a.Card, a.Effect, a.Ability))
                    {
                        var choice = Before(p, "main_action", Arr(MainOptions(p)),
                            Obj(new[] { Field("directed", "true"), Field("ordinal", "1") }));
                        if (choice?.Menu != null)
                        {
                            Answer(p, choice, Action("hand_action", a.Card));
                            yield return p.StartCoroutine(p.UseHandAction(a.Card, current[0].actEffect));
                            if (Active) Mark(p, "hand_action_return");
                        }
                    }
                }
            }
            if (observeTeacher && Active)
            {
                if (!ReferenceEquals(planning, null)) PathEvent("unknown");
                planning = p;
                window++;
                PathEvent("begin", p.ai.GetType().Name);
            }
            while (inner.MoveNext()) yield return inner.Current;
            Main(p, Action("pass"));
            PathEvent("end");
            planning = null;
        }

        [HarmonyPatch(typeof(CardZone), nameof(CardZone.SwapContents))]
        [HarmonyPrefix]
        private static void StageSwap(CardZone zone1, CardZone zone2)
        {
            if (zone1?.owner == null || zone2?.owner != zone1.owner) return;
            var p = zone1.owner;
            bool online = Plugin.NativeProtocol.Value && Plugin.ArenaSeat.Value != 0;
            if (!Active && !online) return;
            string from = Slot(p, zone1), to = Slot(p, zone2);
            if (from != null && to != null)
            {
                if (p.game.turnPlayer == p && p.game.phase.ToString() == "Main")
                {
                    var card = zone1.topCard ?? zone2.topCard;
                    if (card == null) return;
                    // Preserve actual argument order and V6 caller before SwapContents starts.
                    // A callable primitive is not proof of a legal movement candidate.
                    var caller = new System.Diagnostics.StackTrace(false).GetFrames()?
                        .Select(f => f.GetMethod()?.DeclaringType)
                        .FirstOrDefault(t => t?.DeclaringType == typeof(AIVersion6));
                    if (online && caller?.Name.StartsWith("<PositionCardAsAttacker>") == true)
                    {
                        // Observe the V6 call before mutation. Never change the benchmark move.
                        try
                        {
                            if (zone1.topCard == null || !zone1.topCard.CanMove()
                                || (zone2.topCard != null && !zone2.topCard.CanMove()))
                                NativeSession.Fallback(Plugin.GameCount + 1, Seat(p), "main_action",
                                                       "v6_illegal_attacker_swap");
                        }
                        catch (Exception)
                        {
                            NativeSession.Fallback(Plugin.GameCount + 1, Seat(p), "main_action",
                                                   "v6_swap_check_failed");
                        }
                    }
                    if (!Active) return;
                    var detail = Obj(new[] { Field("call", Q("SwapContents")),
                        Field("caller", Q(caller?.Name)), Field("zone1", Q(from)), Field("zone2", Q(to)),
                        Field("first", Key(zone1.topCard)), Field("second", Key(zone2.topCard)) });
                    Answer(p, Before(p, "main_action", Arr(MainOptions(p)), detail),
                        Action("move", card, zone1.topCard != null ? from : to, zone1.topCard != null ? to : from));
                }
                else if (Active) Write("stage_swap", p, Field("from", Q(from)), Field("to", Q(to)), Field("state", Snapshot(p)));
            }
        }

        [HarmonyPatch(typeof(Player), nameof(Player.PlayClimax))]
        [HarmonyPrefix]
        private static void PlayClimax(Player __instance, DeckCard cx, bool byEffect)
        {
            if (Active && !byEffect && __instance.game.phase.ToString() == "Climax")
                Climax(__instance, Keys(new[] { cx }));
        }

        [HarmonyPatch(typeof(AIVersion6), nameof(AIVersion6.AIClimaxPhase))]
        [HarmonyPostfix]
        private static void EndClimax(AIVersion6 __instance, ref IEnumerator __result)
        {
            if (Active && __result != null) __result = FinishClimax(__result, Of(__instance));
        }

        private static void Climax(Player p, string selected) => Answer(p, CardChoice(p, "climax_play",
            p.hand.GetContents().Where(card => card.IsClimax() && card.CanPlayFromHand())), selected);

        private static IEnumerator FinishClimax(IEnumerator inner, Player p)
        {
            if (Directed && !usedClimax && p.climax.size == 0)
            {
                var cx = p.hand.GetContents().FirstOrDefault(c => c.IsClimax() && c.CanPlayFromHand());
                if (cx != null)
                {
                    usedClimax = true;
                    (inner as IDisposable)?.Dispose();
                    var stage = Slots(p).Select(z => z.topCard).Where(c => c != null).ToArray();
                    var before = string.Join(",", stage.Select(c => c.GetPower() + "/" + c.GetSoul()));
                    int stock = p.stock.size;
                    yield return p.StartCoroutine(p.PlayClimax(cx));
                    if (cx.location != p.climax) Plugin.Log("REPLAY_INVALID climax_zone");
                    Plugin.Log("DIRECTED_CLIMAX " + cx.id + " stock=" + stock + "/" + p.stock.size
                        + " stage=" + before + " -> " + string.Join(",", stage.Select(c => c.GetPower() + "/" + c.GetSoul())));
                    yield break;
                }
            }
            while (inner.MoveNext()) yield return inner.Current;
            if (p.climax.size == 0 && p.hand.GetContents().Any(card => card.IsClimax() && card.CanPlayFromHand()))
                Climax(p, "[]");
        }

        private static IEnumerable<DeckCard> Attackers(Player p) => Slots(p).Select(zone => zone.topCard)
            .Where(card => card != null && AttackModes(p, card).Count != 0);

        private static List<string> AttackModes(Player p, DeckCard card)
        {
            var choices = card.GetActionList(searchOnly: false, p);
            if (choices == null) return new List<string>();
            return choices.Select(action => action.actionType.ToString()).Where(action =>
                action == "SideAttack" || action == "DirectAttack" || action.StartsWith("FrontalAttack"))
                .Select(action => action == "SideAttack" ? "side" : action == "DirectAttack" ? "direct" :
                action == "FrontalAttack" ? "frontal" : action).Distinct().ToList();
        }

        // All three attack paths call this after ChangeBattlePosition and
        // before resolving any attack triggers (including stage departure).
        [HarmonyPatch(typeof(DeckCard), nameof(DeckCard.CheckForAutoEffects))]
        [HarmonyPrefix]
        private static void AttackRest(DeckCard __instance, AutoEffectLabel __0, DeckCard __1)
        {
            if (!Active || __0 != AutoEffectLabel.OnAttack || __instance != __1) return;
            try
            {
                var p = __instance.owner;
                if (p.attackingCharacter != __instance || __instance.battlePosition != CardPosition.Rest)
                { Plugin.Log("REPLAY_INVALID attack_rest"); return; }
                Write("boundary", p, Field("name", Q("attack_rest")), Field("actor", Key(__instance)),
                      Field("mode", Q(p.directAttacking ? "direct" : p.battleOpponent != null ? "frontal" : "side")),
                      Field("state", Snapshot(p)));
            }
            catch (Exception ex) { Plugin.Log("REPLAY_ATTACK_FAIL " + ex.GetType().Name); }
        }

        internal static void Attack(Player player, DeckCard card, string mode)
        {
            if (!Active || player.game.gameEnded) return;
            Answer(player, CardChoice(player, "attack_choice", Attackers(player)), Keys(new[] { card }));
            var modes = AttackModes(player, card);
            if (modes.Count > 1) Answer(player, Before(player, "attack_mode", Arr(modes.Select(Q))), Q(mode));
        }

        [HarmonyPatch(typeof(AIVersion6), nameof(AIVersion6.AIAttackPhase))]
        [HarmonyPostfix]
        private static void EndAttack(AIVersion6 __instance, ref IEnumerator __result)
        {
            if (Active && __result != null) __result = FinishAttack(__result, Of(__instance));
        }

        private static IEnumerator FinishAttack(IEnumerator inner, Player p)
        {
            while (inner.MoveNext()) yield return inner.Current;
            if (!p.game.firstTurn && !p.game.gameEnded)
            {
                var attackers = Attackers(p).ToList();
                if (attackers.Count != 0) Answer(p, CardChoice(p, "attack_choice", attackers), "[]");
            }
        }
    }
}
