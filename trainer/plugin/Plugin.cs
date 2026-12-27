using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using BepInEx;
using BepInEx.Configuration;
using HarmonyLib;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace WsTrain
{
    [BepInPlugin("com.ws.train", "WS Train Harness", "0.1.0")]
    public class Plugin : BaseUnityPlugin
    {
        public static Plugin Instance;
        public static ConfigEntry<float> Speed;
        public static ConfigEntry<bool> AutoStart;
        public static ConfigEntry<bool> HumanP1;
        public static ConfigEntry<int> StopAfterGames;
        public static ConfigEntry<string> PlayerDeck;
        public static ConfigEntry<string> AiDeck;
        public static ConfigEntry<bool> OfflineDeckV6;
        public static ConfigEntry<bool> TraceEffects;
        public static ConfigEntry<bool> RecordReplay;
        public static ConfigEntry<bool> ReplayHandProbe, ReplayPhaseProbe;
        public static ConfigEntry<bool> LogDecisions;
        public static ConfigEntry<bool> ActProbe;
        public static ConfigEntry<bool> ActEnumerate;
        public static ConfigEntry<bool> ActExecuteExperiment;
        public static ConfigEntry<int> FixtureBrdAct;
        public static ConfigEntry<string> FixtureBrdAnswer;
        public static ConfigEntry<bool> FixtureActFault;
        public static ConfigEntry<string> FixtureRecoveryCard;
        public static ConfigEntry<bool> FixtureRecoveryEmpty;
        public static ConfigEntry<bool> FixtureRecall;
        public static ConfigEntry<bool> FixtureActRevoke;

        internal static bool ExperimentalActEnabled =>
            NativeProtocol != null && NativeProtocol.Value
            && ActEnumerate != null && ActEnumerate.Value
            && ActExecuteExperiment != null && ActExecuteExperiment.Value;

        public static ConfigEntry<bool> FastRender;
        public static ConfigEntry<bool> DisableRender;
        public static ConfigEntry<bool> UseTeacher;
        public static ConfigEntry<bool> UseTeacherP1;
        public static ConfigEntry<bool> MacroAttackP1;
        public static ConfigEntry<bool> MacroAttackHeuristic;
        public static ConfigEntry<int> ArenaSeat;
        public static ConfigEntry<bool> NativeProtocol;
        internal static ConfigEntry<bool> SyncA2;
        internal static ConfigEntry<bool> V6NullDefenderCounterGuard;
        public static ConfigEntry<bool> CounterDepartureFixture;
        public static ConfigEntry<bool> MixedProbe;
        public static ConfigEntry<bool> IsolatedEpisode;
        public static ConfigEntry<bool> UseTeacherP2;
        public static ConfigEntry<bool> RealClimaxRatio;
        public static ConfigEntry<string> ModelTypes;
        public static ConfigEntry<int> BridgePort;
        public static ConfigEntry<int> NetworkPort;

        private static readonly HashSet<string> _modelTypes = new HashSet<string>();

        private static readonly object _lock = new object();
        private static string _logPath;
        private static int _games;
        private static int _decisions;
        private static float _sessionStart;
        private static bool _restarting;
        private int _frames;
        private float _lastPerfLog;

        private void Awake()
        {
            Instance = this;
            _logPath = Path.Combine(BepInEx.Paths.GameRootPath, "ws_train.log");
            Speed = Config.Bind("General", "TimeScale", 50f, "Unity time scale while playing a duel");
            AutoStart = Config.Bind("General", "AutoStart", true, "Automatically start duel matches in a loop");
            HumanP1 = Config.Bind("General", "HumanP1", false, "Allow human player on P1 against AI model on P2");
            StopAfterGames = Config.Bind("General", "StopAfterGames", 0, "Finish normally after this many games; zero runs continuously");
            PlayerDeck = Config.Bind("General", "PlayerDeck", "AI_Emilia Book", "Deck used by player 1");
            AiDeck = Config.Bind("General", "AiDeck", "AI_Mushoku", "Deck used by player 2");
            OfflineDeckV6 = Config.Bind("General", "OfflineDeckV6", false, "Use V6 with a minimal header for offline deck files");
            TraceEffects = Config.Bind("General", "TraceEffects", false, "Record public effect and attack observations");
            ReplayPhaseProbe = Config.Bind("General", "ReplayPhaseProbe", false, "Directed counter and climax in offline V6 only");
            ReplayHandProbe = Config.Bind("General", "ReplayHandProbe", false, "Directed offline hand action; never train");
            RecordReplay = Config.Bind("General", "RecordReplay", false, "Record a private native V6 replay for rule testing");
            LogDecisions = Config.Bind("General", "LogDecisions", false, "Log every AI decision");
            ActProbe = Config.Bind("General", "ActProbe", false, "Write ACT evidence probes (teacher behavior unchanged)");
            ActEnumerate = Config.Bind("General", "ActEnumerate", false,
                "Send ACT candidates to the policy");
            ActExecuteExperiment = Config.Bind("General", "ActExecuteExperiment", false,
                "Isolated ACT execution trials. These games are excluded from training.");
            FixtureBrdAct = Config.Bind("General", "FixtureBrdAct", 0,
                "Prepare an actual BRD stage state once for an isolated directed fixture.");
            FixtureBrdAnswer = Config.Bind("General", "FixtureBrdAnswer", "native",
                "Optional BRD cost response for a directed fixture only.");
            FixtureActFault = Config.Bind("General", "FixtureActFault", false,
                "Inject an observation fault after a real partial payment in a directed BRD fixture.");
            FixtureRecoveryCard = Config.Bind("General", "FixtureRecoveryCard", "",
                "Prepare a recovery ACT in a directed native experiment.");
            FixtureRecoveryEmpty = Config.Bind("General", "FixtureRecoveryEmpty", false,
                "Use the directed single-recovery fixture without a waiting-room target.");
            FixtureRecall = Config.Bind("General", "FixtureRecall", false,
                "Run the isolated W140-001 grant and payment fixture.");
            FixtureActRevoke = Config.Bind("General", "FixtureActRevoke", false,
                "Run the isolated ALL/S127-029 revoke-effect fixture.");
            FastRender = Config.Bind("General", "FastRender", true, "Unlock framerate + disable vsync/audio");
            DisableRender = Config.Bind("General", "DisableRender", false, "Disable cameras and canvases in Duel (experimental)");
            UseTeacher = Config.Bind("General", "UseTeacher", true, "Ask the stock AIVersion6 for its choice and include it as the teacher action");
            UseTeacherP1 = Config.Bind("General", "UseTeacherP1", true, "Compute the teacher action for player 1");            UseTeacherP2 = Config.Bind("General", "UseTeacherP2", true, "Compute the teacher action for player 2");
            RealClimaxRatio = Config.Bind("General", "RealClimaxRatio", false, "Use the real deck climax density for PredictedClimaxRatio instead of the stock heuristic");
            MacroAttackP1 = Config.Bind("General", "MacroAttackP1", false, "Let the external policy choose the attack order/attacker for player 1");
            MacroAttackHeuristic = Config.Bind("General", "MacroAttackHeuristic", false, "When MacroAttackP1 is on, use the local heuristic attacker instead of asking the external policy");
            ArenaSeat = Config.Bind("General", "ArenaSeat", 1, "Arena seat (0 for stock V6 on both sides)");
            SyncA2 = Config.Bind("General", "SyncA2", false, "a2_sync_v1 isolated bridge only");
            NativeProtocol = Config.Bind("General", "NativeProtocol", false, "Use versioned Arena frames (seat 3 controls both seats)");
            V6NullDefenderCounterGuard = Config.Bind("General", "V6NullDefenderCounterGuard", false,
                "Isolated A2 probe only: skip opponent V6 counter on a missing defender.");
            CounterDepartureFixture = Config.Bind("General", "CounterDepartureFixture", false,
                "Isolated single-game probe only: remove a defender through the native zone API.");
            MixedProbe = Config.Bind("General", "MixedProbe", false, "Isolated V6 hand choice observation");
            IsolatedEpisode = Config.Bind("General", "IsolatedEpisode", false,
                "Non-training active probe, controlled seat only");
            ModelTypes = Config.Bind("General", "ModelTypes",
                "mulligan,level,clock,add_hand,discard,rest,sacrifice,target",
                "Decision types the external model controls when the player's teacher is disabled");
            foreach (var t in ModelTypes.Value.Split(','))
            {
                var s = t.Trim();
                if (s.Length > 0) _modelTypes.Add(s);
            }
            BridgePort = Config.Bind("General", "BridgePort", 5555, "Local TCP port of the Python policy server");
            NetworkPort = Config.Bind("General", "NetworkPort", 0, "Override the game's KCP host port (0 = leave default 7777); set a distinct value per parallel instance");
            Bridge.Port = BridgePort.Value;

            var h = new Harmony("com.ws.train");
            h.PatchAll(typeof(Patches));
            h.PatchAll(typeof(LegalStockTracker));
            if (NativeSync.Enabled && !NativeProtocol.Value) throw NativeSync.Fail("protocol missing");
            if (NativeProtocol.Value)
            {
                if (NativeSync.Enabled)
                {
                    if (!MixedProbe.Value || !IsolatedEpisode.Value || ArenaSeat.Value < 1 || ArenaSeat.Value > 2
                        || (!HumanP1.Value && StopAfterGames.Value != 1) || ExperimentalActEnabled)
                        throw NativeSync.Fail("isolation required");
                    h.PatchAll(typeof(NativeSync));
                    h.PatchAll(typeof(BattleEvidence));
                    h.PatchAll(typeof(AttackObserver));
                }
                h.PatchAll(typeof(NativeExecution));
                if (MixedProbe.Value && IsolatedEpisode.Value)
                {
                    ProbeDispatch.Install(h);
                    h.PatchAll(typeof(MixedEvidence));
                    h.PatchAll(typeof(MixedWindows));
                    h.PatchAll(typeof(MixedTransactions));
                }
                h.PatchAll(typeof(NativeAttackExecution));
                h.PatchAll(typeof(NativeActProbeMove));
                h.PatchAll(typeof(NativeActProbePlace));
                h.PatchAll(typeof(NativeActProbeApply));
                if (ExperimentalActEnabled) NativeActSettlement.Install();
            }
            if (RecordReplay.Value)
            {
                h.PatchAll(typeof(ReplayTrace));
                ReplayTrace.InstallTeacher(h);
                foreach (var patch in typeof(ReplayTrace).GetNestedTypes(System.Reflection.BindingFlags.NonPublic)
                             .Where(type => type.IsDefined(typeof(HarmonyPatch), false)))
                    h.PatchAll(patch);
            }

            else if (NativeProtocol.Value && ArenaSeat.Value != 0)
                ReplayTrace.InstallSafety(h);

            SceneManager.sceneLoaded += OnSceneLoaded;
            _sessionStart = Time.realtimeSinceStartup;
            Log("PLUGIN_START v1 games=" + _games);
        }

        private void OnSceneLoaded(Scene scene, LoadSceneMode mode)
        {
            Log("SCENE " + scene.name);
            if (scene.name == "Duel")
            {
                if (HumanP1.Value && NativeProtocol.Value && !AutoStart.Value)
                {
                    NativeExecution.Clear();
                    NativeAttackExecution.Clear();
                    NativeSession.Reset(_games + 1);
                }
                ApplySpeed();
                if (DisableRender.Value) DisableRendering();
                _lastPerfLog = Time.realtimeSinceStartup;
                StartCoroutine(DuelDiagnostics());
                StartCoroutine(DuelWatchdog());
            }
            else if (scene.name == "MainMenu" && AutoStart.Value && !ReachedGameLimit)
            {
                StartCoroutine(BootAndStart());
            }
        }

        private void ApplySpeed()
        {
            if (FastRender.Value)
            {
                Application.targetFrameRate = 1000;
                QualitySettings.vSyncCount = 0;
                AudioListener.volume = 0f;
            }
            Time.timeScale = Speed.Value;
        }

        private void DisableRendering()
        {
            foreach (var cam in Resources.FindObjectsOfTypeAll<Camera>()) cam.enabled = false;
            foreach (var canvas in Resources.FindObjectsOfTypeAll<Canvas>()) canvas.enabled = false;
            Log("RENDER_DISABLED");
        }

        private IEnumerator DuelWatchdog()
        {
            yield return new WaitForSecondsRealtime(6f);
            var gm = UnityEngine.Object.FindObjectOfType<GameManager>();
            if (gm == null || gm.gameEnded) yield break;
            if (gm.turnPlayer == null || gm.defendingPlayer == null) yield break;
            if (HumanP1.Value)
            {
                if (gm.turnPlayer.ai == null && gm.defendingPlayer.ai == null)
                {
                    Log("WATCHDOG stuck (both ai null) -> back to menu");
                    RestartToMenu();
                }
                yield break;
            }
            if (gm.turnPlayer.ai == null || gm.defendingPlayer.ai == null)
            {
                Log("WATCHDOG stuck (ai null) -> back to menu");
                RestartToMenu();
            }
        }

        private IEnumerator DuelDiagnostics()
        {
            yield return new WaitForSecondsRealtime(2f);
            var gm = UnityEngine.Object.FindObjectOfType<GameManager>();
            if (gm == null) { Log("DIAG no GameManager"); yield break; }
            Log("DIAG forceAI=" + (MainMenuSingleton.instance != null && MainMenuSingleton.instance.forcePlayerToBeAI));
            LogPlayer("turn", gm.turnPlayer);
            LogPlayer("defending", gm.defendingPlayer);
        }

        private static void LogPlayer(string tag, Player p)
        {
            if (p == null) { Log("DIAG " + tag + " null"); return; }
            Log(string.Format("DIAG {0} isAI={1} ai={2} name={3} seat={4}", tag, p.isAI,
                p.ai == null ? "null" : p.ai.GetType().Name, p.gameObject.name, p.isPlayer2 ? 2 : 1));
        }

        private void Update()
        {
            _frames++;
            float now = Time.realtimeSinceStartup;
            if (now - _lastPerfLog >= 5f)
            {
                float fps = _frames / (now - _lastPerfLog);
                _frames = 0;
                _lastPerfLog = now;
                var gm = UnityEngine.Object.FindObjectOfType<GameManager>();
                string st = gm == null ? "no-gm" : ("turn=" + gm.turnCounter + " phase=" + gm.phase);
                Log(string.Format("PERF fps={0:F0} scale={1:F0} {2}", fps, Time.timeScale, st));
            }
        }

        private IEnumerator BootAndStart()
        {
            // Let MainMenuNew.Start and MainMenuSingleton finish initializing.
            yield return new WaitForSecondsRealtime(1.2f);
            var menu = MainMenuSingleton.instance;
            if (menu == null)
            {
                Log("BOOT_FAIL no MainMenuSingleton");
                yield break;
            }
            menu.forcePlayerToBeAI = !HumanP1.Value;
            menu.hotseatMode = false;
            menu.online = false;
            menu.myDeckName = PlayerDeck.Value;
            menu.aiDeckName = AiDeck.Value;
            Log("BOOT loading Duel p1=" + menu.myDeckName + " p2=" + menu.aiDeckName);
            if (NativeProtocol.Value)
            {
                NativeExecution.Clear();
                NativeAttackExecution.Clear();
                NativeSession.Reset(_games + 1);
            }
            SceneManager.LoadScene("Duel");
        }

        public static void OnGameEnd(GameManager gm, Player winner)
        {
            _games++;
            float elapsed = Time.realtimeSinceStartup - _sessionStart;
            string w = winner == null ? "draw" : (winner.isPlayer2 ? "p2" : "p1");
            LastResult = w;
            if (NativeProtocol.Value && MixedProbe.Value && IsolatedEpisode.Value) MixedWindows.Finish();
            if (NativeProtocol.Value) NativeSession.Finish(_games, w);
            Log(string.Format("GAME_END n={0} winner={1} turns={2} elapsed={3:F1}s avg={4:F1}s decisions={5}",
                _games, w, gm.turnCounter, elapsed, elapsed / _games, _decisions));
            _decisions = 0;
        }

        public static bool IsRestarting => _restarting;
        public static bool ReachedGameLimit => StopAfterGames.Value > 0 && _games >= StopAfterGames.Value;
        public static int GameCount => _games;
        public static string LastResult = "";

        public static bool TeacherFor(Player p)
        {
            if (p == null) return UseTeacher.Value;
            return p.isPlayer2 ? UseTeacherP2.Value : UseTeacherP1.Value;
        }

        public static bool IsModelType(string t)
        {
            return t != null && _modelTypes.Contains(t);
        }

        public static int[] Ask(string json)
        {
            if (NativeProtocol.Value)
            {
                NativeSession.LegacyFallback(_games + 1, json);
                return null;
            }
            _decisions++;
            string line = Bridge.Ask(json);
            if (string.IsNullOrEmpty(line)) return null;
            if (line[0] != 'a') return null;
            var parts = line.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
            var result = new int[Math.Max(0, parts.Length - 1)];
            for (int i = 1; i < parts.Length; i++)
            {
                int v;
                if (!int.TryParse(parts[i], out v)) return null;
                result[i - 1] = v;
            }
            return result;
        }

        public static bool ControlsSeat(int seat) =>
            seat == ArenaSeat.Value || (NativeProtocol.Value && ArenaSeat.Value == 3);

        public static void RestartDuel()
        {
            if (_restarting) return;
            _restarting = true;
            Instance.StartCoroutine(RestartRoutine());
        }

        public static void RestartToMenu()
        {
            if (_restarting) return;
            _restarting = true;
            Instance.StartCoroutine(RestartToMenuRoutine());
        }

        private static IEnumerator RestartToMenuRoutine()
        {
            Time.timeScale = 1f;
            yield return null;
            SceneManager.LoadScene("MainMenu");
            yield return new WaitForSecondsRealtime(2f);
            _restarting = false;
        }

        private static IEnumerator RestartRoutine()
        {
            Time.timeScale = 1f;
            yield return null;
            SceneManager.LoadScene("MainMenu");
            yield return new WaitForSecondsRealtime(2f);
            _restarting = false;
        }

        public static void Log(string msg)
        {
            string line = DateTime.Now.ToString("HH:mm:ss.fff") + " " + msg;
            try
            {
                lock (_lock) File.AppendAllText(_logPath, line + Environment.NewLine);
            }
            catch { }
            Debug.Log("[WsTrain] " + msg);
        }
    }

    internal static class Patches
    {
        private static int effectTraceId;

        [HarmonyPatch(typeof(DeckCard), nameof(DeckCard.DoEffect))]
        [HarmonyPostfix]
        private static void AttachEffectTrace(DeckCard __instance, CardEffect effect, DeckCard otherCard,
            CardEffectCategory cardEffectCategory, ref IEnumerator __result)
        {
            if (!Plugin.TraceEffects.Value || effect == null || __result == null) return;
            __result = TraceEffect(__result, __instance, otherCard, effect, cardEffectCategory);
        }

        private static IEnumerator TraceEffect(IEnumerator routine, DeckCard source, DeckCard other,
            CardEffect effect, CardEffectCategory category)
        {
            int id = ++effectTraceId;
            var owner = source.owner;
            if (owner == null)
            {
                while (routine.MoveNext()) yield return routine.Current;
                yield break;
            }
            string labels = string.Join(",", effect.autoEffectLabels.Select(label => label.ToString()));
            string otherId = other == null ? "-" : other.id;
            string key = "game=" + (Plugin.GameCount + 1) + " id=" + id + " turn=" + owner.game.turnCounter
                + " seat=" + (owner.isPlayer2 ? 2 : 1) + " card=" + source.id + " category=" + category
                + " label=" + labels + " other=" + otherId;
            Plugin.Log("EFFECT_BEFORE " + key + " " + EffectZones(source, owner));
            while (routine.MoveNext()) yield return routine.Current;
            Plugin.Log("EFFECT_AFTER " + key + " " + EffectZones(source, owner));
        }

        private static string EffectZones(DeckCard source, Player owner)
        {
            string location = source.location == null ? "-" : source.location.GetLocationName();
            int markers = source.onStage && source.location != null ? source.location.size - 1 : 0;
            return "zone=" + location + " markers=" + markers + " deck=" + owner.deck.size
                + " hand=" + owner.hand.size + " stock=" + owner.stock.size + " clock=" + owner.clock.size
                + " memory=" + owner.memory.size + " waiting=" + owner.waitingRoom.size;
        }

        private static IEnumerable<DeckCard> StageTops(Player player)
        {
            return new[] { player.leftCenterStage.topCard, player.middleCenterStage.topCard,
                player.rightCenterStage.topCard, player.leftBackstage.topCard, player.rightBackstage.topCard };
        }

        private static string StageTrace(IEnumerable<DeckCard> stage)
        {
            return string.Join(",", stage.Select(card => card == null ? "-" : card.id + ":"
                + (int)card.battlePosition + ":" + card.GetLevel() + ":" + card.GetPower() + ":" + card.GetSoul()));
        }

        private static void TraceAttack(Player player, DeckCard card, DeckCard target, string mode)
        {
            if (!Plugin.TraceEffects.Value || player == null || card == null || player.opponent == null) return;
            try
            {
                var own = StageTops(player).ToArray();
                var other = StageTops(player.opponent).ToArray();
                var legal = own.Select(attacker => attacker == null ? "-" : string.Join("+",
                    attacker.GetActionList(searchOnly: false, player).Select(a => a.actionType.ToString())
                        .Where(action => action.EndsWith("Attack") || action.StartsWith("FrontalAttack")).Distinct()));
                Plugin.Log("ATTACK_STATE game=" + (Plugin.GameCount + 1) + " turn=" + player.game.turnCounter
                    + " seat=" + (player.isPlayer2 ? 2 : 1) + " phase=" + player.game.phase
                    + " combat=" + player.game.combatStep + " own=" + StageTrace(own) + " opp=" + StageTrace(other)
                    + " legal=" + string.Join(",", legal) + " slot=" + Array.IndexOf(own, card)
                    + " mode=" + mode + " target=" + (target == null ? -1 : Array.IndexOf(other, target)));
            }
            catch (Exception e) { Plugin.Log("ATTACK_STATE_FAIL " + e.Message); }
        }

        [HarmonyPatch(typeof(DeckSavingAndLoading), nameof(DeckSavingAndLoading.LoadDeck))]
        [HarmonyPrefix]
        private static bool LoadOfflineDeck(string name, ref List<WeissCard> __result)
        {
            if (name != "WsTrainP1" && name != "WsTrainP2") return true;
            var file = Path.Combine(Paths.GameRootPath, "BepInEx", "offline-decks", name + ".txt");
            if (!File.Exists(file)) return true;
            var cards = new List<WeissCard>();
            foreach (var line in File.ReadLines(file))
            {
                var id = line.Trim();
                if (id.Length == 0) continue;
                var card = CardLibrary.FindCard(id);
                if (card == null) throw new InvalidDataException("Unknown offline deck card " + id + " in " + file);
                cards.Add(card);
            }
            if (cards.Count != 50) throw new InvalidDataException("Expected 50 cards in " + file);
            __result = cards;
            return false;
        }

        [HarmonyPatch(typeof(AI), nameof(AI.ChooseSlotToPlaceCard))]
        [HarmonyPrefix]
        private static bool ChooseOfflineEffectSlot(AI __instance, List<CardZone> choices, ref CardZone __result)
        {
            if (choices == null || choices.Count == 0) return true;
            var player = __instance.GetComponent<Player>();
            if (player == null) return true;
            var name = player.isPlayer2 ? Plugin.AiDeck.Value : Plugin.PlayerDeck.Value;
            if (name != "WsTrainP1" && name != "WsTrainP2") return true;
            // The generic AI's hypothetical stage evaluation can throw during native Standby.
            __result = choices.FirstOrDefault(slot => slot.size == 0) ?? choices[0];
            if (Plugin.NativeProtocol.Value && Plugin.ControlsSeat(player.isPlayer2 ? 2 : 1))
                NativeSession.Fallback(Plugin.GameCount + 1, player.isPlayer2 ? 2 : 1,
                                       "slot_place", "teacher_offline_slot_patch");
            Plugin.Log("OFFLINE_EFFECT_SLOT game=" + (Plugin.GameCount + 1) + " player="
                + (player.isPlayer2 ? 2 : 1) + " legal=" + choices.Count + " slot=" + __result.GetLocationName());
            return false;
        }

        [HarmonyPatch(typeof(kcp2k.KcpTransport), "ServerStart")]
        [HarmonyPrefix]
        private static void KcpPortPrefix(kcp2k.KcpTransport __instance)
        {
            try
            {
                int p = Plugin.NetworkPort == null ? 0 : Plugin.NetworkPort.Value;
                if (p > 0)
                {
                    __instance.Port = (ushort)p;
                    Plugin.Log("KCP_PORT " + p);
                }
            }
            catch (Exception e)
            {
                Plugin.Log("KCP_PORT_FAIL " + e.Message);
            }
        }

        [HarmonyPatch(typeof(GameManager), "FullTurn")]
        [HarmonyPrefix]
        private static void RecordFirstTurn(GameManager __instance)
        {
            if (!__instance.firstTurn) return;
            Plugin.Log("FIRST_TURN game=" + (Plugin.GameCount + 1) + " player=" + (__instance.turnPlayer.isPlayer2 ? 2 : 1));
            RecordDeck(__instance.turnPlayer);
            RecordDeck(__instance.defendingPlayer);
        }

        private static void RecordDeck(Player player)
        {
            var cards = player.myCards.Select(card => card.id).OrderBy(id => id, StringComparer.Ordinal).ToArray();
            using (var sha = SHA256.Create())
            {
                var hash = sha.ComputeHash(Encoding.UTF8.GetBytes(string.Join("\n", cards)));
                Plugin.Log("LIVE_DECK game=" + (Plugin.GameCount + 1) + " player=" + (player.isPlayer2 ? 2 : 1)
                    + " cards=" + cards.Length + " sha256=" + BitConverter.ToString(hash).Replace("-", "").ToLowerInvariant());
            }
        }

        [HarmonyPatch(typeof(AIManager), "Start")]
        [HarmonyPostfix]
        private static void AISwap(AIManager __instance)
        {
            try
            {
                var p = __instance.GetComponent<Player>();
                if (p == null || p.ai == null) return;
                var v6 = p.ai as AIVersion6;
                int seat = p.isPlayer2 ? 2 : 1;
                if (v6 == null)
                {
                    string name = p.isPlayer2 ? Plugin.AiDeck.Value : Plugin.PlayerDeck.Value;
                    if (Plugin.OfflineDeckV6.Value && (name == "WsTrainP1" || name == "WsTrainP2"))
                    {
                        var generic = p.ai;
                        bool useArena = Plugin.ControlsSeat(seat);
                        AIVersion6 testingV6 = useArena ? p.gameObject.AddComponent<RemoteAI>()
                            : p.gameObject.AddComponent<AIVersion6>();
                        testingV6.AIFileLines = new[] { "Section Header", "ClimaxMode Auto" };
                        p.ai = testingV6;
                        UnityEngine.Object.Destroy(generic);
                        Plugin.Log((useArena ? "OFFLINE_DECK_ARENA" : "OFFLINE_DECK_V6") + " player=" + seat);
                        return;
                    }
                    Plugin.Log("AI_INITIALIZED game=" + (Plugin.GameCount + 1) + " player=" + seat
                        + " policy=" + p.ai.GetType().Name);
                    return;
                }
                if (!Plugin.ControlsSeat(seat))
                {
                    Plugin.Log("STOCK_V6 player=" + seat);
                    return;
                }
                var lines = v6.AIFileLines;
                var r = p.gameObject.AddComponent<RemoteAI>();
                r.AIFileLines = lines;
                p.ai = r;
                UnityEngine.Object.Destroy(v6);
                Plugin.Log("AI_SWAP player=" + (p.isPlayer2 ? 2 : 1) + " lines=" + (lines == null ? 0 : lines.Length));
            }
            catch (Exception e)
            {
                Plugin.Log("AI_SWAP_FAIL " + e);
            }
        }

        [HarmonyPatch(typeof(Player), "Start")]
        [HarmonyPrefix]
        private static void SetOfflineAIFlagBeforeDeckSetup(Player __instance)
        {
            var menu = MainMenuSingleton.instance;
            if (menu != null && menu.forcePlayerToBeAI && __instance.game.gameMode == GameManager.GameMode.Computer)
                __instance.isAI = true;
        }

        [HarmonyPatch(typeof(AIVersion6), nameof(AIVersion6.AfterDeckCreated))]
        [HarmonyPostfix]
        private static void RecordAISetup(AIVersion6 __instance)
        {
            var player = __instance.GetComponent<Player>();
            Plugin.Log("AI_INITIALIZED game=" + (Plugin.GameCount + 1) + " player=" + (player.isPlayer2 ? 2 : 1)
                + " policy=" + __instance.GetType().Name);
        }

        [HarmonyPatch(typeof(Player), "DirectAttack")]
        [HarmonyPrefix]
        private static void DirectAttackPrefix(Player __instance, DeckCard card)
        {
            Plugin.Log("ATTACK_PREFIX direct");
            TraceAttack(__instance, card, null, "DirectAttack");
            ReplayTrace.Attack(__instance, card, "direct");
            try { if (__instance != null && __instance.ai is RemoteAI ra) ra.NoteAttackObserved("direct", card); }
            catch (Exception e) { Plugin.Log("ATTACK_OBS_FAIL " + e.Message); }
        }

        [HarmonyPatch(typeof(Player), "FrontalAttack")]
        [HarmonyPrefix]
        private static void FrontalAttackPrefix(Player __instance, DeckCard card, DeckCard target)
        {
            Plugin.Log("ATTACK_PREFIX frontal");
            TraceAttack(__instance, card, target, "FrontalAttack");
            ReplayTrace.Attack(__instance, card, "frontal");
            try { if (__instance != null && __instance.ai is RemoteAI ra) ra.NoteAttackObserved("frontal", card); }
            catch (Exception e) { Plugin.Log("ATTACK_OBS_FAIL " + e.Message); }
        }

        [HarmonyPatch(typeof(Player), "SideAttack")]
        [HarmonyPrefix]
        private static void SideAttackPrefix(Player __instance, DeckCard card, DeckCard target)
        {
            TraceAttack(__instance, card, target, "SideAttack");
            ReplayTrace.Attack(__instance, card, "side");
            try { if (__instance != null && __instance.ai is RemoteAI ra) ra.NoteAttackObserved("side", card); }
            catch (Exception e) { Plugin.Log("ATTACK_OBS_FAIL " + e.Message); }
        }

        [HarmonyPatch(typeof(GameManager), "DeclareWinner")]
        [HarmonyPrefix]
        private static void RecordNativeWinner(GameManager __instance, Player winner)
        {
            if (__instance.gameEnded || Plugin.ReachedGameLimit) return;
            var turn = __instance.turnPlayer;
            var defending = __instance.defendingPlayer;
            var p1 = turn.isPlayer2 ? defending : turn;
            var p2 = turn.isPlayer2 ? turn : defending;
            Plugin.Log("NATIVE_RESULT game=" + (Plugin.GameCount + 1) + " winner="
                + (winner == null ? "draw" : (winner == p1 ? "p1" : "p2"))
                + " p1_level=" + p1.level + " p2_level=" + p2.level);
            if (winner != null) ReplayTrace.Winner(winner);
            Plugin.OnGameEnd(__instance, winner);
            if (!Plugin.ReachedGameLimit && Plugin.AutoStart.Value)
                Plugin.RestartDuel();
        }
        [HarmonyPatch(typeof(Player), "PlayClimax")]
        [HarmonyPrefix]
        private static void PlayClimaxPrefix(Player __instance, ref DeckCard cx, bool byEffect)
        {
            try
            {
                if (Plugin.ArenaSeat.Value != 0) return;
                if (byEffect || __instance == null || __instance.ai == null || cx == null) return;
                var ra = __instance.ai as RemoteAI;
                if (ra == null) return;
                var chosen = ra.ChooseClimaxRemote(__instance, cx);
                if (chosen != null && chosen != cx) cx = chosen;
            }
            catch (Exception e)
            {
                Plugin.Log("CLIMAX_PICK_FAIL " + e.Message);
            }
        }
    }
}
