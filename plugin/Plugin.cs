using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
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
        public static ConfigEntry<string> PlayerDeck;
        public static ConfigEntry<string> AiDeck;
        public static ConfigEntry<bool> LogDecisions;

        public static ConfigEntry<bool> FastRender;
        public static ConfigEntry<bool> DisableRender;
        public static ConfigEntry<bool> UseTeacher;
        public static ConfigEntry<bool> UseTeacherP1;
        public static ConfigEntry<bool> MacroAttackP1;
        public static ConfigEntry<bool> MacroAttackHeuristic;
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
            PlayerDeck = Config.Bind("General", "PlayerDeck", "AI_Emilia Book", "Deck used by player 1");
            AiDeck = Config.Bind("General", "AiDeck", "AI_Mushoku", "Deck used by player 2");
            LogDecisions = Config.Bind("General", "LogDecisions", false, "Log every AI decision");
            FastRender = Config.Bind("General", "FastRender", true, "Unlock framerate + disable vsync/audio");
            DisableRender = Config.Bind("General", "DisableRender", false, "Disable cameras and canvases in Duel (experimental)");
            UseTeacher = Config.Bind("General", "UseTeacher", true, "Ask the stock AIVersion6 for its choice and include it as the teacher action");
            UseTeacherP1 = Config.Bind("General", "UseTeacherP1", true, "Compute the teacher action for player 1");            UseTeacherP2 = Config.Bind("General", "UseTeacherP2", true, "Compute the teacher action for player 2");
            RealClimaxRatio = Config.Bind("General", "RealClimaxRatio", false, "Use the real deck climax density for PredictedClimaxRatio instead of the stock heuristic");
            MacroAttackP1 = Config.Bind("General", "MacroAttackP1", false, "Let the external policy choose the attack order/attacker for player 1");
            MacroAttackHeuristic = Config.Bind("General", "MacroAttackHeuristic", false, "When MacroAttackP1 is on, use the local heuristic attacker instead of asking the external policy");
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

            SceneManager.sceneLoaded += OnSceneLoaded;
            _sessionStart = Time.realtimeSinceStartup;
            Log("PLUGIN_START v1 games=" + _games);
        }

        private void OnSceneLoaded(Scene scene, LoadSceneMode mode)
        {
            Log("SCENE " + scene.name);
            if (scene.name == "Duel")
            {
                ApplySpeed();
                if (DisableRender.Value) DisableRendering();
                _lastPerfLog = Time.realtimeSinceStartup;
                StartCoroutine(DuelDiagnostics());
                StartCoroutine(DuelWatchdog());
            }
            else if (scene.name == "MainMenu" && AutoStart.Value)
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
            LogPlayer("P1", gm.turnPlayer);
            LogPlayer("P2", gm.defendingPlayer);
        }

        private static void LogPlayer(string tag, Player p)
        {
            if (p == null) { Log("DIAG " + tag + " null"); return; }
            Log(string.Format("DIAG {0} isAI={1} ai={2} name={3}", tag, p.isAI,
                p.ai == null ? "null" : p.ai.GetType().Name, p.gameObject.name));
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
            menu.forcePlayerToBeAI = true;
            menu.hotseatMode = false;
            menu.online = false;
            menu.myDeckName = PlayerDeck.Value;
            menu.aiDeckName = AiDeck.Value;
            Log("BOOT loading Duel p1=" + menu.myDeckName + " p2=" + menu.aiDeckName);
            SceneManager.LoadScene("Duel");
        }

        public static void OnGameEnd(GameManager gm, Player winner)
        {
            _games++;
            float elapsed = Time.realtimeSinceStartup - _sessionStart;
            string w = winner == null ? "draw" : (winner.isPlayer2 ? "p2" : "p1");
            LastResult = w;
            Log(string.Format("GAME_END n={0} winner={1} turns={2} elapsed={3:F1}s avg={4:F1}s decisions={5}",
                _games, w, gm.turnCounter, elapsed, elapsed / _games, _decisions));
            _decisions = 0;
        }

        public static bool IsRestarting => _restarting;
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

        [HarmonyPatch(typeof(AIManager), "Start")]
        [HarmonyPostfix]
        private static void AISwap(AIManager __instance)
        {
            try
            {
                var p = __instance.GetComponent<Player>();
                if (p == null || p.ai == null) return;
                var v6 = p.ai as AIVersion6;
                if (v6 == null) return;
                var lines = v6.AIFileLines;
                var r = p.gameObject.AddComponent<RemoteAI>();
                r.AIFileLines = lines;
                p.ai = r;
                r.AfterDeckCreated();
                UnityEngine.Object.Destroy(v6);
                Plugin.Log("AI_SWAP player=" + (p.isPlayer2 ? 2 : 1) + " lines=" + (lines == null ? 0 : lines.Length));
            }
            catch (Exception e)
            {
                Plugin.Log("AI_SWAP_FAIL " + e);
            }
        }

        [HarmonyPatch(typeof(Player), "DirectAttack")]
        [HarmonyPrefix]
        private static void DirectAttackPrefix(Player __instance, DeckCard card)
        {
            Plugin.Log("ATTACK_PREFIX direct");
            try { if (__instance != null && __instance.ai is RemoteAI ra) ra.NoteAttackObserved("direct", card); }
            catch (Exception e) { Plugin.Log("ATTACK_OBS_FAIL " + e.Message); }
        }

        [HarmonyPatch(typeof(Player), "FrontalAttack")]
        [HarmonyPrefix]
        private static void FrontalAttackPrefix(Player __instance, DeckCard card, DeckCard target)
        {
            Plugin.Log("ATTACK_PREFIX frontal");
            try { if (__instance != null && __instance.ai is RemoteAI ra) ra.NoteAttackObserved("frontal", card); }
            catch (Exception e) { Plugin.Log("ATTACK_OBS_FAIL " + e.Message); }
        }

        [HarmonyPatch(typeof(Player), "SideAttack")]
        [HarmonyPrefix]
        private static void SideAttackPrefix(Player __instance, DeckCard card, DeckCard target)
        {
            try { if (__instance != null && __instance.ai is RemoteAI ra) ra.NoteAttackObserved("side", card); }
            catch (Exception e) { Plugin.Log("ATTACK_OBS_FAIL " + e.Message); }
        }

        [HarmonyPatch(typeof(GameManager), "GameEndCheck")]
        [HarmonyPrefix]
        private static bool GameEndCheckPrefix(GameManager __instance)
        {
            if (__instance.gameEnded) return false;
            if (Plugin.IsRestarting) return false;
            Player winner = null;
            bool p1dead = __instance.turnPlayer.isDie();
            bool p2dead = __instance.defendingPlayer.isDie();
            if (!p1dead && !p2dead) return true;
            if (!p1dead) winner = __instance.turnPlayer;
            else if (!p2dead) winner = __instance.defendingPlayer;
            Plugin.Log("WINNER_HOOK winner=" + (winner == null ? "null" : (winner.isPlayer2 ? "p2" : "p1")));
            Plugin.OnGameEnd(__instance, winner);
            if (Plugin.AutoStart.Value)
            {
                Plugin.RestartDuel();
            }
            return false;
        }
        [HarmonyPatch(typeof(Player), "PlayClimax")]
        [HarmonyPrefix]
        private static void PlayClimaxPrefix(Player __instance, ref DeckCard cx, bool byEffect)
        {
            try
            {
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
