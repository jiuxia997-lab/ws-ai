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
            serial = 0;
        }

        internal static void Move(DeckCard c, CardZone destination, ref IEnumerator routine)
        {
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

        private static string[] Options(Player p) => p.hand.GetContents().SelectMany(c =>
            c.GetActionList(false, p).Where(a => a.actionType == CardActionType.UseBackup ||
                a.actionType == CardActionType.PlayEvent).Select(a => "\"" + c.cardInstanceID + ":" + a.actionType + "\"")).ToArray();

        internal static IEnumerator Counter(IEnumerator inner, Player p, DeckCard attacker, DeckCard defender)
        {
            var key = Key(p, "counter");
            var opts = Options(p);
            var before = Board(p);
            var turn = p.game.turnCounter;
            string Detail() => ",\"turn\":" + p.game.turnCounter + ",\"attacker\":" + attacker.cardInstanceID
                + ",\"defender\":" + defender.cardInstanceID + ",\"board\":\"" + Board(p) + "\"";
            Record(key, "enter", ",\"options\":[" + string.Join(",", opts) + "]" + Detail());
            yield return inner;
            var after = Options(p);
            Record(key, "return", ",\"options\":[" + string.Join(",", after) + "]" + Detail());
            if (opts.Length != 0 || after.Length != 0 || before != Board(p) || turn != p.game.turnCounter)
                Plugin.Log("MIXED_REJECT nonempty_or_changed_counter");
        }
    }
}
