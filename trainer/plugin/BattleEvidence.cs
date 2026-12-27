using System;
using System.Collections;
using System.Linq;
using HarmonyLib;

namespace WsTrain
{
    // Observe both seats, including native and human declarations.
    internal static class BattleEvidence
    {
        static DeckCard actor, target;
        static int serial, turn;
        static bool confirmed;
        static string mode;

        static string Card(DeckCard c) => c == null ? "null" :
            "{\"uid\":" + c.cardInstanceID + ",\"template\":" + ReplayTrace.Q(c.id)
            + ",\"slot\":" + Array.FindIndex(RemoteAI.Slots(c.owner), z => z.topCard == c)
            + ",\"seat\":" + (c.owner.isPlayer2 ? 2 : 1) + "}";

        static string Snapshot() => "{\"attack_id\":" + serial + ",\"turn\":" + turn
            + ",\"phase\":" + ReplayTrace.Q(actor.owner.game.phase.ToString())
            + ",\"attack_type\":" + ReplayTrace.Q(mode)
            + ",\"attacker\":" + Card(actor) + ",\"defender\":" + Card(target) + "}";

        [HarmonyTargetMethods]
        static System.Collections.Generic.IEnumerable<System.Reflection.MethodBase> TargetMethods() => new[] {
            AccessTools.Method(typeof(Player), "FrontalAttack"),
            AccessTools.Method(typeof(Player), "SideAttack"),
            AccessTools.Method(typeof(Player), "DirectAttack")
        };

        [HarmonyPostfix]
        static void Postfix(System.Reflection.MethodBase __originalMethod, object[] __args, ref IEnumerator __result)
        {
            __result = Watch(__result, (DeckCard)__args[0], __args.Length>1 ? (DeckCard)__args[1] : null,
                __originalMethod.Name);
        }

        static IEnumerator Watch(IEnumerator inner, DeckCard card, DeckCard other, string kind)
        {
            if (actor != null) throw NativeSync.Fail("overlapping attack");
            actor = card;
            target = other;
            turn = actor.owner.game.turnCounter;
            mode = kind;
            serial++;
            confirmed = false;
            Plugin.Log("BATTLE_OPEN " + Snapshot());
            try {
                while (inner.MoveNext()) yield return inner.Current;
            }
            finally {
                Plugin.Log("BATTLE_CLOSE " + serial);
                actor = target = null;
                confirmed = false;
                (inner as IDisposable)?.Dispose();
            }
        }

        internal static void Confirm(DeckCard card)
        {
            if (actor == null || actor != card || mode != "FrontalAttack") return;
            confirmed = card.owner.attackingCharacter == card && card.owner.battleOpponent == target;
            if (confirmed) Plugin.Log("BATTLE_CONFIRM " + Snapshot());
        }

        internal static string Bind(DeckCard source, int parent)
        {
            var p = source.owner.opponent;
            if (!confirmed || actor == null || target == null || turn != p.game.turnCounter
                || actor != p.attackingCharacter || target != p.battleOpponent || actor.owner != p
                || target.owner != source.owner || !actor.onStage || !target.onStage)
                throw NativeSync.Fail("unconfirmed battle");
            string snap = Snapshot();
            var result = snap.Substring(0, snap.Length-1) + ",\"effect_parent\":" + parent
                + ",\"effect_source\":" + Card(source) + "}";
            Plugin.Log("BATTLE_BIND " + result);
            return result;
        }
    }

    internal static class AttackObserver
    {
        [HarmonyPrefix, HarmonyPatch(typeof(DeckCard), nameof(DeckCard.CheckForAutoEffects))]
        static void Observe(DeckCard __instance, AutoEffectLabel __0, DeckCard __1)
        {
            if (__0 == AutoEffectLabel.OnAttack && __instance == __1) BattleEvidence.Confirm(__instance);
        }
    }
}
