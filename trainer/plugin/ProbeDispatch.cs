using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;

namespace WsTrain
{
    internal static class ProbeDispatch
    {
        static readonly List<string> guarded=new List<string>();
        internal static void Install(HarmonyLib.Harmony h)
        {
            foreach (var m in typeof(RemoteAI).GetMethods(System.Reflection.BindingFlags.DeclaredOnly|System.Reflection.BindingFlags.Public|System.Reflection.BindingFlags.Instance))
                if(m.Name.StartsWith("Choose") || m.Name.StartsWith("Answer") || m.Name.StartsWith("ShouldUse") || m.Name=="ScryQuestion")
                    h.Patch(m,prefix:new HarmonyLib.HarmonyMethod(typeof(ProbeDispatch),"StartChoice"),postfix:new HarmonyLib.HarmonyMethod(typeof(ProbeDispatch),"EndChoice"));
            guarded.Add("AIVersion6.ReorderTopCardsOfDeck");
            var prefix=new HarmonyLib.HarmonyMethod(typeof(ProbeDispatch),"BlockTeacher");
            foreach (var t in new[]{typeof(AI),typeof(AIVersion6)})
            foreach (var m in t.GetMethods(System.Reflection.BindingFlags.Instance|System.Reflection.BindingFlags.DeclaredOnly|System.Reflection.BindingFlags.Public|System.Reflection.BindingFlags.NonPublic))
            {
                if (m.IsAbstract || !(m.Name.StartsWith("Choose") || m.Name.StartsWith("Answer") ||
                    m.Name.StartsWith("ShouldUse") || m.Name=="ScryQuestion" || (t==typeof(AI) && m.Name=="ReorderTopCardsOfDeck") || m.Name.StartsWith("AI") && m.Name.EndsWith("Phase"))) continue;
                h.Patch(m,prefix:prefix);
                guarded.Add(t.Name+"."+m.Name);
            }
        }
        static void StartChoice(RemoteAI __instance,ref int __state)
        {
            __state=windows;
        }
        static void EndChoice(RemoteAI __instance, System.Reflection.MethodBase __originalMethod, int __state, object[] __args)
        {
            if (!__instance.MixedControlled) return;
            bool empty=__args.Length>0 && __args[0] is System.Collections.IList list && list.Count==0;
            Plugin.Log("CHOICE_CHECK "+__originalMethod.Name+" "+__state+" "+windows+" "+(empty?1:0));
            if (__state==windows && !empty) Reject("untracked "+__originalMethod.Name);
        }
        static void BlockTeacher(AI __instance,System.Reflection.MethodBase __originalMethod)
        {
            if ((__instance is RemoteAI bot && bot.MixedControlled) || __instance.GetComponent<Player>()?.isPlayer2 == true) Reject("base "+__originalMethod.Name);
        }
        internal static int Last => windows;
        static int seq, windows, rejected;
        static bool opened, closed;
        static readonly string PathName = Path.Combine(BepInEx.Paths.GameRootPath, "dispatch.jsonl");
        static void Emit(string ev, string fields)
        {
            if (!NativeSync.Enabled || !Plugin.IsolatedEpisode.Value || !Plugin.MixedProbe.Value ||
                Plugin.ArenaSeat.Value != 2 || closed)
                throw NativeSync.Fail("probe configuration");
            File.AppendAllText(PathName, "{\"event\":\""+ev+"\",\"seq\":"+(seq++)+
                ",\"session\":\""+NativeSession.Id+"\",\"episode\":1,\"seat\":2"+fields+"}\n");
        }
        internal static void Open()
        {
            if (opened || File.Exists(PathName)) throw NativeSync.Fail("probe reset");
            Emit("open",",\"guarded\":[\""+string.Join("\",\"",guarded)+"\"]"); opened=true;
        }
        internal static void Reject(string reason)
        {
            rejected++;
            throw NativeSync.Fail("unhandled "+reason);
        }
        internal static void Enter(string kind, NativeDecision d, List<NativeAction> actions)
        {
            if (!opened || d.Seat!=2 || d.Episode!=1 || d.Id!=++windows || actions.Count==0)
                Reject("dispatch");
            Emit("enter",",\"decision\":"+d.Id+",\"kind\":\""+kind+"\",\"actions\":["+
                string.Join(",",actions.Select(x=>x.Json(d)))+"]");
        }
        internal static void Return(string kind, NativeDecision d)
        {
            Emit("return",",\"decision\":"+d.Id+",\"kind\":\""+kind+"\",\"action\":"+
                d.Action.Json(d)+",\"index\":"+d.Index+",\"source\":\""+d.Source+"\"");
        }
        internal static void Close()
        {
            Emit("close",",\"windows\":"+windows+",\"teacher_calls\":"+rejected+",\"unhandled\":"+rejected);
            closed=true;
        }
    }
    public partial class RemoteAI
    {
        internal System.Collections.IEnumerator ProbeCounter()
        {
            var pool=player.hand.GetContents().SelectMany(c=>c.GetActionList(false,player)
                .Where(x=>x.actionType==CardActionType.UseBackup || x.actionType==CardActionType.PlayEvent)
                .Select(x=>new {card=c,kind=x.actionType})).ToArray();
            if (pool.Select(x=>x.card).Distinct().Count()!=pool.Length) throw NativeSync.Fail("counter identity");
            var menu=pool.Select(x=>new NativeAction { Kind="choose", Target=x.card }).ToList();
            menu.Add(Skip());
            var offered="["+string.Join(",",pool.Select(x=>"{\"uid\":"+x.card.cardInstanceID+
                ",\"template\":"+ReplayTrace.Q(x.card.id)+",\"source\":"+MixedTransactions.Token(x.card)+
                ",\"action\":"+ReplayTrace.Q(x.kind.ToString())+"}"))+"]";
            int i=ProbeIndex("counter",menu,true,offered);
            if (i==pool.Length) yield break;
            var c=pool[i].card;
            if(c.location!=player.hand) throw NativeSync.Fail("counter location");
            var legal=c.GetActionList(false,player).Where(x=>x.actionType==CardActionType.UseBackup ||
                x.actionType==CardActionType.PlayEvent).ToArray();
            if(legal.Length!=1 || legal[0].actionType!=pool[i].kind ||
                !(pool[i].kind==CardActionType.UseBackup ? c.IsCharacter() : c.IsEvent()))
                throw NativeSync.Fail("counter action changed");
            int decision=ProbeDispatch.Last;
            MixedWindows.ExpectCounter(c,decision,pool[i].kind);
            yield return player.StartCoroutine(pool[i].kind==CardActionType.UseBackup ? player.UseBackup(c) : player.PlayEvent(c));
            if(c.location==player.hand) throw NativeSync.Fail("counter not consumed");
            Plugin.Log("COUNTER_DONE "+decision+" "+MixedTransactions.Token(c)+" "+c.id+" "+pool[i].kind);
        }
        private bool Probe => UsesArena && Plugin.NativeProtocol.Value && NativeSync.Enabled && Plugin.IsolatedEpisode.Value;
        internal NativeDecision OrderChoice(DeckCard[] top)
        {
            return Decide("deck_reorder",top.Select(c=>new NativeAction{Kind="choose",Target=c}).ToList(),false,1);
        }
        private string optionData;
        private int ProbeIndex(string kind, List<NativeAction> actions, bool optional=false,string metadata=null)
        {
            optionData=metadata;
            if (!Probe || Plugin.TeacherFor(player) || actions.Count==0) throw NativeSync.Fail("probe option "+kind);
            var d = Decide(kind,actions,optional,1);
            optionData=null;
            NativeSession.Receipt(d,d.Action);
            return d.Index;
        }
        private List<DeckCard> ProbeList(string kind,List<DeckCard> cards,int count,bool optional)
        {
            var pool=new List<DeckCard>(cards);
            if (pool.Any(x=>x==null || x.location==player.deck) || pool.Distinct().Count()!=pool.Count || count<0)
                throw NativeSync.Fail("unsupported card pool "+kind);
            var picked=new List<DeckCard>();
            while (pool.Count>0 && picked.Count<count)
            {
                var menu=pool.Select(c=>new NativeAction { Kind="choose",Target=c }).ToList();
                if (optional) menu.Add(Skip());
                int i=ProbeIndex(kind,menu,optional);
                if (i==pool.Count) break;
                picked.Add(pool[i]); pool.RemoveAt(i);
            }
            return picked;
        }
    }
}
