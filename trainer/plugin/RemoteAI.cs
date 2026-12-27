using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Reflection;
using System.Text;
using UnityEngine;

namespace WsTrain
{
    /// <summary>
    /// AI that can either delegate every decision to the stock AIVersion6 (teacher mode,
    /// used for collecting imitation data) or to an external policy over a local socket.
    /// </summary>
    public partial class RemoteAI : AIVersion6
    {
        private bool _inited;
        private bool _macroAttack;
        private readonly StringBuilder _sb = new StringBuilder(4096);

        // V6's attack ordering uses private helpers (GetPriority reads the AI file,
        // CheckForCardLabel / GetExtraPowerFromFutureEffects read private state). We
        // subclass AIVersion6 but cannot call them directly, so reflect once.
        private static Type _tSection, _tLabel;
        private static System.Reflection.MethodInfo _miPriority, _miExtraPower, _miLabelCheck;
        private static bool _reflectWarned;

        static RemoteAI()
        {
            var priv = BindingFlags.NonPublic | BindingFlags.Instance;
            _tSection = typeof(AIVersion6).GetNestedType("SectionName", BindingFlags.NonPublic);
            _tLabel = typeof(AIVersion6).GetNestedType("CardLabel", BindingFlags.NonPublic);
            if (_tSection != null)
                _miPriority = typeof(AIVersion6).GetMethod("GetPriority", priv, null, new[] { _tSection, typeof(DeckCard) }, null);
            _miExtraPower = typeof(AIVersion6).GetMethod("GetExtraPowerFromFutureEffects", priv, null, new[] { typeof(DeckCard) }, null);
            if (_tLabel != null)
                _miLabelCheck = typeof(AIVersion6).GetMethod("CheckForCardLabel", priv, null, new[] { typeof(DeckCard), _tLabel }, null);
        }

        public override void AfterDeckCreated()
        {
            if (_inited) return;
            _inited = true;
            base.AfterDeckCreated();
            _macroAttack = UsesArena;
            Plugin.Log("REMOTE_AI ready player=" + (player != null && player.isPlayer2 ? 2 : 1) + " macroAttack=" + _macroAttack);
        }

        // ------------------------------------------------------------------
        // attack phase (macro): the external policy picks the attacker; the
        // attack type follows the stock heuristics (direct > side if losing the
        // power comparison > frontal).
        // ------------------------------------------------------------------

        private DeckCard FacingOf(CardZone z)
        {
            var op = player.opponent;
            var mid = op.middleCenterStage.topCard;
            if (mid != null && mid.HasAppliedEffect(AppliedEffectType.GreatPerformance)) return mid;
            if (z == player.leftCenterStage) return op.rightCenterStage.topCard;
            if (z == player.middleCenterStage) return op.middleCenterStage.topCard;
            if (z == player.rightCenterStage) return op.leftCenterStage.topCard;
            return null;
        }

        private bool AttackModes(DeckCard c, out bool direct, out bool side, out bool frontal)
        {
            direct = false;
            side = false;
            frontal = false;
            var acts = c.GetActionList(searchOnly: false, player);
            if (acts == null) return false;
            foreach (var a in acts)
            {
                if (a.actionType == CardActionType.DirectAttack) direct = true;
                else if (a.actionType == CardActionType.SideAttack) side = true;
                else if (a.actionType == CardActionType.FrontalAttack || a.actionType == CardActionType.FrontalAttackLeftBackstage) frontal = true;
            }
            return direct || side || frontal;
        }

        private int V6Priority(string section, DeckCard c)
        {
            if (_miPriority == null || _tSection == null) return 0;
            try { return (int)_miPriority.Invoke(this, new object[] { Enum.Parse(_tSection, section), c }); }
            catch { return 0; }
        }

        private int ExtraPower(DeckCard c)
        {
            if (_miExtraPower == null) return 0;
            try { return (int)_miExtraPower.Invoke(this, new object[] { c }); }
            catch { return 0; }
        }

        private bool CardLabelCheck(DeckCard c, string label)
        {
            if (_miLabelCheck == null || _tLabel == null) return false;
            try { return (bool)_miLabelCheck.Invoke(this, new object[] { c, Enum.Parse(_tLabel, label) }); }
            catch { return false; }
        }

        private int GetPowerFacingZone(CardZone z)
        {
            var f = FacingOf(z);
            return f != null ? f.GetPower() : 0;
        }

        /// <summary>Exact copy of AIVersion6's attacker ordering (AIAttackPhase, line 4124):
        /// AttackOrder priority, then level reachability, then lethal-soul bonus, then random.</summary>
        private static int _pickLogs;

        private int V6PickIndex(List<DeckCard> stand)
        {
            if (_pickLogs < 3)
            {
                _pickLogs++;
                var dbg = new StringBuilder();
                foreach (var c in stand) dbg.Append(c.id).Append(":").Append(V6Priority("AttackOrder", c)).Append(",");
                Plugin.Log("PICK_DIAG prio=" + (_miPriority != null) + " extra=" + (_miExtraPower != null) + " label=" + (_miLabelCheck != null) + " cands=[" + dbg + "]");
            }
            var chosen = stand
                .OrderByDescending(c => V6Priority("AttackOrder", c))
                .ThenByDescending(c => c.GetLevel() <= player.level ? 0 : (GetPowerFacingZone(c.location) != 0 ? 1 : 2))
                .ThenByDescending(c => (player.opponent.level == 3 && 7 - player.opponent.clock.size == c.GetSoul() + (GetPowerFacingZone(c.location) == 0 ? 1 : 0)) ? 1 : 0)
                .ThenBy(c => UnityEngine.Random.value)
                .First();
            return stand.IndexOf(chosen);
        }

        private List<DeckCard> StandAttackers()
        {
            var stand = new List<DeckCard>();
            foreach (var c in player.GetCardsInLocation(GameLocation.CenterStage))
            {
                if (c.battlePosition != CardPosition.Stand) continue;
                bool d, s, f;
                if (AttackModes(c, out d, out s, out f)) stand.Add(c);
            }
            return stand;
        }

        private bool UsesArena => player != null && Plugin.ControlsSeat(player.isPlayer2 ? 2 : 1);
        private static readonly MethodInfo PlayToSlot = typeof(AIVersion6).GetMethod(
            "PlayCharacterFromHand", BindingFlags.Instance | BindingFlags.NonPublic,
            null, new[] { typeof(DeckCard), typeof(CardZone), typeof(bool) }, null);

        internal static CardZone[] Slots(Player p)
        {
            return new[] { p.leftCenterStage, p.middleCenterStage, p.rightCenterStage,
                           p.leftBackstage, p.rightBackstage };
        }

        // These are the same card and cost pairs handled by the Arena training engine.
        private static readonly Dictionary<string, string> SupportedActCosts = new Dictionary<string, string>
        {
            { "RZ/S55-E065", "1 RestSelf" },
            { "RZ/SE35-E08", "1 SendSelf Memory" },
            { "BRD/W139-001", "1 RestSelf" },
            { "OSK/S133-P01", "1 RestSelf" },
            { "SFN/S108-017", "1 SendSelf Memory" },
            { "SFN/S136-001", "1 RestSelf" },
            { "SFN/S136-005", "Send 1 WaitingRoom Other &&& SendSelf WaitingRoom" },
            { "STS/W140-001", "Send 1 Memory Other && With RECALL" },
            { "STS/W140-024", "SendSelf Memory" },
            { "STS/W140-077", "Discard 1 Any &&& SendSelf WaitingRoom" },
        };

        public override IEnumerator AIMainPhase()
        {
            if (UsesArena && Plugin.NativeProtocol.Value)
            {
                yield return SemanticMain();
                yield break;
            }
            if (!UsesArena || PlayToSlot == null)
            {
                yield return base.AIMainPhase();
                yield break;
            }
            var slots = Slots(player);
            for (int guard = 0; guard < 20; guard++)
            {
                var hand = player.hand.GetContents();
                var playable = new List<int>();
                var options = new List<DeckCard>();
                var locations = new List<int>();
                var actEffects = new List<CardEffect>();
                for (int h = 0; h < hand.Count; h++)
                {
                    var c = hand[h];
                    if ((!c.IsCharacter() && !c.IsEvent()) || !c.CanPlayFromHand()) continue;
                    playable.Add(h);
                    if (c.IsEvent())
                    {
                        options.Add(c);
                        locations.Add(-1);
                        actEffects.Add(null);
                    }
                    else
                    {
                        for (int i = 0; i < slots.Length; i++)
                        {
                            if (slots[i] == null) continue;
                            options.Add(c);
                            locations.Add(i);
                            actEffects.Add(null);
                        }
                    }
                }
                for (int i = 0; i < slots.Length; i++)
                {
                    var source = slots[i]?.topCard;
                    if (source == null || !SupportedActCosts.TryGetValue(source.id, out string expectedCost))
                        continue;
                    foreach (var action in source.GetActionList(false, player))
                    {
                        if (action.actionType != CardActionType.UseAct || action.actEffect == null) continue;
                        var cost = string.Join(" ", action.actEffect.stringParam.Split((char[])null, StringSplitOptions.RemoveEmptyEntries));
                        if (!string.Equals(cost, expectedCost, StringComparison.OrdinalIgnoreCase)) continue;
                        options.Add(source);
                        locations.Add(i);
                        actEffects.Add(action.actEffect);
                        break;
                    }
                }
                if (Plugin.TraceEffects.Value) TraceMain(hand, playable, options, locations);
                if (options.Count == 0) yield break;
                var reply = Plugin.Ask(Request("main_action", options, 1, true, "", null, locations));
                if (reply == null || reply.Length != 1 || reply[0] < -1 || reply[0] >= options.Count)
                {
                    yield return base.AIMainPhase();
                    yield break;
                }
                if (reply[0] == -1) yield break;
                var card = options[reply[0]];
                var effect = actEffects[reply[0]];
                if (effect != null)
                {
                    var handBefore = player.hand.size;
                    var stockBefore = player.stock.size;
                    yield return StartCoroutine(player.UseAct(card, effect));
                    Plugin.Log("ARENA_ACT game=" + (Plugin.GameCount + 1) + " card=" + card.id
                        + " hand_delta=" + (player.hand.size - handBefore)
                        + " stock_delta=" + (player.stock.size - stockBefore));
                    if (player.game.gameEnded) yield break;
                    continue;
                }
                if (card.IsEvent())
                {
                    Plugin.Log("ARENA_PLAY_EVENT " + card.id);
                    yield return StartCoroutine(player.PlayEvent(card));
                    if (player.game.gameEnded || player.hand.GetContents().Contains(card)) yield break;
                    continue;
                }
                IEnumerator play = null;
                try
                {
                    play = (IEnumerator)PlayToSlot.Invoke(this, new object[] {
                        card, slots[locations[reply[0]]], false });
                }
                catch (Exception e) { Plugin.Log("ARENA_PLAY_FAIL " + e.Message); }
                if (play == null)
                {
                    yield return base.AIMainPhase();
                    yield break;
                }
                Plugin.Log("ARENA_PLAY " + card.id + " slot=" + locations[reply[0]]);
                yield return StartCoroutine(play);
                if (player.hand.GetContents().Contains(card)) yield break;
            }
        }

        public override IEnumerator AIClimaxPhase()
        {
            if (UsesArena && Plugin.NativeProtocol.Value)
            {
                yield return SemanticClimax();
                yield break;
            }
            if (!UsesArena)
            {
                yield return base.AIClimaxPhase();
                yield break;
            }
            var options = player.hand.GetContents().FindAll(c => c.IsClimax() && c.CanPlayFromHand());
            if (options.Count == 0) yield break;
            var reply = Plugin.Ask(Request("climax_play", options, 1, true, "", null));
            if (reply == null || reply.Length != 1 || reply[0] < -1 || reply[0] >= options.Count)
            {
                yield return base.AIClimaxPhase();
                yield break;
            }
            if (reply[0] >= 0) yield return StartCoroutine(player.PlayClimax(options[reply[0]], false));
        }

        /// <summary>Exact copy of AIVersion6's side/frontal decision (AIAttackPhase, lines
        /// 4161-4197). Returns true when the stock AI would side-attack.</summary>
        private bool V6SideDecision(DeckCard card, DeckCard facing, bool hasFrontal, bool hasSide)
        {
            if (!hasSide) return false;
            if (!hasFrontal) return true;
            bool flag4 = false;
            int level = facing.GetLevel();
            int power = facing.GetPower();
            int soul = card.GetSoul();
            int num = card.GetPower() + ExtraPower(card);
            if ((V6Priority("ReverseValue", card) <= 0 || num < power)
                && !CardLabelCheck(card, "DontSideAttack")
                && (level == 0 || (player.opponent.level == 3 && 7 - player.opponent.clock.size != soul))
                && !CardIsBombAgainst(card, facing))
            {
                if (level > 0 && player.opponent.level == 3 && 7 - player.opponent.clock.size <= soul - level && soul - level > 0)
                    flag4 = true;
                if (num < power && soul - level > 0)
                {
                    if (level == 0) flag4 = true;
                    else if (V6Priority("DefenderValue", card) > V6Priority("AttackerValue", card)) flag4 = true;
                }
                if ((num == power || (CardIsBombAgainst(facing, card) && num > power))
                    && soul - level > 0 && V6Priority("DefenderValue", card) > 0 && UnityEngine.Random.value < 0.5f)
                    flag4 = true;
            }
            return flag4;
        }

        /// <summary>Teacher label logging: called by a Harmony prefix right before the
        /// stock AI executes an attack, so the candidate set is still standing.</summary>
        public void NoteAttackObserved(string kind, DeckCard card)
        {
            if (_macroAttack || player == null || player.isPlayer2) return;
            try
            {
                var stand = StandAttackers();
                int idx = stand.IndexOf(card);
                if (idx < 0) { Plugin.Log("ATTACK_OBS_MISS " + kind); return; }
                Plugin.Log("TEACHER_ATTACK " + kind + " " + card.id);
                Plugin.Ask(Request("attack", stand, 1, true, "label", new[] { idx }));
            }
            catch (Exception e)
            {
                Plugin.Log("ATTACK_OBS_FAIL " + e.Message);
            }
        }

        public override IEnumerator AIAttackPhase()
        {
            if (UsesArena && Plugin.NativeProtocol.Value)
            {
                yield return SemanticAttack();
                yield break;
            }
            if (!_macroAttack && !UsesArena)
            {
                yield return base.AIAttackPhase();
                yield break;
            }
            int guard = 0;
            string lastKey = null;
            int repeats = 0;
            while (guard++ < 20)
            {
                var stand = StandAttackers();
                if (stand.Count == 0) yield break;
                int v6Idx = V6PickIndex(stand);
                int idx = v6Idx;
                bool stop = false;
                if (!Plugin.MacroAttackHeuristic.Value)
                {
                    try
                    {
                        var reply = Plugin.Ask(Request("attack", stand, 1, true, "macro", new[] { v6Idx }));
                        stop = UsesArena && reply != null && reply.Length == 1 && reply[0] == -1;
                        if (reply != null && reply.Length > 0 && reply[0] >= 0 && reply[0] < stand.Count) idx = reply[0];
                    }
                    catch (Exception e)
                    {
                        Plugin.Log("ATTACK_REQ_FAIL " + e.Message);
                    }
                }
                if (stop) yield break;
                var chosen = stand[idx];
                bool dd, ss, ff;
                AttackModes(chosen, out dd, out ss, out ff);
                var facing = FacingOf(chosen.location);
                bool acted = false;
                string mode = "?";
                if (dd)
                {
                    yield return StartCoroutine(player.DirectAttack(chosen));
                    acted = true; mode = "d";
                }
                else if (facing != null)
                {
                    var side = V6SideDecision(chosen, facing, ff, ss);
                    if (UsesArena && ff && ss)
                    {
                        var reply = Plugin.Ask(Request("attack_mode", new List<DeckCard> { chosen, chosen },
                            1, false, "", new[] { side ? 1 : 0 }));
                        if (reply != null && reply.Length == 1 && (reply[0] == 0 || reply[0] == 1))
                            side = reply[0] == 1;
                    }
                    if (side)
                    {
                        yield return StartCoroutine(player.SideAttack(chosen, facing));
                        acted = true; mode = "s";
                    }
                    else if (ff)
                    {
                        yield return StartCoroutine(player.FrontalAttack(chosen, facing));
                        acted = true; mode = "f";
                    }
                    else if (ss)
                    {
                        yield return StartCoroutine(player.SideAttack(chosen, facing));
                        acted = true; mode = "s";
                    }
                }
                if (!acted || chosen.battlePosition == CardPosition.Stand)
                {
                    var key = chosen.id + ":" + (int)chosen.battlePosition;
                    repeats = key == lastKey ? repeats + 1 : 0;
                    lastKey = key;
                    Plugin.Log("ATTACK_NO_PROGRESS idx=" + idx + " acted=" + acted + " dd=" + dd + " ss=" + ss + " ff=" + ff + " facing=" + (facing != null ? facing.id : "null") + " pos=" + chosen.battlePosition + " repeats=" + repeats);
                    if (repeats >= 2) { Plugin.Log("ATTACK_STUCK"); yield break; }
                    continue;
                }
                lastKey = null;
                Plugin.Log("MACRO_ATTACK " + mode + " " + chosen.id + " pw=" + chosen.GetPower() + " soul=" + chosen.GetSoul() + " v6=" + v6Idx + (facing != null ? (" fpw=" + facing.GetPower() + " flv=" + facing.GetLevel()) : " nodface"));
                var game = UnityEngine.Object.FindObjectOfType<GameManager>();
                if (UsesArena && game != null && (game.firstTurn || game.gameEnded)) yield break;
            }
        }

        // ------------------------------------------------------------------
        // request building
        // ------------------------------------------------------------------

        private static string Esc(string s)
        {
            if (string.IsNullOrEmpty(s)) return "";
            return s.Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\n", " ").Replace("\r", " ").Replace("\t", " ");
        }

        private void CardJson(DeckCard c, int i, int combos = -1) => CardJson(_sb, c, i, combos);

        private static void CardJson(StringBuilder _sb, DeckCard c, int i, int combos = -1)
        {
            var traits = c.GetTraits();
            _sb.Append("{\"i\":").Append(i)
               .Append(",\"id\":\"").Append(Esc(c.id)).Append('"')
               .Append(",\"lv\":").Append(c.GetLevel())
               .Append(",\"co\":").Append(c.GetCost())
               .Append(",\"pw\":").Append(c.GetPower())
               .Append(",\"so\":").Append(c.GetSoul())
               .Append(",\"col\":").Append((int)c.GetColor())
               .Append(",\"cat\":\"").Append(c.IsClimax() ? "C" : (c.IsCharacter() ? "H" : "E")).Append('"')
               .Append(",\"tr\":\"").Append(Esc(traits == null ? "" : string.Join("|", traits.ToArray()))).Append('"')
               .Append(",\"st\":").Append(c.onStage ? 1 : 0)
               .Append(",\"arenaStand\":").Append(c.battlePosition == CardPosition.Stand ? 1 : 0)
               .Append(",\"pos\":").Append((int)c.battlePosition)
               .Append(",\"rest\":").Append(c.battlePosition == CardPosition.Rest ? 1 : 0)
               .Append(",\"fa\":").Append(c.faceUp ? 1 : 0);
            if (combos >= 0) _sb.Append(",\"cb\":").Append(combos);
            _sb.Append('}');
        }

        private void ZonesJson(Player p)
        {
            TrackCombos(p);
            _sb.Append("\"me\":{")
               .Append("\"lv\":").Append(p.level)
               .Append(",\"clk\":").Append(p.clock.size)
               .Append(",\"stk\":").Append(p.stock.size)
               .Append(",\"hnd\":").Append(p.hand.size)
               .Append(",\"dk\":").Append(p.deck.size)
               .Append(",\"wr\":").Append(p.waitingRoom.size)
               .Append(",\"mem\":").Append(p.memory.size)
               .Append(",\"clx\":").Append(p.climax.size)
               .Append(",\"combo\":").Append(_comboHits)
               .Append(",\"hand\":[");
            var hand = p.hand.GetContents();
            for (int i = 0; i < hand.Count; i++)
            {
                if (i > 0) _sb.Append(',');
                _sb.Append('"').Append(Esc(hand[i].id)).Append('"');
            }
            _sb.Append("],\"stage\":[");
            AppendZoneIds(p.leftCenterStage, p.middleCenterStage, p.rightCenterStage, p.leftBackstage, p.rightBackstage);
            _sb.Append("]");
            _sb.Append(",\"hand_uids\":[").Append(string.Join(",", hand.Select(c => c.cardInstanceID))).Append(']');
            AppendPublicCardLists(p);
            _sb.Append("},");

            var o = p.opponent;
            _sb.Append("\"op\":{")
               .Append("\"lv\":").Append(o.level)
               .Append(",\"clk\":").Append(o.clock.size)
               .Append(",\"stk\":").Append(o.stock.size)
               .Append(",\"hnd\":").Append(o.hand.size)
               .Append(",\"dk\":").Append(o.deck.size)
               .Append(",\"wr\":").Append(o.waitingRoom.size)
               .Append(",\"mem\":").Append(o.memory.size)
               .Append(",\"clx\":").Append(o.climax.size)
               .Append(",\"stage\":[");
            AppendZoneIds(o.leftCenterStage, o.middleCenterStage, o.rightCenterStage, o.leftBackstage, o.rightBackstage);
            _sb.Append("]");
            AppendPublicCardLists(o);
            _sb.Append("},\"phase\":\"").Append(Esc(p.game.phase.ToString())).Append('"');
        }

        private void AppendIdArray(string key, IEnumerable<DeckCard> cards)
        {
            _sb.Append(",\"").Append(key).Append("\":[");
            bool first = true;
            if (cards != null)
            {
                foreach (var c in cards)
                {
                    if (!first) _sb.Append(',');
                    first = false;
                    _sb.Append('"').Append(c == null ? "" : Esc(c.id)).Append('"');
                }
            }
            _sb.Append(']');
        }

        private void AppendPublicCardLists(Player pl)
        {
            if (pl == player) _sb.Append(",\"scry_count\":").Append(pl.scryArea.size);
            AppendIdArray("trigger_cards", pl.trigger.GetContents());
            if (pl == player) {
                _sb.Append(",\"trigger_uids\":[").Append(string.Join(",",pl.trigger.GetContents().Select(c=>c.cardInstanceID))).Append(']');
                _sb.Append(",\"clx_uids\":[").Append(string.Join(",",pl.climax.GetContents().Select(c=>c.cardInstanceID))).Append(']');
            }
            AppendIdArray("wr_cards", pl.waitingRoom.GetContents());
            if (pl == player) _sb.Append(",\"wr_uids\":[").Append(string.Join(",",pl.waitingRoom.GetContents().Select(c=>c.cardInstanceID))).Append(']');
            AppendIdArray("clk_cards", pl.clock.GetContents());
            if (pl==player) _sb.Append(",\"clk_uids\":[").Append(string.Join(",",pl.clock.GetContents().Select(c=>c.cardInstanceID))).Append(']');
            AppendIdArray("lv_cards", pl.levelZone.GetContents());
            AppendIdArray("clx_cards", pl.climax.GetContents());
            AppendIdArray("mem_cards", pl.memory.GetContents().Where(c => c != null && c.faceUp));
            _sb.Append(",\"known_stock\":[");
            var stk = LegalStockTracker.Snapshot(pl.stock);
            for (int i = 0; i < stk.Count; i++)
            {
                if (i > 0) _sb.Append(',');
                if (stk[i] != null) _sb.Append('"').Append(Esc(stk[i])).Append('"');
                else _sb.Append("null");
            }
            _sb.Append("],\"stage_pos\":[");
            var slots = new[] { pl.leftCenterStage, pl.middleCenterStage, pl.rightCenterStage,
                                pl.leftBackstage, pl.rightBackstage };
            for (int i = 0; i < slots.Length; i++)
            {
                if (i > 0) _sb.Append(',');
                var c = slots[i]?.topCard;
                _sb.Append(c == null ? "null" : c.battlePosition == CardPosition.Stand ? "0" :
                           c.battlePosition == CardPosition.Rest ? "1" : "2");
            }
            _sb.Append("],\"stage_uids\":[");
            for (int i = 0; i < slots.Length; i++)
            {
                if (i > 0) _sb.Append(',');
                var c = slots[i]?.topCard;
                _sb.Append(c == null ? "null" : c.cardInstanceID.ToString());
            }
            _sb.Append("],\"stage_stats\":[");
            for (int i = 0; i < slots.Length; i++)
            {
                if (i > 0) _sb.Append(',');
                var c = slots[i]?.topCard;
                if (c == null) _sb.Append("null");
                else _sb.Append('[').Append(c.GetLevel()).Append(',').Append(c.GetPower())
                    .Append(',').Append(c.GetSoul()).Append(']');
            }
            _sb.Append("],\"stage_markers\":[");
            for (int i = 0; i < slots.Length; i++)
            {
                if (i > 0) _sb.Append(',');
                _sb.Append('[');
                bool first = true;
                var slot = slots[i];
                if (slot != null)
                foreach (var marker in slot.GetContents())
                {
                    if (marker == slot.topCard) continue;
                    if (!first) _sb.Append(',');
                    first = false;
                    if (marker != null && marker.faceUp) _sb.Append('"').Append(Esc(marker.id)).Append('"');
                    else _sb.Append("null");
                }
                _sb.Append(']');
            }
            _sb.Append(']');
        }

        private void AppendZoneIds(params CardZone[] zones)
        {
            for (int i = 0; i < zones.Length; i++)
            {
                if (i > 0) _sb.Append(',');
                var top = zones[i] == null ? null : zones[i].topCard;
                _sb.Append('"').Append(top == null ? "" : Esc(top.id)).Append('"');
            }
        }

        private void TraceMain(List<DeckCard> hand, List<int> playable, List<DeckCard> options, List<int> locations)
        {
            try
            {
                _sb.Length = 0;
                _sb.Append("{\"game\":").Append(Plugin.GameCount + 1)
                   .Append(",\"turn\":").Append(player.game.turnCounter)
                   .Append(",\"seat\":").Append(player.isPlayer2 ? 2 : 1)
                   .Append(",\"hand\":[");
                for (int i = 0; i < hand.Count; i++)
                {
                    if (i > 0) _sb.Append(',');
                    CardJson(hand[i], i);
                }
                _sb.Append("],\"playable\":[").Append(string.Join(",", playable)).Append("],\"offered\":[");
                for (int i = 0; i < options.Count; i++)
                {
                    if (i > 0) _sb.Append(',');
                    _sb.Append('[').Append(hand.IndexOf(options[i])).Append(',').Append(locations[i]).Append(']');
                }
                _sb.Append("],\"own\":");
                TraceMainZones(player);
                _sb.Append(",\"opp\":");
                TraceMainZones(player.opponent);
                _sb.Append('}');
                Plugin.Log("MAIN_STATE " + _sb);
            }
            catch (Exception e) { Plugin.Log("MAIN_STATE_FAIL " + e.Message); }
        }

        private void TraceMainZones(Player p)
        {
            _sb.Append("{\"level\":").Append(p.level).Append(",\"stock\":").Append(p.stock.size)
               .Append(",\"deck\":").Append(p.deck.size).Append(",\"hand_count\":").Append(p.hand.size)
               .Append(",\"memory_count\":").Append(p.memory.size);
            var zones = new[] { p.clock, p.levelZone, p.waitingRoom, p.climax, p.memory };
            var names = new[] { "clock", "level_cards", "waiting", "climax", "memory" };
            for (int i = 0; i < zones.Length; i++)
            {
                _sb.Append(",\"").Append(names[i]).Append("\":[");
                var cards = zones[i].GetContents().Where(c => zones[i] != p.memory || c.faceUp);
                _sb.Append(string.Join(",", cards.Select(c => "\"" + Esc(c.id) + "\""))).Append(']');
            }
            _sb.Append(",\"stage\":[");
            var stage = Slots(p);
            for (int i = 0; i < stage.Length; i++)
            {
                if (i > 0) _sb.Append(',');
                var card = stage[i]?.topCard;
                if (card == null) _sb.Append("null");
                else _sb.Append("{\"id\":\"").Append(Esc(card.id)).Append("\",\"pos\":")
                        .Append((int)card.battlePosition).Append(",\"markers\":").Append(stage[i].size - 1).Append('}');
            }
            _sb.Append("]}");
        }

        private string Request(string type, List<DeckCard> options, int amount, bool optional, string meta, int[] teacher,
                               List<int> actionSlots = null)
        {
            _sb.Length = 0;
            _sb.Append("{\"t\":\"").Append(type).Append("\",\"p\":").Append(player != null && player.isPlayer2 ? 2 : 1)
               .Append(",\"g\":").Append(Plugin.GameCount)
               .Append(",\"last\":\"").Append(Plugin.LastResult).Append('"')
               .Append(",\"amt\":").Append(amount)
               .Append(",\"opt\":").Append(optional ? 1 : 0)
               .Append(",\"meta\":\"").Append(Esc(meta)).Append('"')
               .Append(",\"teacher\":[");
            if (teacher != null)
            {
                for (int i = 0; i < teacher.Length; i++)
                {
                    if (i > 0) _sb.Append(',');
                    _sb.Append(teacher[i]);
                }
            }
            _sb.Append("],\"cards\":[");
            if (options != null)
            {
                for (int i = 0; i < options.Count; i++)
                {
                    if (i > 0) _sb.Append(',');
                    CardJson(options[i], i);
                }
            }
            _sb.Append("],");
            ZonesJson(player);
            _sb.Append(',');
            ArenaJson(options, actionSlots);
            _sb.Append('}');
            return _sb.ToString();
        }

        private void ArenaJson(List<DeckCard> options, List<int> actionSlots) =>
            ArenaJson(_sb, player, options, actionSlots);

        private static void ArenaJson(StringBuilder _sb, Player player, List<DeckCard> options, List<int> actionSlots)
        {
            var game = UnityEngine.Object.FindObjectOfType<GameManager>();
            var own = Slots(player);
            var opponents = Slots(player.opponent);
            _sb.Append("\"arena\":{\"ownTurn\":").Append(game != null && game.turnPlayer == player ? 1 : 0)
               .Append(",\"firstTurn\":").Append(game != null && game.firstTurn ? 1 : 0)
               .Append(",\"meKnown\":").Append(KnownClimaxes(player, true))
               .Append(",\"opKnown\":").Append(KnownClimaxes(player.opponent, false))
               .Append(",\"meColors\":").Append(ActiveColors(player))
               .Append(",\"opColors\":").Append(ActiveColors(player.opponent))
               .Append(",\"slots\":[");
            for (int i = 0; options != null && i < options.Count; i++)
            {
                if (i > 0) _sb.Append(',');
                _sb.Append(actionSlots == null
                    ? Array.FindIndex(own, s => s != null && s.topCard == options[i])
                    : actionSlots[i]);
            }
            _sb.Append("],\"facing\":[");
            for (int i = 0; i < own.Length; i++)
            {
                if (i > 0) _sb.Append(',');
                var facing = opponents[new[] { 2, 1, 0, 4, 3 }[i]]?.topCard;
                if (facing == null) _sb.Append("null");
                else _sb.Append('[').Append(facing.GetLevel()).Append(',').Append(facing.GetPower()).Append(']');
            }
            _sb.Append("]}");
        }

        private static int KnownClimaxes(Player p, bool own)
        {
            int n = 0;
            foreach (var z in new[] { p.clock, p.levelZone, p.waitingRoom, p.climax, p.memory })
                if (z != null)
                    foreach (var c in z.GetContents())
                        if (c.IsClimax() && (z != p.memory || c.faceUp)) n++;
            if (own)
                foreach (var c in p.hand.GetContents())
                    if (c.IsClimax()) n++;
            return n;
        }

        private static int ActiveColors(Player p)
        {
            int colors = 0;
            foreach (var z in new[] { p.clock, p.levelZone })
                if (z != null)
                    foreach (var c in z.GetContents())
                    {
                        int color = (int)c.GetColor();
                        if (color >= 0 && color < 4) colors |= 1 << color;
                    }
            return colors;
        }

        private int[] Ask(string type, List<DeckCard> options, int amount, bool optional, string meta, List<DeckCard> teacherCards)
        {
            int[] teacher = null;
            if (teacherCards != null)
            {
                teacher = new int[teacherCards.Count];
                for (int i = 0; i < teacherCards.Count; i++)
                {
                    var tc = teacherCards[i];
                    int idx = tc == null ? -1 : options.IndexOf(tc);
                    if (idx < 0 && tc != null && options != null)
                    {
                        for (int j = 0; j < options.Count; j++)
                        {
                            if (options[j] != null && options[j].cardInstanceID == tc.cardInstanceID) { idx = j; break; }
                        }
                        if (idx < 0)
                            Plugin.Log("TEACHER_MISS type=" + type + " card=" + tc.id + " inst=" + tc.cardInstanceID + " optCount=" + options.Count);
                    }
                    teacher[i] = idx;
                }
            }
            var reply = Plugin.Ask(Request(type, options, amount, optional, meta, teacher));
            return reply ?? teacher;
        }

        private int[] AskOne(string type, List<DeckCard> options, int amount, bool optional, string meta, DeckCard teacherCard)
        {
            List<DeckCard> t = null;
            if (teacherCard != null || Plugin.UseTeacher.Value)
            {
                t = new List<DeckCard>();
                if (teacherCard != null) t.Add(teacherCard);
            }
            return Ask(type, options, amount, optional, meta, t);
        }

        private static List<DeckCard> Pick(List<DeckCard> options, int[] idx, int amount)
        {
            var result = new List<DeckCard>();
            if (options == null || idx == null) return result;
            var used = new HashSet<int>();
            foreach (int i in idx)
            {
                if (i < 0 || i >= options.Count || used.Contains(i)) continue;
                used.Add(i);
                result.Add(options[i]);
                if (result.Count >= amount && amount > 0) break;
            }
            return result;
        }

        public int? AskSlotRemote(string type, DeckCard card, List<CardZone> choices, bool rested, int teacherIdx)
        {
            _sb.Length = 0;
            _sb.Append("{\"t\":\"").Append(type).Append("\",\"p\":").Append(player != null && player.isPlayer2 ? 2 : 1)
               .Append(",\"rest\":").Append(rested ? 1 : 0)
               .Append(",\"teacher\":[").Append(teacherIdx).Append("],\"slots\":[");
            for (int i = 0; i < choices.Count; i++)
            {
                if (i > 0) _sb.Append(',');
                _sb.Append('"').Append(Esc(choices[i] == null ? "" : choices[i].gameObject.name)).Append('"');
            }
            _sb.Append("],\"card\":");
            if (card != null) CardJson(card, 0); else _sb.Append("null");
            _sb.Append(',');
            ZonesJson(player);
            _sb.Append('}');
            var r = Plugin.Ask(_sb.ToString());
            return r != null && r.Length > 0 ? (int?)r[0] : null;
        }

        public int? AskEffectRemote(string type, DeckCard card, CardEffect effect, DeckCard other, int teacher)
        {
            _sb.Length = 0;
            _sb.Append("{\"t\":\"").Append(type).Append("\",\"p\":").Append(player != null && player.isPlayer2 ? 2 : 1)
               .Append(",\"teacher\":[").Append(teacher).Append("],\"card\":");
            if (card != null) CardJson(card, 0); else _sb.Append("null");
            _sb.Append(",\"other\":\"").Append(other == null ? "" : Esc(other.id)).Append('"');
            _sb.Append(",\"eff\":{");
            if (effect != null)
            {
                _sb.Append("\"text\":\"").Append(Esc(effect.text == null ? "" : effect.text.Substring(0, Math.Min(160, effect.text.Length))))
                   .Append("\",\"cat\":").Append((int)effect.category)
                   .Append(",\"num\":").Append(effect.number);
            }
            _sb.Append("},");
            ZonesJson(player);
            _sb.Append('}');
            var r = Plugin.Ask(_sb.ToString());
            return r != null && r.Length > 0 ? (int?)r[0] : null;
        }

        public int? AskEffectOrderRemote(List<GameManager.QueuedAction> actions, int teacher)
        {
            _sb.Length = 0;
            _sb.Append("{\"t\":\"effect_order\",\"p\":").Append(player != null && player.isPlayer2 ? 2 : 1)
               .Append(",\"teacher\":[").Append(teacher).Append("],\"actions\":[");
            for (int i = 0; i < actions.Count; i++)
            {
                if (i > 0) _sb.Append(',');
                var a = actions[i];
                _sb.Append("{\"i\":").Append(i)
                   .Append(",\"card\":\"").Append(a.card == null ? "" : Esc(a.card.id)).Append('"')
                   .Append(",\"type\":").Append((int)a.type).Append('}');
            }
            _sb.Append("],");
            ZonesJson(player);
            _sb.Append('}');
            var r = Plugin.Ask(_sb.ToString());
            return r != null && r.Length > 0 ? (int?)r[0] : null;
        }

        // ------------------------------------------------------------------
        // decisions
        // ------------------------------------------------------------------

        /// <summary>Ask the bridge which climax to play from hand (teacher = stock
        /// AIVersion6 choice). Returns null when the bridge is unavailable.</summary>
        public DeckCard ChooseClimaxRemote(Player p, DeckCard teacherCard)
        {
            var hand = new List<DeckCard>();
            foreach (var c in p.hand.GetContents()) if (c != null && c.IsClimax()) hand.Add(c);
            if (hand.Count < 2 || teacherCard == null) return null;
            int ti = hand.IndexOf(teacherCard);
            if (ti < 0) return null;
            var stage = p.GetCardsInLocation(GameLocation.Stage);
            _sb.Length = 0;
            _sb.Append("{\"t\":\"climax\",\"p\":").Append(p.isPlayer2 ? 2 : 1)
               .Append(",\"amt\":1,\"opt\":false,\"meta\":\"climax\",\"teacher\":[").Append(ti).Append("],\"cards\":[");
            for (int i = 0; i < hand.Count; i++)
            {
                int combos = 0;
                foreach (var sc in stage) if (sc != null && hand[i].IsComboWith(sc)) combos++;
                if (i > 0) _sb.Append(',');
                CardJson(hand[i], i, combos);
            }
            _sb.Append("],");
            ZonesJson(p);
            _sb.Append('}');
            var r = Plugin.Ask(_sb.ToString());
            if (r != null && r.Length > 0 && r[0] >= 0 && r[0] < hand.Count) return hand[r[0]];
            return null;
        }

        private bool Teach()
        {
            return Plugin.TeacherFor(player);
        }

        private int _comboHits;
        private HashSet<DeckCard> _lastClimax = new HashSet<DeckCard>();
        public int ComboHits => _comboHits;

        /// <summary>Counts climax-zone entries that combo with a card on our stage
        /// (i.e. the OnSpecificClimaxPlay / CxCombo synergy actually fired).</summary>
        private void TrackCombos(Player p)
        {
            var cur = p.climax.GetContents();
            if (cur.Count > 0 || _lastClimax.Count > 0)
            {
                var stage = p.GetCardsInLocation(GameLocation.Stage);
                foreach (var cx in cur)
                {
                    if (cx == null || _lastClimax.Contains(cx)) continue;
                    foreach (var sc in stage)
                    {
                        if (sc != null && cx.IsComboWith(sc)) { _comboHits++; break; }
                    }
                }
                _lastClimax = new HashSet<DeckCard>(cur);
            }
        }

        public override float PredictedClimaxRatio(Player who)
        {
            if (Plugin.RealClimaxRatio.Value && who != null && who.deck != null && who.deck.size > 0)
                return (float)who.deck.CountClimax() / (float)who.deck.size;
            return base.PredictedClimaxRatio(who);
        }

        private int[] IdxOf(List<DeckCard> options, DeckCard card)
        {
            int i = card == null || options == null ? -1 : options.IndexOf(card);
            return new[] { i };
        }

        private int[] AskIdx(string type, List<DeckCard> options, int amount, bool optional, string meta, int[] teacher)
        {
            var reply = Plugin.Ask(Request(type, options, amount, optional, meta, teacher));
            return reply ?? teacher;
        }

        private bool TeacherOnly(string kind)
        {
            if (Probe) ProbeDispatch.Reject(kind);
            if (Plugin.IsModelType(kind)) return false;
            if (UsesArena && Plugin.NativeProtocol.Value)
                NativeSession.Fallback(Plugin.GameCount + 1, Seat, kind, "teacher_unsupported");
            return true;
        }

        public override List<DeckCard> ChooseCardsToDiscardAtStart(List<DeckCard> options)
        {
            var snapshot = new List<DeckCard>(options);
            if (UsesArena && Plugin.NativeProtocol.Value && Plugin.IsolatedEpisode.Value && Plugin.MixedProbe.Value)
            {
                if (Probe) return MixedEvidence.Observe(player, Seat, "mulligan", -1, snapshot, ProbeList("mulligan", snapshot, snapshot.Count, true));
                NativeSession.Fallback(Plugin.GameCount + 1, Seat, "mulligan", "teacher_unsupported");
                return MixedEvidence.Observe(player, Seat, "mulligan", -1, snapshot, base.ChooseCardsToDiscardAtStart(options));
            }
            bool teach = Teach();
            if (!teach && TeacherOnly("mulligan")) return base.ChooseCardsToDiscardAtStart(options);
            var teacher = teach ? base.ChooseCardsToDiscardAtStart(options) : null;
            var r = Ask("mulligan", snapshot, 0, true, "", teacher);
            if (r == null) return base.ChooseCardsToDiscardAtStart(options);
            return Pick(snapshot, r, r.Length);
        }

        public override DeckCard ChooseCardToLevel(List<DeckCard> options)
        {
            if (UsesArena && Plugin.NativeProtocol.Value)
                return SemanticCardChoice("level", options, false, () => base.ChooseCardToLevel(options));
            if (!UsesArena) return base.ChooseCardToLevel(options);
            var snapshot = options.FindAll(card => !card.IsClimax());
            if (snapshot.Count == 0) snapshot = new List<DeckCard>(options);
            bool teach = Teach();
            if (snapshot.Count <= 1) return snapshot.FirstOrDefault();
            if (!teach && TeacherOnly("level"))
            {
                var fallback = base.ChooseCardToLevel(snapshot);
                return snapshot.Contains(fallback) ? fallback : snapshot[0];
            }
            var teacher = teach ? base.ChooseCardToLevel(snapshot) : null;
            if (teach && !snapshot.Contains(teacher)) teacher = snapshot[0];
            var r = AskIdx("level", snapshot, 1, false, "", teach ? IdxOf(snapshot, teacher) : null);
            if (r != null && r.Length > 0 && r[0] >= 0 && r[0] < snapshot.Count)
                return snapshot[r[0]];
            var choice = teach ? teacher : base.ChooseCardToLevel(snapshot);
            return snapshot.Contains(choice) ? choice : snapshot[0];
        }

        public override DeckCard ChooseCardToClock(List<DeckCard> options, bool clockPhase)
        {
            if (UsesArena && Plugin.NativeProtocol.Value && clockPhase)
                return SemanticCardChoice("clock", options, true, () => base.ChooseCardToClock(options, true));
            var snapshot = new List<DeckCard>(options);
            bool teach = Teach();
            if (!teach && TeacherOnly("clock")) return base.ChooseCardToClock(options, clockPhase);
            var teacher = teach ? base.ChooseCardToClock(options, clockPhase) : null;
            var r = AskIdx("clock", snapshot, 1, true, clockPhase ? "phase" : "cost", teach ? IdxOf(snapshot, teacher) : null);
            if (UsesArena && clockPhase && r != null && r.Length == 1 && r[0] == -1) return null;
            if (r == null || r.Length == 0) return teach ? teacher : base.ChooseCardToClock(options, clockPhase);
            return r[0] < 0 || r[0] >= snapshot.Count ? (teach ? teacher : base.ChooseCardToClock(options, clockPhase)) : snapshot[r[0]];
        }

        public override DeckCard ChooseCardToAddToHand(List<DeckCard> choices)
        {
            if (UsesArena && Plugin.NativeProtocol.Value && Plugin.MixedProbe.Value && Plugin.IsolatedEpisode.Value)
            {
                if (Probe) return MixedTransactions.Add(player, choices, ProbeList("add_hand", choices, 1, false).Single());
                NativeSession.Fallback(Plugin.GameCount + 1, Seat, "add_hand", "teacher_unsupported");
                var menu = new List<DeckCard>(choices);
                return MixedTransactions.Add(player, menu, base.ChooseCardToAddToHand(choices));
            }
            var snapshot = new List<DeckCard>(choices);
            bool teach = Teach();
            if (!teach && TeacherOnly("add_hand")) return base.ChooseCardToAddToHand(choices);
            var teacher = teach ? base.ChooseCardToAddToHand(choices) : null;
            var r = AskIdx("add_hand", snapshot, 1, false, "", teach ? IdxOf(snapshot, teacher) : null);
            if (r == null || r.Length == 0) return teach ? teacher : base.ChooseCardToAddToHand(choices);
            return r[0] < 0 || r[0] >= snapshot.Count ? (teach ? teacher : base.ChooseCardToAddToHand(choices)) : snapshot[r[0]];
        }

        public override List<DeckCard> ChooseCardsToDiscard(List<DeckCard> options, int amount)
        {
            var snapshot = new List<DeckCard>(options);
            if (UsesArena && Plugin.NativeProtocol.Value && Plugin.IsolatedEpisode.Value && Plugin.MixedProbe.Value)
            {
                if (Probe) return MixedEvidence.Observe(player, Seat, "discard", amount, snapshot, ProbeList("discard", snapshot, amount, false));
                NativeSession.Fallback(Plugin.GameCount + 1, Seat, "discard", "teacher_unsupported");
                return MixedEvidence.Observe(player, Seat, "discard", amount, snapshot, base.ChooseCardsToDiscard(options, amount));
            }
            bool teach = Teach();
            if (!teach && TeacherOnly("discard")) return base.ChooseCardsToDiscard(options, amount);
            var teacher = teach ? base.ChooseCardsToDiscard(options, amount) : null;
            var r = Ask("discard", snapshot, amount, false, "", teacher);
            return r == null ? base.ChooseCardsToDiscard(options, amount) : Pick(snapshot, r, amount);
        }

        public override List<DeckCard> ChooseCardsToRest(List<DeckCard> options, int amount)
        {
            if (Probe) return ProbeList("rest",options,amount,false);
            var snapshot = new List<DeckCard>(options);
            bool teach = Teach();
            if (!teach && TeacherOnly("rest")) return base.ChooseCardsToRest(options, amount);
            var teacher = teach ? base.ChooseCardsToRest(options, amount) : null;
            var r = Ask("rest", snapshot, amount, false, "", teacher);
            return r == null ? base.ChooseCardsToRest(options, amount) : Pick(snapshot, r, amount);
        }

        public override List<DeckCard> ChooseCardsToSacrifice(List<DeckCard> options, int amount)
        {
            var snapshot = new List<DeckCard>(options);
            if (NativeSync.Enabled && UsesArena && MixedTransactions.InTransaction)
            {
                var chosen = ProbeList("sacrifice", snapshot, amount, false);
                MixedTransactions.BindSacrifice(player, Seat, amount, snapshot, chosen);
                return chosen;
            }
            bool teach = Teach();
            if (!teach && TeacherOnly("sacrifice")) return base.ChooseCardsToSacrifice(options, amount);
            var teacher = teach ? base.ChooseCardsToSacrifice(options, amount) : null;
            var r = Ask("sacrifice", snapshot, amount, false, "", teacher);
            return r == null ? base.ChooseCardsToSacrifice(options, amount) : Pick(snapshot, r, amount);
        }

        public override void ChooseEffectTargets(List<DeckCard> options, AIChoiceSettings settings, bool optional, int amount, DeckCard effectOwner)
        {
            try
            {
                if (NativeSync.Enabled && UsesArena && amount == 1 && effectOwner != null && MixedTransactions.InEffectBody)
                {
                    SyncTarget(effectOwner, new List<DeckCard>(options), optional);
                    return;
                }
                if (ChooseRevokeFixtureTarget(effectOwner, options)
                    || NativeActSettlement.ChooseBrdFixtureTarget(effectOwner, options, player)
                    || NativeActSettlement.ChooseStsFixtureTarget(effectOwner, options, player, amount)) return;
                ChooseEffectTargetsCore(options, settings, optional, amount, effectOwner);
            }
            finally
            {
                NativeActSettlement.ObserveRecoveryChoice(effectOwner, options, player, amount);
                NativeActSettlement.ObserveExtendedChoice(effectOwner, options, player);
            }
        }

        private void ChooseEffectTargetsCore(List<DeckCard> options, AIChoiceSettings settings, bool optional,
                                             int amount, DeckCard effectOwner)
        {
            var snapshot = new List<DeckCard>(options);
            bool teach = Teach();
            if (UsesArena && Plugin.NativeProtocol.Value && Plugin.MixedProbe.Value && Plugin.IsolatedEpisode.Value)
            {
                if (Probe)
                {
                    var picked=ProbeList("target",snapshot,amount,optional);
                    MixedWindows.Target(player,snapshot,optional,amount,effectOwner,()=>{
                        player.ClearSelectedCards();
                        foreach(var card in picked) player.selectedCards.Add(card);
                    });
                    return;
                }
                NativeSession.Fallback(Plugin.GameCount + 1, Seat, "target", "teacher_unsupported");
                MixedWindows.Target(player, snapshot, optional, amount, effectOwner,
                    () => base.ChooseEffectTargets(options, settings, optional, amount, effectOwner));
                return;
            }
            if (!teach && TeacherOnly("target"))
            {
                base.ChooseEffectTargets(options, settings, optional, amount, effectOwner);
                return;
            }
            List<DeckCard> teacher = null;
            if (teach)
            {
                base.ChooseEffectTargets(options, settings, optional, amount, effectOwner);
                teacher = new List<DeckCard>(player.selectedCards);
            }
            string meta = settings == null ? "null" : settings.context.ToString();
            var r = Ask("target", snapshot, amount, optional, meta, teacher);
            if (r == null)
            {
                base.ChooseEffectTargets(options, settings, optional, amount, effectOwner);
                return;
            }
            var chosen = Pick(snapshot, r, amount);
            player.ClearSelectedCards();
            foreach (var c in chosen) player.selectedCards.Add(c);
        }

        public override bool AnswerYesNoQuestion(DeckCard card, AIChoiceSettings choiceSettings, List<DeckCard> targets, CardEffect effect)
        {
            if (NativeSync.Enabled && UsesArena) return SyncBinary(card, effect, "question");
            bool teach = Teach();
            if (!teach && TeacherOnly("yesno")) return base.AnswerYesNoQuestion(card, choiceSettings, targets, effect);
            bool teacher = teach && base.AnswerYesNoQuestion(card, choiceSettings, targets, effect);
            var opts = targets ?? new List<DeckCard>();
            var r = AskIdx("yesno", opts, 1, false, card == null ? "" : card.id, teach ? new[] { teacher ? 1 : 0 } : null);
            if (r == null) return base.AnswerYesNoQuestion(card, choiceSettings, targets, effect);
            return r.Length > 0 && r[0] != 0;
        }

        public override int AnswerMultipleChoiceQuestion(DeckCard card, AIChoiceSettings choiceSettings, List<DeckCard> targets, CardEffect effect, int choiceCount)
        {
            if (Probe) return ProbeIndex("multi",Enumerable.Range(1,choiceCount).Select(i=>new NativeAction {Kind="choose",Target=card,SearchToken=i}).ToList(),false,
                "{\"uid\":"+card.cardInstanceID+",\"lines\":["+string.Join(",",effect.lines.Select(ReplayTrace.Q))+"]}");
            bool teach = Teach();
            if (!teach && TeacherOnly("multi")) return base.AnswerMultipleChoiceQuestion(card, choiceSettings, targets, effect, choiceCount);
            int teacher = teach ? base.AnswerMultipleChoiceQuestion(card, choiceSettings, targets, effect, choiceCount) : 0;
            var r = AskIdx("multi", null, choiceCount, false, card == null ? "" : card.id, teach ? new[] { teacher } : null);
            if (r == null || r.Length == 0) return base.AnswerMultipleChoiceQuestion(card, choiceSettings, targets, effect, choiceCount);
            return Mathf.Clamp(r[0], 0, Mathf.Max(0, choiceCount - 1));
        }

        public override CardZone ChooseSlotToPlaceCard(DeckCard card, List<CardZone> choices, bool rested)
        {
            bool teach = Teach();
            if (Probe)
            {
                var slots=Slots(player);
                var actions=choices.Select(z=>new NativeAction {Kind="place",Card=card,Slot=Array.IndexOf(slots,z)}).ToList();
                if (actions.Any(x=>x.Slot<0)) throw NativeSync.Fail("invalid slot");
                return MixedWindows.ExpectSlot(card,choices[ProbeIndex("slot_place",actions)],ProbeDispatch.Last);
            }
            if (!teach && TeacherOnly("slot_place")) return base.ChooseSlotToPlaceCard(card, choices, rested);
            var teacher = teach ? base.ChooseSlotToPlaceCard(card, choices, rested) : null;
            int ti = teacher == null ? -1 : choices.IndexOf(teacher);
            var r = AskSlotRemote("slot_place", card, choices, rested, ti);
            if (r == null) return base.ChooseSlotToPlaceCard(card, choices, rested);
            int idx = r.Value;
            return idx < 0 || idx >= choices.Count ? base.ChooseSlotToPlaceCard(card, choices, rested) : choices[idx];
        }

        public override CardZone ChooseSlotToMoveCard(DeckCard card, List<CardZone> choices)
        {
            if (Probe) return choices[ProbeIndex("slot_move",choices.Select(z=>new NativeAction {Kind="place",Card=card,Slot=Array.IndexOf(Slots(player),z)}).ToList())];
            bool teach = Teach();
            if (!teach && TeacherOnly("slot_move")) return base.ChooseSlotToMoveCard(card, choices);
            var teacher = teach ? base.ChooseSlotToMoveCard(card, choices) : null;
            int ti = teacher == null ? -1 : choices.IndexOf(teacher);
            var r = AskSlotRemote("slot_move", card, choices, false, ti);
            if (r == null) return base.ChooseSlotToMoveCard(card, choices);
            int idx = r.Value;
            return idx < 0 || idx >= choices.Count ? base.ChooseSlotToMoveCard(card, choices) : choices[idx];
        }

        public override bool ShouldUseAutoEffect(DeckCard card, CardEffect effect, AIChoiceSettings choiceSettings, DeckCard otherCard = null)
        {
            if (NativeSync.Enabled && UsesArena) return SyncBinary(card, effect, "auto");
            if (UsesArena && Plugin.NativeProtocol.Value && Plugin.MixedProbe.Value && Plugin.IsolatedEpisode.Value)
            {
                NativeSession.Fallback(Plugin.GameCount + 1, Seat, "use_effect", "teacher_unsupported");
                return MixedTransactions.Use(player, card, effect, base.ShouldUseAutoEffect(card, effect, choiceSettings, otherCard));
            }
            bool teach = Teach();
            if (!teach && TeacherOnly("use_effect"))
                return NativeActSettlement.ObserveBrdPaymentAnswer(card, effect, choiceSettings,
                    base.ShouldUseAutoEffect(card, effect, choiceSettings, otherCard));
            bool teacher = teach && base.ShouldUseAutoEffect(card, effect, choiceSettings, otherCard);
            var r = AskEffectRemote("use_effect", card, effect, otherCard, teacher ? 1 : 0);
            bool answer = r == null ? base.ShouldUseAutoEffect(card, effect, choiceSettings, otherCard) : r.Value != 0;
            return NativeActSettlement.ObserveBrdPaymentAnswer(card, effect, choiceSettings, answer);
        }

        public override bool ShouldUseEncore(DeckCard card, CardEffect effect)
        {
            if (Probe) return ProbeIndex("encore",new List<NativeAction>{Skip(),new NativeAction {Kind="choose",Target=card}},true)==1;
            bool teach = Teach();
            if (!teach && TeacherOnly("encore")) return base.ShouldUseEncore(card, effect);
            bool teacher = teach && base.ShouldUseEncore(card, effect);
            var r = AskEffectRemote("encore", card, effect, null, teacher ? 1 : 0);
            return r == null ? base.ShouldUseEncore(card, effect) : r.Value != 0;
        }

        public override bool ScryQuestion(DeckCard card)
        {
            // Isolated policy only. Keep the physically observed sole card on top.
            if (card == null && UsesArena && Plugin.NativeProtocol.Value && Plugin.MixedProbe.Value
                && Plugin.IsolatedEpisode.Value && MixedWindows.KeepSoleCard(player))
            {
                return ProbeIndex("scry",new List<NativeAction> { Skip() },true)!=0;
            }
            bool teach = Teach();
            if (Probe)
            {
                if(card==null) throw NativeSync.Fail("missing scry card");
                return ProbeIndex("scry",new List<NativeAction> { Skip(), new NativeAction{Kind="choose",Target=card} },true)==1;
            }
            if (!teach && TeacherOnly("scry")) return base.ScryQuestion(card);
            bool teacher = teach && base.ScryQuestion(card);
            var r = AskEffectRemote("scry", card, null, null, teacher ? 1 : 0);
            return r == null ? base.ScryQuestion(card) : r.Value != 0;
        }

        public override GameManager.QueuedAction ChooseEffectToResolveFirst(List<GameManager.QueuedAction> actions)
        {
            if (UsesArena && Plugin.NativeProtocol.Value && Plugin.MixedProbe.Value && Plugin.IsolatedEpisode.Value)
            {
                if (Probe)
                {
                    var opts=actions.Select((q,i)=>new NativeAction { Kind="choose",Target=q.card,SearchToken=i+1 }).ToList();
                    return MixedTransactions.Order(player, actions, actions[ProbeIndex("effect_order",opts,false,MixedTransactions.Details(actions))]);
                }
                NativeSession.Fallback(Plugin.GameCount + 1, Seat, "effect_order", "teacher_unsupported");
                var menu = new List<GameManager.QueuedAction>(actions);
                return MixedTransactions.Order(player, menu, base.ChooseEffectToResolveFirst(actions));
            }
            bool teach = Teach();
            if (!teach && TeacherOnly("effect_order")) return base.ChooseEffectToResolveFirst(actions);
            var teacher = teach ? base.ChooseEffectToResolveFirst(actions) : null;
            int ti = teacher == null ? -1 : actions.IndexOf(teacher);
            var r = AskEffectOrderRemote(actions, ti);
            if (r == null) return base.ChooseEffectToResolveFirst(actions);
            int idx = r.Value;
            return idx < 0 || idx >= actions.Count ? base.ChooseEffectToResolveFirst(actions) : actions[idx];
        }
    }
}
