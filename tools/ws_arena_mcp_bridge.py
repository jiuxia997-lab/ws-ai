"""WS-AI <-> ws-arena.top Official MCP Seat Bridge.

Connects a trained WS-AI checkpoint (default: active benchmark R141_v2_P1, also supports ArenaNetV3)
to the official Streamable HTTP MCP seat endpoint at https://ws-arena.top/api/mcp.

Usage:
  1. Play against a human via Official MCP Seat (/play?mode=practice&bot=mcp):
       python tools/ws_arena_mcp_bridge.py --seat-code "<SEAT_CODE>"

  2. Practice against ws-arena.top built-in Greedy AI (e.g. xingta vs xingta):
       python tools/ws_arena_mcp_bridge.py --practice-vs-greedy --deck xingta --opp-deck xingta
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTHONUTF8", "1")
torch.set_num_threads(1)

REPO = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = Path(r"D:\temp\ws-d11-native-9bfda18\r141\ppo_from_C1\r139_v2_P1.pt")
MCP_URL = "https://ws-arena.top/api/mcp"
MCP_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
    "User-Agent": "ws-ai-mcp-bridge/1.0",
}

sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards as ws_cards  # noqa: E402
from state import STAGE_ORDER  # noqa: E402

COLOR_MAP = {"Y": 0, "G": 1, "R": 2, "B": 3}
CAT_MAP = {"C": "H", "E": "E", "X": "C"}  # ws-arena: C=Character, E=Event, X=Climax -> features: H/E/C
ATK_MODE_MAP = {"front": "frontal", "frontal": "frontal", "side": "side", "direct": "direct"}
MOVE_ID_RE = re.compile(r"^move:(\d+)>(\d+)$")


class WSArenaMCPClient:
    """Minimal dependency-free Streamable HTTP MCP client for https://ws-arena.top/api/mcp."""

    def __init__(self, url: str = MCP_URL, timeout: int = 35):
        self.url = url
        self.timeout = timeout
        self._rid = 0

    def _post(self, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.url, data=data, headers=MCP_HEADERS, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def initialize(self) -> dict:
        self._rid += 1
        return self._post({
            "jsonrpc": "2.0",
            "id": self._rid,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "ws-ai-mcp-bridge", "version": "1.0"},
            },
        })

    def call(self, name: str, arguments: dict) -> dict | str:
        self._rid += 1
        res = self._post({
            "jsonrpc": "2.0",
            "id": self._rid,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        })
        if "error" in res:
            raise RuntimeError(f"MCP error on {name}: {res['error']}")
        content = (res.get("result") or {}).get("content") or []
        txt = content[0].get("text", "") if content else ""
        if txt.startswith("{") or txt.startswith("["):
            return json.loads(txt)
        return txt


def load_deck_map_for_ws_arena(deck_spec: str) -> tuple[str, dict[str, int]]:
    """Load a local 50-card deck file (by name in decks/ch07 or path) into ws-arena internal IDs."""
    p = Path(deck_spec)
    if not p.is_file():
        p = REPO / "decks" / "ch07" / f"{deck_spec}.txt"
    if not p.is_file():
        raise FileNotFoundError(f"Deck not found: {deck_spec}")
    lines = [l.strip().replace("/", "-") for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(lines) != 50:
        raise ValueError(f"Deck {p} has {len(lines)} cards (expected 50)")
    return p.stem, dict(Counter(lines))


class WSArenaPolicyAgent:
    """Translates ws-arena.top obs/decision into ArenaNetV2/V3 encode_decision + policy_distribution."""

    def __init__(self, ckpt_path: Path, *, greedy: bool = True, seed: int = 15001):
        self.ckpt_path = ckpt_path
        ckpt = a.load_checkpoint(ckpt_path)
        self.model = a.build_model_from_checkpoint(ckpt).eval().requires_grad_(False)
        self.greedy = greedy
        self.rng = torch.Generator().manual_seed(seed)
        self.card_cache: dict[str, dict] = {}
        self.card_db = None
        game_root = Path(os.environ.get("WS_GAME_ROOT", r"D:\CyberWS CH-0.7"))
        cards_dir = game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards"
        if cards_dir.is_dir():
            try:
                self.card_db = ws_cards.CardDB(cards_dir)
            except Exception:
                self.card_db = None
        self.action_encoding = getattr(self.model, "action_encoding", a.ACTION_ENCODING_VERSION)
        self.feature_schema = getattr(self.model, "feature_schema_version", a.FEATURE_SCHEMA_V2)
        self.turn_main_actions = 0
        self.turn_stage_moves = 0
        self.last_turn_seen = -1
        self.last_main_move = None
        self.decision_counts = Counter()

    def update_card_cache(self, cards_payload: dict | None):
        if isinstance(cards_payload, dict):
            self.card_cache.update(cards_payload)

    def _canon_id(self, raw_id: str | None) -> str:
        if not raw_id:
            return ""
        info = self.card_cache.get(raw_id) or {}
        if info.get("number"):
            return str(info["number"])
        return raw_id.replace("-", "/", 1) if "/" not in raw_id and "-" in raw_id else raw_id

    def _card_json(self, raw_id: str | None, *, stage_entry: dict | None = None, idx: int = 0,
                   mode: str | None = None, slot_name: str | None = None) -> dict:
        info = self.card_cache.get(raw_id or "") or {}
        cid = self._canon_id(raw_id)
        db_card = self.card_db.get(cid) if (self.card_db is not None and cid) else None
        on_stage = stage_entry is not None
        st_state = (stage_entry or {}).get("state", "stand")
        lv = stage_entry.get("level") if on_stage and stage_entry.get("level") is not None else info.get("level", db_card.level if db_card else 0)
        pw = stage_entry.get("power") if on_stage and stage_entry.get("power") is not None else info.get("power", db_card.power if db_card else 0)
        so = stage_entry.get("soul") if on_stage and stage_entry.get("soul") is not None else info.get("soul", db_card.soul if db_card else 0)
        co = info.get("cost", db_card.cost if db_card else 0)
        col_str = str(info.get("color") or (db_card.color if db_card else ""))[:1].upper()
        if info.get("type"):
            cat_str = CAT_MAP.get(str(info["type"])[:1].upper(), "H")
        elif db_card is not None:
            cat_str = {"Character": "H", "Event": "E", "Climax": "C"}.get(db_card.cat, "H")
        else:
            cat_str = "H"
        traits = info.get("traits") or (list(db_card.traits) if db_card else [])
        d = {
            "i": idx,
            "id": cid,
            "lv": int(lv or 0),
            "co": int(co or 0),
            "pw": int(pw or 0),
            "so": int(so or 0),
            "col": COLOR_MAP.get(col_str, 4),
            "cat": cat_str,
            "tr": "|".join(traits),
            "st": on_stage,
            "pos": 1 if st_state == "stand" else 0,
            "rest": st_state != "stand",
            "fa": 1,
            "cb": 0,
        }
        if mode is not None:
            d["mode"] = mode
        if slot_name is not None:
            d["slot"] = slot_name
        return d

    def _is_climax_id(self, raw_id: str | None) -> bool:
        info = self.card_cache.get(raw_id or "") or {}
        return str(info.get("type", "")).upper() == "X"

    def _player_snapshot(self, pl: dict, own: bool) -> tuple[dict, int, set[str]]:
        stage = pl.get("stage") or [None] * 5
        stage_ids = [self._canon_id(s["card"]["id"]) if isinstance(s, dict) and s.get("card") else "" for s in stage[:5]]
        while len(stage_ids) < 5:
            stage_ids.append("")
        snap = {
            "lv": len(pl.get("level") or []),
            "clk": len(pl.get("clock") or []),
            "stk": int(pl.get("stock") or 0),
            "hnd": int(pl.get("handCount") if pl.get("handCount") is not None else len(pl.get("hand") or [])),
            "dk": int(pl.get("deck") or 0),
            "wr": len(pl.get("wr") or []),
            "mem": len(pl.get("memory") or []),
            "clx": 1 if pl.get("climax") else 0,
            "stage": stage_ids,
        }
        pub_cards = list(pl.get("level") or []) + list(pl.get("clock") or []) + list(pl.get("wr") or []) + list(pl.get("memory") or [])
        if pl.get("climax"):
            pub_cards.append(pl["climax"])
        if own:
            pub_cards += list(pl.get("hand") or [])
        known_cx = sum(1 for c in pub_cards if isinstance(c, dict) and self._is_climax_id(c.get("id")))
        colors = set()
        for c in list(pl.get("level") or []) + list(pl.get("clock") or []):
            if isinstance(c, dict):
                col = str((self.card_cache.get(c.get("id") or "") or {}).get("color", ""))[:1].upper()
                if col in COLOR_MAP:
                    colors.add(col)
        return snap, known_cx, colors

    def _score_actions(self, obs: dict, req: dict, actions: list[a.Action]) -> tuple[int, float, float, torch.Tensor]:
        seat = int(obs.get("seat", 1))
        me_pl = obs["players"][seat]
        op_pl = obs["players"][1 - seat]
        me_snap, known_me, col_me = self._player_snapshot(me_pl, own=True)
        op_snap, known_op, col_op = self._player_snapshot(op_pl, own=False)

        op_stage = op_pl.get("stage") or [None] * 5
        facing = []
        for idx in range(5):
            if idx < 3:
                opp_s = op_stage[2 - idx] if (2 - idx) < len(op_stage) else None
                if isinstance(opp_s, dict) and opp_s.get("card"):
                    facing.append((int(opp_s.get("level") or 0), int(opp_s.get("power") or 0)))
                else:
                    facing.append(None)
            else:
                facing.append(None)

        me_stage = me_pl.get("stage") or [None] * 5
        stage_uids = {
            STAGE_ORDER[i]: (me_stage[i]["card"].get("u") if i < len(me_stage) and isinstance(me_stage[i], dict) and me_stage[i].get("card") else None)
            for i in range(5)
        }
        turn_no = int(obs.get("turn") or 0)
        rev_flags = [
            a.is_reverse_of_last_move(act, self.last_main_move, turn_no, seat, stage_uids)
            for act in actions
        ]

        state, cands = a.encode_decision(
            req, actions, me_snap, op_snap,
            own_turn=(int(obs.get("active", seat)) == seat),
            first_turn=bool(obs.get("firstTurn", False)),
            known=(known_me, known_op),
            colors=[col_me, col_op],
            facing=facing,
            action_encoding=self.action_encoding,
            feature_schema_version=self.feature_schema,
            main_actions_this_turn=self.turn_main_actions,
            stage_moves_this_turn=self.turn_stage_moves,
            reverse_flags=rev_flags,
        )
        card_ids = torch.tensor(
            [self.model.card_lookup.get((act.card or {}).get("id"), 0) for act in actions],
            dtype=torch.long,
        )
        cats = torch.tensor([a.action_categories(req["t"], actions)], dtype=torch.long)
        mask = torch.ones((1, len(actions)), dtype=torch.bool)
        yn_v1 = None
        if req["t"] == "yesno" and getattr(self.model, "yesno_mode", "off") != "off":
            yn_vec = req.get("_yn_v1") or a.yn.UNKNOWN
            yn_v1 = a.yn.batch([yn_vec])
        with torch.inference_mode():
            logp, _, _, val = self.model.policy_distribution(
                state.unsqueeze(0), cands.unsqueeze(0), card_ids.unsqueeze(0),
                categories=cats, mask=mask, category_mix_eps=0.0, yesno_v1=yn_v1,
            )
        probs = logp[0].exp()
        if self.greedy:
            idx = int(logp[0].argmax().item())
        else:
            idx = int(torch.multinomial(probs, 1, generator=self.rng).item())
        return idx, float(probs[idx].item()), float(val[0].item()), probs

    def _mulligan(self, opts: list[dict]) -> list[str]:
        """Standard WS mulligan: keep Lv0 characters (+ 1 Climax if we have Lv0s), drop Lv1+/Events/extra CX."""
        kept_cx = False
        has_lv0 = any(
            (self.card_cache.get((o.get("card") or {}).get("id") or "") or {}).get("type") == "C"
            and int((self.card_cache.get((o.get("card") or {}).get("id") or "") or {}).get("level") or 0) == 0
            for o in opts
        )
        drop = []
        for o in opts:
            cid = (o.get("card") or {}).get("id") or ""
            info = self.card_cache.get(cid) or {}
            ctype = str(info.get("type", "C")).upper()
            lv = int(info.get("level") or 0)
            if ctype == "C" and lv == 0:
                continue
            if ctype == "X" and has_lv0 and not kept_cx:
                kept_cx = True
                continue
            drop.append(o["id"])
        return drop

    def _is_support_card(self, raw_id: str | None) -> bool:
        info = self.card_cache.get(raw_id or "") or {}
        txt = str(info.get("text") or "")
        # Cards with on-attack triggers MUST go front row, never back row
        if any(k in txt for k in ("攻击时", "アタック時", "正面攻击")):
            return False
        # Only true assist/support/brainstorm/back-row cards belong in back row
        return any(k in txt for k in ("应援", "応援", "支援", "后列", "後列", "集中"))

    def _collapse_play_slots(self, opts: list[dict], me_stage: list, op_stage: list, first_turn: bool) -> list[dict]:
        """Match training-time placement_mode=1: 1 best slot per hand card, never stomp standing higher-lv cards."""
        other_opts = [o for o in opts if o.get("type") != "play"]
        by_u: dict[int, list[dict]] = {}
        for o in opts:
            if o.get("type") == "play":
                u = int((o.get("card") or {}).get("u") or 0)
                by_u.setdefault(u, []).append(o)

        empty_front = [i for i in (0, 1, 2) if not me_stage[i]]
        empty_back = [i for i in (3, 4) if not me_stage[i]]
        front_count = 3 - len(empty_front)

        selected_plays = []
        for u, s_opts in by_u.items():
            cid = (s_opts[0].get("card") or {}).get("id")
            info = self.card_cache.get(cid or "") or {}
            c_lv = int(info.get("level") or 0)
            c_pw = int(info.get("power") or 0)
            is_sup = self._is_support_card(cid)

            slot_map = {int(o.get("slot", 0)): o for o in s_opts}
            chosen = None

            # Turn 1 first player can only attack once: put extra characters in back row
            if first_turn and front_count >= 1:
                for sl in empty_back:
                    if sl in slot_map:
                        chosen = slot_map[sl]
                        break
                if chosen is None:
                    continue  # Don't overplay or flood front row on first turn!
            elif is_sup:
                for sl in empty_back + empty_front:
                    if sl in slot_map:
                        chosen = slot_map[sl]
                        break
            else:
                # Attacker: prefer empty front slot (bonus if facing empty or beatable opp)
                if empty_front:
                    best_sl = max(
                        (sl for sl in empty_front if sl in slot_map),
                        key=lambda sl: (
                            1 if (op_stage[2 - sl] and c_pw >= int((op_stage[2 - sl] or {}).get("power") or 0)) else 0,
                            1 if not op_stage[2 - sl] else 0,
                            -sl,
                        ),
                        default=None,
                    )
                    if best_sl is not None:
                        chosen = slot_map[best_sl]
                if chosen is None:
                    for sl in empty_back:
                        if sl in slot_map:
                            chosen = slot_map[sl]
                            break
                # Only allow overplay if front is full AND new card is strictly stronger than weakest front slot
                if chosen is None and not empty_front:
                    weakest = min(
                        (sl for sl in (0, 1, 2) if sl in slot_map and isinstance(me_stage[sl], dict)),
                        key=lambda sl: (int(me_stage[sl].get("level") or 0), int(me_stage[sl].get("power") or 0)),
                        default=None,
                    )
                    if weakest is not None:
                        w_lv = int(me_stage[weakest].get("level") or 0)
                        w_pw = int(me_stage[weakest].get("power") or 0)
                        if (c_lv > w_lv) or (c_lv == w_lv and c_pw >= w_pw + 2000):
                            chosen = slot_map[weakest]

            if chosen is not None:
                selected_plays.append(chosen)

        return selected_plays + other_opts

    def _infer_yesno_v1(self, obs: dict, seat: int, msg: str, opts: list[dict]) -> tuple[int, ...]:
        """Best-effort parse of ws-arena.top Chinese pay/yesno prompt into validated 16-dim yesno_v1 vector."""
        me_pl = obs["players"][seat]
        stock = min(int(me_pl.get("stock") or 0), 100)
        hand = min(int(me_pl.get("handCount") if me_pl.get("handCount") is not None else len(me_pl.get("hand") or [])), 100)
        stage_n = sum(1 for s in (me_pl.get("stage") or [])[:5] if isinstance(s, dict) and s.get("card"))
        lv = min(len(me_pl.get("level") or []), 3)
        clk = min(len(me_pl.get("clock") or []), 6)
        txt = msg + " " + " ".join(str(o.get("text") or o.get("label") or "") for o in opts)
        m_stk = re.search(r"(\d+)\s*库存", txt)
        sp_stk = int(m_stk.group(1)) if m_stk else 0
        sp_dis = 1 if ("弃" in txt or "手牌" in txt and "休息室" in txt) else 0
        sp_sac = 1 if (not sp_dis and "舞台" in txt and ("休息室" in txt or "回忆" in txt)) else 0
        sp_clk = 1 if (not sp_dis and not sp_sac and "时计" in txt) else 0
        if sp_dis + sp_sac + sp_clk != 1:
            return a.yn.UNKNOWN
        if "检索" in txt or "牌库" in txt and "加入手牌" in txt:
            g_cond, g_sel, g_rec, g_sea, look = 0, 0, 0, 1, 0
        elif "休息室" in txt and "加入手牌" in txt:
            g_cond, g_sel, g_rec, g_sea, look = 0, 0, 1, 0, 0
        elif "查看" in txt:
            m_lk = re.search(r"查看[^0-9]*(\d+)", txt)
            g_cond, g_sel, g_rec, g_sea, look = 0, 1, 0, 0, min(int(m_lk.group(1)) if m_lk else 3, 9)
        else:
            g_cond, g_sel, g_rec, g_sea, look = 1, 0, 0, 0, 1
        vec = (1, stock, hand, stage_n, lv, clk, sp_stk, sp_dis, sp_sac, sp_clk, g_cond, g_sel, g_rec, g_sea, look, 0)
        try:
            return a.yn.validate(vec)
        except Exception:
            return a.yn.UNKNOWN

    def decide(self, st: dict) -> tuple[list[str], str]:
        """Return (choices, concise_log_str) for the current MCP decision."""
        self.update_card_cache(st.get("cards"))
        obs = st.get("obs") or {}
        dec = st.get("decision") or {}
        opts = dec.get("options") or []
        sel = dec.get("select") or {}
        lo = int(sel.get("min", 0))
        hi = int(sel.get("max", len(opts)))
        method = dec.get("method", "")
        kind = dec.get("kind")
        phase = dec.get("phase") or obs.get("phase", "")
        turn_no = int(obs.get("turn") or 0)
        seat = int(obs.get("seat", 1))

        if turn_no != self.last_turn_seen:
            self.last_turn_seen = turn_no
            self.turn_main_actions = 0
            self.turn_stage_moves = 0
            self.last_main_move = None

        if not opts:
            return [], f"{method}: empty options -> []"

        # 1. Mulligan
        if method == "mulligan":
            self.decision_counts["mulligan"] += 1
            drop = self._mulligan(opts)[:hi]
            return drop, f"mulligan drop {len(drop)}/{len(opts)}"

        # 2. Clock phase (with direct lethal guard at Lv3-6)
        if method == "clock":
            self.decision_counts["clock"] += 1
            me_pl = obs["players"][seat]
            pass_opt = next((o for o in opts if o.get("type") == "pass"), None)
            if len(me_pl.get("level") or []) >= 3 and len(me_pl.get("clock") or []) >= 6 and pass_opt:
                return [pass_opt["id"]], "clock -> PASS (lethal guard Lv3-6)"
            actions = []
            for i, o in enumerate(opts):
                if o.get("type") == "pass":
                    actions.append(a.Action(o["id"], skip=True, kind="skip", amount=0))
                else:
                    cid = (o.get("card") or {}).get("id")
                    actions.append(a.Action(o["id"], self._card_json(cid, idx=i), kind="clock"))
            idx, prob, val, _ = self._score_actions(obs, {"t": "clock", "opt": 1, "amt": 1}, actions)
            return [actions[idx].answer], f"clock -> {opts[idx].get('label', actions[idx].answer)} (p={prob:.2f}, V={val:+.2f})"

        # 3. Level-up choice
        if method == "levelUp":
            self.decision_counts["levelUp"] += 1
            actions = [
                a.Action(o["id"], self._card_json((o.get("card") or {}).get("id"), idx=i), kind="level")
                for i, o in enumerate(opts)
            ]
            idx, prob, val, _ = self._score_actions(obs, {"t": "level", "opt": 0, "amt": 1}, actions)
            return [actions[idx].answer], f"levelUp -> {opts[idx].get('label')} (p={prob:.2f}, V={val:+.2f})"

        # 4. Climax phase
        if method == "climax":
            self.decision_counts["climax"] += 1
            actions = []
            for i, o in enumerate(opts):
                if o.get("type") in ("pass", "end"):
                    actions.append(a.Action(o["id"], skip=True, kind="skip", amount=0))
                else:
                    actions.append(a.Action(o["id"], self._card_json((o.get("card") or {}).get("id"), idx=i), kind="climax_play"))
            idx, prob, val, _ = self._score_actions(obs, {"t": "climax_play", "opt": 1, "amt": 1}, actions)
            return [actions[idx].answer], f"climax -> {opts[idx].get('label')} (p={prob:.2f}, V={val:+.2f})"

        # 5. Main phase (play, event, act, move, end)
        if method == "main":
            self.decision_counts["main"] += 1
            me_stage = (obs["players"][seat].get("stage") or [None] * 5)
            op_stage = (obs["players"][1 - seat].get("stage") or [None] * 5)
            filtered_opts = self._collapse_play_slots(
                opts, me_stage, op_stage, first_turn=bool(obs.get("firstTurn", False))
            )
            if self.turn_stage_moves >= 3 or self.turn_main_actions >= 20:
                non_moves = [o for o in filtered_opts if o.get("type") != "move"]
                if non_moves:
                    filtered_opts = non_moves
            actions = []
            for i, o in enumerate(filtered_opts):
                ot = o.get("type")
                cid = (o.get("card") or {}).get("id")
                if ot in ("end", "pass"):
                    actions.append(a.Action(o["id"], skip=True, kind="pass", amount=0))
                elif ot == "play":
                    sl = STAGE_ORDER[int(o.get("slot", 0))]
                    actions.append(a.Action(o["id"], self._card_json(cid, idx=i), slot=sl, destination=sl, kind="play_char"))
                elif ot == "event":
                    actions.append(a.Action(o["id"], self._card_json(cid, idx=i), kind="play_event"))
                elif ot == "act":
                    sl_i = int(o.get("slot", 0))
                    sl = STAGE_ORDER[sl_i]
                    se = me_stage[sl_i] if sl_i < len(me_stage) else None
                    actions.append(a.Action(o["id"], self._card_json(cid, stage_entry=se, idx=i), slot=sl, kind="use_act", ability_index=int(o.get("index", 0) or 0)))
                elif ot == "move":
                    m_re = MOVE_ID_RE.match(o["id"])
                    src_i = int(m_re.group(1)) if m_re else int(o.get("from", 0) or 0)
                    dst_i = int(m_re.group(2)) if m_re else int(o.get("to", 0) or 0)
                    se = me_stage[src_i] if src_i < len(me_stage) else None
                    c_id = (se.get("card") or {}).get("id") if isinstance(se, dict) else cid
                    actions.append(a.Action(o["id"], self._card_json(c_id, stage_entry=se, idx=i), slot=STAGE_ORDER[src_i], destination=STAGE_ORDER[dst_i], kind="move"))
                else:
                    actions.append(a.Action(o["id"], self._card_json(cid, idx=i), kind="use_act"))

            idx, prob, val, _ = self._score_actions(obs, {"t": "main_action", "opt": 0, "amt": 1}, actions)
            chosen_act = actions[idx]
            chosen_opt = filtered_opts[idx]
            self.turn_main_actions += 1
            if chosen_act.kind == "move":
                self.turn_stage_moves += 1
                s_uid = (me_stage[STAGE_ORDER.index(chosen_act.slot)]["card"].get("u")
                         if isinstance(me_stage[STAGE_ORDER.index(chosen_act.slot)], dict) else None)
                d_uid = (me_stage[STAGE_ORDER.index(chosen_act.destination)]["card"].get("u")
                         if isinstance(me_stage[STAGE_ORDER.index(chosen_act.destination)], dict) else None)
                uids = frozenset(u for u in (s_uid, d_uid) if u is not None)
                self.last_main_move = (turn_no, seat, chosen_act.slot, chosen_act.destination, uids)
            elif chosen_act.kind != "pass":
                self.last_main_move = None
            return [chosen_act.answer], f"main -> {chosen_opt.get('label', chosen_act.answer)} (p={prob:.2f}, V={val:+.2f})"

        # 6. Attack phase (two-stage hierarchical: attack_choice -> attack_mode)
        if method == "attack":
            self.decision_counts["attack"] += 1
            me_stage = obs["players"][seat].get("stage") or [None] * 5
            by_slot: dict[int, list[dict]] = {}
            pass_opt = None
            for o in opts:
                if o.get("type") in ("pass", "end"):
                    pass_opt = o
                else:
                    by_slot.setdefault(int(o.get("slot", 0)), []).append(o)

            # Stage 6a: attack_choice (which slot attacks, or pass)
            slot_actions = []
            slot_keys: list[int | None] = []
            for sl_i, s_opts in sorted(by_slot.items()):
                se = me_stage[sl_i] if sl_i < len(me_stage) else None
                cid = (s_opts[0].get("card") or {}).get("id")
                sl = STAGE_ORDER[sl_i]
                slot_actions.append(a.Action(sl_i, self._card_json(cid, stage_entry=se, idx=len(slot_actions)), slot=sl, kind="attack_choice", source=sl))
                slot_keys.append(sl_i)
            if pass_opt is not None:
                slot_actions.append(a.Action(None, skip=True, kind="skip", amount=0))
                slot_keys.append(None)

            c_idx, c_prob, c_val, _ = self._score_actions(obs, {"t": "attack_choice", "opt": 1, "amt": 1}, slot_actions)
            chosen_slot = slot_keys[c_idx]
            if chosen_slot is None:
                return [pass_opt["id"]], f"attack -> PASS (p={c_prob:.2f}, V={c_val:+.2f})"

            # Stage 6b: attack_mode (front / side / direct)
            mode_opts = by_slot[chosen_slot]
            if len(mode_opts) == 1:
                return [mode_opts[0]["id"]], f"attack -> {mode_opts[0].get('label')} (p={c_prob:.2f}, V={c_val:+.2f})"
            se = me_stage[chosen_slot] if chosen_slot < len(me_stage) else None
            sl = STAGE_ORDER[chosen_slot]
            mode_actions = []
            for i, o in enumerate(mode_opts):
                m_str = ATK_MODE_MAP.get(str(o.get("attackType", "front")).lower(), "frontal")
                cid = (o.get("card") or {}).get("id")
                mode_actions.append(a.Action(o["id"], self._card_json(cid, stage_entry=se, idx=i, mode=m_str), slot=sl, kind=m_str, source=sl))
            m_idx, m_prob, m_val, _ = self._score_actions(obs, {"t": "attack_mode", "slot": sl, "opt": 0, "amt": 1}, mode_actions)
            return [mode_actions[m_idx].answer], f"attack -> {mode_opts[m_idx].get('label')} (slot_p={c_prob:.2f}, mode_p={m_prob:.2f}, V={m_val:+.2f})"

        # 7. Choose (yesno / pay / limit / nextCard / option)
        if method == "choose":
            self.decision_counts[f"choose:{kind}"] += 1
            if kind in ("yesno", "pay", "limit") and len(opts) == 2:
                yes_o = next((o for o in opts if o.get("value") in ("yes", "pay", "use") or o["id"] in ("o:yes", "o:pay")), opts[0])
                no_o = next((o for o in opts if o is not yes_o), opts[-1])
                me_pl = obs["players"][seat]
                msg = str(dec.get("msg") or "")
                # Direct lethal protection if prompt pays clock damage at Lv3-6
                if ("时计" in msg or "clock" in msg.lower()) and len(me_pl.get("level") or []) >= 3 and len(me_pl.get("clock") or []) >= 6:
                    return [no_o["id"]], f"{kind} -> NO (lethal guard: {msg[:35]})"
                actions = [a.Action(no_o["id"], skip=True, kind="decline", amount=0), a.Action(yes_o["id"], kind="accept")]
                yn_vec = self._infer_yesno_v1(obs, seat, msg, opts) if kind == "pay" else a.yn.UNKNOWN
                idx, prob, val, _ = self._score_actions(obs, {"t": "yesno", "opt": 1, "amt": 1, "_yn_v1": yn_vec}, actions)
                lbl = yes_o.get("label", "YES") if idx == 1 else no_o.get("label", "NO")
                return [actions[idx].answer], f"{kind} ({msg[:30]}) -> {lbl} (p={prob:.2f}, V={val:+.2f})"
            if kind == "nextCard":
                me_dk = int((obs["players"][seat]).get("deck") or 0)
                nxt = next((o for o in opts if o["id"] == "o:next"), None)
                stp = next((o for o in opts if o["id"] == "o:stop"), None)
                if nxt and me_dk > 1:
                    return [nxt["id"]], f"nextCard -> next (deck={me_dk})"
                if stp:
                    return [stp["id"]], f"nextCard -> stop (deck={me_dk})"
            return [o["id"] for o in opts[:max(lo, 1)]], f"choose({kind}) -> {[o.get('label') for o in opts[:max(lo, 1)]]}"

        # 8. Pick (end-phase hand discard OR general card selection)
        if method == "pick":
            self.decision_counts[f"pick:{phase}"] += 1
            msg = str(dec.get("msg") or "")
            is_end = (phase == "end" and lo == 1 and hi == 1)
            is_discard = is_end or any(k in msg for k in ("弃", "放入休息室", "放入时计", "放入库存", "费用"))
            t_name = "end_discard" if is_end else "choose"
            meta_name = "Discard" if is_discard else "SearchDeck"
            card_opts = [o for o in opts if o.get("type") == "card"]
            if card_opts and len(card_opts) == len(opts):
                # For discard costs, avoid throwing away our only Lv0/playable cards or needed Climaxes blindly
                if is_discard and not is_end and hi == 1:
                    me_lv = len(obs["players"][seat].get("level") or [])
                    def _discard_score(o):
                        info = self.card_cache.get((o.get("card") or {}).get("id") or "") or {}
                        lv = int(info.get("level") or 0)
                        ct = str(info.get("type") or "C").upper()
                        # Higher score = safer to discard
                        if ct == "X":
                            return 30 if me_lv == 0 else 5
                        if lv > me_lv + 1:
                            return 40 + lv
                        if me_lv >= 2 and lv == 0:
                            return 35
                        return 10 - lv
                    best_i = max(range(len(card_opts)), key=lambda i: _discard_score(card_opts[i]))
                    return [card_opts[best_i]["id"]], f"pick-discard({phase}) -> {card_opts[best_i].get('label')}"

                actions = [
                    a.Action(o["id"], self._card_json((o.get("card") or {}).get("id"), idx=i), kind=t_name)
                    for i, o in enumerate(card_opts)
                ]
                has_skip = (lo == 0 and not is_end)
                if has_skip:
                    actions.append(a.Action(None, skip=True, kind="skip", amount=0))
                idx, prob, val, probs = self._score_actions(obs, {"t": t_name, "meta": meta_name, "opt": int(has_skip), "amt": max(lo, 1)}, actions)
                if hi <= 1:
                    if actions[idx].answer is None:
                        return [], f"pick({phase}) -> SKIP (p={prob:.2f}, V={val:+.2f})"
                    return [actions[idx].answer], f"pick({phase}) -> {card_opts[idx].get('label')} (p={prob:.2f}, V={val:+.2f})"
                # Multi-select: rank cards by model probability
                n_cards = len(card_opts)
                order = torch.argsort(probs[:n_cards], descending=True).tolist()
                skip_p = float(probs[n_cards].item()) if has_skip else 0.0
                picked = []
                for j in order:
                    if len(picked) >= hi:
                        break
                    if len(picked) < lo or float(probs[j].item()) >= skip_p * 0.5:
                        picked.append(card_opts[j]["id"])
                return picked, f"pick({phase}, {lo}..{hi}) -> {len(picked)} cards (V={val:+.2f})"

        # 9. pickSlot (never stomp an occupied slot when empty slots exist!)
        if method == "pickSlot":
            self.decision_counts["pickSlot"] += 1
            empty_opts = [o for o in opts if "空格" in str(o.get("label") or "")]
            if empty_opts:
                return [empty_opts[0]["id"]], f"pickSlot(empty) -> {empty_opts[0].get('label')}"
            # Prefer standing front-row slots for buffs / opponent front-row for debuffs
            front_opts = [o for o in opts if "前列" in str(o.get("label") or "")]
            chosen = front_opts[0] if front_opts else opts[0]
            return [chosen["id"]], f"pickSlot -> {chosen.get('label', chosen['id'])}"

        # 10. Counter / Backup step (pass unless we explicitly choose to counter)
        if method == "counter" or phase == "counter":
            self.decision_counts["counter"] += 1
            pass_o = next((o for o in opts if o.get("type") in ("pass", "end")), None)
            if pass_o:
                return [pass_o["id"]], "counter -> PASS"
            return [opts[0]["id"]] if lo > 0 else [], f"counter -> {opts[0].get('label') if lo > 0 else '[]'}"

        # 11. Encore
        if method == "encore":
            self.decision_counts["encore"] += 1
            pass_o = next((o for o in opts if o.get("type") == "pass"), None)
            if pass_o:
                return [pass_o["id"]], "encore -> PASS"
            return [opts[0]["id"]], f"encore -> {opts[0].get('label')}"

        # 10. Pending auto order & fallback
        self.decision_counts[f"other:{method}"] += 1
        if lo > 0:
            return [o["id"] for o in opts[:lo]], f"{method} -> {[o.get('label', o['id']) for o in opts[:lo]]}"
        return [], f"{method} -> []"


def play_loop(client: WSArenaMCPClient, agent: WSArenaPolicyAgent, game_code: str, *, initial_state: dict | None = None, wait_ms: int = 20000):
    st = initial_state
    if st is None:
        print(f"[MCP] Connecting to seat {game_code}...", flush=True)
        st = client.call("ws_game_state", {"game": game_code, "waitMs": 5000})
        if isinstance(st, dict):
            print(f"[MCP] Connected! status={st.get('status')} — click '测试连接' then '开始练习' in your browser within 30s.", flush=True)

    step = 0
    while True:
        if not isinstance(st, dict):
            print(f"[MCP] Unexpected non-dict response: {st}", flush=True)
            time.sleep(2.0)
            st = client.call("ws_game_state", {"game": game_code, "waitMs": wait_ms})
            continue
        status = st.get("status")
        if status == "over":
            obs = st.get("obs") or {}
            print(f"\n=== GAME OVER (steps={step}) ===", flush=True)
            print("Result:", json.dumps(st.get("result") or obs.get("over"), ensure_ascii=False), flush=True)
            print("Decision counts:", dict(agent.decision_counts), flush=True)
            return st
        if status in ("setup", "waiting", "opponent_turn", "network_error") or not st.get("decision"):
            if status == "setup":
                print("[MCP] Waiting for browser to start game (status=setup)...", flush=True)
            st = client.call("ws_game_state", {"game": game_code, "waitMs": wait_ms})
            continue

        step += 1
        dec_id = st["decisionId"]
        choices, log_msg = agent.decide(st)
        obs = st.get("obs") or {}
        print(f"[T{obs.get('turn', 0):02d} #{step:03d}] {log_msg}", flush=True)
        try:
            st = client.call("ws_play", {"game": game_code, "decisionId": dec_id, "choices": choices})
        except urllib.error.HTTPError as e:
            print(f"[MCP] HTTP {e.code} on ws_play, re-syncing state...", flush=True)
            time.sleep(1.0)
            st = client.call("ws_game_state", {"game": game_code, "waitMs": 5000})


def main():
    ap = argparse.ArgumentParser(description="Connect trained WS-AI model to ws-arena.top Official MCP Seat")
    ap.add_argument("--seat-code", type=str, default=None, help="Private MCP seat code from https://ws-arena.top/play?mode=practice&bot=mcp")
    ap.add_argument("--practice-vs-greedy", action="store_true", help="Run a self-test match against ws-arena.top built-in Greedy AI")
    ap.add_argument("--deck", type=str, default="xingta", help="Deck name (xingta/tuizi/airen_v2/hyj) or path for --practice-vs-greedy")
    ap.add_argument("--opp-deck", type=str, default="xingta", help="Opponent deck name or path for --practice-vs-greedy")
    ap.add_argument("--checkpoint", type=str, default=str(DEFAULT_CKPT), help="Path to ArenaNetV2/V3 .pt checkpoint")
    ap.add_argument("--sample", action="store_true", help="Sample from policy instead of greedy argmax")
    ap.add_argument("--seed", type=int, default=15001)
    args = ap.parse_args()

    if not args.seat_code and not args.practice_vs_greedy:
        ap.error("Specify either --seat-code <CODE> (for human play) or --practice-vs-greedy (for Greedy AI test)")

    ckpt = Path(args.checkpoint)
    print(f"[WS-AI] Loading model: {ckpt}", flush=True)
    agent = WSArenaPolicyAgent(ckpt, greedy=(not args.sample), seed=args.seed)
    print(f"[WS-AI] Loaded {type(agent.model).__name__} (vocab={len(agent.model.card_vocab)}, greedy={agent.greedy})", flush=True)

    client = WSArenaMCPClient()
    init_res = client.initialize()
    srv = (init_res.get("result") or {}).get("serverInfo") or {}
    print(f"[MCP] Connected to {srv.get('name')} v{srv.get('version')} at {MCP_URL}", flush=True)

    if args.practice_vs_greedy:
        d_name, d_map = load_deck_map_for_ws_arena(args.deck)
        o_name, o_map = load_deck_map_for_ws_arena(args.opp_deck)
        print(f"[MCP] Starting practice match vs Greedy AI: {d_name} vs {o_name}...", flush=True)
        st = client.call("ws_start_game", {
            "deck": {"name": d_name, "list": d_map},
            "opponentDeck": {"name": o_name, "list": o_map},
        })
        if not isinstance(st, dict) or not st.get("game"):
            raise RuntimeError(f"Failed to start practice game: {st}")
        play_loop(client, agent, st["game"], initial_state=st, wait_ms=5000)
    else:
        play_loop(client, agent, args.seat_code.strip(), wait_ms=20000)


if __name__ == "__main__":
    main()
