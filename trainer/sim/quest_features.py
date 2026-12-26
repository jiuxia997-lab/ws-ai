"""Universal, zero-hardcoding CardDB quest & prompt-intent semantic features (R163, feature_schema_version=3).

Automatically parses any deck's CardDB scripts to extract:
1. Level-zone quests: `LocationContains Level <N> NameEquals ... / HasTrait ...` and
   `Compare Experience <N> OrMore` (including `GainLevel <M>` effective level bonuses).
2. Memory-zone quests: `LocationContains Memory` / `Compare Memory`.
3. Decision prompt intent: beneficial gain, cost/discard, RestAndMoveToBackstage, PutIntoLevel.
4. Per-candidate tactical state: satisfies unmet level quest, effective Experience contribution,
   missing color coverage, standing vs rested front-row attacker during Attack phase, and skip flag.

Zero card-ID whitelists — works automatically for all existing and future WS decks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from types import MappingProxyType

STATE_SEMANTIC_DIM = 6
ACTION_SEMANTIC_DIM = 6

_RE_LOC_LEVEL = re.compile(r"LocationContains\s+Level\s+(\d+)\s+(.+?)(?:&&&|\|\|\||$)")
_RE_NAME_EQ = re.compile(r"NameEquals\s+(.+?)(?:\s+&&|\s+\|\||$)")
_RE_HAS_TRAIT = re.compile(r"HasTrait\s+([^\s&|]+(?:\s*\|\s*[^\s&|]+)*)")
_RE_EXP_REQ = re.compile(r"Compare\s+Experience\s+(\d+)\s+OrMore")
_RE_GAIN_LEVEL = re.compile(r"^\s*GainLevel\s+(\d+)\b")
_RE_MEM_QUEST = re.compile(
    r"(Not\s+)?(?:LocationContains\s+Memory\s+(\d+)(?:\s+(.+?))?|Compare\s+Memory\s+(\d+)\s+OrMore)(?=\s*&&&|\s*\|\|\||$)"
)

_FRONT_SLOTS = ("left", "mid", "right")


@dataclass(frozen=True)
class LevelRequirement:
    count: int
    name_equals: str | None = None
    traits: tuple[str, ...] = ()


@dataclass(frozen=True)
class DeckQuestIndex:
    level_reqs: tuple[LevelRequirement, ...] = ()
    max_exp_req: int = 0
    memory_req: int = 0
    memory_reqs: tuple[LevelRequirement, ...] = ()
    card_gain_level: dict[str, int] = field(default_factory=lambda: MappingProxyType({}))

    def needs_memory(self, count, visible):
        for req in self.memory_reqs:
            if not req.name_equals and not req.traits:
                if count < req.count:
                    return True
            elif sum(self.card_matches_req(getattr(c, "card", c), req) for c in visible) < req.count:
                return True
        return False

    def effective_level(self, card_id: str, base_level: int) -> int:
        return int(base_level) + self.card_gain_level.get(card_id, 0)

    def card_matches_req(self, card_obj, req: LevelRequirement) -> bool:
        if req.name_equals:
            cname = (getattr(card_obj, "name", "") or "").strip()
            if cname != req.name_equals:
                return False
        if req.traits:
            ctraits = set(getattr(card_obj, "traits", ()) or ())
            if not ctraits.intersection(req.traits):
                return False
        return bool(req.name_equals or req.traits)

    def unmet_level_reqs(self, level_cards) -> list[LevelRequirement]:
        unmet = []
        for req in self.level_reqs:
            matched = sum(1 for c in level_cards if self.card_matches_req(c.card if hasattr(c, "card") else c, req))
            if matched < req.count:
                unmet.append(req)
        return unmet

    def current_experience(self, level_cards) -> int:
        total = 0
        for inst in level_cards:
            c = inst.card if hasattr(inst, "card") else inst
            total += self.effective_level(c.id, c.level)
        return total


def analyze_deck_quests(db, card_ids) -> DeckQuestIndex:
    """Parse CardDB scripts for a deck's unique card IDs (cached)."""
    key = tuple(sorted(set(card_ids)))
    # Each loaded CardDB owns its cache. Synthetic mapping fixtures bypass caching.
    cache = vars(db).setdefault("_quest_index", {}) if hasattr(db, "__dict__") else {}
    cached = cache.get(key)
    if cached is not None:
        return cached

    level_reqs: list[LevelRequirement] = []
    seen_reqs: set[LevelRequirement] = set()
    max_exp = 0
    memory = []
    gain_level: dict[str, int] = {}

    for cid in key:
        card = db.get(cid) if db is not None else None
        if card is None:
            continue
        for blk in getattr(card, "blocks", ()) or ():
            for raw_line in getattr(blk, "body", ()) or ():
                line = raw_line.strip()
                if not line:
                    continue
                m_gl = _RE_GAIN_LEVEL.match(line)
                if m_gl:
                    val = int(m_gl.group(1))
                    if val > gain_level.get(cid, 0):
                        gain_level[cid] = val
                m_exp = _RE_EXP_REQ.search(line)
                if m_exp:
                    max_exp = max(max_exp, int(m_exp.group(1)))
                for negated, number, cond, compare in _RE_MEM_QUEST.findall(line):
                    if negated:
                        continue
                    name = _RE_NAME_EQ.search(cond)
                    trait = _RE_HAS_TRAIT.search(cond)
                    if cond.strip() not in ("", "Any") and not (name or trait):
                        continue
                    requirement = LevelRequirement(int(number or compare),
                        name.group(1).strip() if name else None,
                        tuple(x.strip() for x in trait.group(1).split("|")) if trait else ())
                    if requirement not in memory:
                        memory.append(requirement)
                for m_lv in _RE_LOC_LEVEL.finditer(line):
                    cnt = int(m_lv.group(1))
                    cond = m_lv.group(2).strip()
                    if cond == "Any":
                        continue
                    m_nm = _RE_NAME_EQ.search(cond)
                    m_tr = _RE_HAS_TRAIT.search(cond)
                    name_eq = m_nm.group(1).strip() if m_nm else None
                    traits = tuple(t.strip() for t in m_tr.group(1).split("|") if t.strip()) if m_tr else ()
                    if name_eq or traits:
                        lr = LevelRequirement(count=cnt, name_equals=name_eq, traits=traits)
                        if lr not in seen_reqs:
                            seen_reqs.add(lr)
                            level_reqs.append(lr)

    idx = DeckQuestIndex(
        level_reqs=tuple(level_reqs),
        max_exp_req=max_exp,
        memory_req=max((r.count for r in memory), default=0),
        memory_reqs=tuple(memory),
        card_gain_level=MappingProxyType(gain_level),
    )
    cache[key] = idx
    return idx


def _active_tx_body_text(eng) -> str:
    stack = getattr(eng, "stack", None)
    if not stack:
        return ""
    top = stack[-1]
    body = top.get("body") if isinstance(top, dict) else None
    if not body:
        return ""
    return "\n".join(body)


def _intent(t, meta, body_txt):
    intent_rest_back = (
        "RestAndMoveToBackstage" in meta
        or "横置并移动至后列" in meta
        or ("RestAndMoveToBackstage" in body_txt and t == "choose")
        or ("MoveToOpenPosition False True" in body_txt and t == "choose")
    )
    intent_put_level = (
        t == "level"
        or "PutIntoLevel" in meta
        or ("PutIntoLevel" in body_txt and t == "choose")
    )
    intent_cost_discard = (
        t in ("mulligan", "end_discard")
        or any(k in meta for k in ("Discard", "Pay:", "Pay ", "PayCost", "RemoveFromLevel", "控室", "弃"))
    ) and not intent_put_level and not intent_rest_back
    intent_beneficial_gain = (
        t == "choose"
        and not intent_cost_discard
        and not intent_rest_back
        and not intent_put_level
    )

    return intent_beneficial_gain, intent_cost_discard, intent_rest_back, intent_put_level


def extract_semantic_features(eng, req, actions, *, state_only=False) -> tuple[list[float], list[list[float]]]:
    """Compute universal (state_extras[6], cand_extras[N][6]) for feature_schema_version >= 3."""
    seat = req["p"] - 1
    p = eng.gs.players[seat]
    db = getattr(eng.gs, "db", None)
    qidx = analyze_deck_quests(db, p.own_deck_ids)

    t = req.get("t", "")
    meta = str(req.get("meta") or "")
    body_txt = _active_tx_body_text(eng)

    intent_beneficial_gain, intent_cost_discard, intent_rest_back, intent_put_level = _intent(t, meta, body_txt)

    unmet_lv_reqs = qidx.unmet_level_reqs(p.level_zone.cards)
    cur_exp = qidx.current_experience(p.level_zone.cards)
    unmet_exp = qidx.max_exp_req > 0 and cur_exp < qidx.max_exp_req
    has_unmet_level_quest = bool(unmet_lv_reqs or unmet_exp)
    has_unmet_memory_quest = qidx.needs_memory(p.memory.size, [c for c in p.memory.cards if c.face_up])

    state_extras = [
        float(intent_beneficial_gain),
        float(intent_cost_discard),
        float(intent_rest_back),
        float(intent_put_level),
        float(has_unmet_level_quest),
        float(has_unmet_memory_quest),
    ]

    if state_only:
        return state_extras, []

    # Map stage front-row UIDs to their Stand/Rest position
    in_attack = (getattr(eng.gs, "phase", "") == "Attack")
    front_stand_uids: set[int] = set()
    front_rest_uids: set[int] = set()
    if in_attack:
        for sl in _FRONT_SLOTS:
            z = p.stage.get(sl)
            if z and z.size:
                top_c = z.top
                pos = getattr(top_c, "pos", "Stand")
                if pos == "Stand":
                    front_stand_uids.add(top_c.uid)
                elif pos == "Rest":
                    front_rest_uids.add(top_c.uid)

    # Missing color coverage for level up
    existing_colors = {c.card.color[:1] for c in p.level_zone.cards}
    hand_colors = {c.card.color[:1] for c in p.hand.cards if c.card.level >= 1}
    missing_colors = hand_colors - existing_colors

    cand_extras: list[list[float]] = []
    for act in actions:
        card_dict = act.card or {}
        cid = card_dict.get("id")
        card_obj = db.get(cid) if (db is not None and cid) else None
        uid = act.instance if act.instance is not None else act.target

        sat_lv_quest = 0.0
        exp_norm = 0.0
        adds_color = 0.0
        if card_obj is not None:
            eff_exp = qidx.effective_level(card_obj.id, card_obj.level)
            if qidx.max_exp_req > 0:
                exp_norm = min(1.0, float(eff_exp) / float(qidx.max_exp_req))
            if any(qidx.card_matches_req(card_obj, r) for r in unmet_lv_reqs):
                sat_lv_quest = 1.0
            elif unmet_exp and (cur_exp + eff_exp >= qidx.max_exp_req or eff_exp >= 2):
                sat_lv_quest = 1.0
            if t == "level" and card_obj.color[:1] in missing_colors:
                adds_color = 1.0

        is_stand_front = float(uid in front_stand_uids) if uid is not None else 0.0
        is_rest_front = float(uid in front_rest_uids) if uid is not None else 0.0
        is_skip = float(bool(act.skip))
        cand_extras.append([
            sat_lv_quest,
            exp_norm,
            adds_color,
            is_stand_front,
            is_rest_front,
            is_skip,
        ])

    return state_extras, cand_extras


def extract_semantic_features_from_frame(frame: dict, actions, db=None, *, own_deck_ids=None) -> tuple[list[float], list[list[float]]]:
    """Compute universal (state_extras[6], cand_extras[N][6]) from a CH-0.7 native JSON frame."""
    me = frame.get("me") or {}
    t = frame.get("t", "")
    sync_meta = (frame.get("sync") or {}).get("effect") or {}
    meta = str(frame.get("meta") or sync_meta.get("meta") or sync_meta.get("command") or "")
    phase = str(frame.get("phase") or "")

    # Collect known deck card IDs visible in the CH-0.7 frame (hand/stage may be list[str] or list[dict])
    visible_ids: list[str] = []
    for k in ("hand", "stage", "level", "clock", "wr", "lv_cards", "clk_cards", "wr_cards", "clx_cards", "mem_cards"):
        val = me.get(k)
        if not isinstance(val, list):
            continue
        for item in val:
            if isinstance(item, str) and item:
                visible_ids.append(item)
            elif isinstance(item, dict) and item.get("id"):
                visible_ids.append(item["id"])
    ids = visible_ids if own_deck_ids is None else own_deck_ids
    qidx = analyze_deck_quests(db, ids) if db is not None and ids else DeckQuestIndex()

    lines = sync_meta.get("lines") or []
    pc = sync_meta.get("pc")
    if isinstance(pc, int) and 0 <= pc < len(lines) and not frame.get("meta"):
        meta = lines[pc]
    intent_beneficial_gain, intent_cost_discard, intent_rest_back, intent_put_level = _intent(
        t, meta, "\n".join(lines))

    raw_level = me.get("lv_cards", me.get("level"))
    level_objs = []
    if isinstance(raw_level, list) and db is not None:
        for x in raw_level:
            cid = x if isinstance(x, str) else (x.get("id") if isinstance(x, dict) else None)
            if cid and db.get(cid):
                level_objs.append(db.get(cid))
    unmet_lv_reqs = qidx.unmet_level_reqs(level_objs)
    cur_exp = qidx.current_experience(level_objs)
    unmet_exp = qidx.max_exp_req > 0 and cur_exp < qidx.max_exp_req
    has_unmet_level_quest = bool(unmet_lv_reqs or unmet_exp)
    raw_mem = me.get("mem", me.get("memory", 0))
    mem_cnt = len(raw_mem) if isinstance(raw_mem, list) else (int(raw_mem) if isinstance(raw_mem, int) else 0)
    has_unmet_memory_quest = qidx.needs_memory(mem_cnt, [db.get(cid) for cid in me.get("mem_cards", []) if db and cid])

    state_extras = [
        float(intent_beneficial_gain),
        float(intent_cost_discard),
        float(intent_rest_back),
        float(intent_put_level),
        float(has_unmet_level_quest),
        float(has_unmet_memory_quest),
    ]

    front_stand_insts, front_rest_insts = set(), set()
    if phase.lower().startswith("attack") or (not phase and t in ("attack_choice", "attack_mode")):
        sources = [data[key] for data, key in (((frame.get("sync") or {}), "stage"),
                   (me, "stage_uids"), (frame, "stage_uids")) if key in data]
        uids = sources[0] if sources else []
        if any(not isinstance(v, list) or v != uids for v in sources):
            raise ValueError("inconsistent stage identities")
        positions = me.get("stage_pos") or []
        for i, sc in enumerate((me.get("stage") or [])[:3]):
            raw = sc if isinstance(sc, dict) else {}
            uid = uids[i] if i < len(uids) else raw.get("instance", raw.get("uid"))
            if uid is None:
                continue
            pos = positions[i] if i < len(positions) else raw.get("pos", raw.get("position"))
            if pos is None and "rested" in raw:
                pos = int(raw["rested"])
            if pos is None:
                for item, card in zip(frame.get("actions", []), frame.get("cards", [])):
                    if card and uid in (item.get("target"), item.get("instance")):
                        pos = card.get("pos")
                        break
            if pos in (0, "Stand"):
                front_stand_insts.add(uid)
            elif pos in (1, "Rest"):
                front_rest_insts.add(uid)

    existing_colors = {c.color[:1] for c in level_objs}
    hand_colors = set()
    level_known = isinstance(raw_level, list) or me.get("lv") == 0
    raw_hand = me.get("hand")
    if isinstance(raw_hand, list) and db is not None:
        for x in raw_hand:
            cid = x if isinstance(x, str) else (x.get("id") if isinstance(x, dict) else None)
            cobj = db.get(cid) if cid else None
            if cobj is not None and cobj.level >= 1:
                hand_colors.add(cobj.color[:1])
    missing_colors = hand_colors - existing_colors

    cand_extras: list[list[float]] = []
    for act in actions:
        cid = (act.card or {}).get("id")
        card_obj = db.get(cid) if (db is not None and cid) else None
        inst_id = act.instance if act.instance is not None else act.target
        if ((frame.get("sync") or {}).get("effect") or {}).get("identity") == "tx_token_v1":
            inst_id = None  # Search tokens are scoped to a transaction, never a stage UID.
        sat_lv_quest = 0.0
        exp_norm = 0.0
        adds_color = 0.0
        if card_obj is not None:
            eff_exp = qidx.effective_level(card_obj.id, card_obj.level)
            if qidx.max_exp_req > 0:
                exp_norm = min(1.0, float(eff_exp) / float(qidx.max_exp_req))
            if any(qidx.card_matches_req(card_obj, r) for r in unmet_lv_reqs):
                sat_lv_quest = 1.0
            elif unmet_exp and (cur_exp + eff_exp >= qidx.max_exp_req or eff_exp >= 2):
                sat_lv_quest = 1.0
            if level_known and t == "level" and card_obj.color[:1] in missing_colors:
                adds_color = 1.0
        is_stand_front = float(inst_id in front_stand_insts) if inst_id is not None else 0.0
        is_rest_front = float(inst_id in front_rest_insts) if inst_id is not None else 0.0
        is_skip = float(bool(act.skip))
        cand_extras.append([sat_lv_quest, exp_norm, adds_color, is_stand_front, is_rest_front, is_skip])
    return state_extras, cand_extras
