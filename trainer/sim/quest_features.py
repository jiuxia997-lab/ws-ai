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

STATE_SEMANTIC_DIM = 6
ACTION_SEMANTIC_DIM = 6

_RE_LOC_LEVEL = re.compile(r"LocationContains\s+Level\s+(\d+)\s+(.+?)(?:&&&|\|\|\||$)")
_RE_NAME_EQ = re.compile(r"NameEquals\s+(.+?)(?:\s+&&|\s+\|\||$)")
_RE_HAS_TRAIT = re.compile(r"HasTrait\s+([^\s&|]+)")
_RE_EXP_REQ = re.compile(r"Compare\s+Experience\s+(\d+)\s+OrMore")
_RE_GAIN_LEVEL = re.compile(r"^\s*GainLevel\s+(\d+)\b")
_RE_MEM_QUEST = re.compile(r"(LocationContains\s+Memory|Compare\s+Memory\s+(\d+)\s+OrMore)")

_FRONT_SLOTS = ("left", "mid", "right")
_DECK_QUEST_CACHE: dict[tuple[str, ...], "DeckQuestIndex"] = {}


@dataclass(frozen=True)
class LevelRequirement:
    count: int
    name_equals: str | None = None
    traits: tuple[str, ...] = ()


@dataclass
class DeckQuestIndex:
    level_reqs: tuple[LevelRequirement, ...] = ()
    max_exp_req: int = 0
    memory_req: int = 0
    card_gain_level: dict[str, int] = field(default_factory=dict)

    def effective_level(self, card_id: str, base_level: int) -> int:
        return int(base_level) + self.card_gain_level.get(card_id, 0)

    def card_matches_req(self, card_obj, req: LevelRequirement) -> bool:
        if req.name_equals:
            cname = (getattr(card_obj, "name", "") or "").strip()
            if req.name_equals not in cname and cname != req.name_equals:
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
    cached = _DECK_QUEST_CACHE.get(key)
    if cached is not None:
        return cached

    level_reqs: list[LevelRequirement] = []
    seen_reqs: set[LevelRequirement] = set()
    max_exp = 0
    mem_req = 0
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
                m_mem = _RE_MEM_QUEST.search(line)
                if m_mem:
                    mem_req = max(mem_req, int(m_mem.group(2)) if m_mem.group(2) else 1)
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
        memory_req=mem_req,
        card_gain_level=gain_level,
    )
    _DECK_QUEST_CACHE[key] = idx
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


def _deck_card_ids_for_player(player) -> list[str]:
    ids = []
    for zone in (player.deck, player.hand, player.clock, player.level_zone, player.wr, player.stock, player.memory, player.climax):
        for c in getattr(zone, "cards", ()):
            ids.append(c.card.id)
    for slot_zone in getattr(player, "stage", {}).values():
        for c in getattr(slot_zone, "cards", ()):
            ids.append(c.card.id)
    return ids


def extract_semantic_features(eng, req, actions) -> tuple[list[float], list[list[float]]]:
    """Compute universal (state_extras[6], cand_extras[N][6]) for feature_schema_version >= 3."""
    seat = req["p"] - 1
    p = eng.gs.players[seat]
    db = getattr(eng.gs, "db", None)
    qidx = analyze_deck_quests(db, _deck_card_ids_for_player(p))

    t = req.get("t", "")
    meta = str(req.get("meta") or "")
    body_txt = _active_tx_body_text(eng)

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
        or any(k in meta for k in ("Discard", "Pay:", "RemoveFromLevel", "控室", "弃"))
    ) and not intent_put_level and not intent_rest_back
    intent_beneficial_gain = (
        t == "choose"
        and not intent_cost_discard
        and not intent_rest_back
        and not intent_put_level
    )

    unmet_lv_reqs = qidx.unmet_level_reqs(p.level_zone.cards)
    cur_exp = qidx.current_experience(p.level_zone.cards)
    unmet_exp = qidx.max_exp_req > 0 and cur_exp < qidx.max_exp_req
    has_unmet_level_quest = bool(unmet_lv_reqs or unmet_exp)
    has_unmet_memory_quest = qidx.memory_req > 0 and p.memory.size < qidx.memory_req

    state_extras = [
        float(intent_beneficial_gain),
        float(intent_cost_discard),
        float(intent_rest_back),
        float(intent_put_level),
        float(has_unmet_level_quest),
        float(has_unmet_memory_quest),
    ]

    # Map stage front-row UIDs to their Stand/Rest position
    in_attack = (getattr(eng.gs, "phase", "") == "Attack")
    front_stand_uids: set[int] = set()
    front_rest_uids: set[int] = set()
    if in_attack:
        for sl in _FRONT_SLOTS:
            z = p.stage.get(sl)
            if z and z.size:
                top_c = z.top
                pos = getattr(top_c, "position", "Stand")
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
        uid = act.target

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


def extract_semantic_features_from_frame(frame: dict, actions, db=None) -> tuple[list[float], list[list[float]]]:
    """Compute universal (state_extras[6], cand_extras[N][6]) from a CH-0.7 native JSON frame."""
    me = frame.get("me") or {}
    t = frame.get("t", "")
    sync_meta = (frame.get("sync") or {}).get("effect") or {}
    meta = str(frame.get("meta") or sync_meta.get("meta") or sync_meta.get("command") or "")
    phase = str(frame.get("phase") or "")

    # Collect known deck card IDs visible in the CH-0.7 frame (hand/stage may be list[str] or list[dict])
    visible_ids: list[str] = []
    for k in ("hand", "level", "clock", "wr", "memory", "stage"):
        val = me.get(k)
        if not isinstance(val, list):
            continue
        for item in val:
            if isinstance(item, str) and item:
                visible_ids.append(item)
            elif isinstance(item, dict) and item.get("id"):
                visible_ids.append(item["id"])
    for act in actions:
        cid = (act.card or {}).get("id")
        if cid:
            visible_ids.append(cid)
    qidx = analyze_deck_quests(db, visible_ids) if (db is not None and visible_ids) else DeckQuestIndex()

    intent_rest_back = (
        "RestAndMoveToBackstage" in meta
        or "横置并移动至后列" in meta
        or "MoveToOpenPosition" in meta
    )
    intent_put_level = (t == "level" or "PutIntoLevel" in meta)
    intent_cost_discard = (
        t in ("mulligan", "end_discard")
        or any(k in meta for k in ("Discard", "Pay:", "RemoveFromLevel", "控室", "弃"))
    ) and not intent_put_level and not intent_rest_back
    intent_beneficial_gain = (
        t == "choose"
        and not intent_cost_discard
        and not intent_rest_back
        and not intent_put_level
    )

    raw_level = me.get("level")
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
    has_unmet_memory_quest = qidx.memory_req > 0 and mem_cnt < qidx.memory_req

    state_extras = [
        float(intent_beneficial_gain),
        float(intent_cost_discard),
        float(intent_rest_back),
        float(intent_put_level),
        float(has_unmet_level_quest),
        float(has_unmet_memory_quest),
    ]

    in_attack = phase.lower().startswith("attack")
    front_stand_insts: set[int] = set()
    front_rest_insts: set[int] = set()
    if in_attack:
        stage_list = me.get("stage")
        if isinstance(stage_list, list):
            for s_idx in range(min(3, len(stage_list))):
                sc = stage_list[s_idx]
                if isinstance(sc, dict):
                    inst_id = sc.get("instance") if sc.get("instance") is not None else sc.get("uid")
                    if inst_id is not None:
                        pos = str(sc.get("pos") or sc.get("position") or ("Rest" if sc.get("rested") else "Stand"))
                        if pos == "Stand":
                            front_stand_insts.add(inst_id)
                        elif pos == "Rest":
                            front_rest_insts.add(inst_id)

    arena_pub = frame.get("arena") or {}
    me_colors_bits = arena_pub.get("meColors")
    if isinstance(me_colors_bits, int):
        existing_colors = {c for i, c in enumerate("YGRB") if me_colors_bits & (1 << i)}
    else:
        existing_colors = {c.color[:1] for c in level_objs}
    hand_colors = set()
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
        inst_id = act.target if act.target is not None else act.instance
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
        is_stand_front = float(inst_id in front_stand_insts) if inst_id is not None else 0.0
        is_rest_front = float(inst_id in front_rest_insts) if inst_id is not None else 0.0
        is_skip = float(bool(act.skip))
        cand_extras.append([sat_lv_quest, exp_norm, adds_color, is_stand_front, is_rest_front, is_skip])
    return state_extras, cand_extras
