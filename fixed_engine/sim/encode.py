"""Bridge-compatible encoding of engine states / decision requests.

The BC policy (trainer/python/policy.py + features.py) was trained on the JSON
produced by the BepInEx plugin.  This module reproduces that shape from the
Python engine so a model can play inside the simulator without the game.
"""
from __future__ import annotations

from state import CardInst, PlayerState

# game's CardColor enum order (C#): Yellow, Green, Red, Blue, Undefined
COLORS = {"Y": 0, "G": 1, "R": 2, "B": 3}
CATS = {"Character": "H", "Event": "E", "Climax": "C"}


def card_json(c: CardInst, i: int = 0) -> dict:
    return {
        "i": i,
        "id": c.id,
        "lv": c.level(),
        "co": c.cost(),
        "pw": c.power(),
        "so": c.soul(),
        "col": COLORS.get((c.card.color or "?")[:1].upper(), 4),
        "cat": CATS.get(c.card.cat, "H"),
        "tr": "|".join(c.card.traits),
        "st": bool(c.on_stage),
        "pos": 1 if c.pos == "Stand" else 0,
        "rest": c.pos != "Stand",
        "fa": 1,
        "cb": 0,
    }


def player_json(p: PlayerState, own: bool) -> dict:
    snap = p.snapshot()
    for key in ("stkid", "stkclimax", "dkclimax"):
        snap.pop(key, None)
    if not own:
        snap.pop("hand", None)
    snap["combo"] = snap.get("combo", 0)
    return snap


def build(engine, raw: dict) -> dict:
    """Translate one engine decision request into plugin JSON shape."""
    pi = int(raw.get("p", 1)) - 1
    me = engine.gs.players[pi]
    op = engine.gs.players[1 - pi]
    uid_map = {}
    for p in (me, op):
        for z in list(p.zones.values()) + [p.stage[s] for s in p.stage]:
            for c in z.cards:
                uid_map[c.uid] = c
    uids = raw.get("uids") or []
    cards = []
    pre = raw.get("cards")
    if isinstance(pre, list) and pre and isinstance(pre[0], dict):
        for i, d in enumerate(pre):
            d = dict(d)
            d["i"] = i
            cards.append(d)
    elif uids:
        for i, u in enumerate(uids):
            inst = uid_map.get(u)
            if inst is not None:
                cards.append(card_json(inst, i))
    req = {
        "t": raw.get("t"),
        "p": pi + 1,
        "amt": raw.get("amt", 0),
        "opt": raw.get("opt", 0),
        "meta": raw.get("meta", ""),
        "cards": cards,
        "me": player_json(me, own=True),
        "op": player_json(op, own=False),
    }
    return req
