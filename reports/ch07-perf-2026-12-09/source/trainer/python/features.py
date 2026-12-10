"""Feature encoding shared by training and inference.

Everything here works on the JSON request produced by the BepInEx plugin
(RemoteAI.cs). Keep this file dependency-free (stdlib only) so the bridge
server can import it cheaply.
"""
import zlib

# decision types the card-selection model is trained on
CARD_TYPES = {
    "mulligan",
    "level",
    "clock",
    "add_hand",
    "discard",
    "rest",
    "sacrifice",
    "target",
    "climax",
    "attack",
}

TYPE_LIST = [
    "mulligan",
    "level",
    "clock",
    "add_hand",
    "discard",
    "rest",
    "sacrifice",
    "target",
    "yesno",
    "multi",
    "use_effect",
    "encore",
    "scry",
    "slot_place",
    "slot_move",
    "effect_order",
    "climax",
    "attack",
]
TYPE_INDEX = {t: i for i, t in enumerate(TYPE_LIST)}

# extras appended to every card vector so the same scorer can rank actions
_MODE_INDEX = {"frontal": 0, "side": 1, "direct": 2}
_SLOT_INDEX = {"pass": 0, "left": 1, "mid": 2, "right": 3}

N_TRAIT_BINS = 32
N_ID_BINS = 32
N_META_BINS = 16

CARD_DIM = 4 + 6 + 3 + 4 + N_TRAIT_BINS + N_ID_BINS + 1 + 8  # 90 (last: combo + action extras)
BASE_DIM = 16 + 10 + 32 + len(TYPE_LIST) + N_META_BINS + 7  # 99 (last 2: deck climax density me/op)
STATE_DIM = BASE_DIM


def _deck_density(p):
    dk = p.get("dk") or 0
    dc = p.get("dkclimax")
    if dk <= 0 or dc is None:
        return 0.0
    return min(float(dc) / float(dk), 1.0)


def _bucket(text, n):
    return zlib.crc32(str(text).encode("utf-8")) % n


_CARD_FEAT_CACHE: dict = {}


def card_features(c):
    """c is one entry of req['cards']."""
    key = (c.get("id", ""), bool(c.get("st")), bool(c.get("rest")),
           bool(c.get("fa")), int(c.get("pos", 0) or 0), c.get("cb"),
           c.get("mode"), c.get("slot"), c.get("lv"), c.get("co"), c.get("pw"),
           c.get("so"), c.get("col"), c.get("cat"), str(c.get("tr", "")))
    cached = _CARD_FEAT_CACHE.get(key)
    if cached is not None:
        return cached
    lv = c.get("lv", 0) or 0
    co = c.get("co", 0) or 0
    pw = c.get("pw", 0) or 0
    so = c.get("so", 0) or 0
    col = c.get("col", 0) or 0
    cat = c.get("cat", "H")
    st = 1.0 if c.get("st") else 0.0
    pos = c.get("pos", 0) or 0
    rest = 1.0 if c.get("rest") else 0.0
    fa = 1.0 if c.get("fa") else 0.0
    is_climax = 1.0 if cat == "C" else 0.0
    is_char = 1.0 if cat == "H" else 0.0
    is_event = 1.0 if cat == "E" else 0.0

    f = [
        min(lv, 4) / 4.0,
        min(co, 4) / 4.0,
        min(pw, 12000) / 12000.0,
        min(so, 6) / 6.0,
    ]
    # colour one-hot (enum values 0..5)
    onehot = [0.0] * 6
    if 0 <= col < 6:
        onehot[col] = 1.0
    f += onehot
    f += [is_char, is_climax, is_event]
    f += [st, rest, fa, min(pos, 3) / 3.0]

    traits = [t for t in str(c.get("tr", "")).split("|") if t]
    tb = [0.0] * N_TRAIT_BINS
    for t in traits:
        tb[_bucket(t, N_TRAIT_BINS)] = 1.0
    f += tb

    ib = [0.0] * N_ID_BINS
    ib[_bucket(c.get("id", ""), N_ID_BINS)] = 1.0
    f += ib
    cb = c.get("cb")
    f.append(0.0 if cb is None else min(int(cb), 3) / 3.0)
    # action extras: attack mode (frontal/side/direct) + slot choice
    # (pass/left/mid/right/none).  Card decisions leave these all-zero.
    extra = [0.0] * 8
    mode_i = _MODE_INDEX.get(c.get("mode"))
    if mode_i is not None:
        extra[mode_i] = 1.0
    slot_i = _SLOT_INDEX.get(c.get("slot"))
    if slot_i is not None:
        extra[4 + slot_i] = 1.0
    f += extra
    _CARD_FEAT_CACHE[key] = f
    return f


def _player_feats(p):
    return [
        min(p.get("lv", 0), 4) / 4.0,
        min(p.get("clk", 0), 8) / 8.0,
        min(p.get("stk", 0), 15) / 15.0,
        min(p.get("hnd", 0), 12) / 12.0,
        min(p.get("dk", 0), 50) / 50.0,
        min(p.get("wr", 0), 40) / 40.0,
        min(p.get("mem", 0), 8) / 8.0,
        min(p.get("clx", 0), 8) / 8.0,
    ]


def _board_feats(ids):
    b = [0.0] * 16
    presence = []
    for cid in (ids or [])[:5]:
        presence.append(1.0 if cid else 0.0)
        if cid:
            b[_bucket(cid, 16)] = 1.0
    while len(presence) < 5:
        presence.append(0.0)
    return b, presence


def state_features(req):
    me = req.get("me") or {}
    op = req.get("op") or {}
    f = _player_feats(me) + _player_feats(op)
    bme, pme = _board_feats(me.get("stage"))
    bop, pop = _board_feats(op.get("stage"))
    f += pme + pop + bme + bop

    t = [0.0] * len(TYPE_LIST)
    ti = TYPE_INDEX.get(req.get("t"))
    if ti is not None:
        t[ti] = 1.0
    meta = [0.0] * N_META_BINS
    m = req.get("meta") or ""
    if m:
        meta[_bucket(m, N_META_BINS)] = 1.0
    amt = min(float(req.get("amt") or 0), 8.0) / 8.0
    extra = [
        amt,
        1.0 if req.get("opt") else 0.0,
        1.0 if req.get("p") == 2 else 0.0,
        0.0,
        0.0,
        _deck_density(me),
        _deck_density(op),
    ]
    vec = f + t + meta + extra
    if len(vec) < STATE_DIM:
        vec += [0.0] * (STATE_DIM - len(vec))
    return vec[:STATE_DIM]


def teacher_indices(req):
    out = []
    for i in req.get("teacher") or []:
        try:
            i = int(i)
        except Exception:
            continue
        if i >= 0:
            out.append(i)
    return out
