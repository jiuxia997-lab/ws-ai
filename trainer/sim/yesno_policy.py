"""Versioned, public, pre-decision features for the optional binary actor."""
import torch


MODES = ("off", "center_v1", "learned_v1")
GAINS = ("conditional", "select", "recover", "search")
# known, stock/hand/stage/level/clock, four spends, four gains, look, reorder
WIDTH = 16
PARAMS = WIDTH + 4  # plus three scarcity ratios and lethal-clock indicator
UNKNOWN = (0,) * WIDTH


def encode(offer):
    if offer is None:
        return UNKNOWN
    r = offer.resources
    return validate((1, r.stock, r.hand, r.stage, r.level, r.clock,
                     offer.stock, offer.discard, offer.sacrifice, offer.clock,
                     *(int(offer.gain == name) for name in GAINS), offer.look, int(offer.reorder)))


def validate(values):
    if (not isinstance(values, (tuple, list)) or len(values) != WIDTH
            or any(type(n) is not int or not 0 <= n <= 100 for n in values)):
        raise ValueError("invalid yesno_v1 vector")
    v = tuple(values)
    if v != UNKNOWN and not (
        v[0] == 1 and v[3] <= 5 and v[4] <= 3 and v[5] <= 6
        and all(n <= available for n, available in zip(v[6:9], v[1:4]))
        and sum(v[7:10]) == sum(v[10:14]) == 1 and v[14] <= 9 and v[15] <= 1
        and (v[14] == 1 if v[10] else v[14] > 0 if v[11] else v[14] == 0)
    ):
        raise ValueError("inconsistent yesno_v1 vector")
    return v


def live(model, eng, req):
    if getattr(model, "yesno_mode", "off") == "off" or req["t"] != "yesno":
        return None
    from conditional_yesno import current_offer
    if not hasattr(eng, "stack"):
        raise ValueError("yesno_v1 needs observed transactions")
    return encode(current_offer(eng, req))


def reconstruct(row, transactions):
    """Independently derive counts from the parent entry, never its outcome."""
    from conditional_yesno import Resources, describe
    req = row["yesno_request"]
    tx = transactions.get(row.get("parent"))
    if not tx or row["effect_input"]["pc"] != 0 or not tx["body"]:
        return UNKNOWN
    cmd = tx["body"][0]
    if not cmd.startswith("PayCost "):
        return UNKNOWN
    if (req.get("opt") != 1 or req.get("effect_source") != tx["source"]
            or req["meta"] != "Pay " + cmd[8:] + "?" or tx["owner"] != row["seat"]
            or tx["requests"][0]["seq"] != row["seq"]):
        raise ValueError("yesno_v1 parent mismatch")
    z = tx["before"]
    resources = Resources(len(z["stock"]), len(z["hand"]),
                          sum(len(z[k]) for k in ("left", "mid", "right", "leftback", "rightback")),
                          len(z["level"]), len(z["clock"]))
    return encode(describe(tx["body"], resources))


def batch(vectors):
    if all(v is None for v in vectors):
        return None
    return torch.tensor([validate(v) if v is not None else (-1,) * WIDTH for v in vectors],
                        dtype=torch.float32)


def adjust(head, mode, logits, categories, mask, vectors, accept, decline):
    """Center only recognized offers, before masking, mixing and sampling."""
    if mode == "off":
        if vectors is not None:
            raise ValueError("unexpected yesno_v1 features")
        return logits
    yes = ((categories == accept) & mask).sum(1)
    no = ((categories == decline) & mask).sum(1)
    binary = (yes + no) > 0
    if vectors is None:
        if binary.any():
            raise ValueError("missing yesno_v1 features")
        return logits
    if (vectors.shape != (len(logits), WIDTH) or not torch.isfinite(vectors).all()
            or not torch.equal(binary, vectors[:, 0] >= 0)
            or not ((yes == 1) & (no == 1) & (mask.sum(1) == 2))[binary].all()):
        raise ValueError("invalid yesno_v1 batch or mask")
    active = vectors[:, 0] == 1
    out = logits.clone()
    for i in (accept, decline):
        out[:, i] = logits[:, i] - active * head.bias[i]
    if mode == "learned_v1":
        v = vectors.clamp_min(0)
        scarcity = v[:, 6:9] / v[:, 1:4].clamp_min(1)
        lethal = (v[:, 4] == 3) & (v[:, 5] == 6) & (v[:, 9] == 1)
        scale = v.new_tensor([1, 10, 10, 5, 3, 6, 10, 1, 1, 1, 1, 1, 1, 1, 9, 1])
        features = torch.cat((v / scale, scarcity, lethal[:, None]), dim=1)
        out[:, accept] = out[:, accept] + features @ head.yesno_learned_v1
    return out


ANCHOR = {
    "clock_v1_state_w": "state_encoder.0.weight",
    "clock_v1_state_b": "state_encoder.0.bias",
    "clock_v1_head_w": "category_head.weight",
    "clock_v1_head_b": "category_head.bias",
}


def protect_direct_clock(checkpoint):
    """Opt in on a copy. The pin participates in state_dict/rollout identity."""
    if (checkpoint.get("yesno_mode") != "learned_v1" or not checkpoint.get("placement_mode")
            or "direct_clock_version" in checkpoint or "direct_clock_pin" in checkpoint["model"]):
        raise ValueError("requires unmodified protected yesno checkpoint")
    return dict(checkpoint, direct_clock_version=1,
                model=dict(checkpoint["model"], direct_clock_pin=torch.tensor([1], dtype=torch.int64)))


def direct_clock(values):
    v = validate(values)
    return v[0] == 1 and v[4:6] == (3, 6) and v[9] == 1


def guard_distribution(states, vectors, categories, mask, action_lp, category_lp, accept, decline):
    # adjust() has already checked the complete binary menu. Never change legality.
    if vectors is None:
        return action_lp, category_lp
    active = vectors[:, 0] == 1
    if not torch.equal(states[active, :2], vectors[active, 4:6] / vectors.new_tensor([4, 8])):
        raise ValueError("payment level/clock mismatch")
    blocked = active & (vectors[:, 4] == 3) & (vectors[:, 5] == 6) & (vectors[:, 9] == 1)
    if not blocked.any():
        return action_lp, category_lp
    if not torch.isfinite(action_lp[blocked[:, None] & mask]).all():
        raise ValueError("invalid unguarded payment distribution")
    # Applied after mixing. A singleton support has zero actor gradient and entropy.
    actions = action_lp.masked_fill(blocked[:, None] & mask & (categories == accept), -torch.inf)
    actions = actions.masked_fill(blocked[:, None] & mask & (categories == decline), 0.)
    cats = category_lp.clone()
    cats[blocked, accept] = -torch.inf
    cats[blocked, decline] = 0.
    return actions, cats


def validate_anchor(checkpoint):
    version = checkpoint.get("clock_isolation_version", 0)
    weights = checkpoint["model"]
    names = {k for k in weights if k.startswith("clock_v1_")}
    if type(version) is not int or version not in (0, 1) or names != (set(ANCHOR) if version else set()):
        raise ValueError("clock isolation version or buffers")
    if not version:
        return
    if checkpoint.get("yesno_mode") != "learned_v1":
        raise ValueError("clock isolation requires learned_v1")
    for name, src in ANCHOR.items():
        if (src not in weights or weights[name].shape != weights[src].shape
                or weights[name].dtype != weights[src].dtype or not torch.isfinite(weights[name]).all()):
            raise ValueError("invalid clock anchor")


def anchor_checkpoint(checkpoint):
    """Opt-in copy. A continuation must retain its original anchor."""
    validate_anchor(checkpoint)
    if checkpoint.get("clock_isolation_version", 0) or checkpoint.get("yesno_mode") != "learned_v1":
        raise ValueError("requires unanchored learned_v1")
    w = checkpoint["model"]
    result = dict(checkpoint, clock_isolation_version=1,
                  model={**w, **{n: w[k].detach().clone() for n, k in ANCHOR.items()}})
    validate_anchor(result)
    return result


def isolate(model, states, logits, categories, mask, vectors, accept, decline):
    """Use the frozen category baseline only on ordinary clock searches."""
    from types import SimpleNamespace
    use = (vectors[:, 0] == 1) & (vectors[:, 9] == 1) & (vectors[:, 13] == 1)
    if not use.any():
        return logits
    # features._player_feats: own level /4, clock /8, deck /50.
    public = states[:, [0, 1, 4]] * states.new_tensor([4, 8, 50])
    counts = public.round()
    if (not torch.isfinite(public[use]).all() or (public[use] - counts[use]).abs().max() > 1e-4
            or not torch.equal(counts[use, :2], vectors[use, 4:6])
            or ((counts[use, 2] < 0) | (counts[use, 2] > 50)).any()):
        raise ValueError("clock public counts mismatch")
    level, clock, deck = counts.unbind(1)
    use &= ~((level == 3) & ((clock == 6) | ((clock == 5) & (deck == 1))))
    with torch.no_grad():
        h = torch.tanh(torch.nn.functional.linear(states, model.clock_v1_state_w, model.clock_v1_state_b))
        frozen = torch.nn.functional.linear(h, model.clock_v1_head_w, model.clock_v1_head_b)
    head = SimpleNamespace(bias=model.clock_v1_head_b,
                           yesno_learned_v1=model.category_head.yesno_learned_v1)
    frozen = adjust(head, "learned_v1", frozen, categories, mask, vectors, accept, decline)
    return torch.where(use[:, None], frozen, logits)


def initialize(checkpoint, mode):
    """Return a separate initial checkpoint dictionary. Never change the parent."""
    if (mode not in MODES[1:] or checkpoint.get("yesno_mode", "off") != "off"
            or any(k.startswith("category_head.yesno_") for k in checkpoint["model"])):
        raise ValueError("expected unmodified parent and explicit yesno mode")
    weights = dict(checkpoint["model"])
    weights["category_head.yesno_" + mode] = torch.zeros(PARAMS if mode == "learned_v1" else 1)
    return dict(checkpoint, model=weights, yesno_mode=mode)
