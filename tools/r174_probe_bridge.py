"""Isolated native gate probe. Auxiliary heads use the frozen within-category scorer."""
import torch
import arena
import native_arena as wire
from native_active import NativeEpisode
from r174_ledger import require

EXTRA = frozenset(("mulligan", "discard", "sacrifice", "effect_order", "slot_place", "scry", "target", "add_hand", "rest", "multi", "encore", "slot_move", "counter", "deck_reorder"))


def source_location(frame, uid):
    me = frame["me"]
    hits = [(zone, pos, me[field][pos])
            for zone, field in (("stage", "stage"), ("wr", "wr_cards"))
            for pos, key in enumerate(me[zone+"_uids"]) if key == uid]
    require(type(uid) is int and len(hits) == 1, "unbound queue source")
    return hits[0]


def option_keys(frame):
    kind = frame["t"]
    data = frame.get("option_data")
    if kind == "effect_order":
        require(isinstance(data, list) and len(data) == len(frame["actions"]), "queue metadata")
        keys = []
        for q, card in zip(data, frame["cards"], strict=True):
            zone, pos, cid = source_location(frame, q["uid"])
            require(card["id"] == cid and q.get("template", cid) == cid and q.get("zone", zone) == zone,
                    "queue card mismatch")
            # A waiting-room list offset is not an effect property.
            keys.append((tuple(q["lines"]), cid, zone, pos if zone == "stage" else -1))
    elif kind == "multi":
        require(data and len(frame["actions"]) == 2, "unsupported question")
        lines = data["lines"]
        require(lines.count("If Answer 0") == lines.count("If Answer 1") == 1, "missing branches")
        keys = []
        for action in frame["actions"]:
            answer = action["target"] - 1
            start = lines.index(f"If Answer {answer}") + 1
            depth = 0
            for end in range(start, len(lines)):
                depth += (lines[end] == "{") - (lines[end] == "}")
                if not depth:
                    break
            require(lines[start] == "{" and depth == 0, "malformed branch")
            keys.append((tuple(lines[start:end+1]), answer))
    elif kind == "deck_reorder":
        keys = [((), card["id"]) for card in frame["cards"]]
    else:
        return []
    # Identical visible choices share a score. No opaque identifier breaks ties.
    return keys


def auxiliary(frame):
    kind = frame["t"]
    require(kind in EXTRA and frame["p"] == 2 and frame["protocol"] == 1
            and frame["scope"] == "native_rule_candidates" and frame["teacher_candidates"] is None
            and frame["sync"]["effect"] is None and frame["amt"] == 1
            and frame["actions"], "invalid auxiliary frame")
    place = kind in ("slot_place","slot_move")
    head = "slot_place" if place else "choose"
    acts = []
    for i, (item, card) in enumerate(zip(frame["actions"], frame["cards"], strict=True)):
        if item["skip"]:
            require(item["kind"] == "skip" and card is None and frame["opt"] and not place, "skip")
            acts.append(arena.Action([], skip=True, kind="skip", amount=0))
            continue
        require(card and card["i"] == i and item["kind"] == ("place" if place else "choose"), "option")
        encoded = {k: card[k] for k in ("id", "lv", "co", "pw", "so", "col", "cat", "tr", "st")}
        encoded.update(pos=int(bool(card["arenaStand"])), rest=not card["arenaStand"], fa=1, cb=0)
        if place:
            slot = wire.slot_name(item["slot"])
            require(slot is not None, "missing slot")
            acts.append(arena.Action(slot, encoded, slot, kind=head, instance=item["instance"], destination=slot))
        else:
            require(type(item["target"]) is int and item["target"] >= 0, "bad target")
            if kind == "multi":
                acts.append(arena.Action([item["target"]-1], None, kind=head, amount=item["target"]-1, target=item["target"]))
            else:
                acts.append(arena.Action([i], encoded, kind=head, target=item["target"]))
    require(sum(x.skip for x in acts) == frame["opt"] and len({x.semantic_key for x in acts}) == len(acts),
            "ambiguous probe menu")
    view = frame["arena"]
    colors = [{c for i,c in enumerate("YGRB") if view[k] & (1 << i)} for k in ("meColors", "opColors")]
    s, c = arena.encode_decision(dict(t=head, amt=1, opt=frame["opt"], meta=kind), acts,
            wire.public_view(frame["me"]), wire.public_view(frame["op"]),
            own_turn=view["ownTurn"], first_turn=view["firstTurn"],
            known=(view["meKnown"],view["opKnown"]), colors=colors, facing=view["facing"],
            feature_schema_version=2, main_actions_this_turn=frame["sync"]["main"],
            stage_moves_this_turn=frame["sync"]["moves"])
    if place:
        preferred = next((a.slot for a in acts if not frame["me"]["stage"][arena.STAGE_ORDER.index(a.slot)]),
                         acts[0].slot)
        for i, a in enumerate(acts):
            c[i, arena.PRIOR_COLUMN] = -1 if a.slot == preferred else -3
    encode_options(c, option_keys(frame))
    return s, c, acts


def encode_options(c, keys):
    if keys:
        # Probe-only reuse of otherwise inactive slot context for choice semantics.
        for i, key in enumerate(keys):
            lines = key[0]
            flags = [any(line.startswith(cmd) for line in lines) for cmd in
                     ("PayCost", "Burn", "MoveCard Hand", "MoveCard Stock", "Reorder", "Peek")]
            begin = arena.features.CARD_DIM + 1
            c[i, begin:begin+6] = torch.tensor(flags, dtype=c.dtype)
            c[i, arena.PRIOR_COLUMN] = sorted(keys).index(key) + 1
        require(len(torch.unique(c, dim=0)) >= len(set(keys)), "collapsed candidate features")


class GateEpisode(NativeEpisode):
    def project_frame(self, frame):
        if frame["t"] in EXTRA:
            return auxiliary(frame)
        return super().project_frame(frame)


@torch.inference_mode()
def score(model, frame, deck):
    s, c, acts = auxiliary(frame)
    head = "slot_place" if frame["t"] in ("slot_place","slot_move") else "choose"
    extra, rows = wire.qf.extract_semantic_features_from_frame(dict(frame, t=head), acts,
                                                              wire._get_native_card_db(), own_deck_ids=deck)
    s = torch.cat([s,torch.tensor(extra, dtype=torch.float32)])
    c = torch.cat([c,torch.tensor(rows, dtype=torch.float32)], dim=1)
    ids = torch.tensor([[model.card_lookup.get((a.card or {}).get("id"), 0) for a in acts]])
    lp, *_ = model.policy_distribution(s[None], c[None], ids,
                    categories=torch.tensor([arena.action_categories(head, acts)]),
                    mask=torch.ones(1,len(acts), dtype=torch.bool), yesno_v1=arena.yn.batch([None]))
    require(torch.isfinite(lp).all().item(), "nonfinite auxiliary logits")
    keys = option_keys(frame)
    best = min(range(len(acts)), key=lambda i: (-float(lp[0, i]), keys[i])) if keys else int(lp.argmax())
    return best, dict(searched=False, changed=False, head=head, probabilities=lp[0].exp().tolist())
