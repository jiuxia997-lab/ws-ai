"""Project public simulator menus onto the checked CH-0.7 inference contract."""
import hashlib
import os

import arena
import native_arena as wire
import native_sync
from state import STAGE_ORDER


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _ability(frame, action):
    cid = action.card["id"]
    uid = action.instance
    blocks = native_sync._act_blocks(os.environ["WS_GAME_ROOT"], cid)
    block = dict(blocks)[action.ability_index]
    same = [i for i, b in blocks if bool(b.granted) == bool(block.granted)]
    ordinal = same.index(action.ability_index) + 1
    lines = ["{"] + [" ".join(x.split()) for x in getattr(block, "wire_body", block.body)
                     if x.strip()] + ["}"]
    origin = dict(id=cid, instance=uid, effectNumber=action.ability_index, category="Act") if block.granted else None
    return dict(schema=1, kind="act", category="Act", slot=action.slot, ordinal=ordinal,
                effect_number=action.ability_index, granted=bool(block.granted), origin=origin,
                id=f"nact:sim:1:{frame['decision']}:{uid}:{ordinal}", map=arena.ACT_MAP_VERSION,
                card=dict(template=cid, instance=uid),
                semantic=dict(cost=" ".join(block.arg.split()), lines_sha256=_sha("\n".join(lines)),
                              activation_limit=block.uses_per_turn or 0,
                              text_sha256=_sha(block.rules_text or ""),
                              requirement_sha256=_sha(block.activation_requirement or "")))


def project(frame, eng, actions):
    """Keep synthetic provenance explicit. No private data in the wire frame."""
    frame["prior_protocol"] = "simulator_projection_native_infer"
    kind = frame["t"]
    frame.update(session="sim", episode=1, encoding=2, protocol=1, scope="native_rule_candidates",
                 amt=int(kind in ("clock", "climax_play")), opt=int(kind in ("clock", "climax_play")))
    last = getattr(eng, "last_main_move", None)
    move = None
    if last and last[:2] == (frame["turn"], frame["p"]-1):
        move = {"from": STAGE_ORDER.index(last[2]), "to": STAGE_ORDER.index(last[3]), "pair": sorted(last[4])}
    frame["sync"] = dict(version=native_sync.VERSION, turn=frame["turn"], main=frame["main_count"],
                         moves=frame["move_count"], last=move, stage=frame["stage_uids"], effect=None)
    for i, (item, act) in enumerate(zip(frame["actions"], actions, strict=True)):
        item.pop("ability_index")
        item.update(source=act.source, ability=None, amount=int(not act.skip))
        if act.destination is None:
            item["destination"] = -1
        if act.skip:
            continue
        if act.kind == "use_act":
            item["ability"] = _ability(frame, act)
            frame.update(protocol=arena.WIRE_PROTOCOL_VERSION, contract=arena.ACT_CONTRACT_VERSION,
                         act_map=arena.ACT_MAP_VERSION, map_sha256=wire.act_map.describe()["sha256"])
        if kind in ("clock", "climax_play"):
            item["source"] = "hand"
        if kind == "attack_mode":
            target = eng.gs.players[2-frame["p"]].facing(act.slot)
            item["target"] = target.uid if target else None
        c = act.card
        frame["cards"][i].update({k: c[k] for k in ("co", "so", "col", "cat", "tr", "st")})
        frame["cards"][i].update(i=i, arenaStand=int(bool(c["pos"])))
    return frame
