"""Independent main-phase and optional card-menu comparison. All inputs and detailed outputs are private."""
from collections import Counter
from hashlib import sha256
import json

import torch

import arena
import act_map
import python_acts
from effects import Ctx
import native_arena
from native_replay import Tape, run_evidence, canonical_action, preplay_swap, replay_blocks, REPLAY_BLOCKS
from state import STAGE_ORDER


# Frozen CH-0.7 natural capture. These identities are for offline comparison only.
REPLAY_ACTS = {
    "OSK/S133-079": (
        *REPLAY_BLOCKS["OSK/S133-079"],
        ("Act", "2 RestSelf",
         "40f317a407859637a6c7eb55aafccad62a2f4e070faa050d2d89a61863d84446",
         "72caab7c335c8e889bc0ab16facde3c875e54e28aa964d40b7457ac5051893ff",
         "565d240f5343e625ae579a4d45a770f1f02c6368b5ed4d06da4fbe6f47c28866",
         0, False, None, None),
    ),
    "STS/W140-018": (
        *REPLAY_BLOCKS["STS/W140-018"],
        ("Act", "Send 1 WaitingRoom Other && NameEquals 黎明の刻 レイス &&& SendSelf WaitingRoom",
         "ba7d280b878a4fe0c8909181903b0c076602dd588ee1931e8fd270a58f610350",
         "ab4b16696ad3a75f0e80d6c6394c0b158b0ba6df90d1390cb6a2e19bc8807475",
         "565d240f5343e625ae579a4d45a770f1f02c6368b5ed4d06da4fbe6f47c28866",
         0, False, None, None),
    ),
    "OSK/S133-046": (
        *REPLAY_BLOCKS["OSK/S133-046"],
        ("Act", "2 Discard 1 Any RestSelf",
         "0d5b049bd28faa2f508604f87c334f528b7b08f14639da4cb4ff9ffc4a8ea1cb",
         "5f5b9c6ed78196788bf11711b96709c7f017f7a5dad0cc63e807f78699b9ebfa",
         "565d240f5343e625ae579a4d45a770f1f02c6368b5ed4d06da4fbe6f47c28866",
         0, False, None, None),
    ),
    "STS/W140-072": (
        *REPLAY_BLOCKS["STS/W140-072"],
        ("Act", "Discard 1 Any SendSelf WaitingRoom",
         "93e3b7b67269fc561bb3fbe3a21beae0b8eb288eb67326da427083ad67897dbb",
         "b341403aebafa0f4678509491cc4d83be415beb4e577ba2ab29013e64db1899e",
         "565d240f5343e625ae579a4d45a770f1f02c6368b5ed4d06da4fbe6f47c28866",
         0, False, None, None),
    ),
    "OSK/S107-070": (
        *REPLAY_BLOCKS["OSK/S107-070"],
        ("Act", "1 SendSelf Memory",
         "b70d0de985b5cf04d88e92a74d531efcfde880f90448ef9864d91fe1da6ba110",
         "393c4169f83176a13d4362d5dbf7b859cae6589f23c6282ccabaaa2f34424ac1",
         "565d240f5343e625ae579a4d45a770f1f02c6368b5ed4d06da4fbe6f47c28866",
         0, False, None, None),
    ),
    "OSK/S133-P01": (
        0, "6bad7185288920e4a9e53c72e592264c3b17dd734cdaee0efe9d09b2230bdfb7",
        ("Act", "1 RestSelf",
         "7eba7310a6ba3d74207277a73504b04d8dfdd2bc180aad5e2cf1be2fe6c86ab4",
         "f18292be4ece83a0461e5f1f148a0841f990cc73e06339bfa7b187e27637d0f8",
         "565d240f5343e625ae579a4d45a770f1f02c6368b5ed4d06da4fbe6f47c28866",
         0, False, None, None),
    ),
    "SFN/S136-001": (
        2, "477a773ac11dd8336636e9dfdba5d8f17c7143f0b414f542a6f74e52128f39d2",
        ("Act", "1 RestSelf",
         "24c0079445af4913f78fda193fd402f6b023b1f749a40968b7c1067c74322ee5",
         "3055f51fdb3bf93aaad0a31f3c83a0d419bada54b6a379062bad7f47cb76e96a",
         "565d240f5343e625ae579a4d45a770f1f02c6368b5ed4d06da4fbe6f47c28866",
         0, False, None, None),
    ),
    "SFN/S108-017": (
        2, "02d2a5e225455a3cdc283e8f98f250604150e732bd2acc8b5d699c9f944f7321",
        ("Act", "1 SendSelf Memory",
         "55210de23cf04b1662281997b04470d5761c0b91148dc1ecae2895117272d129",
         "1e5801fc0fd2614592917343047cccf2598162fe1fc7bd36c2c695feafd840d5",
         "edc9879912e0b17d52f694630e065f0a5aa53d5535598d4959119c0ee5462e82",
         0, False, None, None),
    ),
    "SFN/S136-005": (
        2, "94bec51789e0098eec3786ea599a9d4d97ccb80beab12a8f7dd895de5c0f1cef",
        ("Act", "Send 1 WaitingRoom Other &&& SendSelf WaitingRoom",
         "593ecd738f0da53c6da0054a9e2f06900dd9bcc8e030b3b02d2395f0df5dba5a",
         "ce32b1b2eef4df5f7102a86441447040d8dd534d932544632f4833421e5398ce",
         "565d240f5343e625ae579a4d45a770f1f02c6368b5ed4d06da4fbe6f47c28866",
         0, False, None, None),
    ),
}


def replay_index(card, ability, *, card_instance):
    binding = REPLAY_ACTS.get(card.id)
    if binding is None:
        entry = act_map.ENTRIES.get((card.id, act_map.semantic_key(ability)))
        if entry and entry["status"] == "mapped" and ability.get("granted"):
            # The existing mapped grant is self-sourced. Check the live
            # origin instance as well as the registered parent signature.
            origin = ability.get("origin") or {}
            if (origin.get("id") != card.id or origin.get("instance") != card_instance
                    or origin.get("category") != "Cont" or ability.get("ordinal") != 1
                    or ability.get("effect_number") != origin.get("effectNumber")):
                raise act_map.MappingError("replay_grant_origin_mismatch")
            index = act_map.resolve(card.id, ability, card_instance=card_instance,
                                    require_verified=False)
            matches = [block for key, block in python_acts.bound_blocks(card)
                       if key == index and block.granted]
            if len(matches) != 1 or python_acts.fingerprint(card, matches[0]) != entry["python_sha256"]:
                raise act_map.MappingError("replay_grant_binding_mismatch")
            return index
        return act_map.resolve(card.id, ability, card_instance=card_instance)
    index, digest, key = binding
    blocks = replay_blocks(card)
    if (len(blocks) != 1 or blocks[0][0] != index
            or python_acts.fingerprint(card, blocks[0][1]) != digest
            or ability.get("ordinal") != 1 or ability.get("effect_number") != 1):
        raise act_map.MappingError("replay_binding_mismatch")
    entries = {(card.id, key): {"block_index": index, "status": "mapped"}}
    return act_map.resolve(card.id, ability, card_instance=card_instance,
                           entries=entries, require_verified=False)


def visible(snapshot, ids):
    """Counts and stage IDs only. Hidden card identities never enter the encoder."""
    result = {key: len(snapshot[zone]) for key, zone in (
        ("clk", "clock"), ("stk", "stock"), ("hnd", "hand"), ("dk", "deck"),
        ("wr", "wr"), ("mem", "memory"), ("clx", "climax"))}
    result["lv"] = snapshot["lv"]
    result["stage"] = [ids[stack[-1]] if (stack := snapshot["stage"][s]["cards"]) else ""
                       for s in STAGE_ORDER]
    return result


def key(action, uid):
    return (action.kind, uid, action.source, action.slot, action.destination, action.ability_index)


def align(native, python):
    if len(set(native)) != len(native) or len(set(python)) != len(python):
        raise ValueError("ambiguous_identity")
    indexes = {k: i for i, k in enumerate(python)}
    if set(native) != set(indexes):
        return None
    return [indexes[k] for k in native]


def check_masks(native, python, order, native_support, python_support, *, wire=None, batch=None):
    """Check legality in each engine's ordering, then compare the portable subset."""
    n = len(native)
    if not n or align(native, python) != order or len(native_support) != n or len(python_support) != n:
        raise ValueError("mask_identity")
    width = n + 2
    if wire is None:
        wire = native_arena.wire_mask(native, width)
    if batch is None:
        batch = arena.batch_mask(torch.tensor([len(python)]), width)[0]
    for mask in (wire, batch):
        if (mask.dtype != torch.bool or mask.shape != (width,)
                or not mask[:n].all() or mask[n:].any()):
            raise ValueError("mask_padding_or_illegal_hole")
    if (any(type(v) is not bool for v in (*native_support, *python_support))
            or list(native_support) != [python_support[i] for i in order]):
        raise ValueError("mask_support_mismatch")
    return dict(mask_checked=True, legal_count=n, portable_count=sum(native_support),
                fallback_required=not all(native_support))


def compare_encoded(native, python, order):
    ns, nc = native
    ps, pc = python
    if len(nc) != len(pc) or sorted(order) != list(range(len(pc))):
        return "mask", []
    if not torch.equal(ns, ps):
        return "state_encoding", (ns != ps).nonzero().tolist()[:8]
    if not torch.equal(nc, pc[order]):
        return "candidate_encoding", (nc != pc[order]).nonzero().tolist()[:8]
    return None, []


def native_inputs(row, ids):
    data = row.get("menu")
    if not data:
        raise ValueError(row.get("menu_failure") or "missing_menu")
    wire = data["wire"]
    uids = data["uids"]
    states = {s["seat"]: s for s in row["state"]}
    p = row["seat"]
    if (len(row["state"]) != 2 or set(states) != {1, 2} or wire["p"] != p
            or wire["t"] != "main_action" or wire["episode"] != row["game"]
            or wire["decision"] != row["seq"]):
        raise ValueError("frame_identity")
    by_id, by_uid = {}, {}
    for uid, item, card in zip(uids, wire["actions"], wire["cards"], strict=True):
        instance = item["instance"]
        if item.get("target") is not None:
            raise ValueError("unexpected_target")
        if item["kind"] == "pass":
            if (uid is not None or instance is not None or item["source"] is not None
                    or item["slot"] != -1 or item["destination"] != -1):
                raise ValueError("pass_identity")
            continue
        if (type(uid) is not int or type(instance) is not int or uid not in ids or not card
                or ids[uid] != card["id"] or by_id.setdefault(instance, uid) != uid
                or by_uid.setdefault(uid, instance) != instance):
            raise ValueError("instance_identity")
        src = item["source"]
        if src == "hand":
            if item["kind"] == "hand_action" and (item.get("ability") or {}).get("source") != uid:
                raise ValueError("hand_source_identity")
            if item["kind"] not in ("play_char", "play_event", "hand_action") or uid not in states[p]["hand"]:
                raise ValueError("hand_identity")
        elif (item["kind"] not in ("move", "use_act") or src not in STAGE_ORDER
              or states[p]["stage"][src]["cards"][-1:] != [uid]):
            raise ValueError("stage_identity")
    return dict(wire, me=visible(states[p], ids), op=visible(states[3-p], ids)), uids


def execution(before, after):
    """Positive evidence at the next observed boundary, never a policy receipt."""
    answer = before["answer"]
    kind, uid, slot, dest = canonical_action(answer)
    seat = before["seat"]
    if kind == "pass":
        return after["turn"] != before["turn"] or after["phase"] != "Main"
    old, new = (next(s for s in r["state"] if s["seat"] == seat) for r in (before, after))
    if kind == "play_char":
        return uid in old["hand"] and uid not in new["hand"] and new["stage"][slot]["cards"][-1:] == [uid]
    if kind == "move":
        return (old["stage"][slot]["cards"][-1:] == [uid]
                and new["stage"][dest] == old["stage"][slot]
                and new["stage"][slot] == old["stage"][dest])
    # Event/ACT resolution can span nested decisions. A later snapshot alone is insufficient.
    return False


def resolve_hand(template, ability, instance, name):
    # Native identity is checked against the captured contract independently
    # of the Python legal list. Only self-granted Cont ordinal one is mapped.
    origin = dict(id=template, instance=instance, category="Cont", effectNumber=0)
    if (ability.get("origin") != origin or ability.get("category") != "HandAction"
            or ability.get("instance") != instance or ability.get("template") != template
            or ability.get("ordinal") != 1 or ability.get("limit") != 0
            or ability.get("cost") != "Discard 1 NameEquals " + name
            or ability.get("lines") != "a1cfa39739e37bb4d14120e78ce0742e05dddb9870af1f9f0bcd367460ed43b5"
            or ability.get("requirement") != sha256(b"||").hexdigest()):
        raise ValueError("unmapped_hand_ability")
    return 0


def hand_action_diagnostic(engine, player, native_keys, observed):
    """Compare the first hand blocker against independently granted blocks.

    legal_main_actions has already applied InHand effects. A cost-plan match
    does not establish a full menu, an encoding, or a usable action.
    """
    def digest(value):
        return sha256(value.encode("utf-8")).hexdigest()

    checks = []
    for source in player.hand.cards:
        for block in source.static_grants:
            if block.label != "HandAction":
                continue
            # NativeActProbe.NormLines includes the outer effect braces.
            lines = ["{", *block.body, "}"]
            signature = dict(source=native_keys.get(source.uid), category=block.label, in_hand=True,
                             cost=block.arg, lines=digest("\n".join(
                                 " ".join(line.split()) for line in lines if line.strip())),
                             requirement=digest(block.activation_requirement + "||"))
            checks.append(dict(template=source.id,
                               payable=engine.fx.cost_plan(block.arg, Ctx(source, player)) is not None,
                               identity_match=None if observed is None else (
                                   signature["source"] is not None and signature == observed)))
    return checks


class ParityTape(Tape):
    def __init__(self, db, rows):
        self.frames = []
        self.pending = None
        super().__init__(db, rows)

    def inferred(self):
        return any(k.startswith(("inferred_", "normalized_")) and v for k, v in self.boundaries.items())

    def compare_state(self, row):
        if len(row.get("state", [])) != 2 or {s["seat"] for s in row["state"]} != {1, 2}:
            self.fail("missing_seat_state", row)
        super().compare_state(row)
        # Never credit hypothetical states tried by legacy inference or a lookahead.
        if (self.pending is not None and self.gs is self.engine.gs
                and self.rows[self.cursor - 1] is row and row["seq"] > self.pending["seq"]):
            self.pending.update(next_state=row["seq"], inferred=self.inferred(),
                                execution=execution(self.intent, row))
            self.pending = None

    def main_action(self, req, row):
        actions = arena.enumerate_actions(self.engine, req)
        hand = any(a.kind == "hand_action" for a in actions)
        encoded = arena.observe(self.engine, req, actions, action_encoding=(
            arena.HAND_REPLAY_ENCODING if hand else arena.ACTION_ENCODING_VERSION))
        python = [key(a, self.native_keys[a.instance] if a.instance is not None else None)
                  for a in actions]
        frame = dict(seq=row["seq"], seat=row["seat"], inferred=self.inferred(),
                     python=len(actions), selected=row["answer"]["kind"])
        self.frames.append(frame)
        if row.get("menu_failure") == "unsupported_action:HandAction":
            frame["hand_grants"] = hand_action_diagnostic(
                self.engine, self.gs.players[req["p"] - 1], self.native_keys, row.get("blocking_hand_action"))
            self.fail("menu_unavailable", row, reason=row["menu_failure"])
        try:
            wire, uids = native_inputs(row, self.ids)
            frame["native"] = len(uids)
            def resolve_act(card_id, ability, *, card_instance):
                card = self.gs.db.get(card_id)
                if card.id != card_id:
                    raise act_map.MappingError("print_identity_mismatch")
                index = replay_index(card, ability, card_instance=card_instance)
                if (card_id, index) not in act_map.VERIFIED_BLOCKS:
                    frame["offline_act"] = True
                return index

            def hand_identity(template, ability, instance):
                card = self.gs.db.get(template)
                if card.id != template:
                    raise ValueError("hand_print_identity")
                return resolve_hand(template, ability, instance, card.name)

            ns, nc, menu = native_arena.project(wire, resolve_act=resolve_act, resolve_hand=hand_identity)
            if hand:
                frame["hand_encoding"] = arena.HAND_REPLAY_ENCODING
            native = [key(a, uid) for a, uid in zip(menu, uids, strict=True)]
            order = align(native, python)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            self.fail("menu_unavailable", row, reason=str(exc))
        for side, seat in (("me", req["p"]-1), ("op", 2-req["p"])):
            snapshot = arena.public_snapshot(self.gs.players[seat], side == "me")[0]
            for field, value in snapshot.items():
                if wire[side][field] != value:
                    self.fail("visible_state_difference", row, field=f"{side}.{field}",
                              native=wire[side][field], python=value)
        if order is None:
            self.fail("semantic_difference", row, missing=list((Counter(native)-Counter(python)).elements()),
                      extra=list((Counter(python)-Counter(native)).elements()))
        # Card IDs can differ despite identical numeric features (e.g. a rarity suffix).
        for i, j in enumerate(order):
            left, right = menu[i].card["id"], actions[j].card["id"]
            if left != right:
                self.fail("card_id_difference", row, field="candidate.id", native=left, python=right)
        # Resolve production identities again without the offline replay binder.
        native_support = []
        for action in menu:
            portable = action.kind != "hand_action"
            if action.kind == "use_act":
                try:
                    act_map.resolve(action.card["id"], action.ability_ref, card_instance=action.instance)
                except act_map.MappingError:
                    portable = False
            native_support.append(portable)
        from rules import Engine
        formal = Engine(self.gs, None, stage_moves=True)
        legal = formal.legal_main_actions(self.gs.players[req["p"] - 1])
        frame["formal_only"] = sum(a not in req["acts"] for a in legal)
        frame["offline_only"] = sum(a not in legal for a in req["acts"])
        portable = [a.kind != "hand_action" and (a.kind != "use_act" or
                    (a.card["id"], a.ability_index) in act_map.VERIFIED_BLOCKS) for a in actions]
        try:
            frame.update(check_masks(native, python, order, native_support, portable))
        except ValueError as exc:
            self.fail("mask", row, reason=str(exc))
        if frame["formal_only"] or frame["offline_only"]:
            frame["fallback_required"] = True
        frame["fallback_reasons"] = sorted(
            {("hand_action" if a.kind == "hand_action" else "unverified_act")
             for a, supported in zip(menu, native_support) if not supported}
            | ({"formal_menu"} if frame["formal_only"] or frame["offline_only"] else set()))
        frame.update(order=order, moves=sum(a.kind == "move" for a in actions),
                     kinds=dict(Counter(a.kind for a in actions)))
        kind, indexes = compare_encoded((ns, nc), encoded, order)
        if kind:
            self.fail(kind, row, indexes=indexes)
        answer = canonical_action(row["answer"])
        matches = []
        for i, (a, uid) in enumerate(zip(menu, uids, strict=True)):
            dest = a.destination if a.kind == "move" else None
            if (a.kind, uid, a.slot, dest) != answer:
                continue
            if a.kind == "use_act" and (row.get("detail") or {}).get("effect") != a.ability_ref["effect_number"]:
                continue
            matches.append(i)
        if len(matches) != 1:
            if answer[0] == "move":
                self.fail("swap_menu_conflict", row, call=row.get("detail"),
                          legal_destinations=[a.destination for a, uid in zip(menu, uids)
                                              if uid == answer[1] and a.kind == "move"])
            self.fail("answer_identity", row)
        i = matches[0]
        action = actions[order[i]].answer
        if action["kind"] == "play_char" and self.cursor + 1 < len(self.rows):
            if preplay_swap(row, *self.rows[self.cursor:self.cursor+2]) is not None:
                # Legacy Tape can normalize this pair. No independent second menu after the swap.
                self.fail("compound_menu_missing", row)
        frame.update(native_index=i, python_index=order[i],
                     encoding_sha256=sha256(ns.numpy().tobytes()+nc.numpy().tobytes()).hexdigest())
        self.intent = row
        self.pending = frame
        return action


def card_contract(row):
    """Only declare projections where both sides expose the same decision semantics."""
    kind = row["decision"]
    if kind == "attack_choice":
        return {"t": kind}
    if kind in ("clock", "level", "counter"):
        return {"t": kind, "amt": 1, "opt": int(kind != "level")}
    detail = row.get("detail") or {}
    if kind == "choose" and detail.get("amount") == 1 and detail.get("optional") is False:
        if detail.get("cost") in ("StageSend", "HandClock"):
            return dict(t=kind, amt=1, opt=False, meta="Pay: " + detail["cost"])
    return None


def project_cards(row, ids, contract, *, mode_row=None):
    """Encode only observed native inputs. Never consult a Python request or inferred action."""
    menu = row["menu"]
    if not menu or menu["uids"] != row["options"] or len(set(menu["uids"])) != len(menu["uids"]):
        raise ValueError("card_menu_identity")
    p, public = row["seat"], menu["arena"]
    by_seat = {s["seat"]: s for s in row["state"]}
    a, b = (visible(by_seat[i], ids) for i in (p, 3-p))
    actions, keys = [], []
    kind = contract["t"]
    for i, (uid, card, index) in enumerate(zip(menu["uids"], menu["cards"], public["slots"], strict=True)):
        if type(uid) is not int or card["i"] != i or card["id"] != ids[uid]:
            raise ValueError("card_template_identity")
        snapshot = by_seat[p]
        zone = {"clock": "hand", "counter": "hand", "climax_play": "hand", "level": "clock"}.get(kind)
        if contract.get("meta") == "ChoiceTarget":
            zone = "wr"
        if contract.get("meta") == "Pay: HandClock":
            zone = "hand"
        if zone and uid not in snapshot[zone]:
            raise ValueError("illegal_candidate_zone")
        if contract.get("meta") == "Pay: StageSend" and not any(
                z["cards"][-1:] == [uid] for z in snapshot["stage"].values()):
            raise ValueError("illegal_stage_payment")
        slot = None
        if kind == "attack_choice":
            slot = native_arena.slot_name(index)
            if slot is None or by_seat[p]["stage"][slot]["cards"][-1:] != [uid]:
                raise ValueError("attacker_identity")
        value = {k: card[k] for k in ("id", "lv", "co", "pw", "so", "col", "cat", "tr", "st")}
        stand = card["arenaStand"]
        if stand not in (0, 1):
            raise ValueError("card_position")
        value.update(pos=stand, rest=not stand, fa=1, cb=0)
        actions.append(arena.Action(i, value, slot, kind=kind))
        keys.append((uid, slot))
    if mode_row is not None:
        # Attack mode is recorded immediately after choosing the attacking instance.
        # Reuse only the native public snapshot for that exact declaration.
        if (kind != "attack_choice" or mode_row["seq"] != row["seq"] + 1
                or any(row[k] != mode_row[k] for k in ("state", "seat", "phase", "turn", "game"))
                or len(row["answer"]) != 1):
            raise ValueError("mode_context")
        pick = row["options"].index(row["answer"][0])
        uid, slot = keys[pick]
        card = actions[pick].card
        modes = mode_row["options"]
        if len(modes) < 2 or len(set(modes)) != len(modes) or set(modes) != {"frontal", "side"}:
            raise ValueError("mode_options")
        keys = [(uid, slot, m) for m in modes]
        actions = [arena.Action(m, dict(card, mode=m), slot, kind=m) for m in modes]
        contract = {"t": "attack_mode"}
    elif contract.get("opt") or kind == "attack_choice":
        actions.append(arena.Action(len(keys), skip=True, kind="skip", amount=0))
        keys.append((None, None))
    colors = [{c for i, c in enumerate("YGRB") if public[field] & (1 << i)}
              for field in ("meColors", "opColors")]
    encoded = arena.encode_decision(contract, actions, a, b, own_turn=public["ownTurn"],
                                    first_turn=public["firstTurn"],
                                    known=(public["meKnown"], public["opKnown"]),
                                    colors=colors, facing=public["facing"])
    return keys, encoded


def card_execution(before, after):
    kind, choice = before["decision"], before["answer"]
    old, new = (next(s for s in r["state"] if s["seat"] == before["seat"]) for r in (before, after))
    if kind == "climax_play":
        if not choice:
            return after["phase"] != before["phase"] and not new["climax"]
        return (choice[0] in old["hand"] and choice[0] not in new["hand"]
                and new["climax"] == choice)
    if kind == "counter":
        return after.get("name") == "counter_return" and not choice and old == new
    if not choice:
        return (kind == "clock" and old == new and after["phase"] != before["phase"]
                or kind == "attack_choice" and after["phase"] != before["phase"])
    uid = choice[0]
    hand_clock = (before.get("detail") or {}).get("cost") == "HandClock"
    if hand_clock and len(old["clock"]) == 6 and len(old["level"]) == 3:
        # Player_Actions: at max level the oldest clock levels automatically.
        return (len(choice) == 1 and uid in old["hand"]
                and new["hand"] == [c for c in old["hand"] if c != uid]
                and not new["clock"] and new["level"] == old["level"] + old["clock"][:1]
                and new["wr"] == old["wr"] + old["clock"][1:] + [uid])
    if kind == "clock" or hand_clock:
        return uid in old["hand"] and uid not in new["hand"] and uid in new["clock"]
    if kind == "level":
        return uid in old["clock"][:7] and uid in new["level"] and new["lv"] == old["lv"] + 1
    for slot, stack in old["stage"].items():
        if stack["cards"][-1:] == [uid]:
            target = new["stage"][slot]
            if kind == "attack_choice":
                return stack["pos"] == 0 and target["cards"][-1:] == [uid] and target["pos"] in (1, 2)
            if (before.get("detail") or {}).get("cost") == "StageSend":
                return uid in new["wr"] and uid not in target["cards"]
    return False


def choice_destination(before, prompt):
    """Validate temporary reveal and destination request before crediting a recovery."""
    if len(before["answer"]) != 1:
        return None
    uid = before["answer"][0]
    source = before["detail"]["source"]
    old = next(s for s in before["state"] if s["seat"] == before["seat"])
    detail = prompt.get("detail") or {}
    if (prompt.get("decision") != "multi" or prompt["seat"] != before["seat"]
            or prompt["turn"] != before["turn"] or prompt["game"] != before["game"]
            or detail.get("source") != source or detail.get("prompt") != "将这张卡返回手牌还是放置到费用区?"
            or type(prompt["answer"]) is not int or prompt["answer"] not in (0, 1)):
        return None
    state = next(s for s in prompt["state"] if s["seat"] == before["seat"])
    if (old["trigger"] != [source] or state["trigger"] != [source] or uid not in old["wr"]
            or uid in state["wr"] or uid not in state["scry"]):
        return None
    return ("hand", "stock")[prompt["answer"]]


class CardParityTape(ParityTape):
    """Opt-in additional gate for new tapes; preserve old rule-only replay evidence."""
    def __init__(self, db, rows):
        self.card_frames = []
        self.waiting_card = None
        self.waiting_mode = None
        self.phase_menus = rows[0].get("phaseMenus") is True
        super().__init__(db, rows)

    def answer(self, req):
        answer = super().answer(req)
        if self.phase_menus and req["t"] == "attack_mode":
            row = self.rows[self.cursor - 1]
            if self.waiting_card is None:
                self.fail("missing_attack_choice", row)
            before, _ = self.waiting_card
            try:
                keys, native = project_cards(before, self.ids, {"t": "attack_choice"}, mode_row=row)
            except (ValueError, TypeError, IndexError, KeyError) as exc:
                self.fail("mode_context", row, reason=str(exc))
            actions = arena.enumerate_actions(self.engine, req)
            py_keys = [(self.native_keys[a.instance], a.slot, a.kind) for a in actions]
            order = align(keys, py_keys)
            if order is None:
                self.fail("mode_identity", row)
            try:
                masks = check_masks(keys, py_keys, order,
                                    [m in native_arena.KINDS["attack_mode"] for m in row["options"]],
                                    [a.kind in req["modes"] for a in actions])
            except ValueError as exc:
                self.fail("mask", row, reason=str(exc))
            error, indices = compare_encoded(native, arena.observe(self.engine, req, actions), order)
            if error:
                self.fail(error, row, indexes=indices)
            pick = row["options"].index(answer)
            if actions[order[pick]].answer != answer:
                self.fail("mode_index", row)
            self.waiting_mode = dict(seq=row["seq"], seat=row["seat"], kind="attack_mode",
                subtype=None, selected=answer, order=order, inferred=self.inferred(), **masks,
                native_index=pick, python_index=order[pick],
                encoding_sha256=sha256(b"".join(t.numpy().tobytes() for t in native)).hexdigest())
            self.card_frames.append(self.waiting_mode)
        return answer

    def compare_state(self, row):
        super().compare_state(row)
        if (self.waiting_card is None or self.gs is not self.engine.gs
                or self.rows[self.cursor - 1] is not row):
            return
        before, record = self.waiting_card
        if before["decision"] == "attack_choice" and row.get("decision") == "attack_mode":
            return
        if self.phase_menus and before["decision"] == "attack_choice" and before["answer"]:
            mode = self.waiting_mode
            if (row.get("name") != "attack_rest" or row.get("actor") != before["answer"][0]
                    or row.get("mode") != (mode["selected"] if mode else "direct")
                    or not card_execution(before, row)):
                self.fail("attack_mode_receipt", row)
            if mode:
                mode.update(next_state=row["seq"], execution=True, inferred=self.inferred())
                self.waiting_mode = None
        if record["subtype"] == "ChoiceTarget" and before["answer"]:
            if row["seq"] <= record.get("revealed", record["seq"]):
                return
            if "destination" not in record:
                destination = choice_destination(before, row)
                if destination is None:
                    self.fail("choice_intermediate_difference", row)
                record.update(destination=destination, revealed=row["seq"])
                return
            state = next(s for s in row["state"] if s["seat"] == before["seat"])
            uid = before["answer"][0]
            record.update(next_state=row["seq"], inferred=self.inferred(),
                          execution=uid in state[record["destination"]] and uid not in state["scry"])
            self.waiting_card = None
            return
        if row["seq"] > record["seq"]:
            record.update(next_state=row["seq"], execution=card_execution(before, row), inferred=self.inferred())
            self.waiting_card = None

    def card_choice(self, req, row):
        selected = super().card_choice(req, row)
        contract = card_contract(row)
        if self.phase_menus and row["decision"] == "climax_play":
            contract = dict(t="climax_play", amt=1, opt=1)
        detail = row.get("detail") or {}
        if row["decision"] == "choose" and detail.get("optional") is True and detail.get("amount") == 1:
            snapshot = next(s for s in row["state"] if s["seat"] == row["seat"])
            source = detail.get("source")
            native_trigger = self.by_native.get(source)
            if (native_trigger and snapshot["trigger"] == [source]
                    and native_trigger.card.trigger == "Choice"):
                if (self.gs.trigger_zone.top is not native_trigger
                        or req.get("meta") != "SearchLocationForTargets"
                        or not set(row["options"]).issubset(snapshot["wr"])):
                    self.fail("choice_trigger_identity", row)
                if not row["options"]:
                    # Tape already compared the two pools. Skip-only is not a policy decision.
                    if selected or req.get("uids") or row["answer"] != []:
                        self.fail("choice_empty_difference", row)
                    self.boundaries["empty_choice_trigger"] += 1
                    return selected
                contract = dict(t="choose", amt=1, opt=True, meta="ChoiceTarget")
        if contract is None:
            return selected
        kind = row["decision"]
        record = dict(seq=row["seq"], seat=row["seat"], kind=kind, inferred=self.inferred(),
                      subtype=contract.get("meta"), selected=bool(selected))
        self.card_frames.append(record)
        if len(selected) > 1 or (not selected and kind != "attack_choice" and not contract.get("opt")):
            self.fail("selection_cardinality", row)
        # Counter has no live decision head. Its typed offline comparison uses the
        # same card vectors and a separate semantic discriminator outside the tensor.
        if kind == "counter":
            import encode
            actions = [arena.Action([i], encode.card_json(self.gs.cards_by_uid[u], i), kind=kind, target=u)
                       for i, u in enumerate(req["uids"])]
            actions.append(arena.Action([], skip=True, kind="skip", amount=0))
        else:
            actions = arena.enumerate_actions(self.engine, req)
        if not actions:
            self.fail("unsupported_card_menu", row)
        py_keys = [(None if a.skip else self.native_keys[a.instance if a.instance is not None else a.target],
                    a.slot) for a in actions]
        try:
            keys, native = project_cards(row, self.ids, contract)
            order = align(keys, py_keys)
        except (KeyError, ValueError, IndexError, TypeError) as exc:
            self.fail("card_menu_unavailable", row, reason=str(exc))
        if order is None:
            self.fail("card_semantic_difference", row)
        for i, (uid, _) in enumerate(keys):
            if uid is not None and actions[order[i]].card["id"] != self.ids[uid]:
                self.fail("card_id_difference", row)
        try:
            record.update(check_masks(keys, py_keys, order,
                [kind in native_arena.KINDS for _ in keys],
                [req["t"] in arena.LIVE_DECISIONS for _ in actions]))
        except ValueError as exc:
            self.fail("mask", row, reason=str(exc))
        if record["fallback_required"]:
            record["fallback_reasons"] = ["no_live_adapter:" + (record.get("subtype") or kind)]
        python = arena.observe(self.engine, req, actions)
        error, indices = compare_encoded(native, python, order)
        if error:
            self.fail(error, row, indexes=indices)
        pick = row["options"].index(row["answer"][0]) if selected else len(row["options"])
        if actions[order[pick]].answer != selected:
            self.fail("card_index_difference", row)
        record.update(order=order, native_index=pick, python_index=order[pick],
                      encoding_sha256=sha256(b"".join(t.numpy().tobytes() for t in native)).hexdigest())
        if kind == "counter" and selected:
            # A nested target chooser is not the counter receipt.
            self.pending_counter = row, record
        else:
            self.waiting_card = row, record
        return selected

    def confirm_counter(self, before, row):
        # Called only after the engine verified invocation, return, state and payment.
        pending = getattr(self, "pending_counter", None)
        if (not pending or pending[0] is not before or row.get("name") != "counter_return"
                or row["seq"] <= before["seq"] or row["seat"] != before["seat"]):
            self.fail("counter_receipt_identity", row)
        pending[1].update(next_state=row["seq"], execution=True, inferred=self.inferred())
        self.pending_counter = None


def classify(diff):
    if not diff:
        return "complete"
    k = diff["kind"]
    if k in ("missing_reorder_evidence", "missing_stage_send_evidence", "missing_encore_evidence"):
        return "capture_or_unsupported"
    if k == "menu_unavailable":
        reason = diff["reason"]
        if reason.startswith("capture_error:"):
            return "capture_error"
        if reason.partition(":")[0] in {"unsupported_action", "act_slot_invalid", "act_candidate",
                                        "act_identity_missing", "move_card_slot_invalid", "play_event_not_in_hand"}:
            return "unsupported_native_menu"
        if reason == "missing_menu":
            return "capture_or_unsupported"
        return "mapping" if "mapping" in reason or "identity" in reason else "invalid_frame"
    if k in ("mask", "candidate_encoding", "state_encoding"):
        return "encoding"
    if k in ("native_record_missing", "compound_menu_missing"):
        return "capture"
    if k == "shuffle_inventory_difference":
        return "random_or_inventory"
    if k == "decision_difference" and (diff.get("python_prompt") or "").startswith("是否将此卡放到卡组底?"):
        return "possible_missing_scry"
    if k in ("card_id_difference", "visible_state_difference"):
        return "visible_identity_or_state"
    if k == "state_difference":
        return "execution_or_state"
    if k in ("candidate_difference", "semantic_difference"):
        return "legal_menu"
    return "event_or_rule_unresolved"


def game_id(rows):
    # Ignore run-specific session metadata and event numbering when checking copies.
    evidence = [{k: v for k, v in row.items() if k not in ("seq", "game", "menu", "menu_failure")} for row in rows]
    return sha256(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main():
    from argparse import ArgumentParser
    from pathlib import Path
    from native_replay import CardDB, compare_game, read_tape

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--game-root", type=Path, required=True)
    parser.add_argument("--tape", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--card-parity", action="store_true", help="check non-main menus on new tapes")
    parser.add_argument("--sample-class", choices=("natural", "directed", "legacy"), default="natural")
    args = parser.parse_args()
    root = args.game_root / "Weiss Schwarz_Data/StreamingAssets/Cards"
    if not root.is_dir() or args.output.exists():
        parser.error("missing card library or output already exists")
    db = CardDB(root)
    seen, games, quarantined = set(), [], []
    for path in args.tape:
        raw = path.read_bytes()
        grouped = read_tape(path, raw)
        if not grouped:
            parser.error("empty replay tape")
        evidence = run_evidence(path, grouped, args.sample_class)
        if evidence["errors"]:
            quarantined.append(dict(tape_sha256=sha256(raw).hexdigest(), **evidence))
            continue
        for number, rows in grouped.items():
            digest = game_id(rows)
            if digest in seen:
                parser.error("duplicate replay game")
            seen.add(digest)
            result = compare_game(db, number, rows, tape_type=CardParityTape if args.card_parity else ParityTape)
            result.update(evidence=evidence, tape_sha256=sha256(raw).hexdigest(), game_sha256=digest,
                          category=classify(result["first_difference"]),
                          terminal=rows[-1]["type"] == "winner",
                          main_total=sum(r.get("decision") == "main_action" for r in rows))
            games.append(result)
    report = dict(engine=arena.engine_fingerprint(), effect_version=arena.EFFECT_SIGNATURE_VERSION,
                  action_encoding=arena.ACTION_ENCODING_VERSION, games=games, quarantined=quarantined)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
    print(dict(Counter(game["category"] for game in games)))
    return int(bool(quarantined) or not games or any(g["first_difference"] or not g["frames"]
                                or any(f["inferred"] or not f.get("execution") for f in g["frames"])
                                or (args.card_parity and (not g.get("card_frames") or any(
                                    f["inferred"] or not f.get("execution") for f in g["card_frames"])))
                                or any(k.startswith(("inferred_", "normalized_")) for k in g["matched_boundaries"])
                                for g in games))


if __name__ == "__main__":
    raise SystemExit(main())
