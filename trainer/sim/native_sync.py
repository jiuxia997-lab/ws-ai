"""Opt-in CH-0.7 sync/1 sideband. Never interpret missing context as a safe offer."""
from hashlib import sha256
import os
import re
from functools import lru_cache
from pathlib import Path
import cards
import torch
import arena
import yesno_policy as yn
from conditional_yesno import Resources, describe
from training_gate import search_risk

PIN = "cc75b2c3bb790f13db5039518be48cb75371855205a084720a77dfe71cbef525"
VERSION = "a2_sync_v1"


def require(ok, why):
    if not ok:
        raise ValueError("sync: " + why)


def integer(x, minimum=0):
    require(type(x) is int and x >= minimum, "integer")
    return x


@lru_cache(maxsize=128)
def _act_blocks(root, template):
    # Only the requested print's box. Reject aliases and ambiguous definitions.
    box = template.split("/")[-1].split("-")[0]
    require(re.fullmatch(r"[A-Za-z0-9]+", box), "ACT box")
    base = Path(root) / "Weiss Schwarz_Data/StreamingAssets"
    definitions = [card for f in (base/"Cards").glob(f"*/{box}/CardData.txt")
                   for card in cards.parse_carddata(f) if card.id == template]
    require(len(definitions) == 1, "ACT definition")
    card = definitions[0]
    macros = cards.parse_macros(base/"CommonEffects.txt")
    cards.expand_card(card, macros)
    # Also expand any remaining *Macro(...) keywords (e.g. Act1RestSelfSalvageBrainstorm) for native ACT signature verification.
    supported = cards.MACROS_BY_CATEGORY.get(card.cat, ())
    extra_calls = [f"*{kw}" for kw in card.kws
                   if kw.partition("(")[0] not in supported and kw.partition("(")[0] not in cards.APPENDED_MACROS
                   and kw.partition("(")[0] in macros]
    if extra_calls:
        _, extra_blocks = cards._expand_body(extra_calls, macros, 0)
        card.blocks.extend(extra_blocks)
    # Native ACT hashes include nested grants before Python hoists their blocks.
    for block in card.blocks:
        if block.label == "Act":
            block.wire_body = tuple(block.body)
    cards.extract_nested_blocks(card)
    cards.link_detached_grants(card)
    return [(i, b) for i, b in enumerate(card.blocks) if b.label == "Act"]


def resolve_act(template, ref, *, card_instance, simulator=False):
    inst = integer(card_instance)
    self_granted = (
        ref["granted"] is True
        and isinstance(ref["origin"], dict)
        and ref["origin"].get("id") == template
        and integer(ref["origin"].get("instance")) == inst
    )
    require(ref["kind"] == "act" and ref["map"] == arena.ACT_MAP_VERSION and
            integer(ref["schema"]) == 1 and ((not ref["granted"] and ref["origin"] is None) or self_granted) and
            ref["card"] == {"template": template, "instance": inst}, "ACT identity")
    blocks = [(i, b) for i, b in _act_blocks(os.environ.get("WS_GAME_ROOT", ""), template)
              if bool(getattr(b, "granted", False)) == bool(ref["granted"])]
    ordinal = integer(ref["ordinal"], 1)
    # Match multi-ACT cards unambiguously by (cost, lines_sha256) within valid ordinal range; no foreign grants.
    require(len(blocks) >= 1 and 1 <= ordinal <= len(blocks), "ACT ordinal")
    matched = []
    for i, b in blocks:
        b_cost = " ".join(b.arg.split())
        b_lines = ["{"] + [" ".join(l.split()) for l in getattr(b, "wire_body", b.body) if l.strip()] + ["}"]
        if (ref["semantic"]["cost"] == b_cost
                and sha256("\n".join(b_lines).encode()).hexdigest() == ref["semantic"]["lines_sha256"]):
            matched.append((i, b, b_cost))
    require(len(matched) == 1, "ACT signature")
    index, block, cost = matched[0]
    std_ok = re.fullmatch(r"(?:[1-9]\d* )?(?:Discard 1 Any (?:&&& )?)?(?:RestSelf|SendSelf (?:Memory|WaitingRoom|BottomOfDeck|Hand|Clock))", cost)
    send_ok = re.fullmatch(
        r"(?:[1-9]\d* )?(?:"
        r"Send 1 (?:Memory|WaitingRoom) Other(?: && [^&]+)?(?: &&& SendSelf (?:Memory|WaitingRoom|BottomOfDeck|Hand|Clock))?"
        r"|SendSelf (?:Memory|WaitingRoom|BottomOfDeck|Hand|Clock) &&& Send 1 (?:Memory|WaitingRoom) Other(?: && [^&]+)?"
        r")",
        cost,
    )
    wr_clk_ok = re.fullmatch(r"(?:[1-9]\d* )?SendFromWaitingRoomToBottom 1 Clock [^&]+(?: &&& SendSelf (?:Memory|WaitingRoom|BottomOfDeck|Hand|Clock))?", cost)
    if simulator:
        # In-process SimulationFrame only. The native wire has a separate payment proof.
        import python_acts
        require(std_ok or send_ok or wr_clk_ok or not python_acts.unsupported(block),
                "simulator ACT payment unsupported")
    else:
        require(bool(std_ok or send_ok or wr_clk_ok), "ACT payment unsupported")
    return index


def validate_act_return(row, action, before):
    proof = row["act"]
    cost = action["ability"]["semantic"]["cost"].split()
    stock = int(cost[0]) if cost[0].isdigit() else 0
    send_self_zone = cost[cost.index("SendSelf") + 1] if "SendSelf" in cost and cost.index("SendSelf") + 1 < len(cost) else "stage"
    require(proof["identity"] == action["ability"]["id"] and
            integer(proof["dispatch"], 1) < integer(proof["payment"], 1) < integer(proof["effect"], 1)
            and proof["done"] is True and proof["queue"] is True and
            integer(proof["before"]) == before and integer(proof["after"]) == before-stock and
            proof["rest"] is ("RestSelf" in cost) and
            (proof["zone"] == send_self_zone
             or (send_self_zone == "BottomOfDeck" and proof["zone"] in ("Deck", "deck", "BottomOfDeck"))) and
            integer(proof["discard"]) == int("Discard" in cost), "ACT receipt")


def validate_checkpoint(path, data, *, v2_sha256=None):
    actual = sha256(path.read_bytes()).hexdigest()
    if v2_sha256 is None:
        require(actual == PIN, "not frozen A2")
    else:
        require(data.get("network_version") in (2, 3) and actual == v2_sha256, "untrusted ArenaNet v2")
    schema_ok = (data["feature_schema_version"] == 2
                 or (data["feature_schema_version"] == 3 and data.get("network_version") == 3))
    require(schema_ok and data["action_encoding_version"] == 2
            and data["policy_arch_version"] == "hierarchical_v1"
            and data["independent_critic_encoder"] is True and data["yesno_mode"] == "learned_v1"
            and data["placement_mode"] == 1 and data["direct_clock_version"] == 1, "architecture")
    vocab = data["card_vocab"]
    min_vocab = 79
    vocab_ok = (len(vocab) >= min_vocab) if data.get("network_version", 1) >= 3 else (len(vocab) == min_vocab)
    require(vocab_ok and len(vocab) == len(set(vocab)) and all(isinstance(v, str) and v for v in vocab), "vocab")


def context(frame):
    sync = frame["sync"]
    require(sync["version"] == VERSION and integer(frame["turn"], 1) == sync["turn"]
            and type(sync["turn"]) is int, "version or turn")
    main, moves = integer(sync["main"]), integer(sync["moves"])
    require(moves <= main, "action counts")
    stage = sync["stage"]
    require(isinstance(stage, list) and len(stage) == 5, "stage")
    ids = [integer(x) for x in stage if x is not None]
    require(len(ids) == len(set(ids)) and all(bool(card) == (uid is not None)
            for uid, card in zip(stage, frame["me"]["stage"], strict=True)), "stage identity")
    slots = dict(zip(arena.STAGE_ORDER, stage, strict=True))
    prior = sync["last"]
    last = None
    if prior is not None:
        a, b = integer(prior["from"]), integer(prior["to"])
        pair = prior["pair"]
        require(moves and a != b and max(a, b) < 5 and 1 <= len(pair) <= 2
                and len(set(pair)) == len(pair) and all(integer(v) >= 0 for v in pair), "swap")
        last = (frame["turn"], frame["p"]-1, arena.STAGE_ORDER[a], arena.STAGE_ORDER[b], frozenset(pair))
    return slots, last


def features(frame, actions):
    slots, last = context(frame)
    for a in actions:
        if a.kind == "use_act":
            require(a.slot in slots and slots[a.slot] == integer(a.instance) and
                    frame["me"]["stage"][arena.STAGE_ORDER.index(a.slot)] == a.card["id"], "ACT slot")
        if a.kind == "move":
            require(slots[a.slot] == integer(a.instance), "moving instance")
    return dict(feature_schema_version=2, main_actions_this_turn=frame["sync"]["main"],
                stage_moves_this_turn=frame["sync"]["moves"],
                reverse_flags=[arena.is_reverse_of_last_move(a, last, frame["turn"], frame["p"]-1, slots)
                               for a in actions])


def request_features(frame):
    e = frame["sync"]["effect"]
    cmd = e["command"]
    line = e["lines"][integer(e["pc"])]
    if frame["t"] == "choose":
        return dict(amt=1, opt=frame["opt"], meta=cmd)
    if cmd == "PayCost":
        return dict(opt=1, meta="Pay " + line.removeprefix("PayCost ") + "?")
    if cmd == "RevealUpTo":
        return dict(opt=1, meta="Reveal one more card from the deck?")
    require(cmd in ("Question", "Question_Obvious"), "no Python binary contract")
    return dict(amt=1, opt=1, meta=line.partition(" ")[2])


def effect(frame):
    e = frame["sync"]["effect"]
    if frame["t"] not in ("yesno", "choose"):
        require(e is None, "foreign effect")
        return None, False
    require(frame["protocol"] == 1 and frame["amt"] == 1 and integer(e["parent"], 1)
            and integer(e["uid"]) >= 0 and isinstance(e["source"], str) and e["source"], "parent")
    lines = e["lines"]
    pc = integer(e["pc"])
    require(isinstance(lines, list) and pc < len(lines) and all(type(l) is str for l in lines), "program")
    cmd = lines[pc].split()
    require(cmd and e["command"] == cmd[0], "instruction")
    require(lines[0] != "{" or (lines[-1] == "}" and 0 < pc < len(lines)-1), "program boundary")
    me = frame["me"]
    if frame["t"] == "yesno":
        require(frame["opt"] == 1 and e["route"] in ("question", "auto", "payment")
                and (cmd[0] == "PayCost") == (e["route"] == "payment"), "yesno origin")
        body = lines[1:-1] if lines[0] == "{" and lines[-1] == "}" else lines
        offer = None
        if e["route"] == "payment" and pc == int(body is not lines):
            offer = describe(body, Resources(me["stk"], me["hnd"], sum(map(bool, me["stage"])),
                                             me["lv"], me["clk"]))
        return yn.encode(offer), False
    minimum = integer(e["min"])
    require(e["route"] == "target" and integer(e["max"]) == 1 and minimum in (0, 1)
            and frame["opt"] == 1-minimum and e["pool"] and len(e["pool"]) == len(set(e["pool"])),
            "not a single choice")
    require([integer(v) for v in e["pool"]] == [a["target"] for a in frame["actions"] if not a["skip"]]
            and e["ids"] == [c["id"] for c in frame["cards"] if c is not None], "pool order")
    deck_search = (cmd[0] == "SearchDeck"
                   or (cmd[0] in ("SearchLocationForTargets", "SearchLocationForMultipleTargets")
                       and len(cmd) > 1 and cmd[1] == "Deck"))
    if deck_search or {"identity", "tokens", "uids"}.intersection(e):
        require(deck_search and e.get("identity") == "tx_token_v1"
                and isinstance(e.get("tokens"), list) and isinstance(e.get("uids"), list)
                and [integer(v, 1) for v in e["tokens"]] == e["pool"]
                and len(e["uids"]) == len(e["pool"]) <= me["dk"], "search tokens")
        assigned = [u for u in e["uids"] if integer(u)]
        require(len(assigned) == len(set(assigned)), "duplicate assigned uid")
    if cmd[0] in ("SearchDeck", "SearchWaitingRoom"):
        deck = cmd[0] == "SearchDeck"
        from effects import LOCATIONS
        args = cmd[1:]
        if args and args[0].lower() in LOCATIONS:
            require(LOCATIONS[args.pop(0).lower()] == ("deck" if deck else "wr"), "search command zone")
        limits = []
        while args and args[0].isdigit() and len(limits) < 2:
            limits.append(int(args.pop(0)))
        bounds = (limits[0], limits[-1]) if limits else (0, 1)
        require(e["zone"] == ("deck" if deck else "other") and bounds == (minimum, 1), "search location")
        if not deck:
            require(len(e["pool"]) <= me["wr"], "waiting pool")
            return None, False
        risk = search_risk(me["lv"], me["clk"], me["dk"], minimum, 1, len(e["pool"]))
        return None, bool(risk and risk["options"])
    require(e["zone"] == ("deck" if deck_search else "other"), "zone")
    if cmd[0] == "ChooseCard":
        # effects._exec: a single 0..1 choice over the current target pool.
        require(minimum == 0, "ChooseCard must be optional")
    elif cmd[0] in ("ChooseCardsFromTargets", "ChooseCharactersFromTargets", "SearchLocationForTargets",
                    "SearchLocationForMultipleTargets"):
        i = 2 if cmd[0] in ("SearchLocationForTargets", "SearchLocationForMultipleTargets") else 1
        require(cmd[i:i+2] == [str(minimum), "1"]
                or (cmd[0] == "ChooseCharactersFromTargets" and cmd[1:3] == ["1", "1"] and minimum == 0)
                or (cmd[0] == "SearchLocationForMultipleTargets" and cmd[i:i+2] == [str(minimum), "X"]),
                "bounds disagree")
    else:
        require(cmd[0] in ("ChooseCharacter", "ChooseCharacterOptional", "ChooseCharacterFromTargets",
                            "ChooseCharacterFromTargets_Optional")
                and minimum == int("Optional" not in cmd[0]), "unproven single")
    if deck_search:
        risk = search_risk(me["lv"], me["clk"], me["dk"], minimum, 1, len(e["pool"]))
        return None, bool(risk and risk["options"])
    return None, False


def menu(frame, actions, encoded):
    _, danger = effect(frame)
    if frame["t"] == "yesno":
        require([a.kind for a in actions] == ["decline", "accept"], "binary menu")
    if frame["t"] == "choose":
        require([a.skip for a in actions] == [False]*len(frame["sync"]["effect"]["pool"])
                + [True]*frame["opt"], "choice skip")
        if danger:
            require(len(actions) == 2 and actions[-1].skip, "last card")
            encoded[-1, arena.PRIOR_COLUMN] = -2


def _valid_mass(frame, lp):
    if abs(lp.exp().sum().item()-1) <= 1e-6:
        return True
    # Only a local simulation frame can use this check. Never change wire
    # validation or the probabilities consumed by candidate selection.
    if lp.dtype != torch.float32 or frame.get("prior_protocol") != "simulator_projection_native_infer":
        return False
    from live_search import SimulationFrame
    return (isinstance(frame, SimulationFrame)
            and abs(lp.double().exp().sum().item()-1) <= 1e-6 + torch.finfo(lp.dtype).eps)


def _check_outputs(lp, value, allowed):
    require(value.numel() == 1 and bool(torch.isfinite(value).all()), "policy nonfinite value")
    require(lp.shape == (1, len(allowed)), "policy width")
    require(any(allowed), "policy all blocked")
    legal = torch.tensor([allowed], device=lp.device)
    require(bool(torch.isfinite(lp[legal]).all()), "policy nonfinite legal score")
    require(bool(torch.isneginf(lp[~legal]).all()), "policy forbidden mass")


def distribution(model, frame, state, candidates, actions, ids, mask):
    require(len(actions) > 0 and len(candidates) == len(actions), "policy empty or incomplete menu")
    require(mask.dtype == torch.bool and mask.shape == (len(actions),) and bool(mask.all()),
            "policy invalid dense mask")
    vector, danger = effect(frame)
    cats = arena.action_categories(frame["t"], actions)
    def compute():
        return model.policy_distribution(
            state[None], candidates[None], ids, categories=torch.tensor([cats]), mask=mask[None],
            yesno_v1=yn.batch([vector]) if vector is not None else None)
    blocked = vector is not None and yn.direct_clock(vector)
    allowed = [not (blocked and a.kind == "accept") for a in actions]
    lp, _, _, value = compute()
    _check_outputs(lp, value, allowed)
    if not _valid_mass(frame, lp):
        require(lp.dtype == torch.float32 and isinstance(model, arena.ArenaNetV3)
                and not model.training, "policy invalid mass")
        token = arena.precise_hierarchy.set(True)
        try:
            corrected, _, _, repeated_value = compute()
        finally:
            arena.precise_hierarchy.reset(token)
        _check_outputs(corrected, repeated_value, allowed)
        require(torch.equal(repeated_value, value), "policy inconsistent value")
        require(_valid_mass(frame, corrected), "policy invalid mass after precise hierarchy")
        lp = corrected
    return dict(categories=cats, log_probs=[v if torch.isfinite(x) else None for v, x in zip(lp[0].tolist(), lp[0])],
                probabilities=lp[0].exp().tolist(), direct=blocked, last=danger, value=value.item(),
                yesno_v1=vector)
