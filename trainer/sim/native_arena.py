"""Versioned native inference and offline audit for the Arena policy."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
import re
from math import isfinite
from pathlib import Path
import socketserver
import sys
from time import perf_counter

import torch

import act_map
import native_sync as sync
import quest_features as qf

_NATIVE_CARD_DB = None


def _get_native_card_db():
    global _NATIVE_CARD_DB
    if _NATIVE_CARD_DB is None:
        root = os.environ.get("WS_GAME_ROOT")
        if root:
            cards_dir = Path(root) / "Weiss Schwarz_Data/StreamingAssets/Cards"
            if cards_dir.is_dir():
                import cards as _cards
                _NATIVE_CARD_DB = _cards.CardDB(cards_dir)
    return _NATIVE_CARD_DB
import arena
from state import STAGE_ORDER


DECISION_TYPES = frozenset(arena.LIVE_DECISIONS)
PUBLIC_FIELDS = frozenset(("lv", "clk", "stk", "hnd", "dk", "wr", "mem", "clx", "stage"))
KINDS = {
    "main_action": frozenset(arena.MAIN_ACTION_KINDS),
    "attack_choice": frozenset(("attack_choice", "skip")),
    "attack_mode": frozenset(("direct", "side", "frontal")),
    "clock": frozenset(("clock", "skip")),
    "level": frozenset(("level",)),
    "climax_play": frozenset(("climax_play", "skip")),
}


def slot_name(index):
    if index is None or index == -1:
        return None
    if type(index) is not int or not 0 <= index < len(STAGE_ORDER):
        raise ValueError("invalid stage slot")
    return STAGE_ORDER[index]


def public_view(player):
    return {key: player[key] for key in PUBLIC_FIELDS}


def project(frame, *, resolve_act=act_map.resolve, resolve_hand=None):
    """Translate a native wire frame without consulting private oracle fields."""
    protocol = frame["protocol"]
    hand = protocol == 3
    if hand:
        if (resolve_hand is None or frame.get("contract") != "replay_hand_v1"
                or frame["t"] != "main_action" or frame.get("act_map") != arena.ACT_MAP_VERSION
                or frame.get("map_sha256") != act_map.describe()["sha256"]
                or not any(a["kind"] == "hand_action" for a in frame["actions"])):
            raise ValueError("hand replay contract unavailable")
        legacy = False
    elif protocol == 1:
        legacy = True
        if frame.get("contract") is not None or frame.get("act_map") is not None:
            raise ValueError("legacy protocol cannot carry an ACT contract")
    elif protocol == arena.WIRE_PROTOCOL_VERSION:
        legacy = False
        if frame.get("contract") != arena.ACT_CONTRACT_VERSION:
            raise ValueError("native ACT contract is missing or incompatible")
        if frame.get("act_map") != arena.ACT_MAP_VERSION:
            raise ValueError("native ACT map version is incompatible")
        if frame.get("map_sha256") != act_map.describe()["sha256"]:
            raise ValueError("native ACT map hash is incompatible")
    else:
        raise ValueError("native decision protocol is incompatible")
    if (frame["encoding"] != (arena.HAND_REPLAY_ENCODING if hand else arena.ACTION_ENCODING_VERSION)
            or frame["scope"] != "native_rule_candidates"):
        raise ValueError("native decision protocol, action encoding or scope is incompatible")
    kind = frame["t"]
    if (type(frame["p"]) is not int or frame["p"] not in (1, 2) or (kind not in DECISION_TYPES
            and not ("sync" in frame and kind in ("choose", "yesno")))
            or not isinstance(frame["session"], str) or not frame["session"]
            or any(type(frame[key]) is not int or frame[key] <= 0 for key in ("episode", "decision"))):
        raise ValueError("invalid seat or decision type")
    req = {"t": kind}
    if kind in ("clock", "level", "climax_play"):
        if frame["amt"] != 1 or bool(frame["opt"]) != (kind != "level"):
            raise ValueError("unsupported choice cardinality")
        req.update(amt=1, opt=int(frame["opt"]))
    extra = "sync" in frame and kind in ("yesno", "choose")
    if extra:
        req.update(sync.request_features(frame))
    actions = []
    for index, (item, card) in enumerate(zip(frame["actions"], frame["cards"], strict=True)):
        name = item["kind"]
        if extra:
            binary = kind == "yesno"
            skip = name in ("skip", "decline")
            if (item["skip"] is not skip or item["amount"] != int(not skip)
                    or any(item[k] is not None for k in ("instance", "source", "ability"))
                    or item["slot"] != -1 or item["destination"] != -1
                    or (binary and name not in ("decline", "accept"))
                    or (not binary and name not in ("choose", "skip"))
                    or (card is None) != (binary or skip)
                    or (item["target"] is None) != (binary or skip)):
                raise ValueError("invalid synchronous candidate")
            if binary:
                actions.append(arena.Action(not skip, skip=skip, kind=name, amount=int(not skip)))
                continue
        skip = name in ("pass", "skip")
        if not extra and ((name not in KINDS[kind] and not (hand and name == "hand_action"))
                or item["skip"] is not skip
                or item["amount"] != (0 if skip else 1)
                or (card is None) != skip):
            raise ValueError("invalid native candidate")
        slot = slot_name(item["slot"])
        destination = slot_name(item["destination"])
        if name == "move" and (slot is None or destination is None or slot == destination
                               or item["source"] != slot):
            raise ValueError("invalid stage move")
        if name == "play_char" and (slot is None or destination != slot or item["source"] != "hand"):
            raise ValueError("invalid stage placement")
        ability_ref = item["ability"]
        ability_index = None
        if name == "hand_action":
            if (not hand or item["source"] != "hand" or slot is not None or destination is not None
                    or not isinstance(ability_ref, dict) or item["target"] is not None):
                raise ValueError("invalid hand replay action")
            ability_index = resolve_hand(card["id"], ability_ref, item["instance"])
        elif name == "use_act":
            if "sync" in frame and (item["source"] != slot or destination is not None or item["target"] is not None):
                raise ValueError("invalid ACT origin")
            if legacy:
                raise ValueError("legacy protocol cannot carry native ACT")
            if not isinstance(ability_ref, dict):
                raise ValueError("native ACT has no mapped ability")
            ordinal = ability_ref.get("ordinal")
            expected_id = "nact:{}:{}:{}:{}:{}".format(
                frame["session"], frame["episode"], frame["decision"],
                item["instance"], ordinal)
            if ability_ref.get("id") != expected_id:
                raise ValueError("native ACT decision identity mismatch")
            if ability_ref.get("slot") != slot:
                raise ValueError("native ACT slot mismatch")
            if ability_ref.get("category") != "Act":
                raise ValueError("native ACT category mismatch")
            granted = ability_ref.get("granted")
            origin = ability_ref.get("origin")
            if type(granted) is not bool or granted != (origin is not None):
                raise ValueError("native ACT grant origin mismatch")
            if granted and (not isinstance(origin, dict) or not origin.get("id")
                            or type(origin.get("effectNumber")) is not int):
                raise ValueError("native ACT grant origin is invalid")
            try:
                template = card["id"] if card is not None else None
                if "sync" in frame:
                    from live_search import SimulationFrame
                    ability_index = sync.resolve_act(template, ability_ref, card_instance=item["instance"],
                                                     simulator=isinstance(frame, SimulationFrame))
                else:
                    ability_index = resolve_act(template, ability_ref, card_instance=item["instance"])
            except act_map.MappingError as exc:
                raise ValueError(f"native ACT mapping rejected: {exc}") from exc
        elif ability_ref is not None:
            raise ValueError("non-ACT candidate carries an ability identity")
        if card is not None:
            if card["i"] != index:
                raise ValueError("card index disagrees with candidate order")
            # Match encode.card_json and Engine._act_card, including the position
            # convention encoded by historical Python checkpoints.
            card = {k: card[k] for k in ("id", "lv", "co", "pw", "so", "col", "cat", "tr", "st", "arenaStand")}
            stand = bool(card.pop("arenaStand"))
            card.update(pos=int(stand), rest=not stand, fa=1, cb=0)
            if kind == "main_action" and slot is not None:
                card["slot"] = slot
            if kind == "attack_mode":
                card["mode"] = name
        elif name == "pass":
            card = {"id": "", "col": 4, "cat": "H", "slot": "pass"}
        actions.append(arena.Action(index, card, slot, skip, kind=name, instance=item["instance"],
                                    source=item["source"], destination=destination,
                                    ability_index=ability_index, target=item["target"], amount=item["amount"],
                                    ability_ref=ability_ref if name == "use_act" else None))
    if not actions or len({a.semantic_key for a in actions}) != len(actions):
        raise ValueError("empty or ambiguous native candidate table")
    encoded_identity = [(a.kind, a.instance, a.source, a.slot, a.destination,
                         a.ability_index, a.target, a.amount) for a in actions]
    if len(set(encoded_identity)) != len(encoded_identity):
        raise ValueError("multiple native abilities share one Python ability index")
    if not extra and kind != "attack_mode" and sum(a.skip for a in actions) != (kind != "level"):
        raise ValueError("unexpected pass/skip legality")
    public = frame["arena"]
    colors = [{color for i, color in enumerate("YGRB") if public[key] & (1 << i)}
              for key in ("meColors", "opColors")]
    state, candidates = arena.encode_decision(req, actions, public_view(frame["me"]), public_view(frame["op"]),
                                              own_turn=public["ownTurn"], first_turn=public["firstTurn"],
                                              known=(public["meKnown"], public["opKnown"]),
                                              colors=colors, facing=public["facing"],
                                              action_encoding=frame["encoding"],
                                              **(sync.features(frame, actions) if "sync" in frame else {}))
    if "sync" in frame:
        sync.menu(frame, actions, candidates)
    return state, candidates, actions


def identity(event):
    return event["session"], event["episode"], event["decision"]


def load_policy(checkpoint, *, sync_a2=False, v2_sha256=None):
    if v2_sha256 is not None and not sync_a2:
        raise ValueError("v2 requires explicit sync")
    data = arena.load_checkpoint(checkpoint)
    if arena.checkpoint_action_encoding(data) != arena.ACTION_ENCODING_VERSION:
        raise ValueError("native protocol v1 requires encoding v2; use the separate legacy evaluator")
    if sync_a2:
        sync.validate_checkpoint(Path(checkpoint), data, v2_sha256=v2_sha256)
    elif arena.checkpoint_feature_schema(data) != 1 or arena.checkpoint_policy_arch(data) != arena.POLICY_ARCH_FLAT_V1:
        raise ValueError("explicit sync negotiation required")
    model = arena.build_model_from_checkpoint(data).eval().requires_grad_(False)
    model.native_sync = sync_a2
    model.native_v2_pin = v2_sha256
    return model


def wire_mask(actions, width):
    """Dense, already projected native menu. Padding is never a candidate."""
    if not actions or len(actions) > width or len(set(a if isinstance(a, tuple) else a.semantic_key for a in actions)) != len(actions):
        raise ValueError("invalid native mask domain")
    return torch.tensor([True for _ in actions] + [False] * (width - len(actions)), dtype=torch.bool)


@torch.inference_mode()
def infer(model, frame, *, own_deck_ids=None):
    arena.validate_attack_target(frame)
    return _infer_projected(model, frame, own_deck_ids=own_deck_ids)


def _infer_projected(model, frame, *, own_deck_ids=None):
    active = getattr(model, "native_sync", False)
    if active != ("sync" in frame):
        raise ValueError("native protocol mismatch")
    state, candidates, actions = _checked_projection(frame) if active else project(frame)
    if getattr(model, "feature_schema_version", 1) >= arena.FEATURE_SCHEMA_V3:
        s_ext, c_ext = qf.extract_semantic_features_from_frame(frame, actions, _get_native_card_db(), own_deck_ids=own_deck_ids)
        state = torch.cat([state, torch.tensor(s_ext, dtype=torch.float32)], dim=0)
        candidates = torch.cat([candidates, torch.tensor(c_ext, dtype=torch.float32)], dim=1)
    ids = None
    if model.card_lookup:
        ids = torch.tensor([[model.card_lookup.get((a.card or {}).get("id"), 0) for a in actions]])
    mask = wire_mask(actions, len(actions))
    if active:
        return dict(identity=list(identity(frame)), seat=frame["p"], kind=frame["t"],
                    state=state.tolist(), candidates=candidates.tolist(), mask=mask.tolist(),
                    card_ids=ids[0].tolist(), order=frame["actions"],
                    **sync.distribution(model, frame, state, candidates, actions, ids, mask))
    logits, _ = model(state[None], candidates[None], ids)
    if not torch.isfinite(logits).all():
        raise ValueError("non-finite policy score")
    index = int(logits[0].masked_fill(~mask, -torch.inf).argmax())
    return {"identity": list(identity(frame)), "seat": frame["p"], "kind": frame["t"],
            "state": state.tolist(), "candidates": candidates.tolist(), "mask": mask.tolist(),
            "logits": logits[0].tolist(), "index": index,
            "wire_protocol": frame["protocol"],
            "act_map_sha256": act_map.describe()["sha256"] if frame["protocol"] != 1 else None,
            "action": frame["actions"][index]}


def serve(checkpoint, port, output, *, fixture_brd_act=None, fixture_recovery_card=None):
    torch.set_num_threads(1)
    model = load_policy(checkpoint)
    policy = sha256(checkpoint.read_bytes()).hexdigest()
    fixture_games = set()
    with output.open("x", encoding="utf-8") as log:
        class Handler(socketserver.StreamRequestHandler):
            def report_connection(self, stage, replies, error=None):
                event = {"event": "policy_connection", "stage": stage, "replies": replies,
                         "utc": datetime.now(timezone.utc).isoformat()}
                if error is not None:
                    event.update(error=type(error).__name__, winerror=getattr(error, "winerror", None),
                                 errno=error.errno)
                print(json.dumps(event), file=sys.stderr, flush=True)

            def handle(self):
                replies = 0
                while True:
                    try:
                        line = self.rfile.readline()
                    except (ConnectionResetError, ConnectionAbortedError) as exc:
                        self.report_connection("read_waiting_request", replies, exc)
                        return
                    if not line:
                        self.report_connection("eof", replies)
                        return
                    start = perf_counter()
                    frame = None
                    try:
                        frame = json.loads(line)
                        result = infer(model, frame)
                        index = result["index"]
                        game = tuple(result["identity"][:2])
                        if (fixture_brd_act is not None or fixture_recovery_card is not None) and game not in fixture_games:
                            fixture_index = next((i for i, item in enumerate(frame["actions"])
                                                  if item["kind"] == "use_act"
                                                  and (item["ability"]["card"]["template"] == fixture_recovery_card
                                                       or (item["ability"]["card"]["template"] == "BRD/W139-001"
                                                           and item["ability"]["ordinal"] == fixture_brd_act))), None)
                            if fixture_index is not None:
                                index = fixture_index
                                result["fixture_index"] = index
                                fixture_games.add(game)
                        response = "pick {} {} {} {}".format(*result["identity"], index)
                        result["policy_sha256"] = policy
                        result["policy_ms"] = (perf_counter() - start) * 1000
                    except (ValueError, KeyError, TypeError, RuntimeError, IndexError) as exc:
                        result = {"error": str(exc), "identity":
                                  [frame.get(k) for k in ("session", "episode", "decision")]
                                  if isinstance(frame, dict) else None}
                        response = "reject"
                    log.write(json.dumps(result, ensure_ascii=False) + "\n")
                    log.flush()
                    try:
                        self.wfile.write((response + "\n").encode("ascii"))
                    except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError) as exc:
                        self.report_connection("write_reply", replies, exc)
                        return
                    replies += 1

        with socketserver.TCPServer(("127.0.0.1", port), Handler) as server:
            map_info = act_map.describe()
            print(f"READY {port} {policy} protocol={arena.WIRE_PROTOCOL_VERSION} "
                  f"contract={arena.ACT_CONTRACT_VERSION} "
                  f"map={map_info['version']}:{map_info['sha256']}", flush=True)
            server.serve_forever()


def records(path):
    def unique_object(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON field")
        return obj

    def reject_nonfinite(_):
        raise ValueError("non-finite JSON number")

    records = []
    with path.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, 1):
            if line.strip():
                try:
                    records.append(json.loads(line, object_pairs_hook=unique_object,
                                              parse_constant=reject_nonfinite))
                except ValueError as exc:
                    raise ValueError(f"{path.name} line {number}: {exc}") from exc
    return records


TRACE_DIAGNOSTICS = frozenset(("act_probe", "act_move", "act_apply", "act_execution", "act_recall_fixture"))
ACT_DELEGATION = frozenset(("teacher_act_execution_disabled", "act_experiment_rejected",
                            "act_experiment_unverified"))
TEACHER_WITHOUT_REQUEST = frozenset((
    "teacher_unsupported", "teacher_unrepresented_native_action",
    "teacher_unrepresented_attack_target", "teacher_after_incomplete_attack",
    "teacher_offline_slot_patch",
))
VALIDATION_ERRORS = (ValueError, KeyError, TypeError, IndexError, RuntimeError, OverflowError)


def _log_identity(session, episode, decision=None, *, allow_zero=False):
    if (not isinstance(session, str) or not session or type(episode) is not int or episode <= 0
            or (decision is not None and
                (type(decision) is not int or decision < (0 if allow_zero else 1)))):
        raise ValueError("invalid log identity")
    return (session, episode) if decision is None else (session, episode, decision)


class TeacherLedger:
    """Pair main handoffs with actual coroutine entry and return in isolated runs."""
    def __init__(self, seat):
        if type(seat) is not int or seat not in (1, 2):
            raise ValueError("invalid controlled seat")
        self.seat = seat
        self.expected = None
        self.turn = None
        self.completed = 0
        self.counter = None
        self.counter_passes = 0

    def record(self, row):
        event = row["event"]
        if event in ("decision", "execution", "teacher_main", "fallback"):
            seat = row["p" if event == "decision" else "seat"]
            if type(seat) is not int or seat != self.seat:
                raise ValueError("wrong controlled seat")
        if event == "teacher_counter":
            turn, options = row["turn"], row["options"]
            if (type(row["seat"]) is not int or row["seat"] != self.seat or self.expected
                    or type(turn) is not int or turn < 1 or not isinstance(options, list)
                    or any(not isinstance(x, str) or not re.fullmatch(r"-?[0-9]+:(PlayEvent|UseBackup)", x)
                           for x in options) or len(set(options)) != len(options)):
                raise ValueError("invalid counter window")
            if row["phase"] == "enter" and self.counter is None:
                self.counter = (turn, options, "pass")
            elif row["phase"] == "return" and self.counter == (turn, options, "return"):
                self.counter = None
                self.counter_passes += 1
            else:
                raise ValueError("counter teacher order")
            return
        if event == "fallback" and row["reason"] == "isolated_counter_pass":
            if (not self.counter or self.counter[2] != "pass" or row["kind"] != "counter"
                    or type(row["decision"]) is not int or row["decision"] != 0):
                raise ValueError("unpaired counter pass")
            self.counter = (*self.counter[:2], "return")
            return
        if self.counter is not None:
            raise ValueError("incomplete counter takeover")
        if event == "teacher_main":
            turn = row["turn"]
            if type(turn) is not int or turn < 1:
                raise ValueError("invalid teacher turn")
            if row["phase"] == "enter" and self.expected == "enter":
                self.expected, self.turn = "return", turn
            elif row["phase"] == "return" and self.expected == "return" and self.turn == turn:
                self.expected = self.turn = None
                self.completed += 1
            else:
                raise ValueError("teacher order")
        elif self.expected == "enter" or (self.expected and event in ("terminal", "decision")):
            raise ValueError("incomplete teacher takeover")
        elif event == "fallback" and row["kind"] == "main_action" and row["reason"] in (
                "teacher_unrepresented_native_action", "policy_rejected"):
            if self.expected:
                raise ValueError("overlapping teacher handoff")
            self.expected = "enter"


def _index_evidence(trace, predictions, *, lifecycle):
    episodes = defaultdict(list)
    tables = {event: {} for event in ("decision", "execution", "fallback")}
    responses = {}
    failures = []

    def fail(key, reason):
        failures.append({"identity": key, "reason": reason})

    teachers = {}
    finished = set()
    last_decision = {}
    for row in trace:
        key = None
        try:
            if not isinstance(row, dict):
                raise ValueError("invalid trace")
            if row.get("directed", False) is not False:
                fail(None, "directed_trace")
            event = row["event"]
            if event in TRACE_DIAGNOSTICS:
                continue  # Private diagnostic records never contribute training fields.
            game = _log_identity(row["session"], row["episode"])
            key = game
            items = episodes[game]
            if game in finished:
                fail(game, "event_after_terminal")
            if lifecycle and not items and event != "reset":
                fail(game, "event_before_reset")
            items.append(row)
            if event == "reset" and "isolated_probe" in row:
                if row["isolated_probe"] is not True:
                    fail(game, "invalid_probe_marker")
                teachers[game] = TeacherLedger(row["controlled_seat"])
            if game in teachers:
                teachers[game].record(row)
                if event in ("teacher_main", "teacher_counter"):
                    continue
            if event == "reset":
                if "act_experiment" in row and type(row["act_experiment"]) is not bool:
                    fail(game, "invalid_act_experiment_mode")
                if len(items) != 1:
                    fail(game, "duplicate_or_late_reset")
            elif event == "terminal":
                finished.add(game)
                if row["winner"] not in ("p1", "p2", "draw"):
                    fail(game, "invalid_terminal_winner")
            elif event in tables:
                decision = row["decision"]
                key = _log_identity(*game, decision, allow_zero=event == "fallback")
                if len(key) != 3:
                    raise ValueError("missing decision number")
                if event == "decision":
                    if decision <= last_decision.get(game, 0):
                        fail(key, "decision_out_of_order")
                    else:
                        last_decision[game] = decision
                if event in ("fallback", "execution"):
                    if type(row["seat"]) is not int or row["seat"] not in (1, 2):
                        raise ValueError("invalid event seat")
                if event == "fallback":
                    if not all(isinstance(row[k], str) and row[k] for k in ("kind", "reason")):
                        raise ValueError("invalid fallback kind or reason")
                    if decision == 0:
                        if row["reason"] not in TEACHER_WITHOUT_REQUEST:
                            fail(game, f"unlinked_abnormal_fallback:{row['reason']}")
                        continue
                if key in tables[event]:
                    fail(key, f"duplicate_{event}")
                else:
                    tables[event][key] = row
                if event != "decision" and key not in tables["decision"]:
                    fail(key, f"{event}_without_preceding_decision")
            else:
                fail(game, "unknown_trace_event")
        except VALIDATION_ERRORS:
            fail(key, "invalid_trace_record")

    for row in predictions:
        key = None
        try:
            if not isinstance(row, dict):
                raise ValueError("invalid prediction")
            if row.get("directed", False) is not False:
                fail(None, "directed_prediction")
            fields = row["identity"]
            if not isinstance(fields, list) or len(fields) != 3:
                raise ValueError("invalid prediction identity")
            key = _log_identity(*fields)
            if len(key) != 3:
                raise ValueError("missing decision number")
            if key in responses:
                fail(key, "duplicate_prediction")
            else:
                responses[key] = row
            if key not in tables["decision"]:
                fail(key, "prediction_without_decision")
        except VALIDATION_ERRORS:
            fail(key, "invalid_prediction_record")

    for key, frame in tables["decision"].items():
        if key not in responses:
            fail(key, "missing_prediction")
        receipt, fallback = tables["execution"].get(key), tables["fallback"].get(key)
        if lifecycle and receipt is None and fallback is None:
            fail(key, "missing_execution_or_fallback")
        if receipt is not None and fallback is not None:
            fail(key, "execution_and_fallback")
        if fallback is not None and (fallback["kind"] != frame.get("t")
                                     or fallback["seat"] != frame.get("p")):
            fail(key, "fallback_identity_mismatch")
    if lifecycle:
        for game in episodes.keys() - finished:
            fail(game, "missing_terminal")
    if not episodes:
        fail(None, "empty_trace")
    return episodes, tables, responses, failures


def _checked_projection(frame):
    _log_identity(*identity(frame))
    if type(frame["protocol"]) is not int or type(frame["encoding"]) is not int:
        raise ValueError("invalid protocol or encoding type")
    if frame["protocol"] == 1 and frame.get("map_sha256") is not None:
        raise ValueError("legacy protocol cannot carry a map hash")
    kind = frame["t"]
    if not isinstance(frame["actions"], list) or not isinstance(frame["cards"], list):
        raise ValueError("invalid action or card list")
    expected_amount = int(kind in ("clock", "level", "climax_play", "yesno", "choose"))
    if (type(frame["amt"]) is not int or frame["amt"] != expected_amount
            or type(frame["opt"]) is not int or frame["opt"] not in (0, 1)):
        raise ValueError("invalid choice cardinality fields")
    for item in frame["actions"]:
        if set(item) != {"kind", "instance", "source", "slot", "destination", "ability", "target", "amount", "skip"}:
            raise ValueError("invalid candidate fields")
        _check_ability_fields(item["ability"])
        if type(item["amount"]) is not int or any(
            item[k] is not None and type(item[k]) is not int
            for k in ("slot", "destination", "instance", "target")
        ) or (item["source"] is not None and not isinstance(item["source"], str)):
            raise ValueError("invalid candidate field type")
    for side in ("me", "op"):
        for name in PUBLIC_FIELDS - {"stage"}:
            if type(frame[side][name]) is not int or frame[side][name] < 0:
                raise ValueError("invalid public zone count")
        if not isinstance(frame[side]["stage"], list) or len(frame[side]["stage"]) != len(STAGE_ORDER):
            raise ValueError("invalid public stage")
    for name in ("ownTurn", "firstTurn", "meKnown", "opKnown", "meColors", "opColors"):
        value = frame["arena"][name]
        if type(value) is not int or value < 0:
            raise ValueError("invalid public arena field")
    for name in ("ownTurn", "firstTurn"):
        if frame["arena"][name] not in (0, 1):
            raise ValueError("invalid public turn flag")
    for name in ("meColors", "opColors"):
        if frame["arena"][name] > 15:
            raise ValueError("invalid public color bitset")
    state, candidates, actions = project(frame)
    if not (torch.isfinite(state).all() and torch.isfinite(candidates).all()):
        raise ValueError("non-finite projected inputs")
    return state, candidates, actions


def _check_ability_fields(ability):
    if ability is None:
        return
    if not isinstance(ability, dict) or set(ability) != {
        "schema", "kind", "id", "card", "slot", "ordinal", "effect_number", "category",
        "granted", "origin", "semantic", "map",
    }:
        raise ValueError("invalid ability fields")
    if type(ability["schema"]) is not int or type(ability["effect_number"]) is not int:
        raise ValueError("invalid ability number")
    card, semantic, origin = ability["card"], ability["semantic"], ability["origin"]
    if set(card) != {"template", "instance"} or type(card["instance"]) is not int:
        raise ValueError("invalid ability card")
    if set(semantic) != {"cost", "text_sha256", "lines_sha256", "requirement_sha256", "activation_limit"}:
        raise ValueError("invalid ability fingerprint fields")
    if (not isinstance(semantic["cost"], str) or type(semantic["activation_limit"]) is not int
            or any(not isinstance(semantic[k], str) for k in ("text_sha256", "lines_sha256", "requirement_sha256"))):
        raise ValueError("invalid ability fingerprint types")
    if origin is not None and (set(origin) != {"id", "instance", "effectNumber", "category"}
                               or type(origin["instance"]) is not int
                               or not isinstance(origin["category"], str)):
        raise ValueError("invalid ability origin")


def _same_wire_value(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _same_tensor_values(actual, expected):
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(_same_tensor_values(a, b) for a, b in zip(actual, expected)))
    if type(expected) is bool:
        return actual is expected
    return type(actual) in (int, float) and actual == expected


def _checked_prediction(frame, row, projected, *, legacy_v1, policy_sha=None, sampled=False):
    if not sampled and ("behavior" in row or "candidate_order" in row):
        raise ValueError("sampled prediction requires isolated verifier")
    if "error" in row:
        raise ValueError("prediction_rejected")
    if "fixture_index" in row:
        raise ValueError("fixture_selection_requires_independent_audit")
    if (type(row["seat"]) is not int or row["seat"] != frame["p"] or row["kind"] != frame["t"]):
        raise ValueError("prediction_identity_mismatch")
    policy = row["policy_sha256"]
    if not isinstance(policy, str) or not policy or (policy_sha is not None and policy != policy_sha):
        raise ValueError("missing_or_wrong_policy")
    protocol = frame["protocol"]
    expected_map = frame["map_sha256"] if protocol != 1 else None
    # Historical v1 predictions lacked both metadata fields. Partial metadata is never migrated.
    historical = (legacy_v1 and protocol == 1 and "wire_protocol" not in row
                  and "act_map_sha256" not in row)
    if not historical and (type(row.get("wire_protocol")) is not int or row["wire_protocol"] != protocol
                           or "act_map_sha256" not in row or row["act_map_sha256"] != expected_map):
        raise ValueError("prediction_protocol_or_map_mismatch")
    state, candidates, actions = projected
    trusted = {"state": state.tolist(), "candidates": candidates.tolist(), "mask": [True] * len(actions)}
    for field, expected in trusted.items():
        if not _same_tensor_values(row[field], expected):
            raise ValueError(f"prediction_{field}_mismatch")
    index, logits = row["index"], row["logits"]
    if (type(index) is not int or not 0 <= index < len(actions)
            or not isinstance(logits, list) or len(logits) != len(actions)
            or any(type(v) not in (int, float) or not isfinite(v) for v in logits)
            or (not sampled and index != max(range(len(actions)), key=logits.__getitem__))
            or not _same_wire_value(row["action"], frame["actions"][index])):
        raise ValueError("invalid_policy_choice")
    # Allow only known metadata and rebuild features and action from the verified frame.
    result = dict(trusted, identity=list(identity(frame)), seat=frame["p"], kind=frame["t"],
                  logits=logits, index=index, action=frame["actions"][index], policy_sha256=policy,
                  wire_protocol=protocol, act_map_sha256=expected_map)
    if "policy_ms" in row:
        if type(row["policy_ms"]) not in (int, float) or not isfinite(row["policy_ms"]) or row["policy_ms"] < 0:
            raise ValueError("invalid_policy_timing")
        result["policy_ms"] = row["policy_ms"]
    return result, historical


def _act_settlement(receipt):
    evidence = receipt.get("act_evidence") if receipt else None
    if not isinstance(evidence, dict) or type(evidence.get("schema")) is not int or evidence["schema"] != 2:
        return None
    if "fault_injected" in evidence:
        return None
    outcome = evidence.get("outcome")
    costs, targets = evidence.get("costs"), evidence.get("target_counts")
    optional = evidence.get("optional_answer")
    if (outcome not in ("settled", "declined") or evidence.get("effect_completed") is not True
            or evidence.get("queue_completed") is not True or optional is not None and type(optional) is not bool
            or not isinstance(costs, list) or not costs
            or not isinstance(targets, list) or any(type(n) is not int or n < 0 for n in targets)
            or any(type(evidence.get(k)) is not int or evidence[k] < 0 for k in ("slot_choices", "effect_moves"))):
        return None
    selections, moves = evidence.get("targets"), evidence.get("effect_move_tokens")
    if (not isinstance(selections, list) or len(selections) != len(targets)
            or any(not isinstance(row, list) or len(row) != count for row, count in zip(selections, targets))
            or not isinstance(moves, list) or len(moves) != evidence["effect_moves"]
            or any(type(token) is not int or token <= 0 for row in [*selections, moves] for token in row)):
        return None
    fields = (("stock_paid", "expected_stock"), ("rested", "expected_rested"), ("sent", "expected_sent"))
    for index, cost in enumerate(costs):
        if (not isinstance(cost, dict) or cost.get("scope") != ("activation" if index == 0 else "effect")
                or cost.get("engine_committed") is not True or cost.get("verified") is not True
                or not isinstance(cost.get("parts"), list) or not cost["parts"]
                or any(not isinstance(part, str) or not part for part in cost["parts"])
                or type(cost.get("moves")) is not int or cost["moves"] < 0
                or any(type(cost.get(key)) is not int or cost[key] < 0 for names in fields for key in names)
                or any(cost[actual] != cost[expected] for actual, expected in fields)):
            return None
    if outcome == "declined" and (optional is not False or len(costs) != 1):
        return None
    if outcome == "settled" and (optional is False or optional is True and len(costs) == 1):
        return None
    # Derive the plan from the verified ability map, never from the receipt's
    # copies of actual and expected fields.
    try:
        action = receipt["action"]
        ability = action["ability"]
        card_id = ability["card"]["template"]
        block = act_map.resolve(card_id, ability, card_instance=action["instance"])
    except (KeyError, TypeError, AttributeError, ValueError):
        return None
    brd = evidence.get("brd")
    if not isinstance(brd, dict):
        return None
    paid = [(cost["parts"], cost["stock_paid"], cost["rested"], cost["sent"]) for cost in costs]
    if card_id in ("STS/W140-008", "STS/W140-024"):
        contract = evidence.get("recovery")
        if not isinstance(contract, dict) or outcome != "settled" or optional is not None:
            return None
        choices = contract.get("choices")
        prompts = contract.get("prompts")
        if (type(prompts) is not int or prompts < 0 or not _same_wire_value(prompts, contract.get("selection_points"))
                or not isinstance(choices, list)
                or len(choices) > prompts or any(type(token) is not int or token <= 0 for token in choices)
                or not _same_wire_value(choices, contract.get("moved_to_hand"))
                or not _same_wire_value(choices, contract.get("final_in_hand")) or any(token not in moves for token in choices)):
            return None
        if card_id == "STS/W140-024":
            # Older receipts only established the positive one-target path.
            eligible = contract.get("eligible_count", 1)
            if (block != 0 or paid != [(["Stock", "SendSelf"], 0, 0, 1)]
                    or prompts != 1 or type(eligible) is not int or eligible < 0
                    or len(choices) != min(1, eligible) or contract.get("source_in_memory") is not True
                    or any(token not in choices for row in selections for token in row)
                    or ("eligible_count" in contract and not _same_wire_value(choices, list(dict.fromkeys(moves))))):
                return None
        else:
            hits = brd.get("hits")
            if (block != 2 or paid != [(["Stock", "RestSelf"], 1, 1, 0)] or brd.get("source_rested") is not True
                    or type(hits) is not int or not 0 <= hits <= 4 or prompts != hits
                    or not _same_wire_value(brd.get("brainstorm_count"), 4) or not _same_wire_value(brd.get("flips"), 4)):
                return None
        return outcome
    if card_id in ("STS/W140-013", "STS/W140-019", "STS/W140-077"):
        return outcome if outcome == "settled" and optional is None and _verified_sts(card_id, block, paid, evidence) else None
    if card_id != "BRD/W139-001":
        return None
    if block == 1:
        expected = [(["Stock"], 0, 0, 0)]
        if outcome == "declined":
            if paid != expected or any(targets) or moves or brd.get("placed_token") != 0:
                return None
        else:
            expected.append((["Stock", "SendSelf"], 1, 0, 1))
            selection = brd.get("placement_targets")
            token, slot = brd.get("placed_token"), brd.get("final_slot")
            if (optional is not True or brd.get("source_sent") is not True or paid != expected
                    or type(token) is not int or type(slot) is not int
                    or not isinstance(selection, list) or len(selection) > 1):
                return None
            if selection:
                entered = brd.get("entered_slot")
                if (type(selection[0]) is not int or token != selection[0] or token <= 0
                        or not 0 <= slot < 5 or type(entered) is not int or entered != slot
                        or brd.get("moved_from_waiting_room") is not True):
                    return None
            elif token != 0 or slot != -1 or any(targets):
                return None
    elif block == 0:
        if outcome != "settled" or optional is not None or paid != [(["Stock", "RestSelf"], 1, 1, 0)]:
            return None
        keys = ("brainstorm_count", "flips", "hits", "peeked", "kept", "discarded")
        if any(type(brd.get(key)) is not int for key in keys) or brd.get("source_rested") is not True:
            return None
        count, flips, hits, peeked, kept, discarded = (brd[key] for key in keys)
        if count != 4 or flips != 4 or not 0 <= hits <= 4 or (peeked, kept, discarded) != (3*hits, hits, 2*hits):
            return None
    else:
        return None
    return outcome


def _verified_sts(card_id, block, paid, evidence):
    proof = evidence.get("sts")
    if not isinstance(proof, dict) or proof.get("source_sent") is not True:
        return False
    choices = proof.get("choices")
    if not isinstance(choices, list) or any(type(token) is not int or token <= 0 for token in choices):
        return False
    if card_id == "STS/W140-013":
        hits = proof.get("climaxes")
        return (block == 1 and paid == [(["Stock", "SendSelf"], 0, 0, 1)]
                and _same_wire_value(proof.get("own_mill"), 2)
                and _same_wire_value(proof.get("opponent_mill"), 2)
                and type(hits) is int and 0 <= hits <= 4
                and (len(choices) in (1, 2) if hits else not choices)
                and _same_wire_value(choices, proof.get("bounced")))
    if card_id == "STS/W140-019":
        slot = proof.get("original_slot")
        return (block == 1 and paid == [(["Stock", "SendSelf"], 0, 0, 1)]
                and len(choices) == 1 and _same_wire_value(choices[0], proof.get("changed_token"))
                and type(slot) is int and 0 <= slot < 5 and _same_wire_value(slot, proof.get("final_slot"))
                and type(proof.get("level")) is int and proof["level"] >= 3
                and proof.get("standing") is True and proof.get("power_2000") is True)
    discarded = proof.get("discarded_token")
    return (block == 0 and paid == [(["Stock", "Stock", "Discard", "Stock", "SendSelf"], 0, 0, 2)]
            and type(discarded) is int and discarded > 0 and len(choices) == 2 and discarded != choices[0]
            and _same_wire_value([choices[0]], proof.get("recovered"))
            and _same_wire_value(choices[1], proof.get("memory_token")))


def _matches_receipt(receipt, frame, verified):
    source = "forced" if len(frame["actions"]) == 1 else "model"
    return (receipt is not None and receipt.get("seat") == frame["p"]
            and receipt.get("source") == source and type(receipt.get("index")) is int
            and receipt["index"] == verified["index"]
            and _same_wire_value(receipt.get("action"), verified["action"])
            and (_act_settlement(receipt) is not None if verified["action"]["kind"] == "use_act"
                 else "act_evidence" not in receipt))


def _diagnostic_delegation(fallback, receipt, verified):
    return (fallback is not None and fallback["reason"] in ACT_DELEGATION
            and receipt is None and verified["action"]["kind"] == "use_act")


def shadow(model, trace, predictions, policy_sha, *, legacy_v1=False, full_trace=False):
    """Recompute inference. Execution and training eligibility are verified separately by audit."""
    lifecycle = full_trace or any(isinstance(row, dict) and row.get("event") in ("reset", "terminal") for row in trace)
    _, tables, proposals, failures = _index_evidence(trace, predictions, lifecycle=lifecycle)
    invalid = {problem["identity"] for problem in failures}
    counts = Counter()
    nontrivial = Counter()
    migrated = 0
    for key, frame in tables["decision"].items():
        if key not in proposals or key in invalid or key[:2] in invalid:
            continue
        try:
            verified, historical = _checked_prediction(
                frame, proposals[key], _checked_projection(frame), legacy_v1=legacy_v1, policy_sha=policy_sha)
            receipt, fallback = tables["execution"].get(key), tables["fallback"].get(key)
            if receipt is not None and not _matches_receipt(receipt, frame, verified):
                raise ValueError("execution_not_verified")
            if fallback is not None and not _diagnostic_delegation(fallback, receipt, verified):
                raise ValueError("unexpected_execution_fallback")
            reproduced = infer(model, frame)
            for field in ("logits", "index", "action"):
                if reproduced[field] != verified[field]:
                    raise ValueError(f"wire replay differs at {field}")
            count = len(frame["actions"])
            reversed_cards = [dict(card, i=i) if card is not None else None
                              for i, card in enumerate(reversed(frame["cards"]))]
            reverse = infer(model, dict(frame, actions=frame["actions"][::-1], cards=reversed_cards))
            for field in ("candidates", "mask", "logits"):
                torch.testing.assert_close(torch.as_tensor(reproduced[field]),
                                           torch.as_tensor(reverse[field][::-1]), rtol=1e-5, atol=1e-6)
            if reverse["action"] != reproduced["action"]:
                chosen_score = reproduced["logits"][count - 1 - reverse["index"]]
                if abs(chosen_score - max(reproduced["logits"])) > 1e-6:
                    raise ValueError("candidate permutation chose a different untied action")
            hidden = deepcopy(frame)
            hidden["op"].update(hand=["private-opponent-card"], deck_order=["private-opponent-deck"])
            hidden["me"]["deck_order"] = ["private-own-deck"]
            hidden["oracle"] = {"future_random": [123]}
            if infer(model, hidden) != reproduced:
                raise ValueError("private oracle fields reached policy")
        except (*VALIDATION_ERRORS, AssertionError) as exc:
            failures.append({"identity": key, "reason": str(exc)})
            continue
        counts[frame["t"], frame["p"]] += 1
        nontrivial[frame["t"], frame["p"]] += count > 1
        migrated += historical
    if not counts and not failures:
        failures.append({"identity": None, "reason": "no_decisions_to_verify"})
    return {"passed": [{"kind": k, "seat": s, "count": n, "nontrivial": nontrivial[k, s]}
                       for (k, s), n in counts.items()], "failed": failures, "legacy_v1_predictions": migrated}


def audit(trace, predictions, *, legacy_v1=False, model=None, policy_sha=None, sample_seed=None):
    """Audit evidence and admit samples only after checkpoint inference is reproduced."""
    if (model is None) != (policy_sha is None):
        raise ValueError("model and policy hash must be provided together")
    episodes, tables, proposals, ledger_failures = _index_evidence(trace, predictions, lifecycle=True)
    isolated = (any("isolated_probe" in row for row in predictions if isinstance(row, dict))
                or any("isolated_probe" in row for rows in episodes.values() for row in rows))
    sampler = None
    if sample_seed is not None:
        from native_sampling import Sampler
        if (model is None or legacy_v1 or len(episodes) != 1 or not isolated
                or not all(row.get("isolated_probe") is True for row in predictions)):
            raise ValueError("sampling is isolated only")
        sampler = Sampler(sample_seed)
    episode_failures = defaultdict(list)
    global_failures = []
    for failure in ledger_failures:
        key = failure["identity"]
        if key is not None and key[:2] in episodes:
            episode_failures[key[:2]].append(failure["reason"] + (f":{key[2]}" if len(key) == 3 else ""))
        else:
            global_failures.append(failure)
    decision_counts = Counter()
    execution_counts = Counter()
    result = []
    migrated = 0
    for (session, number), rows in episodes.items():
        failures = episode_failures[session, number]
        if any(row["event"] == "reset" and row.get("act_experiment") is True for row in rows):
            failures.append("act_experimental_episode")
        winner = next((row.get("winner") for row in rows if row["event"] == "terminal"), None)
        terminated = winner in ("p1", "p2", "draw")
        if not terminated:
            failures.append("missing_or_invalid_terminal")
        delegated = Counter((row["kind"], row["reason"], row["seat"]) for row in rows
                            if row["event"] == "fallback" and isinstance(row.get("kind"), str)
                            and isinstance(row.get("reason"), str) and type(row.get("seat")) is int)
        transitions = []
        last_by_seat = {}
        policies = set()
        outcomes = Counter()
        game_executions = Counter()
        for frame in (row for row in rows if row["event"] == "decision"):
            try:
                key = _log_identity(*identity(frame))
                if len(key) != 3:
                    raise ValueError("invalid decision identity")
            except VALIDATION_ERRORS:
                outcomes["invalid_decision"] += 1
                continue
            receipt, fallback = tables["execution"].get(key), tables["fallback"].get(key)
            row = proposals.get(key)
            decision = key[2]
            try:
                projected = _checked_projection(frame)
                decision_counts[frame["t"], frame["p"]] += 1
            except VALIDATION_ERRORS as exc:
                outcomes["rejected_before_execution" if fallback and fallback.get("reason") == "bridge_or_reply"
                         and row and "error" in row and not receipt else "invalid_decision"] += 1
                failures.append(f"invalid_frame:{decision}:{exc}")
                continue
            if row is None:
                outcomes["incomplete_evidence"] += 1
                continue
            if "error" in row:
                rejected = fallback and fallback["reason"] in ("bridge_or_reply", "policy_rejected") and not receipt
                outcomes["rejected_before_execution" if rejected else "abnormal_execution"] += 1
                failures.append(f"prediction_rejected:{decision}")
                continue
            try:
                trusted, historical = _checked_prediction(
                    frame, row, projected, legacy_v1=legacy_v1, policy_sha=policy_sha,
                    sampled=sampler is not None)
                if sampler is not None:
                    sampler.verify(frame, row, infer(model, frame))
                if sampler is None and model is not None and infer(model, frame)["logits"] != trusted["logits"]:
                    raise ValueError("prediction_logits_mismatch")
            except VALIDATION_ERRORS as exc:
                outcomes["invalid_prediction"] += 1
                failures.append(f"invalid_prediction:{decision}:{exc}")
                continue
            migrated += historical
            policies.add(trusted["policy_sha256"])
            source = "forced" if len(projected[2]) == 1 else "model"
            if _diagnostic_delegation(fallback, receipt, trusted):
                reason = fallback["reason"]
                if reason == "teacher_act_execution_disabled":
                    outcomes["teacher_after_model_choice"] += 1
                    failures.append(f"diagnostic_act_fallback:{decision}")
                else:
                    outcome = ("rejected_before_execution" if reason == "act_experiment_rejected"
                               else "experimental_act_unverified")
                    outcomes[outcome] += 1
                    failures.append(f"{reason}:{decision}")
                continue
            if trusted["action"]["kind"] == "use_act":
                if not fallback and _matches_receipt(receipt, frame, trusted):
                    outcomes["experimental_act_" + _act_settlement(receipt)] += 1
                    if "act_experimental_episode" not in failures:
                        failures.append(f"act_settlement_outside_experimental_episode:{decision}")
                else:
                    outcomes["abnormal_execution"] += 1
                    failures.append(f"act_execution_without_settlement_contract:{decision}")
                continue
            if (not receipt or fallback or receipt.get("seat") != frame["p"] or receipt.get("source") != source
                    or type(receipt.get("index")) is not int or receipt["index"] != trusted["index"]
                    or not _same_wire_value(receipt.get("action"), trusted["action"])):
                outcomes["abnormal_execution"] += 1
                failures.append(f"unverified_execution:{decision}")
                continue
            outcomes[source] += 1
            game_executions[frame["t"], source, frame["p"]] += 1
            if source == "model" and model is not None and not isolated:
                last_by_seat[frame["p"]] = len(transitions)
                trusted.pop("policy_ms", None)
                transitions.append(dict(trusted, actions=frame["actions"], episode=number, reward=0,
                                        terminated=False, truncated=False))
        # A delegation marker alone does not prove a safe execution by the teacher.
        # Retain verified model counts for diagnostics, never export a mixed trajectory.
        if delegated:
            transitions.clear()
            last_by_seat.clear()
        if len(policies) > 1:
            failures.append("mixed_policy_versions")
        quarantined = bool(failures or global_failures)
        if not quarantined:
            execution_counts.update(game_executions)
            for seat, index in last_by_seat.items():
                transitions[index]["reward"] = 0 if winner == "draw" else 1 if winner == f"p{seat}" else -1
                transitions[index]["terminated"] = True
        result.append({"session": session, "episode": number, "winner": winner,
                       "terminated": terminated, "truncated": not terminated,
                       "status": "quarantined" if quarantined else "verified_mixed" if delegated else "verified",
                       "failures": failures, "observed_frames": sum(row["event"] == "decision" for row in rows),
                       "decision_outcomes": dict(outcomes),
                       "structural_model_actions": 0 if quarantined else outcomes["model"],
                       "training_eligible": not quarantined and bool(transitions),
                       "fallbacks": [{"kind": k, "reason": r, "seat": s, "count": count}
                                     for (k, r, s), count in delegated.items()],
                       "transitions": [] if quarantined else transitions})
    return {"episodes": result, "failures": global_failures, "legacy_v1_predictions": migrated,
            "policy_recomputed": model is not None, "checkpoint_sha256": policy_sha,
            "frames": [{"kind": k, "seat": s, "count": n} for (k, s), n in decision_counts.items()],
            "executions": [{"kind": k, "source": source, "seat": s, "count": n}
                           for (k, source, s), n in execution_counts.items()]}



def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("serve")
    server.add_argument("--checkpoint", required=True, type=Path)
    server.add_argument("--port", required=True, type=int)
    server.add_argument("--output", required=True, type=Path)
    server.add_argument("--fixture-brd-act", type=int, choices=(1, 2),
                        help="isolated native fixture: choose this BRD ordinal once per game")
    server.add_argument("--fixture-recovery-card", choices=(
        "STS/W140-008", "STS/W140-013", "STS/W140-019", "STS/W140-024", "STS/W140-077"))
    verify = commands.add_parser("audit")
    verify.add_argument("--trace", required=True, type=Path)
    verify.add_argument("--predictions", required=True, type=Path)
    verify.add_argument("--output", required=True, type=Path)
    verify.add_argument("--checkpoint", type=Path, help="recompute policy scores to admit training transitions")
    replay = commands.add_parser("shadow")
    replay.add_argument("--trace", required=True, type=Path)
    replay.add_argument("--predictions", required=True, type=Path)
    replay.add_argument("--checkpoint", required=True, type=Path)
    replay.add_argument("--output", required=True, type=Path)
    for command in (verify, replay):
        command.add_argument("--legacy-v1", action="store_true",
                             help="accept historical v1 predictions missing both version fields")
    args = parser.parse_args()
    if args.command == "serve":
        serve(args.checkpoint, args.port, args.output, fixture_brd_act=args.fixture_brd_act,
              fixture_recovery_card=args.fixture_recovery_card)
        return 0

    try:
        logs = records(args.trace), records(args.predictions)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.exit(1, f"native evidence read failed: {exc}\n")
    model, policy_sha = None, None
    if args.checkpoint is not None:
        torch.set_num_threads(1)
        model = load_policy(args.checkpoint)
        policy_sha = sha256(args.checkpoint.read_bytes()).hexdigest()
    if args.command == "shadow":
        report = shadow(model, *logs, policy_sha, legacy_v1=args.legacy_v1, full_trace=True)
        failed = bool(report["failed"])
    else:
        report = audit(*logs, legacy_v1=args.legacy_v1, model=model, policy_sha=policy_sha)
        failed = bool(report["failures"] or any(e["status"] == "quarantined" for e in report["episodes"]))
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
