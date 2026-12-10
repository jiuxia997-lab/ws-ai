"""Versioned native inference and offline audit for the Arena policy."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import socketserver
from time import perf_counter

import torch

import act_map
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


def project(frame):
    """Translate a native wire frame without consulting private oracle fields."""
    protocol = frame["protocol"]
    if protocol == 1:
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
    if (frame["encoding"] != arena.ACTION_ENCODING_VERSION
            or frame["scope"] != "native_rule_candidates"):
        raise ValueError("native decision protocol, action encoding or scope is incompatible")
    kind = frame["t"]
    if (type(frame["p"]) is not int or frame["p"] not in (1, 2) or kind not in DECISION_TYPES
            or not isinstance(frame["session"], str) or not frame["session"]
            or any(type(frame[key]) is not int or frame[key] <= 0 for key in ("episode", "decision"))):
        raise ValueError("invalid seat or decision type")
    req = {"t": kind}
    if kind in ("clock", "level", "climax_play"):
        if frame["amt"] != 1 or bool(frame["opt"]) != (kind != "level"):
            raise ValueError("unsupported choice cardinality")
        req.update(amt=1, opt=int(frame["opt"]))
    actions = []
    for index, (item, card) in enumerate(zip(frame["actions"], frame["cards"], strict=True)):
        name = item["kind"]
        skip = name in ("pass", "skip")
        if (name not in KINDS[kind] or item["skip"] is not skip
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
        if name == "use_act":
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
                ability_index = act_map.resolve(card["id"] if card is not None else None,
                                                ability_ref, card_instance=item["instance"])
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
    if kind != "attack_mode" and sum(a.skip for a in actions) != (kind != "level"):
        raise ValueError("unexpected pass/skip legality")
    public = frame["arena"]
    colors = [{color for i, color in enumerate("YGRB") if public[key] & (1 << i)}
              for key in ("meColors", "opColors")]
    state, candidates = arena.encode_decision(req, actions, public_view(frame["me"]), public_view(frame["op"]),
                                              own_turn=public["ownTurn"], first_turn=public["firstTurn"],
                                              known=(public["meKnown"], public["opKnown"]),
                                              colors=colors, facing=public["facing"])
    return state, candidates, actions


def identity(event):
    return event["session"], event["episode"], event["decision"]


def load_policy(checkpoint):
    data = arena.load_checkpoint(checkpoint)
    if arena.checkpoint_action_encoding(data) != arena.ACTION_ENCODING_VERSION:
        raise ValueError("native protocol v1 requires encoding v2; use the separate legacy evaluator")
    model = arena.ArenaNet(data.get("card_vocab", [])).eval()
    model.load_state_dict(data["model"])
    return model


@torch.inference_mode()
def infer(model, frame):
    state, candidates, actions = project(frame)
    ids = None
    if model.card_lookup:
        ids = torch.tensor([[model.card_lookup.get((a.card or {}).get("id"), 0) for a in actions]])
    mask = torch.ones(len(actions), dtype=torch.bool)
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


def serve(checkpoint, port, output):
    torch.set_num_threads(1)
    model = load_policy(checkpoint)
    policy = sha256(checkpoint.read_bytes()).hexdigest()
    with output.open("x", encoding="utf-8") as log:
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                for line in self.rfile:
                    start = perf_counter()
                    frame = None
                    try:
                        frame = json.loads(line)
                        result = infer(model, frame)
                        response = "pick {} {} {} {}".format(*result["identity"], result["index"])
                        result["policy_sha256"] = policy
                        result["policy_ms"] = (perf_counter() - start) * 1000
                    except (ValueError, KeyError, TypeError, RuntimeError, IndexError) as exc:
                        result = {"error": str(exc), "identity":
                                  [frame.get(k) for k in ("session", "episode", "decision")]
                                  if isinstance(frame, dict) else None}
                        response = "reject"
                    log.write(json.dumps(result, ensure_ascii=False) + "\n")
                    log.flush()
                    self.wfile.write((response + "\n").encode("ascii"))

        with socketserver.TCPServer(("127.0.0.1", port), Handler) as server:
            map_info = act_map.describe()
            print(f"READY {port} {policy} protocol={arena.WIRE_PROTOCOL_VERSION} "
                  f"contract={arena.ACT_CONTRACT_VERSION} "
                  f"map={map_info['version']}:{map_info['sha256']}", flush=True)
            server.serve_forever()


def records(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def shadow(model, trace, predictions, policy_sha):
    """Recompute captured inference and test index, ordering and privacy invariance."""
    proposals = {tuple(row["identity"]): row for row in predictions if "error" not in row}
    counts = Counter()
    failures = []
    nontrivial = Counter()
    for frame in trace:
        if frame["event"] != "decision":
            continue
        key = identity(frame)
        kind, seat = frame["t"], frame["p"]
        expected = proposals.get(key)
        if expected is None or expected["policy_sha256"] != policy_sha:
            failures.append({"identity": key, "reason": "missing_or_wrong_policy"})
            continue
        try:
            reproduced = infer(model, frame)
            for field in ("state", "candidates", "mask", "logits", "index", "action",
                          "wire_protocol", "act_map_sha256"):
                if reproduced[field] != expected[field]:
                    raise ValueError(f"wire replay differs at {field}")
            count = len(frame["actions"])
            reversed_cards = [dict(card, i=i) if card is not None else None
                              for i, card in enumerate(reversed(frame["cards"]))]
            permuted = dict(frame, actions=frame["actions"][::-1], cards=reversed_cards)
            reverse = infer(model, permuted)
            for field in ("candidates", "mask", "logits"):
                torch.testing.assert_close(torch.as_tensor(reproduced[field]),
                                           torch.as_tensor(reverse[field][::-1]),
                                           rtol=1e-5, atol=1e-6)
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
        except (ValueError, AssertionError, KeyError, TypeError, IndexError) as exc:
            failures.append({"identity": key, "reason": str(exc)})
            continue
        counts[kind, seat] += 1
        nontrivial[kind, seat] += count > 1
    return {"passed": [{"kind": k, "seat": s, "count": n, "nontrivial": nontrivial[k, s]}
                       for (k, s), n in counts.items()], "failed": failures}


def audit(trace, predictions):
    """Join independently logged execution to policy requests and quarantine games."""
    episodes = defaultdict(lambda: {"frames": [], "receipts": {}, "failures": [], "delegated": Counter(),
                                   "terminal": None, "reset": 0, "seen": set()})
    proposals = {}
    duplicates = set()
    for row in predictions:
        if "error" in row:
            continue
        key = tuple(row["identity"])
        if key in proposals:
            duplicates.add(key)
        proposals[key] = row
    for row in trace:
        episode = episodes[row["session"], row["episode"]]
        event = row["event"]
        if event == "reset":
            episode["reset"] += 1
        elif event == "terminal":
            if episode["terminal"] is not None:
                episode["failures"].append("duplicate_terminal")
            episode["terminal"] = row["winner"]
        elif event == "decision":
            key = identity(row)
            if key in episode["seen"]:
                episode["failures"].append("duplicate_decision")
            episode["seen"].add(key)
            episode["frames"].append(row)
        elif event == "execution":
            key = identity(row)
            if key in episode["receipts"]:
                episode["failures"].append("duplicate_execution")
            episode["receipts"][key] = row
        elif event == "fallback":
            episode["delegated"][row["kind"], row["reason"], row["seat"]] += 1
            if not row["reason"].startswith("teacher_"):
                episode["failures"].append(row["reason"])

    result = []
    frame_counts = Counter()
    execution_counts = Counter()
    for (session, number), episode in episodes.items():
        transitions = []
        failures = episode["failures"]
        if episode["reset"] != 1:
            failures.append("missing_or_duplicate_reset")
        winner = episode["terminal"]
        if winner not in ("p1", "p2", "draw"):
            failures.append("missing_terminal")
        if episode["receipts"].keys() - episode["seen"]:
            failures.append("execution_without_decision")
        last_by_seat = {}
        policies = set()
        for frame in episode["frames"]:
            key = identity(frame)
            frame_counts[frame["t"], frame["p"]] += 1
            response, executed = proposals.get(key), episode["receipts"].get(key)
            expected_source = "forced" if len(frame["actions"]) == 1 else "model"
            expected_map = act_map.describe()["sha256"] if frame["protocol"] != 1 else None
            if (key in duplicates or response is None or executed is None
                    or executed["seat"] != frame["p"] or response["seat"] != frame["p"]
                    or response["kind"] != frame["t"] or executed["source"] != expected_source
                    or response.get("wire_protocol") != frame["protocol"]
                    or response.get("act_map_sha256") != expected_map
                    or executed["index"] != response["index"]
                    or not 0 <= response["index"] < len(frame["actions"])
                    or executed["action"] != response["action"]
                    or response["action"] != frame["actions"][response["index"]]):
                failures.append(f"unverified_execution:{frame['decision']}")
                continue
            execution_counts[frame["t"], executed["source"], frame["p"]] += 1
            if executed["source"] == "model":
                policies.add(response["policy_sha256"])
                last_by_seat[frame["p"]] = len(transitions)
                transitions.append(dict(response, actions=frame["actions"], episode=number, reward=0,
                                        terminated=False, truncated=False))

        if len(policies) > 1:
            failures.append("mixed_policy_versions")
        if not failures:
            for seat, index in last_by_seat.items():
                transitions[index]["reward"] = 0 if winner == "draw" else 1 if winner == f"p{seat}" else -1
                transitions[index]["terminated"] = True
        result.append({"session": session, "episode": number, "winner": winner,
                       "terminated": winner in ("p1", "p2", "draw"),
                       "truncated": winner not in ("p1", "p2", "draw"),
                       "status": "quarantined" if failures else
                                 "verified_mixed" if episode["delegated"] else "verified",
                       "failures": failures, "observed_frames": len(episode["frames"]),
                       "fallbacks": [{"kind": k, "reason": r, "seat": s, "count": count}
                                     for (k, r, s), count in episode["delegated"].items()],
                       "transitions": transitions if not failures else []})
    return {"episodes": result, "frames": [{"kind": k, "seat": s, "count": n}
                                         for (k, s), n in frame_counts.items()],
            "executions": [{"kind": k, "source": source, "seat": s, "count": n}
                           for (k, source, s), n in execution_counts.items()]}


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("serve")
    server.add_argument("--checkpoint", required=True, type=Path)
    server.add_argument("--port", required=True, type=int)
    server.add_argument("--output", required=True, type=Path)
    verify = commands.add_parser("audit")
    verify.add_argument("--trace", required=True, type=Path)
    verify.add_argument("--predictions", required=True, type=Path)
    verify.add_argument("--output", required=True, type=Path)
    replay = commands.add_parser("shadow")
    replay.add_argument("--trace", required=True, type=Path)
    replay.add_argument("--predictions", required=True, type=Path)
    replay.add_argument("--checkpoint", required=True, type=Path)
    replay.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "serve":
        serve(args.checkpoint, args.port, args.output)
    else:
        logs = records(args.trace), records(args.predictions)
        if args.command == "shadow":
            torch.set_num_threads(1)
            report = shadow(load_policy(args.checkpoint), *logs,
                            sha256(args.checkpoint.read_bytes()).hexdigest())
        else:
            report = audit(*logs)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
