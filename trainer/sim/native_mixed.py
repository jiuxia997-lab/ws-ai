"""Isolated V6 hand probe. Reports only, never exports trajectories."""
import hashlib
import json

import torch
import arena
import native_arena as native

SCOPE = frozenset(("clock", "level", "main_action", "climax_play", "attack_choice", "attack_mode"))


def require(condition, field):
    if not condition:
        raise ValueError(field)


def check_moves(fallbacks, events):
    """Verify the observed hand subset and reference-linked movement, not caller intent."""
    it = iter(events)
    counts = {}
    for number, f in enumerate(fallbacks, 1):
        kind = f["kind"]
        require((kind == "mulligan" if number == 1 else kind == "discard")
                and f["reason"] == "teacher_unsupported" and f["decision"] == 0, "authority")
        key = {k: f[k] for k in ("session", "episode", "seat", "kind")}
        key["request"] = number

        def take(stage):
            row = next(it, None)
            require(row and row.get("stage") == stage and all(
                native._same_wire_value(row.get(k), v) for k, v in key.items()), "teacher linkage")
            return row

        choice = take("choice")
        hand, options, selected = (choice[k] for k in ("hand", "options", "selected"))
        require(all(isinstance(ids, list) and all(type(i) is int for i in ids)
                    and len(set(ids)) == len(ids) for ids in (hand, options, selected))
                and set(selected) <= set(options) <= set(hand), "teacher candidates")
        require(type(choice["amount"]) is int and (
            choice["amount"] == -1 and options == hand and len(hand) == 5 if kind == "mulligan"
            else choice["amount"] == len(selected) > 0), "teacher quantity")
        remaining = set(hand)
        moved = set()
        for uid in selected:
            row = take("move")
            remaining.remove(uid)
            require(type(row.get("origin_uid")) is int and row["origin_uid"] == uid
                    and all(row[k] is True for k in ("located", "waiting", "from_hand"))
                    and type(row["uid"]) is int and row["uid"] not in moved
                    and row["uid"] not in remaining and row["after"].count(row["uid"]) == 1
                    and len(row["hand"]) == len(remaining) and set(row["hand"]) == remaining,
                    "teacher move")
            moved.add(row["uid"])
        counts[kind] = counts.get(kind, 0) + len(moved)
    require(fallbacks and next(it, None) is None, "missing or orphan teacher evidence")
    return counts


@torch.inference_mode()
def preview(model, trace, predictions, events, terminal, *, seat, policy_sha):
    require(not model.training and native.DECISION_TYPES == SCOPE and seat in (1, 2), "scope")
    result = native.audit(trace, predictions, model=model, policy_sha=policy_sha)
    require(not result["failures"] and len(result["episodes"]) == 1, "ledger")
    game = result["episodes"][0]
    require(game["status"] == "verified_mixed" and not game["training_eligible"]
            and trace[0].get("isolated_probe") is True and trace[0]["controlled_seat"] == seat
            and game["terminated"] and not game["truncated"], "not isolated complete mixed")
    reward = 0 if game["winner"] == "draw" else 1 if game["winner"] == f"p{seat}" else -1
    require(terminal["episode"] == [game["session"], game["episode"]]
            and terminal["terminated"] is True and terminal["truncated"] is False
            and terminal["rejected"] is False and terminal["reason"] is None
            and terminal["training_eligible"] is False and type(terminal["reward"]) is int
            and terminal["reward"] == reward, "terminal mismatch")
    frames = [x for x in trace if x["event"] == "decision"]
    delegated = [x for x in trace if x["event"] == "fallback"]
    require(all(x["seat"] == seat for x in delegated) and terminal["last"] == frames[-1]["decision"],
            "control mismatch")
    # The isolated profile is synchronous. Keep all observations and receipts in
    # the original ledger, including teacher segments after the last model choice.
    pending = None
    timeline = []
    for offset, event in enumerate(trace):
        kind = event["event"]
        if kind == "decision":
            require(pending is None, "overlapping requests")
            pending = event["decision"]
        elif kind == "execution":
            require(pending is not None and pending == event["decision"], "receipt order")
            pending = None
        else:
            require(pending is None and kind in ("reset", "fallback", "terminal"), "open request")
        timeline.append((offset, kind, event.get("decision"), event.get("source", event.get("kind"))))
    require(pending is None, "missing receipt")
    moves = check_moves(delegated, events)
    decisions, keys, scores = [], [], []
    for frame, row in zip(frames, predictions, strict=True):
        require(frame["p"] == seat and frame["t"] in SCOPE
                and row["identity"] == list(native.identity(frame)), "frame order")
        state, candidates, actions = native._checked_projection(frame)
        if len(actions) == 1:
            continue
        ids = None
        if model.card_lookup:
            ids = torch.tensor([model.card_lookup.get((a.card or {}).get("id"), 0) for a in actions])
        decisions.append(arena.Decision(state, candidates, row["index"], ids))
        scores.append(row["logits"])
        keys.append(frame["decision"])
    require(len(keys) == game["structural_model_actions"] > 0, "model subset")
    states, candidates, ids, mask, indices, returns = arena.prepare_update_batch(model, [(reward, decisions)])
    logits, values = model(states, candidates, ids)
    require(not logits.requires_grad and torch.isfinite(values).all() and torch.isfinite(logits[mask]).all()
            and mask.gather(1, indices[:, None]).all() and (returns == reward).all(), "batch")
    for i, expected in enumerate(scores):
        require(mask[i].sum() == len(expected) and torch.allclose(
            logits[i, mask[i]], torch.tensor(expected), atol=1e-5, rtol=1e-5), "batch projection")
    return dict(session=game["session"], episode=game["episode"], seat=seat,
                status="shape_only", training_eligible=False, policy_sha256=policy_sha,
                behavior="greedy", chosen_probability=1, model_decisions=keys,
                forced=game["decision_outcomes"].get("forced", 0), delegated=len(delegated),
                timeline=timeline, physical_moves=moves, reward=reward, terminated=True, truncated=False,
                states=list(states.shape), candidates=list(candidates.shape), mask=list(mask.shape),
                card_ids=None if ids is None else list(ids.shape),
                blockers=["greedy", "teacher_caller_and_redraw_unverified", "inherited_v6_not_exhaustive"])


def inspect(folder, checkpoint, frozen):
    """Caller supplies a pre-run trusted freeze, never inferred from the inspected run."""
    def read(name):
        return (folder / name).read_text(encoding="utf-8-sig")

    fp = json.loads(read("fingerprints.json"))
    for key in ("assembly", "plugin", "p1", "p2"):
        require(fp[key].lower() == frozen[key] and len(frozen[key]) == 64, key)
    require(hashlib.sha256((folder / "com.ws.train.cfg").read_bytes()).hexdigest() == fp["config"].lower(),
            "config")
    require(hashlib.sha256(checkpoint.read_bytes()).hexdigest() == fp["weights"].lower() == frozen["policy"],
            "checkpoint")
    settings = dict(line.split(" = ", 1) for line in read("com.ws.train.cfg").splitlines() if " = " in line)
    require(all(settings.get(k) == "true" for k in ("NativeProtocol", "MixedProbe", "IsolatedEpisode"))
            and settings.get("ActExecuteExperiment") == "false", "profile")
    summary = json.loads(read("summary.json"))
    require(summary["status"] == "requested_terminals" and summary["terminal_count"] == 1
            and summary["seat"] == frozen["seat"] and not read("server.err").strip(), "run status")
    terminal, = [json.loads(s) for s in read("server.log").splitlines() if s.startswith("{")]
    events = [json.loads(s.split("MIXED ", 1)[1]) for s in read("ws_train.log").splitlines() if "MIXED " in s]
    anomalies = {name: [i for i, line in enumerate(read(name).splitlines(), 1)
                        if any(token in line.lower() for token in ("exception", "[error", "watchdog", "abort"))]
                 for name in ("unity-player.log", "LogOutput.log", "ws_train.log")}
    report = preview(native.load_policy(checkpoint), native.records(folder / "native_policy.jsonl"),
                   native.records(folder / "predictions.jsonl"), events, terminal,
                     seat=frozen["seat"], policy_sha=frozen["policy"])
    report["log_flags"] = anomalies
    if any(anomalies.values()):
        report["blockers"].append("log_anomaly")
    return report
