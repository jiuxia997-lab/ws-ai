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


def check_moves(fallbacks, events, offsets=None):
    """Verify the observed hand subset and reference-linked movement, not caller intent."""
    it = iter(events)
    counts = {}
    for number, f in enumerate(fallbacks, 1):
        kind = f["kind"]
        require((kind == "mulligan" if number == 1 else kind == "discard")
                and f["reason"] == "teacher_unsupported" and f["decision"] == 0, "authority")
        key = {k: f[k] for k in ("session", "episode", "seat", "kind")}
        key["request"] = number
        if offsets is not None:
            key["offset"] = offsets[number-1]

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
        if offsets is not None:
            require(options == hand and type(choice["deck"]) is int and choice["deck"] >= 0
                    and type(choice["limit"]) is int and (
                        choice["caller"] == "FirstTurnDiscardStep" and choice["limit"] == -1
                        if kind == "mulligan" else choice["caller"] == "EndPhase"
                        and 0 <= choice["limit"] == len(hand) - len(selected)), "teacher caller")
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
        if offsets is not None:
            deck = choice["deck"]
            for _ in range(len(selected) if kind == "mulligan" else 0):
                draw = take("draw")
                deck -= 1
                require(draw["located"] is True and draw["top"] is True and deck >= 0
                        and draw["deck"] == deck and type(draw["uid"]) is int
                        and draw["uid"] not in remaining | moved and type(draw["origin_uid"]) is int,
                        "invalid draw")
                remaining.add(draw["uid"])
                require(sorted(draw["hand"]) == sorted(remaining), "draw hand")
            end = take("return")
            require(end["end_offset"] == key["offset"] and end["pending"] == 0
                    and end["deck"] == deck and sorted(end["hand"]) == sorted(remaining), "teacher return")
        counts[kind] = counts.get(kind, 0) + len(moved)
    require(fallbacks and next(it, None) is None, "missing or orphan teacher evidence")
    return counts


@torch.inference_mode()
def preview(model, trace, predictions, events, terminal, *, seat, policy_sha, sample_seed=None):
    return _preview(model, trace, predictions, events, terminal, seat=seat, policy_sha=policy_sha,
                    sample_seed=sample_seed, verified=())


@torch.inference_mode()
def _preview(model, trace, predictions, events, terminal, *, seat, policy_sha, sample_seed, verified):
    require(not model.training and native.DECISION_TYPES == SCOPE and seat in (1, 2), "scope")
    result = native.audit(trace, predictions, model=model, policy_sha=policy_sha, sample_seed=sample_seed)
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
    pending = []
    timeline = []
    for offset, event in enumerate(trace):
        kind = event["event"]
        if kind == "decision":
            if pending or event["t"] == "attack_mode":
                require(len(pending) == 1, "orphan attack mode")
                attack_pair(trace[offset-1:offset+3])
            pending.append(event["decision"])
        elif kind == "execution":
            require(pending and pending.pop(0) == event["decision"], "receipt order")
        else:
            require(not pending and kind in ("reset", "fallback", "terminal"), "open request")
        timeline.append((offset, kind, event.get("decision"), event.get("source", event.get("kind"))))
    require(not pending, "missing receipt")
    if sample_seed is not None:
        require(trace[1]["event"] == "fallback" and trace[1]["kind"] == "mulligan"
                and all(type(row.get("decision")) is int for row in frames)
                and all(a["decision"] < b["decision"] for a, b in zip(frames, frames[1:])),
                "unordered sampling ledger")
    offsets = hand_offsets(trace, verified)
    moves = check_moves([trace[i] for i in offsets], events, offsets if sample_seed is not None else None)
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
    loss_preview = None
    if sample_seed is not None:
        by_id = {row["identity"][2]: row for row in predictions}
        logged = torch.tensor([by_id[i]["behavior"]["log_prob"] for i in keys], dtype=torch.float64)
        logp = logits.double().masked_fill(~mask, -torch.inf).log_softmax(1)
        chosen = logp.gather(1, indices[:, None]).squeeze(1)
        require(torch.allclose(chosen, logged, atol=1e-5, rtol=1e-5), "batch behavior")
        entropy = -(logp.exp() * logp.masked_fill(~mask, 0)).sum(1).mean()
        actor = -((returns - values).clamp(-2, 2) * chosen).mean()
        critic = torch.nn.functional.smooth_l1_loss(values, returns)
        require(torch.isfinite(actor + critic + entropy), "loss")
        loss_preview = dict(actor=float(actor), critic=float(critic), entropy=float(entropy),
                            entropy_coef=0.01, total=float(actor + 0.5 * critic - 0.01 * entropy))
    return dict(session=game["session"], episode=game["episode"], seat=seat,
                status="shape_only", training_eligible=False, policy_sha256=policy_sha,
                behavior="greedy" if sample_seed is None else "masked-categorical-cpu-v1",
                loss_preview=loss_preview, model_decisions=keys,
                forced=game["decision_outcomes"].get("forced", 0), delegated=len(delegated),
                timeline=timeline, physical_moves=moves, reward=reward, terminated=True, truncated=False,
                states=list(states.shape), candidates=list(candidates.shape), mask=list(mask.shape),
                card_ids=None if ids is None else list(ids.shape),
                blockers=["greedy", "teacher_caller_and_redraw_unverified", "inherited_v6_not_exhaustive"]
                if sample_seed is None else [])


def verify_main_return(trace, prediction, windows, *, policy_sha, rng_before):
    """Verify a narrow, action-free handoff. Does not grant training eligibility."""
    from native_active import requires_teacher

    start, end = windows
    i = start["offset"]
    require(type(i) is int and 2 <= i < len(trace) - 2, "main offset")
    frame, reject, enter, leave, successor = trace[i-2:i+3]
    key = list(native.identity(frame))
    require(frame["event"] == "decision" and requires_teacher(frame)
            and prediction["identity"] == key and prediction["error"] == "teacher_before_sampling"
            and prediction["policy_sha256"] == policy_sha and prediction["rng_unchanged"] == rng_before
            and native._same_wire_value(prediction["candidate_order"], frame["actions"])
            and not {"index", "action", "behavior", "logits"}.intersection(prediction), "sampled handoff")
    require(reject["event"] == "fallback" and reject["decision"] == key[2]
            and reject["kind"] == "main_action" and reject["reason"] == "policy_rejected"
            and enter["event"] == "teacher_main" and enter["phase"] == "enter"
            and leave == dict(enter, phase="return") and enter["turn"] == frame["turn"]
            and successor["event"] == "decision" and successor["t"] == "climax_play"
            and successor["turn"] == frame["turn"] and successor["p"] == frame["p"]
            and successor["decision"] > key[2], "main order")
    require(all((x["session"], x["episode"]) == tuple(key[:2]) for x in
                (reject, enter, leave, start, end, successor))
            and all(x["seat"] == frame["p"] for x in (reject, enter, leave, start, end))
            and not any(x["event"] == "execution" and x["decision"] == key[2] for x in trace),
            "ambiguous handoff")
    require(start["kind"] == "teacher_main" and start["phase"] == "enter" and start["cursor"] == i
            and start["turn"] == frame["turn"] and start["board"] and start["calls"] == []
            and end == dict(start, phase="return"), "teacher action or changed board")
    require(all(native._same_wire_value(frame[k], successor[k]) for k in ("me", "op")),
            "changed successor")
    return key


# Pre-dispatch R19 probes. Historical diagnostics only, never candidate admission.
HISTORICAL_COUNTER_PLUGINS = frozenset({
    "2d441ec1d94555948241c5ef94ad027fbaf09d173ad7ac860621884713e63db9",
    "49e09d13ce37be73dbe2076e644ead2fd5c3f372d7f6ec6aa08768d8fcb5ddaf",
})


def attack_pair(rows):
    """NativeAttackExecution.CheckDeclaration emits two ordered receipts at one declaration."""
    require(len(rows) == 4, "incomplete attack")
    first, mode, a, b = rows
    require([x["event"] for x in rows] == ["decision","decision","execution","execution"]
            and first["t"] == "attack_choice" and mode["t"] == "attack_mode"
            and {k:v for k,v in first.items() if k not in ("decision","t","opt","actions","cards")} ==
                {k:v for k,v in mode.items() if k not in ("decision","t","opt","actions","cards")}
            and first["decision"] == a["decision"] < b["decision"] == mode["decision"]
            and a["action"]["kind"] == "attack_choice" and b["action"]["kind"] in ("direct","side","frontal")
            and a["action"]["instance"] is not None and all(a["action"][k] == b["action"][k]
                for k in ("instance","source","slot")), "invalid joint declaration")


def hand_offsets(trace, verified):
    remaining = {i for i, row in enumerate(trace) if row["event"] == "fallback"}
    for proof in verified:
        i = proof["offset"]
        require(i in remaining and all(trace[i][k] == proof[k] for k in ("session","episode","seat","kind"))
                and trace[i]["reason"] == "teacher_unsupported" and trace[i]["decision"] == 0, "event identity")
        remaining.remove(i)
    return sorted(remaining)


def check_windows(trace, log, seat, *, require_seal=True, historical_plugin=None, verified=()):
    """Isolated sidecar only. Never infer a pass from a missing window."""
    windows = [json.loads(s.split("WINDOW ", 1)[1]) for s in log.splitlines() if "WINDOW " in s]
    startup = [s for s in log.splitlines() if "MIXED_GUARD " in s]
    if startup:
        require(len(startup) == 1 and "display_only unchanged=True" in startup[0]
                and "MIXED_DIAG playerAI=False missing=True opponentAI=True missing=True" in log
                and "MIXED_READY controlled=True opponent=AIVersion6 hand=5 deck=45" in log
                and log.index("MIXED_DIAG ") < log.index("MIXED_GUARD ") < log.index("MIXED_READY "),
                "startup guard")
    historical = historical_plugin is not None
    require(not historical or historical_plugin in HISTORICAL_COUNTER_PLUGINS, "untrusted counter version")
    completed = {}
    previous = 0
    groups = {}
    for row in windows:
        number = row["window"]
        require(type(number) is int and number >= 1 and row["seat"] == seat
                and row["session"] == trace[0]["session"] and row["episode"] == trace[0]["episode"]
                and row["offset"] == row["cursor"] and 0 <= row["offset"] < len(trace) - 1
                and row["offset"] >= previous, "window identity")
        previous = row["offset"]
        groups.setdefault(number, []).append(row)
    require(list(groups) == list(range(1, len(groups)+1)), "window sequence")
    if require_seal:
        seals = [s.split("MIXED_END ", 1)[1] for s in log.splitlines() if "MIXED_END " in s]
        require(seals == [f"windows={len(groups)} pending=False"], "unsealed windows")
    verified = [p for p in verified if not (p["kind"] == "effect_order" and p["window"] is None)]
    explained = {p["window"]: p for p in verified}
    require(len(explained) == len(verified), "duplicate window proof")
    for number, rows in groups.items():
        first, last = rows[0], rows[-1]
        kind = first["kind"]
        require(first["phase"] == "enter" and last["phase"] == "return"
                and all(x["kind"] == kind and x["offset"] == first["offset"] for x in rows),
                "window return")
        if number in explained:
            proof = explained.pop(number)
            require(len(rows) == 2 and first["offset"] == proof["offset"] and
                    (kind, proof["kind"]) in (("target","target"), ("discard_cost","discard")),
                    "wrong transaction window")
            kind = "verified_" + kind
        elif kind == "counter":
            options = first["options"]
            require(isinstance(options, list) and first["board"] and first["attacker"] != first["defender"]
                    and dict(first, phase="return") == last, "changed counter state")
            if not historical:
                require(len(rows) == 3, "missing counter dispatch")
                require(rows[1]["phase"] == "dispatch" and rows[1]["calls"] == [], "counter used")
            else:
                require(len(rows) == 2 and not options, "unproven counter pass")
            kind = "historical_counter" if historical else ("teacher_counter_pass" if options else "forced_counter")
        elif kind == "sole_return":
            require(len(rows) == 2 and (first["deck"], first["scry"]) == (0, 1)
                    and (last["deck"], last["scry"]) == (1, 0)
                    and all(type(x["instance"]) is int for x in rows), "sole card return")
        elif kind == "reorder":
            require(0 < first["count"] <= first["size"] and last["matched"] is True, "reorder")
            for swap in rows[1:-1]:
                require(swap["phase"] == "swap" and swap["a"] != swap["b"] and all(
                    first["size"] - first["count"] <= swap[k] < first["size"] for k in ("a", "b")),
                    "swap outside reorder")
        else:
            raise ValueError("unverified effect " + kind)
        completed[kind] = completed.get(kind, 0) + 1
    require(not explained, "missing window proof")
    return completed


def inspect(folder, checkpoint, frozen, *, evidence_sha=None, card_data=None):
    """Caller supplies a pre-run trusted freeze, never inferred from the inspected run."""
    def read(name):
        return (folder / name).read_text(encoding="utf-8-sig")

    if "sample_seed" in frozen:
        require(frozen["plugin"] not in HISTORICAL_COUNTER_PLUGINS, "historical counter evidence")
        # Require the sealed capture ledger outside the run being checked.
        for name in ("fingerprints.json", "summary.json", "com.ws.train.cfg", "ws_train.log",
                     "unity-player.log", "LogOutput.log", "server.log", "server.err",
                     "native_policy.jsonl", "predictions.jsonl", "lifecycle.jsonl"):
            require(evidence_sha and evidence_sha.get(name) == hashlib.sha256((folder / name).read_bytes()).hexdigest(),
                    "unsealed evidence: " + name)
    fp = json.loads(read("fingerprints.json"))
    for key in ("assembly", "plugin", "p1", "p2"):
        require(fp[key].lower() == frozen[key] and len(frozen[key]) == 64, key)
    require(hashlib.sha256((folder / "com.ws.train.cfg").read_bytes()).hexdigest() == fp["config"].lower(),
            "config")
    require(hashlib.sha256(checkpoint.read_bytes()).hexdigest() == fp["weights"].lower() == frozen["policy"],
            "checkpoint")
    if "relations-v1" in frozen.get("contracts", []):
        require(frozen.get("config") == fp["config"].lower() and "sample_seed" in frozen
                and "tx-v1-observe-only" in frozen["contracts"] and " REL_END " in read("ws_train.log"),
                "unsealed mixed profile")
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
    # Validate observed parent/child evidence before applying the existing, stricter
    # whole-episode gates. Partial chains never suppress a refusal.
    transactions = None
    verified = ()
    if (frozen.get("transactions") == "tx-v1" or "tx-v1-observe-only" in frozen.get("contracts", [])
            or " TX " in read("ws_train.log")):
        import native_transactions
        require(frozen.get("transactions") == "tx-v1"
                or "tx-v1-observe-only" in frozen.get("contracts", []), "unfrozen transactions")
        require(card_data is not None, "missing frozen trait data")
        transactions = native_transactions.coverage(native.records(folder / "native_policy.jsonl"),
                                                     read("ws_train.log"), frozen["seat"], card_data,
                                                     relations_enabled="relations-v1" in frozen.get("contracts", []))
        verified = transactions["verified_events"]
        if "relations-v1" in frozen.get("contracts", []):
            transactions["relations"] = native_transactions.relations(
                native.records(folder / "native_policy.jsonl"), read("ws_train.log"), frozen["seat"])
            require(not transactions["relations"].get("unverified"), "unverified relation")
            native_transactions.passive_queue(native.records(folder / "native_policy.jsonl"),
                                              read("ws_train.log"), frozen["seat"], verified)
        else:
            require(" REL " not in read("ws_train.log") and "REL_END " not in read("ws_train.log"),
                    "unfrozen relations")
    seed = frozen.get("sample_seed")
    if seed is not None:
        from native_sampling import VERSION
        require(frozen["version"] == VERSION and type(seed) is int, "frozen behavior")
        if transactions is not None:
            require(not native_transactions.unresolved(read("ws_train.log"), verified), "unverified teacher")
        else:
            require("MIXED_REJECT" not in read("ws_train.log"), "unverified teacher")
        require(bool(events) and events[0].get("offset") == 1 and events[0].get("request") == 1,
                "missing initial teacher")
    trace = native.records(folder / "native_policy.jsonl")
    windows = check_windows(trace, read("ws_train.log"), frozen["seat"], verified=verified) if seed is not None else {}
    report = _preview(native.load_policy(checkpoint), trace,
                   native.records(folder / "predictions.jsonl"), events, terminal,
                     seat=frozen["seat"], policy_sha=frozen["policy"], sample_seed=seed, verified=verified)
    report["transactions"] = transactions
    report["windows"] = windows
    report["log_flags"] = anomalies
    if any(anomalies.values()):
        report["blockers"].append("log_anomaly")
    if seed is not None:
        report["status"] = "quarantined" if report["blockers"] else "candidate_only"
    return report
