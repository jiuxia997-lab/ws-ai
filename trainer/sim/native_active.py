"""Isolated sequential native episodes, one controlled seat. No optimizer or replay buffer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import select
import socket
from time import monotonic

import torch
import native_arena as wire


class NativeEpisode:
    """The launcher supplies a fresh client. One reset per episode, one reply per request."""
    def __init__(self, channel, trace, seat, timeout=30):
        self.channel, self.trace, self.seat = channel, trace, seat
        self.timeout = timeout
        self.game = None
        self.last = 0
        self.frame = self.observation = None
        self.reward = 0
        self.terminated = self.truncated = self.started = False
        self.reason = None
        self.pending = {}
        self.act_after = None
        self.offered = None
        self.offset = 0
        self.expected_game = None
        self.require_isolation = False
        self.teacher = None
        self.rejected = False
        self.sync_a2 = False
        self.settlements = {}

    def next_episode(self):
        """Advance a persistent bridge only across a confirmed native boundary."""
        if not self.terminated or self.truncated or not self.teacher:
            raise RuntimeError("no confirmed isolated boundary")
        if hasattr(self, "_advanced"):
            raise RuntimeError("boundary consumed")
        self._advanced = True
        other = NativeEpisode(self.channel, self.trace, self.seat, self.timeout)
        other.offset, other.last = self.offset, self.last
        other.expected_game = self.game[0], self.game[1] + 1
        return other

    def observe(self):
        return self.observation

    def legal_actions(self):
        return tuple(range(len(self.observation[1]))) if self.observation else ()

    def reset(self):
        if self.started:
            raise RuntimeError("new isolated client required")
        self.started = True
        return self._advance()

    def step(self, index):
        if self.frame is None:
            raise RuntimeError("no pending decision")
        if index is not None and (type(index) is not int or index not in self.legal_actions()):
            raise ValueError("invalid action")
        # Consume before sending. A failed write must never replay a payment.
        frame, self.frame, self.observation = self.frame, None, None
        key = wire.identity(frame)
        source = "forced" if len(frame["actions"]) == 1 else "model"
        self.pending[key] = (index, frame["actions"][index] if index is not None else None, source, frame["t"])
        if self.sync_a2 and index is not None and frame["actions"][index]["kind"] == "use_act":
            self.settlements[key] = (index, frame["decision"], True, frame["actions"][index], frame["me"]["stk"])
        if self.sync_a2 and index is not None and frame["t"] in ("yesno", "choose"):
            ctx = frame["sync"]["effect"]
            lines = ctx.get("lines") or []
            pc = ctx.get("pc")
            cmd_line = lines[pc] if isinstance(pc, int) and 0 <= pc < len(lines) and isinstance(lines[pc], str) else ""
            is_hand_clock_pay = (
                frame["t"] == "yesno"
                and ctx.get("route") == "payment"
                and bool(index)
                and cmd_line.strip().startswith("PayCost ")
                and "HandClock" in cmd_line.split()
            )
            self.settlements[key] = (
                index, ctx["parent"], bool(index) if ctx["route"] == "payment" else None, is_hand_clock_pay
            )
        reply = "reject {} {} {}".format(*key) if index is None else "pick {} {} {} {}".format(*key, index)
        try:
            if self.sync_a2 and index is not None:
                reply = reply.replace("pick ", "pick_a2_sync_v1 ", 1)
            self.channel.sendall((reply + "\n").encode("ascii"))
        except OSError:
            self._stop("send_error")
        else:
            self._advance()
        return self.observe(), self.reward, self.terminated, self.truncated

    def _stop(self, reason):
        self.frame = self.observation = None
        self.reason, self.truncated, self.reward = reason, True, 0

    def _receipts(self):
        if not self.trace.exists():
            return
        with self.trace.open("rb") as log:
            log.seek(self.offset)
            for line in log:
                if not line.endswith(b"\n"):
                    break
                self.offset += len(line)
                row = json.loads(line)
                if not isinstance(row, dict):
                    return self._stop("invalid_record")
                event = row["event"]
                if event in wire.TRACE_DIAGNOSTICS:
                    continue
                if row.get("directed", False) is not False or row.get("act_experiment", False) is not False:
                    return self._stop("unexpected_experiment")
                game = wire._log_identity(row["session"], row["episode"])
                # Frozen opponent's no-participant counter window, never a reply
                # to a model request. The original fallback remains in the trace.
                if (self.sync_a2 and self.game == game and event == "fallback"
                        and type(row["decision"]) is int and row["decision"] == 0
                        and type(row["seat"]) is int and row["seat"] == 3 - self.seat
                        and row["kind"] == "counter" and row["reason"] == "invalid_counter_participants"):
                    if self.teacher is not None and (self.teacher.counter or self.teacher.expected):
                        return self._stop("overlapping_counter")
                    continue
                if self.teacher is not None:
                    if game != self.game:
                        return self._stop("session_changed")
                    self.teacher.record(row)
                    if event in ("teacher_main", "teacher_counter"):
                        continue
                if event in ("execution", "fallback", "decision"):
                    if len(wire._log_identity(*wire.identity(row), allow_zero=event == "fallback")) != 3:
                        return self._stop("invalid_decision")
                    if event != "decision" and (type(row["seat"]) is not int or row["seat"] != self.seat):
                        return self._stop("wrong_seat")
                if event == "reset" and self.game is None:
                    if self.expected_game is not None and self.expected_game != game:
                        return self._stop("nonconsecutive_reset")
                    if self.require_isolation and game[1] != 1:
                        return self._stop("invalid_first_game")
                    if self.require_isolation or "isolated_probe" in row or self.expected_game is not None:
                        if row.get("isolated_probe") is not True or row.get("controlled_seat") != self.seat:
                            return self._stop("missing_isolation")
                        if (self.sync_a2 and row.get("sync") != wire.sync.VERSION) or (not self.sync_a2 and "sync" in row):
                            return self._stop("sync_handshake")
                        self.teacher = wire.TeacherLedger(row["controlled_seat"])
                    self.game = game
                elif game != self.game:
                    return self._stop("session_changed")
                elif event == "terminal":
                    if self.settlements:
                        return self._stop("missing_sync_return")
                    if self.pending or self.offered is not None or row["winner"] not in ("p1", "p2", "draw"):
                        return self._stop("missing_receipt_or_winner")
                    self.terminated = True
                    self.reward = 0 if row["winner"] == "draw" else (1 if row["winner"] == f"p{self.seat}" else -1)
                    return
                elif event == "sync_return" and self.sync_a2:
                    key = wire.identity(row)
                    expected = self.settlements.pop(key, None)
                    if (not expected or key in self.pending or type(row["episode"]) is not int
                            or type(row["seat"]) is not int
                            or row["seat"] != self.seat or type(row["index"]) is not int
                            or type(row["decision"]) is not int or type(row["parent"]) is not int
                            or expected[:2] != (row["index"], row["parent"]) or row["paid"] is not expected[2]
                            or not isinstance(row["state"], list) or len(row["state"]) != 6
                            or any(type(v) is not int or v < 0 for v in row["state"])):
                        return self._stop("sync_return_mismatch")
                    if len(expected) == 5:
                        wire.sync.validate_act_return(row, expected[3], expected[4])
                        self.act_after = row["state"]
                    elif "act" in row:
                        return self._stop("unexpected_act_return")
                elif event == "fallback" and row["decision"] == 0:
                    top_settlement = next(reversed(self.settlements.values()), None)
                    in_handclock_settlement = (
                        top_settlement is not None
                        and len(top_settlement) == 4
                        and top_settlement[2] is True
                        and top_settlement[3] is True
                    )
                    if self.sync_a2 and row["kind"] in (*wire.DECISION_TYPES, "yesno", "use_effect"):
                        if not (row["kind"] == "clock" and row.get("reason") == "teacher_unsupported"
                                and in_handclock_settlement):
                            return self._stop("unexpected_model_delegation")
                    if not isinstance(row["kind"], str) or not row["kind"]:
                        return self._stop("invalid_handoff")
                    if (self.teacher and row["kind"] == "main_action" and row["reason"] == "counter_fixture_setup"
                            and getattr(self, "counter_fixture", False)):
                        continue
                    if (self.teacher and row["kind"] == "counter"
                            and row["reason"] == "isolated_counter_pass"):
                        continue  # explicit alternate policy, quarantined by offline audit
                    if row["reason"] not in wire.TEACHER_WITHOUT_REQUEST:
                        return self._stop(row["reason"])
                elif event in ("execution", "fallback"):
                    key = wire.identity(row)
                    if key not in self.pending or row["seat"] != self.seat:
                        return self._stop("unexpected_receipt")
                    index, action, source, kind = self.pending.pop(key)
                    if event == "fallback":
                        if (index is not None or row["reason"] != "policy_rejected"
                                or row["kind"] != kind or self.teacher is None):
                            return self._stop("unverified_execution")
                        self.rejected = True
                    elif (index is None or row["source"] != source or (action.get("kind") == "use_act" and not self.sync_a2)
                          or type(row["index"]) is not int or row["index"] != index
                          or not wire._same_wire_value(action, row["action"])):
                        return self._stop("receipt_mismatch")
                elif event == "decision" and self.offered is None:
                    if row["t"] == "main_action" and any(len(x) == 5 for x in self.settlements.values()):
                        return self._stop("missing_act_return")
                    if self.act_after is not None:
                        if row["t"] != "main_action" or self.act_after != [
                                row["me"][k] for k in ("lv", "clk", "hnd", "stk", "dk", "wr")]:
                            return self._stop("ACT successor mismatch")
                        self.act_after = None
                    self.offered = row
                else:
                    return self._stop("invalid_event")

    def project_frame(self, frame):
        return wire._checked_projection(frame)

    def _advance(self):
        deadline = monotonic() + self.timeout
        buf = bytearray()
        try:
            while monotonic() < deadline:
                self._receipts()
                if self.terminated or self.truncated:
                    return
                if not select.select([self.channel], [], [], .05)[0]:
                    continue
                # The bridge writes the trace before sending. A terminal and the
                # next reset may both have arrived while waiting for readability.
                # Leave the next request in the socket for next_episode().
                self._receipts()
                if self.terminated or self.truncated:
                    return
                chunk = self.channel.recv(65536)
                if not chunk:
                    self._receipts()
                    if not self.terminated and not self.truncated:
                        self._stop("disconnect")
                    return
                buf.extend(chunk)
                if not buf.endswith(b"\n"):
                    continue
                frame = json.loads(buf)
                self._receipts()
                if self.truncated or self.terminated:
                    return
                key = wire.identity(frame)
                if (not wire._same_wire_value(self.offered, frame)
                        or frame["event"] != "decision" or key[:2] != self.game
                        or key[2] <= self.last or frame["p"] != self.seat):
                    return self._stop("invalid_order_or_seat")
                self.offered = None
                self.last, self.frame = key[2], frame
                try:
                    if ("sync" in frame) != self.sync_a2:
                        return self._stop("protocol_negotiation")
                    state, candidates, actions = self.project_frame(frame)
                    self.observation = state, candidates, wire.wire_mask(actions, len(actions))
                except wire.VALIDATION_ERRORS as exc:
                    if self.sync_a2:
                        self.projection_error = str(exc)
                    self.observation = None  # caller may only reject the complete frame
                return self.observe()
            self._stop("timeout")
        except (OSError, *wire.VALIDATION_ERRORS):
            self._stop("transport_or_trace_error")


def requires_teacher(frame):
    # Isolated sampling has no online ACT execution authority. Preserve the whole menu.
    return frame["t"] == "main_action" and any(
        a["kind"] in ("use_act", "hand_action") for a in frame["actions"])


def verify_sync_predictions(model, frames, rows, seed, checkpoint_sha):
    """Recompute the sampled path from the original requests, never reuse stored logits."""
    expected_pin = getattr(model, "native_v2_pin", None) if getattr(model, "network_version", 1) >= 2 else wire.sync.PIN
    if not expected_pin or checkpoint_sha != expected_pin or type(seed) is not int or seed <= 0:
        raise ValueError("invalid frozen probe")
    rng = torch.Generator().manual_seed(seed)
    maximum = 0.
    previous = 0
    session = None
    for frame, row in zip(frames, rows, strict=True):
        key = wire.identity(frame)
        if session is None:
            session = key[:2]
        if (key[:2] != session or key[2] <= previous or row["policy_sha256"] != checkpoint_sha
                or row["version"] != wire.sync.VERSION or row["sample_seed"] != seed):
            raise ValueError("prediction identity mismatch")
        previous = key[2]
        # Reproduce historical v2 logits only. Older native clients did not
        # export defender UIDs. This exception never runs in live inference.
        legacy_v2 = (getattr(model, "feature_schema_version", 1) < 3 and frame["t"] == "attack_mode"
                     and "stage_uids" not in frame["op"])
        expected = wire._infer_projected(model, frame) if legacy_v2 else wire.infer(model, frame)
        for k in ("identity", "seat", "kind", "state", "candidates", "card_ids", "mask",
                  "categories", "order", "direct", "last", "probabilities", "log_probs"):
            if not wire._same_wire_value(expected[k], row[k]):
                raise ValueError("prediction mismatch: " + k)
        index = sample_sync(expected, rng)
        if (type(row["index"]) is not int or index != row["index"]
                or not wire._same_wire_value(frame["actions"][index], row["action"])
                or type(row["logp"]) not in (float, int) or not abs(row["logp"] - expected["log_probs"][index]) <= 1e-5):
            raise ValueError("sample mismatch")
        maximum = max(maximum, abs(row["logp"] - expected["log_probs"][index]))
    if not previous:
        raise ValueError("empty predictions")
    return maximum


def sample_sync(result, rng):
    probabilities = torch.tensor(result["probabilities"])
    return int(torch.multinomial(probabilities, 1, generator=rng)) if len(probabilities) > 1 else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--seat", type=int, choices=(1, 2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, choices=range(1, 51), default=1)
    parser.add_argument("--reject-first-main", action="store_true")
    parser.add_argument("--counter-fixture", action="store_true")
    parser.add_argument("--sample-seed", type=int)
    parser.add_argument("--sync-a2", action="store_true")
    parser.add_argument("--v2-sha256", help="external ArenaNet v2 checkpoint pin for the A2 sync protocol")
    args = parser.parse_args()
    sampler = None
    rng = None
    if args.sync_a2:
        if (args.games != 1 or args.sample_seed is None or args.sample_seed <= 0
                or args.counter_fixture or args.reject_first_main):
            parser.error("sync_a2 requires one frozen isolated episode with an explicit seed")
        rng = torch.Generator().manual_seed(args.sample_seed)
    elif args.sample_seed is not None:
        from native_sampling import Sampler
        if args.games != 1 or args.reject_first_main or args.counter_fixture:
            parser.error("sampling requires one ordinary isolated game")
        sampler = Sampler(args.sample_seed)
    torch.set_num_threads(1)
    model = wire.load_policy(args.checkpoint, sync_a2=args.sync_a2, v2_sha256=args.v2_sha256)
    digest = sha256(args.checkpoint.read_bytes()).hexdigest()
    with socket.create_server(("127.0.0.1", args.port)) as server, args.output.open("x", encoding="utf8") as log:
        print("READY active", flush=True)
        conn, _ = server.accept()
        with conn:
            env = NativeEpisode(conn, args.trace, args.seat)
            env.require_isolation = True
            env.sync_a2 = args.sync_a2
            env.counter_fixture = args.counter_fixture
            reject = args.reject_first_main
            for i in range(args.games):
                if i:
                    env = env.next_episode()
                env.reset()
                while env.frame is not None:
                    frame = env.frame
                    if args.sync_a2 and any(a["kind"] == "hand_action" for a in frame["actions"]):
                        result = dict(identity=list(wire.identity(frame)), error="no_online_act_contract",
                                      candidate_order=frame["actions"], policy_sha256=digest)
                    elif not args.sync_a2 and sampler is not None and requires_teacher(frame):
                        result = dict(identity=list(wire.identity(frame)), error="teacher_before_sampling",
                                      candidate_order=frame["actions"], policy_sha256=digest,
                                      rng_unchanged=sampler.state())
                    elif not env.legal_actions() or (reject and frame["t"] == "main_action"):
                        result = dict(identity=list(wire.identity(frame)), error="preflight_rejected")
                        if args.sync_a2:
                            result["reason"] = getattr(env, "projection_error", "empty menu")
                        if frame["t"] == "main_action":
                            reject = False
                    else:
                        start = monotonic()
                        result = wire.infer(model, frame)
                        if args.sync_a2:
                            idx = sample_sync(result, rng)
                            result.update(index=idx, logp=result["log_probs"][idx], action=frame["actions"][idx],
                                          sample_seed=args.sample_seed, version=wire.sync.VERSION)
                        elif sampler is not None:
                            result = sampler.sample(frame, result)
                        result.update(policy_sha256=digest, policy_ms=(monotonic() - start) * 1000)
                    result["isolated_probe"] = True
                    print(json.dumps(result), file=log, flush=True)
                    env.step(result.get("index"))
                    if args.sync_a2 and "error" in result:
                        env._stop(result["error"])
                print(json.dumps(dict(terminated=env.terminated, truncated=env.truncated,
                                      episode=env.game, reward=env.reward, training_eligible=False,
                                      counter_passes=env.teacher.counter_passes if env.teacher else 0,
                                      teachers=env.teacher.completed if env.teacher else 0, rejected=env.rejected, reason=env.reason, last=env.last)), flush=True)
                if args.sync_a2 and env.terminated and not env.truncated:
                    frames = [f for f in wire.records(args.trace) if f["event"] == "decision"]
                    error = verify_sync_predictions(model, frames, wire.records(args.output), args.sample_seed, digest)
                    print(json.dumps(dict(sync_recomputed=len(frames), max_logp_error=error)), flush=True)
                if env.truncated or not env.teacher or env.game[1] != i + 1:
                    raise SystemExit(1)


if __name__ == "__main__":
    main()
