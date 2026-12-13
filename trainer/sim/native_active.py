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
        self.offered = None
        self.offset = 0
        self.expected_game = None
        self.require_isolation = False
        self.teacher = None
        self.rejected = False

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
        reply = "reject {} {} {}".format(*key) if index is None else "pick {} {} {} {}".format(*key, index)
        try:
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
                        self.teacher = wire.TeacherLedger(row["controlled_seat"])
                    self.game = game
                elif game != self.game:
                    return self._stop("session_changed")
                elif event == "terminal":
                    if self.pending or self.offered is not None or row["winner"] not in ("p1", "p2", "draw"):
                        return self._stop("missing_receipt_or_winner")
                    self.terminated = True
                    self.reward = 0 if row["winner"] == "draw" else (1 if row["winner"] == f"p{self.seat}" else -1)
                    return
                elif event == "fallback" and row["decision"] == 0:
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
                    elif (index is None or row["source"] != source or action.get("kind") == "use_act"
                          or type(row["index"]) is not int or row["index"] != index
                          or not wire._same_wire_value(action, row["action"])):
                        return self._stop("receipt_mismatch")
                elif event == "decision" and self.offered is None:
                    self.offered = row
                else:
                    return self._stop("invalid_event")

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
                    state, candidates, actions = wire._checked_projection(frame)
                    self.observation = state, candidates, wire.wire_mask(actions, len(actions))
                except wire.VALIDATION_ERRORS:
                    self.observation = None  # caller may only reject the complete frame
                return self.observe()
            self._stop("timeout")
        except (OSError, *wire.VALIDATION_ERRORS):
            self._stop("transport_or_trace_error")


def requires_teacher(frame):
    # Isolated sampling has no online ACT execution authority. Preserve the whole menu.
    return frame["t"] == "main_action" and any(
        a["kind"] in ("use_act", "hand_action") for a in frame["actions"])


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
    args = parser.parse_args()
    sampler = None
    if args.sample_seed is not None:
        from native_sampling import Sampler
        if args.games != 1 or args.reject_first_main or args.counter_fixture:
            parser.error("sampling requires one ordinary isolated game")
        sampler = Sampler(args.sample_seed)
    torch.set_num_threads(1)
    model = wire.load_policy(args.checkpoint)
    digest = sha256(args.checkpoint.read_bytes()).hexdigest()
    with socket.create_server(("127.0.0.1", args.port)) as server, args.output.open("x", encoding="utf8") as log:
        print("READY active", flush=True)
        conn, _ = server.accept()
        with conn:
            env = NativeEpisode(conn, args.trace, args.seat)
            env.require_isolation = True
            env.counter_fixture = args.counter_fixture
            reject = args.reject_first_main
            for i in range(args.games):
                if i:
                    env = env.next_episode()
                env.reset()
                while env.frame is not None:
                    frame = env.frame
                    if sampler is not None and requires_teacher(frame):
                        result = dict(identity=list(wire.identity(frame)), error="teacher_before_sampling",
                                      candidate_order=frame["actions"], policy_sha256=digest,
                                      rng_unchanged=sampler.state())
                    elif not env.legal_actions() or (reject and frame["t"] == "main_action"):
                        result = dict(identity=list(wire.identity(frame)), error="preflight_rejected")
                        if frame["t"] == "main_action":
                            reject = False
                    else:
                        start = monotonic()
                        result = wire.infer(model, frame)
                        if sampler is not None:
                            result = sampler.sample(frame, result)
                        result.update(policy_sha256=digest, policy_ms=(monotonic() - start) * 1000)
                    result["isolated_probe"] = True
                    print(json.dumps(result), file=log, flush=True)
                    env.step(result.get("index"))
                print(json.dumps(dict(terminated=env.terminated, truncated=env.truncated,
                                      episode=env.game, reward=env.reward, training_eligible=False,
                                      counter_passes=env.teacher.counter_passes if env.teacher else 0,
                                      teachers=env.teacher.completed if env.teacher else 0, rejected=env.rejected, reason=env.reason, last=env.last)), flush=True)
                if env.truncated or not env.teacher or env.game[1] != i + 1:
                    raise SystemExit(1)


if __name__ == "__main__":
    main()
