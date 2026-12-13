"""One isolated native game, one controlled seat. No optimizer or replay buffer."""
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
    """The launcher supplies a fresh client. One reset per process, one reply per request."""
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
        self.pending[key] = (index, frame["actions"][index] if index is not None else None)
        reply = "reject" if index is None else "pick {} {} {} {}".format(*key, index)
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
                event = row["event"]
                if event in wire.TRACE_DIAGNOSTICS:
                    continue
                game = row["session"], row["episode"]
                if event == "reset" and self.game is None:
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
                    if row["reason"] not in wire.TEACHER_WITHOUT_REQUEST:
                        return self._stop(row["reason"])
                elif event in ("execution", "fallback"):
                    key = wire.identity(row)
                    if key not in self.pending or row["seat"] != self.seat:
                        return self._stop("unexpected_receipt")
                    index, action = self.pending.pop(key)
                    if event == "fallback":
                        if index is not None or row["reason"] != "bridge_or_reply":
                            return self._stop("unverified_execution")
                    elif (index is None or type(row["index"]) is not int or row["index"] != index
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--seat", type=int, choices=(1, 2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reject-first-main", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = wire.load_policy(args.checkpoint)
    digest = sha256(args.checkpoint.read_bytes()).hexdigest()
    with socket.create_server(("127.0.0.1", args.port)) as server, args.output.open("x", encoding="utf8") as log:
        print("READY active", flush=True)
        conn, _ = server.accept()
        with conn:
            env = NativeEpisode(conn, args.trace, args.seat)
            env.reset()
            reject = args.reject_first_main
            while env.frame is not None:
                frame = env.frame
                if not env.legal_actions() or (reject and frame["t"] == "main_action"):
                    result = dict(identity=list(wire.identity(frame)), error="preflight_rejected")
                    if frame["t"] == "main_action":
                        reject = False
                else:
                    start = monotonic()
                    result = wire.infer(model, frame)
                    result.update(policy_sha256=digest, policy_ms=(monotonic() - start) * 1000)
                result["isolated_probe"] = True
                print(json.dumps(result), file=log, flush=True)
                env.step(result.get("index"))
            print(json.dumps(dict(terminated=env.terminated, truncated=env.truncated,
                                  reward=env.reward, reason=env.reason, last=env.last)), flush=True)


if __name__ == "__main__":
    main()
