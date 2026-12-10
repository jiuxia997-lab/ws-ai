"""Exercise migrated CLI entrypoints from an unrelated working directory."""
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest

SIM = Path(__file__).resolve().parent
BRIDGE = SIM.parent / "python/bridge_server.py"


class StartupTests(unittest.TestCase):
    def test_unavailable_bridge_modes_fail_before_creating_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for flags in (["--mode", "model"], ["--mode", "heuristic"], ["--mode", "rl"],
                          ["--mode", "echo", "--hybrid-rules", "1"],
                          ["--mode", "echo", "--reward-log", str(root / "reward.jsonl")]):
                with self.subTest(flags=flags):
                    result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(BRIDGE),
                                             "--out", str(root / "out.jsonl"),
                                             "--results", str(root / "results.jsonl"), *flags],
                                            cwd=root, capture_output=True, text=True, timeout=15)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn("missing runtime modules", result.stderr)
                    self.assertEqual(list(root.iterdir()), [])

    def bridge_exchange(self, mode):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "project/trainer/python/bridge_server.py"
            script.parent.mkdir(parents=True)
            shutil.copy2(BRIDGE, script)
            cwd = root / "unrelated"
            cwd.mkdir()
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            process = subprocess.Popen([sys.executable, "-B", "-X", "utf8", str(script),
                                        "--mode", mode, "--port", str(port), "--quiet"],
                                       cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                deadline = time.monotonic() + 10
                while True:
                    if process.poll() is not None:
                        self.fail(process.communicate()[1].decode("utf-8"))
                    try:
                        client = socket.create_connection(("127.0.0.1", port), timeout=1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            self.fail("bridge did not start")
                        time.sleep(0.03)
                with client:
                    client.sendall(json.dumps({"t": "clock", "p": 1, "g": 1,
                                               "teacher": [2]}).encode() + b"\n")
                    with client.makefile("rb") as reader:
                        self.assertEqual(reader.readline(), b"a 2\n")
                data = script.parents[1] / "data/decisions.jsonl"
                if mode == "collect":
                    while data.stat().st_size == 0 and time.monotonic() < deadline:
                        time.sleep(0.03)
                    record = json.loads(data.read_text(encoding="utf-8").strip())
                    self.assertEqual(record["teacher"], [2])
                else:
                    self.assertEqual(data.read_bytes(), b"")
                self.assertTrue((data.parent / "results.jsonl").is_file())
                self.assertEqual(list(cwd.iterdir()), [])
            finally:
                process.terminate()
                try:
                    process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate(timeout=5)

    def test_echo_protocol_and_default_paths(self):
        self.bridge_exchange("echo")

    def test_collect_protocol_and_default_paths(self):
        self.bridge_exchange("collect")

    def test_selfplay_missing_resources_reports_game_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(SIM / "selfplay.py"),
                                     "--game-root", tmp, "--games", "1"],
                                    cwd=tmp, capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 2)
            self.assertIn("specify --game-root", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_selfplay_rejects_empty_runs(self):
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(SIM / "selfplay.py"),
                                 "--games", "0"], capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 2)
        self.assertIn("positive --games", result.stderr)


if __name__ == "__main__":
    unittest.main()
