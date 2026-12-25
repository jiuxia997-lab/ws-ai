"""Unit & real-frame smoke tests for R172 Universal Online Within-Turn AlphaZero Search."""
import json
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("WS_GAME_ROOT", r"D:\CyberWS CH-0.7")

SIM = Path(__file__).resolve().parent
REPO = SIM.parents[1]
sys.path.insert(0, str(SIM))

import arena  # noqa: E402
import cards  # noqa: E402
import live_search as ls  # noqa: E402
import native_arena as wire  # noqa: E402

CKPT = Path(r"D:\temp\ws-d11-native-9bfda18\r171\decoupled_heads\r171c_v3_H_yn_all3.pt")
R171_EVAL_DIR = Path(r"D:\temp\ws-d11-native-9bfda18\r171\eval_ch07_yn_all3_128\H_yn_all3_8deck_128")


class TestR172LiveSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["WS_GAME_ROOT"])
        cls.db = cards.CardDB(cls.root / "Weiss Schwarz_Data/StreamingAssets/Cards")
        cls.tuizi_ids = ls.load_deck_ids(REPO / "decks" / "ch07" / "tuizi.txt")
        cls.mxd_ids = ls.load_deck_ids(REPO / "decks" / "ch07" / "mxd.txt")
        cls.model = wire.load_policy(
            CKPT, sync_a2=True,
            v2_sha256="c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86",
        )

    def test_reconstruct_and_search_real_ch07_frames(self):
        """Run LiveWithinTurnSearcher on real CH-0.7 frames across clock, main_action, climax_play, attack_choice."""
        searcher = ls.LiveWithinTurnSearcher(self.model, self.db, self.tuizi_ids, self.tuizi_ids, k_det=3)
        checked = {}
        for jf in sorted(R171_EVAL_DIR.rglob("native_policy.jsonl")):
            for line in jf.read_text(encoding="utf-8", errors="replace").splitlines():
                frame = json.loads(line)
                t = frame.get("t")
                if t in ls.PHASE_FOR_DECISION and t not in checked and len(frame.get("actions", [])) >= 2:
                    if frame.get("arena", {}).get("ownTurn") != 1:
                        continue
                    # Only test frames matching tuizi deck
                    hand_ids = frame.get("me", {}).get("hand") or []
                    if not any(cid.startswith("OSK/") for cid in hand_ids):
                        continue
                    res = wire.infer(self.model, frame)
                    idx, info = searcher.select_action(frame, res)
                    self.assertTrue(0 <= idx < len(frame["actions"]))
                    self.assertTrue(info["searched"], f"Expected searched=True on {t}, got {info}")
                    self.assertLess(info["elapsed_ms"], 5000.0)
                    checked[t] = info
                if len(checked) >= 4:
                    break
            if len(checked) >= 4:
                break
        self.assertGreaterEqual(len(checked), 3, f"Only checked {list(checked.keys())}")
        print(f"[test_r172_live_search] Checked real CH-0.7 frames: {checked}", flush=True)


if __name__ == "__main__":
    unittest.main()
