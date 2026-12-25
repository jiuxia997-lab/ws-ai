"""R143 Positive & Adversarial Unit Tests for Public Encore L1 Proofs (Path A & Path B)."""
import copy
import os
from pathlib import Path
import sys
import unittest

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO / "trainer" / "sim"), str(REPO / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import training_gate as g  # noqa: E402


def _make_path_a_case(*, with_climax: bool = True):
    """Build a canonical Path A (paid Encore RevealUpTo answer=True -> 1-card refresh -> next-turn Clock) fixture."""
    before_zones = {
        "deck": [96],
        "hand": [86, 87, 91],
        "wr": [100, 93, 76],
        "clock": [51, 52],
        "level": [53],
        "stock": [54],
        "memory": [],
        "climax": [],
        "stage": [82, 77],
    }
    pool = [100, 93, 76, 91, 96]
    penalty = 76
    after_deck = [100, 93, 91, 96]
    draw_uid = after_deck[-1]  # 96
    after_zones = {
        "deck": after_deck,
        "hand": [86, 87],
        "wr": [],
        "clock": [51, 52, penalty],
        "level": [53],
        "stock": [54],
        "memory": [],
        "climax": [],
        "stage": [82, 77],
    }
    pay_moves = [[91, "hand", "wr"]]
    rev_moves = [[96, "deck", "effect"]]
    cleanup_moves = [[96, "effect", "wr"]] + [[x, None, "deck"] for x in pool] + [[penalty, "deck", "clock"]]
    tx_moves = pay_moves + rev_moves + cleanup_moves

    body = [
        "PayCost Discard 1 IsEvent",
        "{",
        "RevealUpTo Deck 5",
        "AIChoice AddToHand",
        "ChooseCardsFromTargets 0 1 HasTrait 冒険者|魔法 && IsCharacter",
        "RevealTargets",
        "MoveCard Hand",
        "PutTheRestIntoTheWaitingRoom",
        "}",
    ]
    rows = []
    if with_climax:
        cx_uid = 50
        rows.append({
            "seq": 0, "episode": "ep-a", "seat": 1, "turn": 6, "phase": "Climax", "t": "climax_play",
            "source": "model", "seat_role": "opponent_model", "receipt": True,
            "index": 0, "answer": [0],
            "menu": [["climax_play", None, None, None, None, None, cx_uid, 1]],
            "mask": [True],
            "selected": ["climax_play", None, None, None, None, None, cx_uid, 1],
            "moves": [[cx_uid, "hand", "climax"]], "before": "b0", "after": "a0",
        })
        cx_cleanup = [[cx_uid, "climax", "wr"]]
        seq_pay, seq_rev, seq_clk = 1, 2, 3
    else:
        rows.append({
            "seq": 0, "episode": "ep-a", "seat": 1, "turn": 6, "phase": "Main", "t": "main_action",
            "source": "opponent", "receipt": True, "index": 0, "answer": [0],
            "menu": [["pass", None, None, None, None, None, None, 0]], "mask": [True],
            "selected": ["pass", None, None, None, None, None, None, 0],
            "moves": [], "before": "b0", "after": "a0",
        })
        rows.append({
            "seq": 1, "episode": "ep-a", "seat": 1, "turn": 6, "phase": "Attack", "t": "attack_choice",
            "source": "opponent", "receipt": True, "moves": [], "before": "a0", "after": "s_pay",
        })
        cx_cleanup = []
        seq_pay, seq_rev, seq_clk = 2, 3, 4

    tx = {
        "id": 42, "episode": "ep-a", "owner": 2, "source": 59, "source_owner": 2,
        "card": "TEST/S01-001", "kind": "Auto", "from_auto": True,
        "parent": None, "children": [], "payment_moves": [], "paid": [True], "returned": True,
        "body": body, "path": [0, 2, 3, 4, 5, 6, 7],
        "requests": [
            {"tx": 42, "episode": "ep-a", "seq": seq_pay, "seat": 2, "pc": 0, "t": "yesno",
             "meta": "Pay Discard 1 IsEvent?", "source": 59, "answer": True},
            {"tx": 42, "episode": "ep-a", "seq": seq_rev, "seat": 2, "pc": 2, "t": "yesno",
             "meta": g._REVEAL_PROMPT, "source": None, "answer": True},
        ],
        "cmd_windows": [
            {"pc": 0, "start": 0, "end": 1},
            {"pc": 2, "start": 1, "end": 2, "deck_before": [96]},
            {"pc": 3, "start": 2, "end": 2},
            {"pc": 4, "start": 2, "end": 2},
            {"pc": 5, "start": 2, "end": 2},
            {"pc": 6, "start": 2, "end": 2},
            {"pc": 7, "start": 2, "end": len(tx_moves)},
        ],
        "before": before_zones, "after": after_zones, "moves": tx_moves,
        "unsupported": [], "unknown_conditions": [], "unknown_control_flows": [],
    }
    row_pay = {
        "seq": seq_pay, "episode": "ep-a", "seat": 2, "turn": 6, "phase": "Encore", "t": "yesno",
        "source": "model", "seat_role": "learner", "receipt": True, "answer": True, "parent": 42,
        "index": 1, "selected": ["accept", None, None, None, None, None, None, 1],
        "categories": [18, 17], "category": 17,
        "menu": [["decline", None, None, None, None, None, None, 0], ["accept", None, None, None, None, None, None, 1]],
        "mask": [True, True],
        "yesno_request": {"t": "yesno", "p": 2, "opt": 1, "meta": "Pay Discard 1 IsEvent?"},
        "yesno_return": {"request": {"t": "yesno", "p": 2, "opt": 1, "meta": "Pay Discard 1 IsEvent?"}, "answer": True, "parent": 42},
        "effect_input": {"parent": 42, "source_uid": 59, "pc": 0, "seat": 2, "t": "yesno", "meta": "Pay Discard 1 IsEvent?"},
        "moves": list(pay_moves), "before": "s_pay", "after": "s_rev",
    }
    row_rev = {
        "seq": seq_rev, "episode": "ep-a", "seat": 2, "turn": 6, "phase": "Encore", "t": "yesno",
        "source": "model", "seat_role": "learner", "receipt": True, "answer": True, "parent": 42,
        "index": 1, "selected": ["accept", None, None, None, None, None, None, 1],
        "categories": [18, 17], "category": 17,
        "menu": [["decline", None, None, None, None, None, None, 0], ["accept", None, None, None, None, None, None, 1]],
        "mask": [True, True],
        "yesno_request": {"t": "yesno", "p": 2, "opt": 1, "meta": g._REVEAL_PROMPT},
        "yesno_return": {"request": {"t": "yesno", "p": 2, "opt": 1, "meta": g._REVEAL_PROMPT}, "answer": True, "parent": 42},
        "effect_input": {"parent": 42, "source_uid": 59, "pc": 2, "seat": 2, "t": "yesno", "meta": g._REVEAL_PROMPT},
        "moves": rev_moves + cleanup_moves + cx_cleanup + [[draw_uid, "deck", "hand"]],
        "before": "s_rev", "after": "s_clk",
    }
    clock_hand = [86, 87, draw_uid]
    row_clk = {
        "seq": seq_clk, "episode": "ep-a", "seat": 2, "turn": 7, "phase": "Clock", "t": "clock",
        "source": "model", "seat_role": "learner", "receipt": True,
        "menu": [["clock", None, None, None, None, None, u, 1] for u in clock_hand] + [["skip", None, None, None, None, None, None, 0]],
        "mask": [True] * (len(clock_hand) + 1),
        "before": "s_clk", "after": "s_end", "moves": [],
    }
    rows.extend([row_pay, row_rev, row_clk])
    return tx, rows


def _make_path_b_case(*, with_climax: bool = True):
    """Build a canonical Path B (paid Encore RevealUpTo answer=False -> next-turn Clock) fixture."""
    before_zones = {
        "deck": [90, 94],
        "hand": [80, 92],
        "wr": [70, 71],
        "clock": [51],
        "level": [],
        "stock": [],
        "memory": [],
        "climax": [],
        "stage": [55],
    }
    after_zones = {
        "deck": [90, 94],
        "hand": [80],
        "wr": [70, 71, 92],
        "clock": [51],
        "level": [],
        "stock": [],
        "memory": [],
        "climax": [],
        "stage": [55],
    }
    pay_moves = [[92, "hand", "wr"]]
    draw_uid = 94
    body = [
        "PayCost Discard 1 IsEvent",
        "{",
        "RevealUpTo Deck 5",
        "PutTheRestIntoTheWaitingRoom",
        "}",
    ]
    rows = []
    if with_climax:
        cx_uid = 48
        rows.append({
            "seq": 0, "episode": "ep-b", "seat": 1, "turn": 2, "phase": "Climax", "t": "climax_play",
            "source": "opponent", "receipt": True, "answer": [0],
            "moves": [[cx_uid, "hand", "climax"]], "before": "b0", "after": "a0",
        })
        cx_cleanup = [[cx_uid, "climax", "wr"]]
        seq_pay, seq_rev, seq_clk = 1, 2, 3
    else:
        rows.append({
            "seq": 0, "episode": "ep-b", "seat": 1, "turn": 2, "phase": "Main", "t": "main_action",
            "source": "opponent", "receipt": True, "index": 0, "answer": [0],
            "menu": [["pass", None, None, None, None, None, None, 0]], "mask": [True],
            "selected": ["pass", None, None, None, None, None, None, 0],
            "moves": [], "before": "b0", "after": "a0",
        })
        rows.append({
            "seq": 1, "episode": "ep-b", "seat": 1, "turn": 2, "phase": "Attack", "t": "attack_choice",
            "source": "opponent", "receipt": True, "moves": [], "before": "a0", "after": "s_pay",
        })
        cx_cleanup = []
        seq_pay, seq_rev, seq_clk = 2, 3, 4

    tx = {
        "id": 12, "episode": "ep-b", "owner": 2, "source": 61, "source_owner": 2,
        "card": "TEST/S01-002", "kind": "Auto", "from_auto": True,
        "parent": None, "children": [], "payment_moves": [], "paid": [True], "returned": True,
        "body": body, "path": [0, 2, 3],
        "requests": [
            {"tx": 12, "episode": "ep-b", "seq": seq_pay, "seat": 2, "pc": 0, "t": "yesno",
             "meta": "Pay Discard 1 IsEvent?", "source": 61, "answer": True},
            {"tx": 12, "episode": "ep-b", "seq": seq_rev, "seat": 2, "pc": 2, "t": "yesno",
             "meta": g._REVEAL_PROMPT, "source": None, "answer": False},
        ],
        "cmd_windows": [
            {"pc": 0, "start": 0, "end": 1},
            {"pc": 2, "start": 1, "end": 1, "deck_before": [90, 94]},
            {"pc": 3, "start": 1, "end": 1},
        ],
        "before": before_zones, "after": after_zones, "moves": list(pay_moves),
        "unsupported": [], "unknown_conditions": [], "unknown_control_flows": [],
    }
    row_pay = {
        "seq": seq_pay, "episode": "ep-b", "seat": 2, "turn": 2, "phase": "Encore", "t": "yesno",
        "source": "model", "seat_role": "learner", "receipt": True, "answer": True, "parent": 12,
        "index": 1, "selected": ["accept", None, None, None, None, None, None, 1],
        "categories": [18, 17], "category": 17,
        "menu": [["decline", None, None, None, None, None, None, 0], ["accept", None, None, None, None, None, None, 1]],
        "mask": [True, True],
        "yesno_request": {"t": "yesno", "p": 2, "opt": 1, "meta": "Pay Discard 1 IsEvent?"},
        "yesno_return": {"request": {"t": "yesno", "p": 2, "opt": 1, "meta": "Pay Discard 1 IsEvent?"}, "answer": True, "parent": 12},
        "effect_input": {"parent": 12, "source_uid": 61, "pc": 0, "seat": 2, "t": "yesno", "meta": "Pay Discard 1 IsEvent?"},
        "moves": list(pay_moves), "before": "s_pay", "after": "s_rev",
    }
    rev_moves = cx_cleanup + [[draw_uid, "deck", "hand"]]
    row_rev = {
        "seq": seq_rev, "episode": "ep-b", "seat": 2, "turn": 2, "phase": "Encore", "t": "yesno",
        "source": "model", "seat_role": "learner", "receipt": True, "answer": False, "parent": 12,
        "index": 0, "selected": ["decline", None, None, None, None, None, None, 0],
        "categories": [18, 17], "category": 18,
        "menu": [["decline", None, None, None, None, None, None, 0], ["accept", None, None, None, None, None, None, 1]],
        "mask": [True, True],
        "yesno_request": {"t": "yesno", "p": 2, "opt": 1, "meta": g._REVEAL_PROMPT},
        "yesno_return": {"request": {"t": "yesno", "p": 2, "opt": 1, "meta": g._REVEAL_PROMPT}, "answer": False, "parent": 12},
        "effect_input": {"parent": 12, "source_uid": 61, "pc": 2, "seat": 2, "t": "yesno", "meta": g._REVEAL_PROMPT},
        "turn_draw": {
            "start": len(rev_moves) - 1, "seat": 2, "turn": 3, "top": draw_uid,
            "before": [80], "after": [80, draw_uid], "moves": [[draw_uid, "deck", "hand"]],
            "clock": "s_clk",
        },
        "moves": rev_moves, "before": "s_rev", "after": "s_clk",
    }
    clock_hand = [80, draw_uid]
    row_clk = {
        "seq": seq_clk, "episode": "ep-b", "seat": 2, "turn": 3, "phase": "Clock", "t": "clock",
        "source": "model", "seat_role": "learner", "receipt": True,
        "menu": [["clock", None, None, None, None, None, u, 1] for u in clock_hand] + [["skip", None, None, None, None, None, None, 0]],
        "mask": [True] * (len(clock_hand) + 1),
        "before": "s_clk", "after": "s_end", "moves": [],
    }
    rows.extend([row_pay, row_rev, row_clk])
    return tx, rows


class TestR143EncoreL1(unittest.TestCase):
    def test_path_a_positive_with_and_without_climax(self):
        for cx in (True, False):
            tx, rows = _make_path_a_case(with_climax=cx)
            self.assertEqual(g.l1_violations({}, [tx], rows), {}, f"Path A cx={cx} should pass")

    def test_path_b_positive_with_and_without_climax(self):
        for cx in (True, False):
            tx, rows = _make_path_b_case(with_climax=cx)
            self.assertEqual(g.l1_violations({}, [tx], rows), {}, f"Path B cx={cx} should pass")

    def test_path_a_adversarial_counterexamples_all_rejected(self):
        base_tx, base_rows = _make_path_a_case(with_climax=True)

        def _check_rejected(mutate, label):
            tx = copy.deepcopy(base_tx)
            rows = copy.deepcopy(base_rows)
            mutate(tx, rows)
            vio = g.l1_violations({}, [tx], rows)
            self.assertTrue(bool(vio), f"Path A counterexample MUST be rejected: {label}")

        # 1. Duplicate payment / wrong payment card
        _check_rejected(lambda tx, r: r[1]["moves"].append([86, "hand", "wr"]), "duplicate payment in prev row")
        _check_rejected(lambda tx, r: tx["moves"].__setitem__(0, [999, "hand", "wr"]), "forged payment card not in hand")
        # 2. Unpaid claiming settled
        _check_rejected(lambda tx, r: tx.__setitem__("paid", [False]), "paid=[False]")
        _check_rejected(lambda tx, r: tx.__setitem__("paid", []), "paid=[]")
        # 3. Forged reveal answer
        _check_rejected(lambda tx, r: r[2].__setitem__("answer", False), "forged reveal answer")
        # 4. Missing or duplicate refresh penalty
        _check_rejected(lambda tx, r: tx["after"]["clock"].pop(), "missing refresh penalty")
        _check_rejected(lambda tx, r: tx["after"]["clock"].append(93), "duplicate refresh penalty")
        # 5. Forged deck top draw
        _check_rejected(lambda tx, r: r[2]["moves"].__setitem__(-1, [93, "deck", "hand"]), "forged deck top draw")
        # 6. Extra draw, missing draw, missing climax+draw, missing draw + tampered clock mask
        _check_rejected(lambda tx, r: r[2]["moves"].append([93, "deck", "hand"]), "extra draw")
        _check_rejected(lambda tx, r: r[2]["moves"].pop(), "missing draw on Encore->Clock")
        _check_rejected(lambda tx, r: r[2].__setitem__("moves", r[2]["moves"][:-2]), "missing climax and draw")
        def _missing_draw_bad_mask(tx, r):
            r[2]["moves"].pop()
            r[3]["mask"][0] = False
        _check_rejected(_missing_draw_bad_mask, "missing draw + tampered clock mask")
        _check_rejected(lambda tx, r: r[2]["moves"].pop(-2), "missing climax cleanup when played")
        # 6b. Joint over-payment: PayCost Discard 1 IsEvent, actually discard 2 cards with consistent zones/menu
        def _joint_overpay_a(tx, r):
            pay2 = [[91, "hand", "wr"], [87, "hand", "wr"]]
            pool2 = [100, 93, 76, 91, 87, 96]
            penalty2 = 76
            deck2 = [100, 93, 91, 87, 96]
            rev2 = [[96, "deck", "effect"]]
            cln2 = [[96, "effect", "wr"]] + [[x, None, "deck"] for x in pool2] + [[penalty2, "deck", "clock"]]
            tx["moves"] = pay2 + rev2 + cln2
            tx["cmd_windows"][0]["end"] = 2
            tx["cmd_windows"][1]["start"] = 2
            tx["cmd_windows"][1]["end"] = 3
            for w in tx["cmd_windows"][2:-1]:
                w["start"] = w["end"] = 3
            tx["cmd_windows"][-1]["start"] = 3
            tx["cmd_windows"][-1]["end"] = len(tx["moves"])
            tx["after"]["hand"] = [86]
            tx["after"]["deck"] = deck2
            r[1]["moves"] = list(pay2)
            r[2]["moves"] = rev2 + cln2 + [[50, "climax", "wr"], [96, "deck", "hand"]]
            r[3]["menu"] = [["clock", None, None, None, None, None, u, 1] for u in (86, 96)] + [["skip", None, None, None, None, None, None, 0]]
            r[3]["mask"] = [True, True, True]
        _check_rejected(_joint_overpay_a, "joint over-payment Discard 1 -> 2")
        # 6c. Non-bool paid=[1], forged payment source/meta, unknown out-of-range UID
        _check_rejected(lambda tx, r: tx.__setitem__("paid", [1]), "non-bool paid=[1]")
        _check_rejected(lambda tx, r: tx["requests"][0].__setitem__("source", 999), "forged payment request source")
        _check_rejected(lambda tx, r: tx["requests"][0].__setitem__("meta", "Pay Discard 2 IsEvent?"), "mismatched payment meta")
        def _inject_unknown_uid_a(tx, r):
            tx["before"]["memory"].append(999)
            tx["after"]["memory"].append(999)
        _check_rejected(_inject_unknown_uid_a, "unknown out-of-range UID 999 in before/after")
        # 7. Illegal climax cleanup (wrong seat / wrong uid / forged climax when empty)
        _check_rejected(lambda tx, r: r[0].__setitem__("seat", 2), "climax wrong seat")
        _check_rejected(lambda tx, r: r[2]["moves"].__setitem__(-2, [999, "climax", "wr"]), "climax wrong uid")
        # 8. Duplicate / cross-zone UID
        _check_rejected(lambda tx, r: tx["after"]["hand"].append(96), "duplicate uid across hand and deck")
        # 9. Wrong seat / turn / phase
        _check_rejected(lambda tx, r: r[3].__setitem__("turn", 8), "wrong successor turn")
        _check_rejected(lambda tx, r: r[3].__setitem__("seat", 1), "wrong successor seat")
        _check_rejected(lambda tx, r: r[2].__setitem__("phase", "Main"), "wrong phase")
        # 10. Clock menu missing card / extra action / bad mask
        _check_rejected(lambda tx, r: r[3]["menu"].pop(0), "clock menu missing card")
        _check_rejected(lambda tx, r: r[3]["menu"].insert(0, ["clock", None, None, None, None, None, 999, 1]), "clock menu extra card")
        _check_rejected(lambda tx, r: r[3]["mask"].__setitem__(0, False), "clock menu bad mask")
        # 11. Missing receipt / returned=False
        _check_rejected(lambda tx, r: tx.__setitem__("returned", False), "tx returned=False")
        _check_rejected(lambda tx, r: r[2].__setitem__("receipt", False), "row receipt=False")

    def test_path_b_adversarial_counterexamples_all_rejected(self):
        base_tx, base_rows = _make_path_b_case(with_climax=True)

        def _check_rejected(mutate, label):
            tx = copy.deepcopy(base_tx)
            rows = copy.deepcopy(base_rows)
            mutate(tx, rows)
            vio = g.l1_violations({}, [tx], rows)
            self.assertTrue(bool(vio), f"Path B counterexample MUST be rejected: {label}")

        # 1. Forged / wrong payment
        _check_rejected(lambda tx, r: tx["moves"].__setitem__(0, [999, "hand", "wr"]), "wrong payment card")
        _check_rejected(lambda tx, r: r[1]["moves"].append([80, "hand", "wr"]), "duplicate payment in prev row")
        # 2. Unpaid claiming settled
        _check_rejected(lambda tx, r: tx.__setitem__("paid", []), "unpaid claiming settled")
        _check_rejected(lambda tx, r: tx.__setitem__("paid", [False]), "paid=[False]")
        # 3. Forged reveal move when declined
        def _forged_reveal(tx, r):
            tx["moves"].append([94, "deck", "effect"])
            tx["cmd_windows"][1]["end"] = 2
        _check_rejected(_forged_reveal, "forged reveal move when declined")
        # 4. Forged deck top / extra draw / missing draw / missing draw + turn_draw + bad mask
        _check_rejected(lambda tx, r: r[2]["moves"].__setitem__(-1, [90, "deck", "hand"]), "forged deck top")
        _check_rejected(lambda tx, r: r[2]["moves"].append([90, "deck", "hand"]), "extra draw")
        _check_rejected(lambda tx, r: r[2]["moves"].pop(), "missing draw")
        def _strip_draw_and_proof(tx, r):
            r[2]["moves"].pop()
            del r[2]["turn_draw"]
        _check_rejected(_strip_draw_and_proof, "missing draw + deleted turn_draw")
        def _strip_draw_proof_bad_mask(tx, r):
            r[2]["moves"].pop()
            del r[2]["turn_draw"]
            r[3]["mask"][0] = False
        _check_rejected(_strip_draw_proof_bad_mask, "missing draw + deleted turn_draw + bad clock mask")
        # 4b. Joint over-payment: PayCost Discard 1 IsEvent, actually discard 2 cards consistently
        def _joint_overpay_b(tx, r):
            pay2 = [[92, "hand", "wr"], [80, "hand", "wr"]]
            tx["moves"] = list(pay2)
            tx["cmd_windows"][0]["end"] = 2
            tx["cmd_windows"][1]["start"] = tx["cmd_windows"][1]["end"] = 2
            tx["cmd_windows"][2]["start"] = tx["cmd_windows"][2]["end"] = 2
            tx["after"]["hand"] = []
            tx["after"]["wr"] = [70, 71, 92, 80]
            r[1]["moves"] = list(pay2)
            r[2]["turn_draw"]["before"] = []
            r[2]["turn_draw"]["after"] = [94]
            r[3]["menu"] = [["clock", None, None, None, None, None, 94, 1], ["skip", None, None, None, None, None, None, 0]]
            r[3]["mask"] = [True, True]
        _check_rejected(_joint_overpay_b, "joint over-payment Discard 1 -> 2")
        # 4c. Non-bool paid=[1], forged payment source, unknown out-of-range UID
        _check_rejected(lambda tx, r: tx.__setitem__("paid", [1]), "non-bool paid=[1]")
        _check_rejected(lambda tx, r: tx["requests"][0].__setitem__("source", 999), "forged payment request source")
        def _inject_unknown_uid_b(tx, r):
            tx["before"]["memory"].append(999)
            tx["after"]["memory"].append(999)
        _check_rejected(_inject_unknown_uid_b, "unknown out-of-range UID 999 in before/after")
        # 5. Illegal climax cleanup
        _check_rejected(lambda tx, r: r[0].__setitem__("seat", 2), "climax wrong seat")
        _check_rejected(lambda tx, r: r[2]["moves"].__setitem__(0, [999, "climax", "wr"]), "climax wrong uid")
        # 6. Wrong hand after payment / duplicate UID
        _check_rejected(lambda tx, r: tx["after"]["hand"].append(92), "payment card still in hand")
        # 7. Wrong seat / turn / phase
        _check_rejected(lambda tx, r: r[3].__setitem__("turn", 4), "wrong successor turn")
        _check_rejected(lambda tx, r: r[3].__setitem__("seat", 1), "wrong successor seat")
        _check_rejected(lambda tx, r: r[2].__setitem__("phase", "Attack"), "wrong phase")
        # 8. Clock menu / mask tampered
        _check_rejected(lambda tx, r: r[3]["menu"].pop(0), "clock menu missing card")
        _check_rejected(lambda tx, r: r[3]["mask"].__setitem__(0, False), "clock menu bad mask")
        # 9. Missing receipt / unbound decision
        _check_rejected(lambda tx, r: tx.__setitem__("returned", False), "tx returned=False")
        _check_rejected(lambda tx, r: r[2].__setitem__("receipt", False), "row receipt=False")

    def test_early_climax_exit_before_encore_positive_and_negative(self):
        """Climax played in Climax phase and sent to wr during Attack leaves climax empty at Encore."""
        base_tx, base_rows = _make_path_b_case(with_climax=True)
        cx_uid = base_rows[0]["moves"][0][0]
        cx_turn = base_rows[0]["turn"]
        cx_ep = base_rows[0]["episode"]
        cx_seat = base_rows[0]["seat"]
        # Insert an Attack-phase early climax exit between seq=0 (Climax) and seq=1 (Encore pay)
        cx_clear = {
            "seq": 1, "episode": cx_ep, "turn": cx_turn, "phase": "Attack", "seat": cx_seat,
            "seat_role": base_rows[0].get("seat_role"), "source": base_rows[0]["source"], "t": "yesno", "receipt": True,
            "answer": True, "moves": [[cx_uid, "climax", "wr"]],
        }
        rows = [copy.deepcopy(base_rows[0]), cx_clear]
        for r in base_rows[1:]:
            r2 = copy.deepcopy(r)
            r2["seq"] += 1
            rows.append(r2)
        # Remove end-of-turn [cx_uid, 'climax', 'wr'] from seq=3 (formerly seq=2) since climax already exited
        rows[3]["moves"] = [m for m in rows[3]["moves"] if m != [cx_uid, "climax", "wr"]]
        rows[3]["turn_draw"]["start"] = len(rows[3]["moves"]) - 1
        tx = copy.deepcopy(base_tx)
        for q in tx["requests"]:
            q["seq"] += 1
        # Positive: passes full L1 entry point
        self.assertEqual(g.l1_violations({}, [tx], rows), {})

        def _check_rej(mut, label):
            tx2, r2 = copy.deepcopy(tx), copy.deepcopy(rows)
            mut(tx2, r2)
            vio = g.l1_violations({}, [tx2], r2)
            self.assertTrue(bool(vio), f"expected rejection for {label}")

        # Negatives:
        _check_rej(lambda t, r: r[1]["moves"].__setitem__(0, [cx_uid + 1, "climax", "wr"]), "early exit wrong uid")
        _check_rej(lambda t, r: r[1].__setitem__("seat", 3 - cx_seat), "early exit wrong seat")
        _check_rej(lambda t, r: r[1].__setitem__("receipt", False), "early exit receipt=False")
        _check_rej(lambda t, r: r[1]["moves"].__setitem__(0, [cx_uid, "climax", "bogus"]), "early exit bogus zone")
        _check_rej(lambda t, r: r[1]["moves"].__setitem__(0, [cx_uid, "climax", "wr", "extra"]), "early exit 4-elem move")
        _check_rej(lambda t, r: r[1].__setitem__("seq", True), "early exit bool seq")
        _check_rej(lambda t, r: r[3]["moves"].insert(0, [cx_uid, "climax", "wr"]), "duplicate climax cleanup after early exit")

    def test_encore_multi_request_reveal_and_stage_cleanup_positive_and_negative(self):
        """Unpaid multi-request Encore RevealUpTo with non-empty hand, front-row stage->wr cleanup, and opponent climax."""
        ep = "r152-encore-multi"
        before = {
            "deck": [31, 7, 15, 28, 33], "hand": [20, 29], "wr": [40],
            "clock": [1, 2], "stock": [], "memory": [], "level": [], "climax": [],
            "left": [], "mid": [], "right": [9], "leftback": [10], "rightback": [],
        }
        after = dict(before, deck=[31, 7], wr=[40, 15, 28, 33])
        tx_moves = [
            [33, "deck", "effect"], [28, "deck", "effect"], [15, "deck", "effect"],
            [15, "effect", "wr"], [28, "effect", "wr"], [33, "effect", "wr"],
        ]
        tx = {
            "id": 6, "episode": ep, "owner": 1, "source": 17, "source_owner": 1, "card": "TEST/S01-043",
            "kind": "Auto", "from_auto": True, "parent": None, "children": [], "returned": True,
            "paid": [], "payment_moves": [],
            "body": ["RevealUpTo Deck 3", "PutTheRestIntoTheWaitingRoom"],
            "path": [0, 1],
            "cmd_windows": [
                {"pc": 0, "start": 0, "end": 3, "deck_before": [31, 7, 15, 28, 33]},
                {"pc": 1, "start": 3, "end": 6, "deck_before": [31, 7]},
            ],
            "requests": [
                {"tx": 6, "episode": ep, "seq": 1, "seat": 1, "pc": 0, "t": "yesno", "meta": g._REVEAL_PROMPT, "answer": True},
                {"tx": 6, "episode": ep, "seq": 2, "seat": 1, "pc": 0, "t": "yesno", "meta": g._REVEAL_PROMPT, "answer": True},
                {"tx": 6, "episode": ep, "seq": 3, "seat": 1, "pc": 0, "t": "yesno", "meta": g._REVEAL_PROMPT, "answer": True},
            ],
            "moves": tx_moves, "before": before, "after": after,
        }
        rows = [
            {
                "seq": 0, "episode": ep, "turn": 2, "phase": "Climax", "seat": 2, "seat_role": None,
                "source": "opponent", "t": "climax_play", "receipt": True, "answer": [0],
                "moves": [[94, "hand", "climax"]],
            },
            {
                "seq": 1, "episode": ep, "turn": 2, "phase": "Encore", "seat": 1, "seat_role": "learner",
                "source": "model", "t": "yesno", "parent": 6, "receipt": True, "answer": True,
                "effect_input": {"parent": 6, "pc": 0, "source_uid": 17, "meta": g._REVEAL_PROMPT, "seat": 1, "t": "yesno"},
                "moves": [[33, "deck", "effect"]],
            },
            {
                "seq": 2, "episode": ep, "turn": 2, "phase": "Encore", "seat": 1, "seat_role": "learner",
                "source": "model", "t": "yesno", "parent": 6, "receipt": True, "answer": True,
                "effect_input": {"parent": 6, "pc": 0, "source_uid": 17, "meta": g._REVEAL_PROMPT, "seat": 1, "t": "yesno"},
                "moves": [[28, "deck", "effect"]],
            },
            {
                "seq": 3, "episode": ep, "turn": 2, "phase": "Encore", "seat": 1, "seat_role": "learner",
                "source": "model", "t": "yesno", "parent": 6, "receipt": True, "answer": True,
                "effect_input": {"parent": 6, "pc": 0, "source_uid": 17, "meta": g._REVEAL_PROMPT, "seat": 1, "t": "yesno"},
                "after": "h_end",
                "moves": [
                    [15, "deck", "effect"], [15, "effect", "wr"], [28, "effect", "wr"], [33, "effect", "wr"],
                    [9, "right", "wr"], [94, "climax", "wr"], [7, "deck", "hand"],
                ],
            },
            {
                "seq": 4, "episode": ep, "turn": 3, "phase": "Clock", "seat": 1, "seat_role": "learner",
                "source": "model", "t": "clock", "receipt": True, "before": "h_end",
                "menu": [
                    ["clock", None, None, None, None, None, 20, 1],
                    ["clock", None, None, None, None, None, 29, 1],
                    ["clock", None, None, None, None, None, 7, 1],
                    ["skip", None, None, None, None, None, None, 0],
                ],
                "mask": [True, True, True, True],
            },
        ]
        # Positive: passes full L1 entry point
        self.assertEqual(g.l1_violations({}, [tx], rows), {})

        def _check_rej(mut, label):
            tx2, r2 = copy.deepcopy(tx), copy.deepcopy(rows)
            mut(tx2, r2)
            vio = g.l1_violations({}, [tx2], r2)
            self.assertTrue(bool(vio), f"expected rejection for {label}")

        # Negatives: spoofed opponent source on model row, backrow cleanup, wrong stage uid, duplicate draw, tampered clock menu
        def _spoof_opp_clock(t, r):
            r[4]["source"] = "opponent"
            r[4]["seat_role"] = None
            del r[4]["menu"]
            del r[4]["mask"]
            r[4]["answer"] = [0]
        _check_rej(_spoof_opp_clock, "spoofed opponent source on model row")
        _check_rej(lambda t, r: r[3]["moves"].__setitem__(4, [10, "leftback", "wr"]), "illegal backrow stage cleanup")
        _check_rej(lambda t, r: r[3]["moves"].__setitem__(4, [99, "right", "wr"]), "forged stage cleanup uid")
        _check_rej(lambda t, r: r[3]["moves"].insert(5, [9, "right", "wr"]), "duplicate slot stage cleanup")
        _check_rej(lambda t, r: r[3]["moves"].append([31, "deck", "hand"]), "extra draw")
        _check_rej(lambda t, r: r[4]["menu"].pop(0), "tampered clock menu")

    def test_r153_fix_p1_and_p2_opponent_spoofing_and_cross_seat_bounds_rejected(self):
        """R153-fix P1-01/P1-02/P2-01: reject opponent-row spoofing on model rows, invalid cross climax, and forged seat WR."""
        # 1. P1-02: Path A with row/nxt spoofed to opponent while pay_row remains model with tampered receipt & q_pay
        tx_a, rows_a = _make_path_a_case(with_climax=False)
        tx_p12, r_p12 = copy.deepcopy(tx_a), copy.deepcopy(rows_a)
        for idx in (2, 3):
            r_p12[idx]["source"] = "opponent"
            r_p12[idx]["seat_role"] = None
            for k in ("yesno_request", "yesno_return", "menu", "mask", "selected", "index"):
                r_p12[idx].pop(k, None)
            if idx == 3:
                r_p12[idx]["answer"] = [0]
        r_p12[1]["yesno_return"] = {"answer": False}
        r_p12[1]["mask"] = [False, False]
        tx_p12["requests"][0]["source"] = 999
        tx_p12["requests"][0]["meta"] = "BOGUS"
        self.assertTrue(bool(g.l1_violations({}, [tx_p12], r_p12)), "P1-02 mixed opponent/model pay_row must reject")

        # Also reject pure opponent Path A when q_pay source/meta is forged
        tx_opp, r_opp = copy.deepcopy(tx_a), copy.deepcopy(rows_a)
        for idx in (1, 2, 3):
            r_opp[idx]["source"] = "opponent"
            r_opp[idx]["seat_role"] = None
            for k in ("yesno_request", "yesno_return", "menu", "mask", "selected", "index"):
                r_opp[idx].pop(k, None)
        r_opp[3]["answer"] = [0]
        tx_opp["requests"][0]["source"] = 999
        self.assertTrue(bool(g.l1_violations({}, [tx_opp], r_opp)), "P1-02 forged q_pay source on opponent path must reject")

        # 2. P1-01 & P2-01: cross-seat draw adversarial cases
        ep = "r153fix-cross"
        p1_deck = list(range(1, 26))
        p1_hand = [26, 27]
        p1_wr = list(range(28, 45))
        p1_clk = [45, 46]
        p1_lvl = [47]
        p1_stk = [48, 49, 50]
        p2_deck = list(range(51, 76))
        p2_hand = [76, 77]
        p2_wr = list(range(78, 95))
        p2_clk = [95, 96]
        p2_lvl = [97]
        p2_stk = [98, 99, 100]
        top_p2 = p2_deck[-1]
        layout = [
            ["deck", [[u] for u in p1_deck[:-2]]], ["deck", [[u] for u in p2_deck[:-1]]],
            ["hand", [[u] for u in p1_hand]], ["hand", [[u] for u in p2_hand + [top_p2]]],
            ["wr", [[u] for u in p1_wr + [p1_deck[-2], p1_deck[-1]]]], ["wr", [[u] for u in p2_wr]],
            ["clock", [[u] for u in p1_clk]], ["clock", [[u] for u in p2_clk]],
            ["level", [[u] for u in p1_lvl]], ["level", [[u] for u in p2_lvl]],
            ["stock", [[u] for u in p1_stk]], ["stock", [[u] for u in p2_stk]],
            ["left", []], ["left", []], ["mid", []], ["mid", []], ["right", []], ["right", []],
        ]
        clock_h = g.digest([layout, 1, 3, "Clock", None])
        before_p1 = {
            "deck": p1_deck, "hand": p1_hand, "wr": p1_wr, "clock": p1_clk,
            "level": p1_lvl, "stock": p1_stk, "memory": [], "climax": [],
            "left": [], "mid": [], "right": [], "leftback": [], "rightback": [],
        }
        after_p1 = dict(before_p1, deck=p1_deck[:-2], wr=p1_wr + [p1_deck[-2], p1_deck[-1]])
        tx_c = {
            "id": 9, "episode": ep, "owner": 1, "source": 10, "source_owner": 1, "card": "TEST/S01-043",
            "kind": "Auto", "from_auto": True, "parent": None, "children": [], "returned": True,
            "paid": [], "payment_moves": [],
            "body": ["RevealUpTo Deck 2", "PutTheRestIntoTheWaitingRoom"],
            "path": [0, 1],
            "cmd_windows": [
                {"pc": 0, "start": 0, "end": 2, "deck_before": p1_deck},
                {"pc": 1, "start": 2, "end": 4, "deck_before": p1_deck[:-2]},
            ],
            "requests": [
                {"tx": 9, "episode": ep, "seq": 1, "seat": 1, "pc": 0, "t": "yesno", "meta": g._REVEAL_PROMPT, "answer": True},
                {"tx": 9, "episode": ep, "seq": 2, "seat": 1, "pc": 0, "t": "yesno", "meta": g._REVEAL_PROMPT, "answer": True},
            ],
            "moves": [
                [p1_deck[-1], "deck", "effect"], [p1_deck[-2], "deck", "effect"],
                [p1_deck[-2], "effect", "wr"], [p1_deck[-1], "effect", "wr"],
            ],
            "before": before_p1, "after": after_p1,
        }
        rows_c = [
            {
                "seq": 0, "episode": ep, "turn": 2, "phase": "Main", "seat": 1, "seat_role": "learner",
                "source": "model", "t": "main_action", "receipt": True, "moves": [],
            },
            {
                "seq": 1, "episode": ep, "turn": 2, "phase": "Encore", "seat": 1, "seat_role": "learner",
                "source": "model", "t": "yesno", "parent": 9, "receipt": True, "answer": True,
                "index": 1, "selected": ["accept", None, None, None, None, None, None, 1],
                "categories": [18, 17], "category": 17,
                "menu": [["decline", None, None, None, None, None, None, 0], ["accept", None, None, None, None, None, None, 1]],
                "mask": [True, True],
                "yesno_request": {"t": "yesno", "p": 1, "opt": 1, "meta": g._REVEAL_PROMPT},
                "yesno_return": {"request": {"t": "yesno", "p": 1, "opt": 1, "meta": g._REVEAL_PROMPT}, "answer": True, "parent": 9},
                "effect_input": {"parent": 9, "pc": 0, "source_uid": 10, "meta": g._REVEAL_PROMPT, "seat": 1, "t": "yesno"},
                "moves": [[p1_deck[-1], "deck", "effect"]],
            },
            {
                "seq": 2, "episode": ep, "turn": 2, "phase": "Encore", "seat": 1, "seat_role": "learner",
                "source": "model", "t": "yesno", "parent": 9, "receipt": True, "answer": True,
                "index": 1, "selected": ["accept", None, None, None, None, None, None, 1],
                "categories": [18, 17], "category": 17,
                "menu": [["decline", None, None, None, None, None, None, 0], ["accept", None, None, None, None, None, None, 1]],
                "mask": [True, True],
                "yesno_request": {"t": "yesno", "p": 1, "opt": 1, "meta": g._REVEAL_PROMPT},
                "yesno_return": {"request": {"t": "yesno", "p": 1, "opt": 1, "meta": g._REVEAL_PROMPT}, "answer": True, "parent": 9},
                "effect_input": {"parent": 9, "pc": 0, "source_uid": 10, "meta": g._REVEAL_PROMPT, "seat": 1, "t": "yesno"},
                "after": clock_h,
                "moves": [
                    [p1_deck[-2], "deck", "effect"], [p1_deck[-2], "effect", "wr"], [p1_deck[-1], "effect", "wr"],
                    [top_p2, "deck", "hand"],
                ],
                "turn_draw": {
                    "seat": 2, "turn": 3, "top": top_p2, "start": 3,
                    "prior_deck": p2_deck, "before": p2_hand, "after": p2_hand + [top_p2],
                    "moves": [[top_p2, "deck", "hand"]], "draw_layout": layout, "clock": clock_h,
                },
            },
            {
                "seq": 3, "episode": ep, "turn": 3, "phase": "Clock", "seat": 2, "seat_role": "opponent_model",
                "source": "model", "t": "clock", "receipt": True, "before": clock_h,
                "menu": [["clock", None, None, None, None, None, u, 1] for u in p2_hand + [top_p2]]
                        + [["skip", None, None, None, None, None, None, 0]],
                "mask": [True] * (len(p2_hand) + 2),
            },
        ]
        self.assertEqual(g.l1_violations({}, [tx_c], rows_c), {}, "baseline cross-seat case must pass")

        # P1-01: spoof source='opponent' while keeping seat_role='learner' and tampering yesno_return/mask
        tx1, r1 = copy.deepcopy(tx_c), copy.deepcopy(rows_c)
        r1[2]["source"] = "opponent"
        r1[2]["yesno_return"]["answer"] = False
        r1[2]["mask"] = [False, False]
        self.assertTrue(bool(g.l1_violations({}, [tx1], r1)), "P1-01 spoofed opponent on learner row must reject")

        # P2-01a: invalid receipt=False climax_play in same turn must reject (not silently fallback)
        tx2, r2 = copy.deepcopy(tx_c), copy.deepcopy(rows_c)
        r2[0]["phase"] = "Climax"
        r2[0]["t"] = "climax_play"
        r2[0]["receipt"] = False
        r2[0]["moves"] = [[999, "hand", "climax"]]
        self.assertTrue(bool(g.l1_violations({}, [tx2], r2)), "P2-01a unreceipted climax_play must reject")

        # P2-01b: forged seat_stage_wr using a card already in p2_wr (never placed on left) must reject
        tx3, r3 = copy.deepcopy(tx_c), copy.deepcopy(rows_c)
        r3[2]["moves"].insert(3, [p2_wr[0], "left", "wr"])
        r3[2]["turn_draw"]["start"] = 4
        self.assertTrue(bool(g.l1_violations({}, [tx3], r3)), "P2-01b forged seat_stage_wr not on stage must reject")

    def test_r161_empty_deck_reveal_refresh_positive_and_adversarial(self):
        """R161: Empty-deck RevealUpTo refresh L1 proof must accept genuine refresh+reveal and reject all tampering."""
        ep = "r161-empty-deck-reveal"
        wr_pool = [11, 12, 13, 14, 15]
        ref_moves = [[u, None, "deck"] for u in wr_pool]
        pen_move = [11, "deck", "clock"]
        rev_moves = [[12, "deck", "effect"], [13, "deck", "effect"]]
        all_moves = ref_moves + [pen_move] + rev_moves
        tx = {
            "id": 7, "episode": ep, "owner": 1, "source": 50, "card": "TEST/S01-001",
            "mode": "active", "body": ["RevealUpTo Deck 3"], "path": [0],
            "before": {"deck": [], "wr": list(wr_pool), "hand": [], "clock": []},
            "after": {"deck": [14, 15], "wr": [], "hand": [], "clock": [11]},
            "cmd_windows": [{"pc": 0, "start": 0, "end": len(all_moves), "deck_before": []}],
            "requests": [
                {"tx": 7, "episode": ep, "seq": 0, "seat": 1, "pc": 0, "t": "yesno", "meta": g._REVEAL_PROMPT, "answer": True},
                {"tx": 7, "episode": ep, "seq": 1, "seat": 1, "pc": 0, "t": "yesno", "meta": g._REVEAL_PROMPT, "answer": True},
                {"tx": 7, "episode": ep, "seq": 2, "seat": 1, "pc": 0, "t": "yesno", "meta": g._REVEAL_PROMPT, "answer": False},
            ],
            "moves": all_moves,
        }
        rows = [
            {
                "seq": 0, "episode": ep, "turn": 4, "phase": "Main", "seat": 1, "t": "yesno",
                "parent": 7, "answer": True,
                "effect_input": {"parent": 7, "pc": 0, "source_uid": 50, "meta": g._REVEAL_PROMPT, "seat": 1, "t": "yesno"},
                "moves": ref_moves + [pen_move, rev_moves[0]],
            },
            {
                "seq": 1, "episode": ep, "turn": 4, "phase": "Main", "seat": 1, "t": "yesno",
                "parent": 7, "answer": True,
                "effect_input": {"parent": 7, "pc": 0, "source_uid": 50, "meta": g._REVEAL_PROMPT, "seat": 1, "t": "yesno"},
                "moves": [rev_moves[1]],
            },
            {
                "seq": 2, "episode": ep, "turn": 4, "phase": "Main", "seat": 1, "t": "yesno",
                "parent": 7, "answer": False,
                "effect_input": {"parent": 7, "pc": 0, "source_uid": 50, "meta": g._REVEAL_PROMPT, "seat": 1, "t": "yesno"},
                "moves": [],
            },
        ]
        # Positive: genuine empty-deck refresh + 2 reveals + decline
        self.assertEqual(g.l1_violations({}, [tx], rows), {}, "valid empty-deck refresh+reveal must pass")

        # Positive: immediate decline on empty deck with zero moves
        tx_dec = copy.deepcopy(tx)
        tx_dec["requests"] = [dict(tx["requests"][0], answer=False)]
        tx_dec["moves"] = []
        tx_dec["cmd_windows"][0]["end"] = 0
        r_dec = [dict(rows[0], answer=False, moves=[])]
        self.assertEqual(g.l1_violations({}, [tx_dec], r_dec), {}, "immediate decline on empty deck must pass")

        # Adv 1: missing refresh penalty (deck->clock) must reject
        t1, r1 = copy.deepcopy(tx), copy.deepcopy(rows)
        t1["moves"] = ref_moves + rev_moves
        t1["cmd_windows"][0]["end"] = len(t1["moves"])
        r1[0]["moves"] = ref_moves + [rev_moves[0]]
        self.assertTrue(bool(g.l1_violations({}, [t1], r1)), "missing refresh penalty must reject")

        # Adv 2: forged card UID in refresh pool (not in wr_before) must reject
        t2, r2 = copy.deepcopy(tx), copy.deepcopy(rows)
        t2["moves"][0] = [999, None, "deck"]
        r2[0]["moves"][0] = [999, None, "deck"]
        self.assertTrue(bool(g.l1_violations({}, [t2], r2)), "forged refresh pool UID must reject")

        # Adv 3: revealing the refresh-penalty card itself must reject
        t3, r3 = copy.deepcopy(tx), copy.deepcopy(rows)
        t3["moves"][-2] = [11, "deck", "effect"]
        r3[0]["moves"][-1] = [11, "deck", "effect"]
        self.assertTrue(bool(g.l1_violations({}, [t3], r3)), "revealing penalty card must reject")

        # Adv 4: duplicate revealed UID must reject
        t4, r4 = copy.deepcopy(tx), copy.deepcopy(rows)
        t4["moves"][-1] = [12, "deck", "effect"]
        r4[1]["moves"] = [[12, "deck", "effect"]]
        self.assertTrue(bool(g.l1_violations({}, [t4], r4)), "duplicate revealed UID must reject")

        # Adv 5: fabricated move on immediate decline must reject
        t5, r5 = copy.deepcopy(tx_dec), copy.deepcopy(r_dec)
        t5["moves"] = [[12, "deck", "effect"]]
        t5["cmd_windows"][0]["end"] = 1
        self.assertTrue(bool(g.l1_violations({}, [t5], r5)), "move on empty-deck decline must reject")

        # Adv 6: tampered row[0] moves missing refresh prefix must reject
        t6, r6 = copy.deepcopy(tx), copy.deepcopy(rows)
        r6[0]["moves"] = [rev_moves[0]]
        self.assertTrue(bool(g.l1_violations({}, [t6], r6)), "row[0] missing refresh prefix must reject")

        # Adv 7 (R161-fix P1-01a): bool True spoofing int UID 1 in ref/pen/rev must reject
        wr_bool = [1, 2, 3, 4, 5]
        tb = copy.deepcopy(tx)
        tb["before"]["wr"] = list(wr_bool)
        tb["moves"] = [[u, None, "deck"] for u in wr_bool] + [[1, "deck", "clock"], [2, "deck", "effect"], [3, "deck", "effect"]]
        tb["cmd_windows"][0]["end"] = len(tb["moves"])
        rb = copy.deepcopy(rows)
        rb[0]["moves"] = tb["moves"][:7]
        rb[1]["moves"] = [[3, "deck", "effect"]]
        self.assertEqual(g.l1_violations({}, [tb], rb), {}, "int UID 1 baseline must pass")
        for idx_bad, label in ((0, "ref"), (5, "pen"), (6, "rev")):
            t_bad, r_bad = copy.deepcopy(tb), copy.deepcopy(rb)
            if idx_bad == 6:
                t_bad["moves"][5][0] = 2
                t_bad["moves"][6][0] = True
                r_bad[0]["moves"][5][0] = 2
                r_bad[0]["moves"][6][0] = True
            else:
                t_bad["moves"][idx_bad][0] = True
                r_bad[0]["moves"][idx_bad][0] = True
            self.assertTrue(bool(g.l1_violations({}, [t_bad], r_bad)), f"bool UID spoof in {label} must reject")

        # Adv 8 (R161-fix P1-01b): deleting all prompt_reqs when wr_before is non-empty must reject
        t8 = copy.deepcopy(tx)
        t8["requests"] = []
        t8["moves"] = []
        t8["cmd_windows"][0]["end"] = 0
        self.assertTrue(bool(g.l1_violations({}, [t8], [])), "deleted prompt_reqs with non-empty wr must reject")


if __name__ == "__main__":
    unittest.main()
