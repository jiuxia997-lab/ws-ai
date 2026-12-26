"""Offline A95 sampling audit. No revealed identity, future frame or return enters a branch."""
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import live_search as ls
import native_arena as wire
from r174_effect_search import branch, restore
from r174_ledger import require


@torch.inference_mode()
def audit(root):
    torch.set_num_threads(1)
    with (root/"native_policy.jsonl").open(encoding="utf8") as log:
        f = next(x for x in map(json.loads, log) if x["event"] == "decision" and x["decision"] == 95)
    cursor, pending = restore(f)
    require(cursor.source[1] == "OSK/S133-063" and cursor.parent == 59 and cursor.answer(1) is True,
            "wrong A95")
    base = root.parent.parent
    model = wire.load_policy(base.parent/"r171/decoupled_heads/r171c_v3_H_yn_all3.pt", sync_a2=True,
            v2_sha256="c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86")
    folder = base/"r174_gates12/client/BepInEx/offline-decks"
    search = SimpleNamespace(db=wire._get_native_card_db(), model=model,
                             me_deck_ids=ls.load_deck_ids(folder/"WsTrainP2.txt"),
                             op_deck_ids=ls.load_deck_ids(folder/"WsTrainP1.txt"))
    original = ls._restore_world
    pool = None
    top = None

    def observe_sample(*args):
        nonlocal pool, top
        gs, eng, seat = original(*args)
        deck = gs.players[seat].deck.cards
        current = Counter(c.id for c in deck)
        require(len(deck) == 17 and (pool is None or pool == current), "non-fixed deck multiset")
        pool = current
        top = "芸能界" in deck[-1].card.traits
        return gs, eng, seat

    def sample(first, count):
        draws = 0
        states = Counter()
        with patch.object(ls, "_restore_world", observe_sample):
            for seed in range(first, first+count):
                _, state, _ = branch(search, f, cursor, pending, 1, seed)
                require(state == [3, 1, 2+int(top), 5, 17-int(top), 16], "conditional outcome mismatch")
                draws += int(top)
                states[tuple(state)] += 1
        return dict(first=first, n=count, draw=draws, keep=count-draws,
                    outcomes=[dict(state=key, count=n) for key,n in states.items()])

    original_three = sample(9500285, 3)
    report = sample(9500285, 32)
    held_out = sample(9500317, 512)
    # Count traits independently of frequency, using only the fixed public multiset.
    gs, _, seat = original(search.db, f, search.me_deck_ids, search.op_deck_ids, 9500317, pending)
    hits = sum("芸能界" in c.card.traits for c in gs.players[seat].deck.cards)
    p = hits / 17
    n, rate = held_out["n"], held_out["draw"]/held_out["n"]
    z = 1.959964
    center = rate + z*z/(2*n)
    half = z*(rate*(1-rate)/n + z*z/(4*n*n))**0.5
    return dict(strict="FAIL", original=original_three, review=report, independent=held_out,
                fixed_pool_hits=hits, pool_size=17, expected_draw=p, rate=rate,
                wilson95=[(center+s*half)/(1+z*z/n) for s in (-1, 1)], calibration="not certified")


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]))))
