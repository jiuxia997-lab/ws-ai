"""Independently replay the frozen decision service on a build6 trace."""
import json
from pathlib import Path
import sys

import torch
import live_search as ls
import native_arena as wire
from r174_effect_search import select
from r174_probe_bridge import EXTRA, score
from r174_strict_probe import check, require, CURRENT


def replay(root):
    result = check(root)
    meta = json.loads((root/"run.json").read_text("utf8"))
    require(meta["dll"] == CURRENT and meta["build"] == "build6", "wrong replay version")
    home = root.parent
    torch.set_num_threads(1)
    model = wire.load_policy(home.parent.parent / "r171/decoupled_heads/r171c_v3_H_yn_all3.pt", sync_a2=True,
                             v2_sha256="c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86")
    ids = [ls.load_deck_ids(home / f"client/BepInEx/offline-decks/WsTrainP{i}.txt") for i in (1, 2)]
    search = ls.LiveWithinTurnSearcher(model, wire._get_native_card_db(), ids[1], ids[0], k_det=6, max_cands=5)
    decisions = [json.loads(line) for line in (root/"native_policy.jsonl").read_text("utf8").splitlines()]
    service = [json.loads(line) for line in (root/"decisions.jsonl").read_text("utf8").splitlines()]
    count = 0
    for f in decisions:
        if f["event"] != "decision":
            continue
        if f["t"] in EXTRA:
            idx, info = score(model, f, ids[1])
        else:
            idx, info = search.select_action(f, wire.infer(model, f, own_deck_ids=ids[1]))
            if f["sync"]["effect"]:
                try:
                    idx, info = select(search, f, idx)
                except ValueError as ex:
                    info["blocked_effect"] = str(ex)
        recorded = service[count]
        count += 1
        info.pop("elapsed_ms", None)
        recorded["info"].pop("elapsed_ms", None)
        require(idx == recorded["idx"] and json.loads(json.dumps(info)) == recorded["info"],
                f"model replay mismatch at {count}")
    return dict(result, recomputed=count, seed=meta["seed"])


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1]))))
