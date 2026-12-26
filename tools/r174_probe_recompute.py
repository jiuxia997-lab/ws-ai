"""Independently replay the frozen decision service on a build2 trace."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import torch
import live_search as ls
import native_arena as wire
from r174_effect_search import select, UnsupportedProgram
from r174_probe_bridge import EXTRA, score
from r174_strict_probe import check, require, ARCHIVE


def baseline(home, name, digest):
    path = home / (name + ".py")
    require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "wrong diagnostic source")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replay(root):
    result = check(root)
    meta = json.loads((root/"run.json").read_text("utf8"))
    scorer_live = score
    if meta["dll"] == ARCHIVE:
        scorer_live = baseline(root.parent.parent/"r174_gates14", "archive_bridge13",
                               "2d8981fc11e6a13990b614bc52735b0eacbbbe5acb63916cd5e45f60e5e7a965").score
    home = root.parent
    torch.set_num_threads(1)
    model = wire.load_policy(home.parent.parent / "r171/decoupled_heads/r171c_v3_H_yn_all3.pt", sync_a2=True,
                             v2_sha256="c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86")
    ids = [ls.load_deck_ids(home.parent / "r174_gates12" / f"client/BepInEx/offline-decks/WsTrainP{i}.txt") for i in (1, 2)]
    search = ls.LiveWithinTurnSearcher(model, wire._get_native_card_db(), ids[1], ids[0], k_det=6, max_cands=5)
    decisions = [json.loads(line) for line in (root/"native_policy.jsonl").read_text("utf8").splitlines()]
    service = [json.loads(line) for line in (root/"decisions.jsonl").read_text("utf8").splitlines()]
    diagnostic = result["diagnostic"]
    directed = diagnostic in ("baseline_aux_until_reorder", "prior_until_reorder")
    if directed:
        require(result["reorders"] == 1 and meta["seed"] == 1917440174, "missing diagnostic trigger")
        require(hashlib.sha256((home/"r174_effect_programs.json").read_bytes()).hexdigest()
                == "12ef87d5eaee8b2669cdce7cf1ad69cd1a527fc0f1a4067f4fd28ac7e0d3bf83", "baseline programs")
        old_aux = baseline(home, "baseline_probe_bridge",
                           "44bffe0481e7e211270a8ad1f20bbfc86b951692575a66214b31fbd8dd80f5b1")
        old_fx = baseline(home, "baseline_effect_search",
                          "d118d73ff8ca19cf3f2591864a8644152805e79ad85f69d089ab29ce9b235769")
    count = 0
    for f in decisions:
        if f["event"] != "decision":
            continue
        if f["t"] in EXTRA:
            if f["t"] == "deck_reorder":
                directed = False
            scorer = old_aux.score if directed else scorer_live
            idx, info = scorer(model, f, ids[1])
        else:
            idx, info = search.select_action(f, wire.infer(model, f, own_deck_ids=ids[1]))
            effect = f["sync"]["effect"]
            frozen = effect and "defender" in effect and (
                diagnostic == "prior_until_battle89" and f["decision"] < 89
                or diagnostic == "prior_until_reorder" and directed)
            if effect and not frozen:
                try:
                    chooser = (old_fx.select if directed and f["sync"]["effect"]["source"] == "OSK/S133-063"
                               else select)
                    idx, info = chooser(search, f, idx)
                except UnsupportedProgram as ex:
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
