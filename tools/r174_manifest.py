"""Fingerprint exact local inputs without copying weights or gameplay data."""
import json
import os
import sys
from pathlib import Path

import numpy
import torch
import arena
import cards
from r174_recount import BASE, DECKS, OUT, digest


def write_manifest():
    root = Path(os.environ["WS_GAME_ROOT"])
    db = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    decks = arena.load_decks(db, root, DECKS)
    ckpt = BASE / "r171/decoupled_heads/r171c_v3_H_yn_all3.pt"
    data = arena.load_checkpoint(ckpt)
    model = arena.build_model_from_checkpoint(data)
    assert all(torch.isfinite(x).all() for x in model.state_dict().values())
    effects = arena.effect_fingerprint(db, decks)
    human = BASE / "human_play"
    paths = [Path("trainer/sim") / (name + ".py") for name in
             ("arena", "effects", "state", "quest_features", "native_arena", "live_search", "training_gate", "rules")]
    paths += list(Path("tools").glob("r174*.py")) + [Path("tools/r172_validate_live_search_ab.py")]
    paths += [human / "plugin_src" / f for f in ("Plugin.cs", "LegalStockTracker.cs", "RemoteAI.cs",
                                                "NativeArena.cs", "NativeSync.cs", "MixedTransactions.cs")]
    paths += [human / "client/BepInEx/plugins/WsTrainPlugin.dll", human / "serve_e2_human.py",
              root / "Weiss Schwarz_Data/Managed/Assembly-CSharp.dll"]
    paths += [human / f"client/BepInEx/offline-decks/WsTrainP{i}.txt" for i in (1, 2)]
    result = dict(engine=arena.engine_fingerprint(), effects=effects,
                  effect_match=arena.effect_signature_matches(data, effects),
                  checkpoint=digest(ckpt), schema=arena.checkpoint_feature_schema(data),
                  files={str(p): digest(p) for p in paths}, deck_order=DECKS,
                  decks={k: digest(Path("decks/ch07") / (k+".txt")) for k in DECKS},
                  python=sys.executable, version=sys.version, torch=torch.__version__,
                  numpy=numpy.__version__, cpus=os.cpu_count(), workers=int(os.environ.get("WS_WORKERS", "6")))
    with (OUT / "inputs.json").open("x") as f:
        json.dump(result, f, indent=2)
    print(result["effect_match"], result["schema"], result["checkpoint"])


if __name__ == "__main__":
    write_manifest()
