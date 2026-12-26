"""Gate R v1. Read-only protocol and reproducible local fingerprints."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy
import torch

from r174_protocol import BASE, DECKS, SEEDS, preflight
from r174_verify import digest

ROOT = Path(__file__).resolve().parents[1]
GAME = Path(r"D:\CyberWS CH-0.7")
MODEL = BASE / "r171/decoupled_heads/r171c_v3_H_yn_all3.pt"
A2 = BASE / "r113/guarded.pt"
PROTECTED = BASE / "r133/before.json"
DEV = 1749000000
WINDOWS = ["clock", "main_action", "climax_play", "attack_choice", "attack_mode"]
POLICIES = {name: dict(k=k, max_cands=5 if k else 0, windows=WINDOWS[:n])
            for name, k, n in (("v4", 6, 5), ("v3", 4, 4), ("raw", 0, 0))}
WORKERS = 4
# One owner-approved invocation. The exclusive output directory is also the run lock.
RAW_OUT = BASE / "r174/r174_a_raw_9bf3ef6/raw"
RAW_PLAN_SHA256 = "3de9d784b1bfc72557701495da86cb8219877a24e223451befed837bfb798a84"


def check_execution(data, out):
    if data["group"] == "smoke":
        require(len(data["games"]) == 16 and out.resolve() != RAW_OUT.resolve(), "invalid smoke output")
        return
    require(data["group"] == "raw" and out.resolve() == RAW_OUT.resolve()
            and not out.exists(), "formal group locked")
    require(hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() == RAW_PLAN_SHA256,
            "approved raw plan drift")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf8").strip()


def save(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def plan(group):
    data = preflight()
    training = {v for f in data["training"].values() for v in f["seeds"]}
    require("SMOKE1_search_shard.pt" in data["training"], "missing SMOKE1")
    dev = set(range(DEV, DEV + 8))
    formal = {x for s in SEEDS.values() for x in range(s, s + 128)}
    # Conservative envelope including R171 ablations and the R172 reused block.
    tuning = range(197000000, 198000000)
    require(not dev.intersection(training | formal) and not any(x in tuning for x in dev),
            "development overlap")
    smoke = [(DEV+i, deck, DECKS[(i+1) % 8], i % 2 + 1, seat, "raw")
             for i, deck in enumerate(DECKS) for seat in (1, 2)]
    formal_plans = data.pop("suites")
    data.update(version="gate-r-v1", group=group, training_seeds=len(training),
                development_overlap=0, formal_mutual_overlap=0, development=[DEV, DEV+7],
                tuning_envelope=[tuning.start, tuning.stop-1],
                formal={k: [s, s+127] for k, s in SEEDS.items()},
                games=smoke if group == "smoke" else formal_plans[group])
    return data


def protected():
    require(digest(PROTECTED) == "aed5956f711829bbe0fcab26b69515faf143acf17a7841a8ed140afca1a08952",
            "protected reference drift")
    refs = json.loads(PROTECTED.read_text("utf-8-sig"))
    require(len(refs) == 85, "reference size")
    for path, value in refs.items():
        require(digest(BASE/path) == value.lower(), path)
    return dict(count=85, path=str(PROTECTED), sha256=digest(PROTECTED))


def inputs(out, commit, *, historical=False):
    env = dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1",
               PYTHONDONTWRITEBYTECODE="1", WS_GAME_ROOT=str(GAME),
               WS_A2_CHECKPOINT=str(A2), PYTHONPATH=r"trainer\sim;tools")
    require(all(os.getenv(k) == v for k, v in env.items()), "environment drift")
    require(Path.cwd() == ROOT and not sys.flags.optimize, "run at repository root without -O")
    require(git("rev-parse", commit) == commit, "unknown revision")
    paths = ["trainer/sim/*.py", "tools/*.py", "decks/ch07/*.txt"]
    require(not git("status", "--porcelain", "--", *paths), "source/deck drift")
    changed = set(git("diff", "--name-only", commit, "--", *paths).splitlines())
    require(not changed or (historical and all(p.endswith(".py") for p in changed)), "source/deck drift")
    files = git("ls-tree", "-r", "--name-only", commit, "--", "trainer/sim", "tools").splitlines()
    files = [p for p in files if p.endswith(".py")]
    sources = {}
    for path in files:
        if path in changed:
            blob = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)
            sources[path] = hashlib.sha256(blob).hexdigest()
        else:
            sources[path] = digest(ROOT/path)
    static = GAME / "Weiss Schwarz_Data/StreamingAssets"
    definitions = sorted((static/"Cards").rglob("CardData.txt"))
    require(definitions, "no card definitions")
    definitions += [p for d in (static, static/"Cards") for p in sorted(d.glob("CommonEffects*.txt"))]
    weights = {str(p): digest(p) for p in [MODEL, A2]}
    require(weights[str(MODEL)] == "c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86"
            and weights[str(A2)] == "cc75b2c3bb790f13db5039518be48cb75371855205a084720a77dfe71cbef525",
            "weight drift")
    return dict(code_commit=commit, output=str(out.resolve()), env=env, python=sys.version,
                executable=sys.executable, torch=str(torch.__version__), numpy=numpy.__version__,
                workers=WORKERS, protection=protected(), gate_r=("APPROVED_R174_A_ONLY" if out.resolve() == RAW_OUT.resolve() else "HOLD"),
                gate_c="HOLD", sp5="FROZEN",
                policies=POLICIES, weights=weights, static_version="CH-0.7",
                definitions={str(p): digest(p) for p in definitions},
                decks={k: digest(ROOT/f"decks/ch07/{k}.txt") for k in DECKS},
                sources=sources,
                protocol_sha256=digest(out/"plan.json"), evidence=["games.jsonl", "summary.json"])
