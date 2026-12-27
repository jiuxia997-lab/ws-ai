"""CPU-only pure policy comparison and paired, search-free evaluation contracts."""
from collections import defaultdict
import math
from pathlib import Path
import random

import torch

from r190_train import Runtime, Trainer, cert, load_index
from r190_dataset import DEVELOPMENT


STRATA = {"core": ("bd2","anima","doro","wangxuan"), "series": ("8shutuizi",),
          "similar": ("airen",)}
HOLDOUT = {d for ds in STRATA.values() for d in ds}


class PurePolicy:
    """Input is a batch of public Arena tensors and an optional public semantic batch."""
    def __init__(self, path, index_path, pins, config, engineering=False):
        self.semantic = None
        encoder = None
        if config["mode"] in ("B","C"):
            self.semantic = load_index(index_path, config)
            encoder = self.semantic[0].SemanticEncoder(config["semantic"]["vocab_size"])
        elif config.get("semantic"):
            config = dict(config, observed_semantic=config["semantic"], semantic=None)
        self.runner = Trainer(config, pins, Runtime(), encoder, engineering=engineering)
        self.runner.restore(path, resume=False)

    @torch.no_grad()
    def compare(self, x, semantic):
        return self.runner.parent.policy_distribution(**x), self.runner.net(x, semantic)


def independent(batches, runner, *, manifest, sha, used_seeds, used_games, used_shas):
    """Consume a future independently certified reader, never the C2 development reader.

    batches() is the external certification adapter. The fixed C2 cert.load only supports
    production seed ranges and cannot certify a new G2 population.
    """
    if cert.digest(Path(manifest)) != sha or sha in used_shas:
        raise ValueError("G2 manifest overlap or mismatch")
    import json
    info = json.loads(Path(manifest).read_text("utf8"))
    if info["split"] != "independent" or set(info["pool"]) != set(DEVELOPMENT):
        raise ValueError("not an independent development-pool acceptance set")
    seeds = set(info["seeds"])
    games = set(info["games"])
    if (not seeds or not games or seeds.intersection(used_seeds) or games.intersection(used_games)
            or any(cert.FIRST_SEED <= s < cert.FIRST_SEED+192 for s in seeds)):
        raise ValueError("contaminated G2")
    def checked():
        seen, seen_games = set(), set()
        for batch in batches(manifest, sha):
            for group, deck, y in batch[3]:
                if deck not in DEVELOPMENT or y["seed"] not in seeds or y["game"] not in games:
                    raise ValueError("unbound record")
                seen.add(y["seed"])
                seen_games.add(y["game"])
            yield batch
        if seen != seeds or seen_games != games:
            raise ValueError("incomplete acceptance")
    return runner.evaluate(checked(), DEVELOPMENT, "independent")


def schedule(pairs, excluded):
    """One seed, same decks, swap policy seats. The candidate observes each side once."""
    used = set(excluded)
    jobs = []
    for seed,a,b in pairs:
        if seed in used or a == b or cert.FIRST_SEED <= seed < cert.FIRST_SEED+192:
            raise ValueError("repeated seed or invalid decks")
        used.add(seed)
        for seat in (1,2):
            jobs.append(dict(seed=seed, decks=[a,b], candidate_seat=seat, search=[False,False],
                             opponent="H_yn_all3", fallback=False))
    return jobs


def paired(outcomes, jobs):
    """Recompute wins from seat winners. Exact sign randomization on decisive pairs."""
    expected = {(j["seed"],j["candidate_seat"]):j for j in jobs}
    if len(expected) != len(jobs) or not jobs:
        raise ValueError("empty or duplicate schedule")
    for (seed, seat), job in expected.items():
        other = expected.get((seed, 3-seat))
        if seat not in (1,2) or not other or other["decks"] != job["decks"] or job["opponent"] != "H_yn_all3":
            raise ValueError("invalid seat pairing")
    pairs = defaultdict(list)
    for row in outcomes:
        key = row["seed"], row["candidate_seat"]
        job = expected.pop(key, None)
        if (not job or any(row[k] != v for k,v in job.items()) or row["winner"] not in (1,2)
                or row["search"] != [False,False] or row["fallback"] or row["truncated"]
                or row["illegal"] or row["leak"] or row["teacher"]):
            raise ValueError("invalid result")
        pairs[key[0]].append(int(key[1] == row["winner"]))
    if expected or any(len(v)!=2 for v in pairs.values()):
        raise ValueError("missing pairs")
    def stats(values):
        n = len(values)
        wins = values.count(2)
        losses = values.count(0)
        m = wins+losses
        p = min(1.,2 * sum(math.comb(m,k) for k in range(min(wins,losses)+1)) / (2**m))
        rng = random.Random(190)
        boot = sorted(sum(rng.choices(values,k=n))/(2*n) for _ in range(2000))
        return dict(pairs=n, wins=sum(values), win_rate=sum(values)/(2*n), sweeps=wins,
                    swept=losses, two_sided=p, paired_ci95=[boot[49],boot[1949]])
    deck_map = {j["seed"]:set(j["decks"]) for j in jobs}
    tiers = defaultdict(list)
    for seed, pair in pairs.items():
        for name,decks in STRATA.items():
            if deck_map[seed] & set(decks):
                tiers[name].append(sum(pair))
    return dict(total=stats([sum(x) for x in pairs.values()]),
                strata={k:stats(v) for k,v in tiers.items()})
