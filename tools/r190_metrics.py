"""Offline counts only. An independent acceptance set and external audits are still required."""
from collections import Counter, defaultdict
import math
import random

import torch

from r190_losses import evidence


def ratio(n, d):
    return n / d if d else None


def summarize(c):
    n = c["n"]
    return dict(counts=dict(c), net=c["net"], per1000=ratio(1000*c["net"], n),
                net_per_edit=ratio(c["net"], c["edits"]), agreement_keep=ratio(c["kept"], c["agree"]),
                top1_keep=ratio(n-c["edits"], n), absorption=ratio(c["absorbed"], c["high"]),
                search_match=ratio(c["match"], n), third=ratio(c["third"], n),
                reliable_precision=ratio(c["absorbed"], c["reliable_edits"]),
                value_loss=ratio(c["loss"], c["covered"]), value_coverage=ratio(c["covered"], n),
                direction=ratio(c["direction_ok"],c["direction_n"]),
                stable_accuracy=ratio(c["correct"], c["pairs"]), category_shift=ratio(c["shift"], n),
                action_tv=ratio(c["tv"], n), category_tv=ratio(c["cat_tv"], n),
                within_tv=ratio(c["within_tv"], n))


class Metrics:
    def __init__(self, pool, split):
        self.pool, self.split = pool, split
        self.groups = defaultdict(Counter)
        self.decks = {k: Counter() for k in pool}
        self.scope = defaultdict(Counter)
        self.clusters = defaultdict(Counter)
        self.shift = Counter()
        self.margins = defaultdict(Counter)
        self.slices = defaultdict(Counter)
        self.coverage = Counter()

    def add(self, student, parent, inputs, labels, meta):
        s, c, w = [v.detach().float().cpu() for v in student[:3]]
        p, pc, pw = [v.detach().float().cpu() for v in parent[:3]]
        mask, cats = inputs["mask"].cpu(), inputs["categories"].cpu()
        pairs = evidence(labels["worlds"], labels["searched"])["positive"].cpu()
        correct = pairs & (s[:, :, None] > s[:, None, :])
        target = labels["target"].cpu()
        for i, (group, deck, y) in enumerate(meta):
            a, b, k = int(p[i].argmax()), int(s[i].argmax()), y["pick"]
            same, high = a == k, a != k and y["tier"] == "reliable"
            ca, cb = int(cats[i, a]), int(cats[i, b])
            values = y["mean"]
            known = b < len(values) and values[b] is not None and values[k] is not None
            err = (~torch.isfinite(s[i]) & mask[i]) | (~torch.isneginf(s[i]) & ~mask[i])
            tv = lambda x, z: float((x.exp() - z.exp()).abs().sum() / 2)
            direction = high and values[a] is not None and values[k] > values[a]
            counts = dict(direction_n=int(direction),direction_ok=int(direction and s[i,k]>s[i,a]),n=1, agree=int(same), kept=int(same and b == k), match=int(b == k),
                          net=int(b == k)-int(same), edits=int(a != b), third=int(len({a,b,k}) == 3),
                          reliable_edits=int(a != b and y["tier"] == "reliable"), high=int(high), absorbed=int(high and b == k), shift=int(ca != cb),
                          illegal=int(not mask[i, b]), mask_errors=int(err.sum()), covered=int(known),
                          loss=max(v for v in values if v is not None)-values[b] if known else 0.,
                          correct=int(correct[i].sum()), pairs=int(pairs[i].sum()),
                          tv=tv(s[i], p[i]), cat_tv=tv(c[i], pc[i]),
                          within_tv=float(((w[i].exp()-pw[i].exp()).abs()*pc[i].exp()[cats[i]]).sum()/2))
            tags = [tag for action in y.get("coverage", []) for tag in action]
            self.coverage.update(tags)
            if y.get("ids") and not y.get("unknown_ids"):
                tags.append("known_only")
            if y.get("new_to_train"):
                tags.append("new_to_train")
            if y.get("unknown_trained"):
                tags.append("unknown_trained")
            for key in (["window/" + y.get("window",group)] +
                        ["mechanism/"+name for name in y.get("mechanisms",[])] +
                        ["semantic/"+name for name in set(tags)]):
                self.slices[key].update(counts)
            window = y.get("window",group)
            self.slices["window_deck/"+window+"/"+deck].update(counts)
            for view in ("all",window):
                self.margins[view][ca] -= 1
                self.margins[view][cb] += 1
            self.shift[f"{ca}->{cb}"] += 1
            for counter in (self.groups[group], self.decks[deck], self.clusters[y["seed"]],
                            self.scope["all"], self.scope["target" if target[i] else "other"]):
                counter.update(counts)

    def report(self):
        all_rows = self.scope["all"]
        if not all_rows["n"]:
            raise ValueError("no decisions")
        net = sorted((c["net"] for c in self.decks.values()), reverse=True)
        rng = random.Random(190)
        blocks = list(self.clusters.values())
        estimates = []
        for _ in range(500):
            sample = rng.choices(blocks, k=len(blocks))
            estimates.append(1000*sum(b["net"] for b in sample)/sum(b["n"] for b in sample))
        estimates.sort()
        shifts = {k:max(map(abs,delta.values()))/(all_rows["n"] if k=="all" else self.slices["window/"+k]["n"])
                  for k,delta in self.margins.items()}
        return dict(category_delta=shifts,coverage=dict(self.coverage), slices={k:summarize(v) for k,v in self.slices.items()},
                    split=self.split, pool_size=len(net), pool=self.pool,
                    scopes={k:summarize(self.scope[k]) for k in ("all","target","other")},
                    groups={k:summarize(v) for k,v in self.groups.items()},
                    decks={k:summarize(v) for k,v in self.decks.items()},
                    transitions=dict(self.shift), without_best=sum(net[1:]), without_best_two=sum(net[2:]),
                    positive=sum(v > 0 for v in net), required_positive=math.ceil(.75*len(net)),
                    paired_seeds=len(blocks), net_per1000_ci95=[estimates[12], estimates[487]] if len(blocks)>1 else None,
                    formal_pass=None)


def acceptance(report, audit):
    """Never call on dev/diagnostic. Shift decision uses a separately frozen review standard."""
    if report["split"] != "independent":
        raise ValueError("independent acceptance only")
    required = {"assets","category_ok","truncated","leak","teacher","fallback","isolated"}
    if (not required <= audit.keys() or audit["isolated"] is not True
            or set(report["decks"]) != set(report["pool"]) or len(report["decks"]) not in (8,10)
            or report["pool_size"] != len(report["decks"]) or not report["scopes"]["all"]["counts"].get("n")):
        return False
    if len(report["decks"]) == 10:
        from r190_dataset import DEVELOPMENT
        if set(report["pool"]) != set(DEVELOPMENT):
            return False
    a = report["scopes"]["all"]
    other = report["scopes"]["other"]
    return all([a["net"] > 0, (a["per1000"] or 0) >= 8, (a["net_per_edit"] or 0) >= .05,
                (a["agreement_keep"] or 0) >= .95, (other["top1_keep"] or 0) >= .99,
                report["positive"] >= math.ceil(.75*len(report["decks"])), report["without_best_two"] > 0,
                all(v["counts"].get("n", 0) for v in report["decks"].values()),
                a["counts"]["illegal"] == a["counts"]["mask_errors"] == 0,
                audit["assets"] == 85, audit["category_ok"] is True,
                all(audit[k] == 0 for k in ("truncated","leak","teacher","fallback"))])
