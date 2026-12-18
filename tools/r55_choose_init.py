"""Bounded choose-only initialization on verified R53 single-target demonstrations."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from r47_c4_collect import arena, c2e, sha256_file
from training_gate import require

SOURCE = "91a5792cebacf1d62dd9086e04b2193bb65a67edbe7a4f1f4cb26f8ff0c74a2d"
DEMO = "f07e5e7eef4b29d97e933ef8254ea9b7e88018607a62beaffcb9226019477116"
COLUMN = arena.features.STATE_DIM + arena.DECISIONS.index("choose")
SELECT = arena.CATEGORY_INDEX["choose_select"]
SKIP = arena.CATEGORY_INDEX["choose_skip"]


def split(records):
    train, valid, rates = [], [], []
    for game in records:
        rows = game["rows"]
        for row in rows:
            require(row["state"][COLUMN] == 1 and len(row["ids"]) == row["n"] + int(row["optional"])
                    and 0 <= row["idx"] < len(row["ids"]), "invalid demo")
        if game["seed"] % 4 == 0:
            valid.extend(rows)
        else:
            train.extend(rows)
            optional = [r for r in rows if r["optional"]]
            if optional:
                rates.append(sum(r["idx"] < r["n"] for r in optional) / len(optional))
    require(train and valid and rates, "empty split")
    return train, valid, (sum(rates) + 1) / (len(rates) + 2)


def ranking_inputs(model, rows):
    rows = [r for r in rows if r["n"] > 1 and r["idx"] < r["n"]]
    require(rows, "no comparable target menus")
    with torch.no_grad():
        states = torch.tensor([r["state"] for r in rows])
        # Neither the candidate position nor the teacher's answer is a feature.
        cards = pad_sequence([torch.tensor(r["features"][:r["n"]]) for r in rows], batch_first=True)
        ids = pad_sequence([torch.tensor(r["ids"][:r["n"]]) for r in rows], batch_first=True)
        mask = torch.arange(ids.shape[1])[None, :] < torch.tensor([r["n"] for r in rows])[:, None]
        enc = model.encode_candidates(cards, ids)
        return (model.state_encoder[0](states), enc, model.action_bias(enc).squeeze(-1),
                mask, torch.tensor([r["idx"] for r in rows]))


def scores(inputs, delta):
    pre, encoded, bias, mask, _ = inputs
    h = torch.tanh(pre + delta)
    logits = (encoded * h[:, None]).sum(-1) / math.sqrt(h.shape[1]) + bias
    return logits.masked_fill(~mask, -torch.inf)


def fit_delta(inputs):
    delta = torch.zeros(inputs[0].shape[1], requires_grad=True)
    for _ in range(40):
        loss = F.cross_entropy(scores(inputs, delta), inputs[-1]) + .002 * delta.square().sum()
        grad, = torch.autograd.grad(loss, delta)
        require(torch.isfinite(grad).all().item(), "nonfinite gradient")
        with torch.no_grad():
            delta.sub_(grad / grad.norm().clamp_min(.05) * .1)
            delta.div_(delta.norm().clamp_min(1.))
    return delta.detach()


@torch.no_grad()
def diagnostics(inputs, delta):
    logits = scores(inputs, delta)
    targets = inputs[-1]
    return dict(n=len(targets), nll=F.cross_entropy(logits, targets).item(),
                matched_probability=logits.softmax(1).gather(1, targets[:, None]).mean().item())


@torch.no_grad()
def joint_nll(model, rows):
    states = torch.tensor([r["state"] for r in rows])
    cards = pad_sequence([torch.tensor(r["features"]) for r in rows], batch_first=True)
    ids = pad_sequence([torch.tensor(r["ids"]) for r in rows], batch_first=True)
    cats = pad_sequence([torch.tensor([SELECT]*r["n"] + [SKIP]*int(r["optional"])) for r in rows],
                        batch_first=True, padding_value=-1)
    lp = model.policy_distribution(states, cards, ids, categories=cats, mask=cats >= 0)[0]
    return F.nll_loss(lp, torch.tensor([r["idx"] for r in rows])).item()


def initialize(parent, demo, output):
    torch.set_num_threads(1)
    data = demo.read_bytes()
    require(sha256_file(parent) == SOURCE and hashlib.sha256(data).hexdigest() == DEMO, "wrong input")
    records = [json.loads(line) for line in data.splitlines()]
    model, base = c2e.strict_load_model(parent, arena.load_checkpoint(parent)["deck_signature"])
    train, valid, prior = split(records)
    delta = fit_delta(ranking_inputs(model, train))
    metrics = {}
    for deck in ["total", *base["deck_pool"]]:
        rows = [r for g in records if g["seed"] % 4 == 0 and deck in ("total", g["deck"]) for r in g["rows"]]
        inputs = ranking_inputs(model, rows)
        metrics[deck] = [diagnostics(inputs, torch.zeros_like(delta)), diagnostics(inputs, delta)]
    use_rank = all(b["nll"] - a["nll"] <= .005 for a, b in metrics.values())
    old, new = metrics["total"]
    use_rank = use_rank and new["nll"] < old["nll"]
    before = joint_nll(model, valid)
    with torch.no_grad():
        offset = math.log(prior / (1 - prior)) / 2
        model.category_head.bias[SELECT] = offset
        model.category_head.bias[SKIP] = -offset
        if use_rank:
            model.state_encoder[0].weight[:, COLUMN].add_(delta)
    after = joint_nll(model, valid)
    require(math.isfinite(after) and after < before, "no validation improvement")
    meta = dict(git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                source_checkpoint_sha256=SOURCE, source_update_index=base["yesno_init"]["source_update_index"],
                teacher_sha256=DEMO, fit=len(train), validation=len(valid), prior=prior,
                conditional=metrics, rank_applied=use_rank, joint_before=before, joint_after=after)
    payload = dict(base, model=model.state_dict(), choose_init=meta, is_production_checkpoint=False)
    with output.open("xb") as f:
        torch.save(payload, f)
    net, _ = c2e.strict_load_model(output, base["deck_signature"])
    for k, value in net.state_dict().items():
        changed = value != base["model"][k]
        if k == "category_head.bias":
            changed[[SELECT, SKIP]] = False
        if use_rank and k == "state_encoder.0.weight":
            changed[:, COLUMN] = False
        require(not changed.any().item(), "unexpected parameter change")
    require(sha256_file(parent) == SOURCE, "parent changed")
    return dict(meta, checkpoint_sha256=sha256_file(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("parent", "demo", "output"):
        parser.add_argument(name, type=Path)
    print(json.dumps(initialize(**vars(parser.parse_args())), indent=2))
