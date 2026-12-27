"""Paired six-world evidence and full-menu protection, computed in float32."""
import torch
from torch.nn import functional as F

DEFAULT = dict(rank=1., soft=1., kl=1., keep=1., aux=0.)


def evidence(worlds, searched):
    diff = worlds.float()[:, :, None, :] - worlds.float()[:, None, :, :]
    mean = diff.mean(-1)
    error = diff.std(-1) / diff.size(-1)**0.5
    valid = searched[:, :, None] & searched[:, None, :]
    valid = valid & ~torch.eye(valid.size(1), dtype=torch.bool, device=valid.device)
    tie = valid & (mean.abs() < 1e-7)
    uncertain = valid & ~tie & (mean.abs() < 2 * error)
    weak = valid & ~tie & ~uncertain & (mean.abs() < .015)
    stable = valid & ~(tie | uncertain | weak)
    return dict(positive=stable & (mean > 0), negative=stable & (mean < 0),
                weak=weak, tie=tie, uncertain=uncertain, unsearched=~searched)


def losses(student, parent, x, labels, weights=None, temperature=.1, replay=1., advantage=1.):
    w = DEFAULT | (weights or {})
    if w.keys() != DEFAULT.keys() or temperature <= 0 or min(replay, advantage, *w.values()) < 0:
        raise ValueError("invalid loss configuration")
    legal, cats = x["mask"], x["categories"]
    searched = labels["searched"] & legal
    target = labels["target"]
    lp, cp, within = [v.float() for v in student[:3]]
    ref, pc, pw = [v.detach().float() for v in parent[:3]]
    base = ref.argmax(1)
    if not torch.isfinite(lp[legal]).all() or not torch.isfinite(ref[legal]).all():
        raise FloatingPointError("invalid legal log probabilities")
    log = lp.masked_fill(~legal, 0)
    prior = ref.masked_fill(~legal, 0)
    p = prior.exp() * legal
    kl = (p * (prior - log)).sum(1)
    active = torch.zeros_like(cp).scatter_add_(1, cats, legal.float()) > 0
    cat_kl = (pc.exp() * (pc.masked_fill(~active, 0) - cp.masked_fill(~active, 0))).sum(1)
    inside = (p * (pw.masked_fill(~legal, 0) - within.masked_fill(~legal, 0))).sum(1)
    pairs = evidence(labels["worlds"], searched)["positive"]
    rank = F.softplus(log[:, None, :] - log[:, :, None])
    rank = (rank * pairs).sum((1, 2)) / pairs.sum((1, 2)).clamp_min(1)
    enough = searched.sum(1) >= 2
    safe = torch.where(enough[:, None], searched, legal)
    def subset(v):
        return F.log_softmax(v.masked_fill(~safe, -torch.inf), 1).masked_fill(~safe, 0)
    q = subset(labels["worlds"].float().mean(-1) / temperature).exp() * safe
    soft = -(q * subset(log)).sum(1)
    agree = (base == labels["pick"]) & labels["reliable"] & enough
    keep = -log.gather(1, base[:, None]).flatten()
    scale = torch.where(agree, replay, advantage) * labels.get("quality", 1.)
    terms = dict(rank=(rank * scale * target).mean(), soft=(soft * enough * scale * target).mean(),
                 kl=kl.mean(), keep=(keep * agree * replay).mean(), aux=(cat_kl + inside).mean())
    total = sum(w[k] * v for k, v in terms.items())
    if not torch.isfinite(total):
        raise FloatingPointError("loss")
    return total, dict(terms, total=total, category_kl=cat_kl.mean(), within_kl=inside.mean(),
                       non_target_kl=(kl * ~target).sum() / (~target).sum().clamp_min(1))
