"""Research-only wrapper. No production registry or deployment changes."""
import copy

import torch
from torch import nn

import arena

VERSION = "r190_policy_v1"
SCHEMA = "r190_semantic_v1"
MODES = ("A0", "A1", "A2", "B", "C")


def drop_ids(ids, mask, probability):
    # One draw per (row, identity), with zero reserved for missing/OOV.
    valid = mask & (ids > 0)
    first = (ids[:, :, None] == ids[:, None, :]) & valid[:, None, :]
    column = first.long().argmax(-1)
    dropped = valid & (torch.rand(ids.shape, device=ids.device).gather(1, column) < probability)
    return ids.masked_fill(dropped, 0), dropped


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(64, 256), nn.SiLU(), nn.Linear(256, 192))
        self.gate = nn.Linear(192 + 64, 192)
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, h, semantic, present):
        gate = self.gate(torch.cat((h, semantic), -1)).sigmoid()
        return h + (gate * self.project(semantic)).masked_fill(~present[..., None], 0)


class _Menu:
    """Per-call view for ArenaNet's original hierarchical scoring implementation."""
    def __init__(self, net, fusion, semantic, present):
        self.net, self.fusion = net, fusion
        self.semantic, self.present = semantic, present

    def __getattr__(self, name):
        return getattr(self.net, name)

    def encode_candidates(self, candidates, card_ids):
        h = self.net.encode_candidates(candidates, card_ids)
        return self.fusion(h, self.semantic, self.present)


class Student(nn.Module):
    def __init__(self, parent, mode, targets, encoder=None, dropout=None):
        super().__init__()
        if not isinstance(parent, arena.ArenaNetV3) or parent.width != 192:
            raise ValueError("H_yn_all3 required")
        if mode not in MODES or not targets or not set(targets) <= set(arena.DECISION_GROUP_NAMES):
            raise ValueError("ablation or target")
        if (mode in ("B", "C")) != (encoder is not None):
            raise ValueError("semantic encoder required only for B/C")
        self.dropout = (0.3 if mode == "C" else 0.) if dropout is None else dropout
        if not 0 <= self.dropout <= 1 or (mode != "C" and self.dropout):
            raise ValueError("identity dropout")
        self.base = copy.deepcopy(parent).requires_grad_(False)
        self.base.card_id_dropout_p = 0.
        self.encoder = encoder
        self.fusion = Fusion() if encoder is not None else None
        self.blocks = ["base.group_adapters." + str(arena.DECISION_GROUP_NAMES.index(g))
                       for g in sorted(set(targets))]
        if mode != "A0":
            self.blocks += ["base.action_bias", "base.fuse"]
        if mode in ("A2", "B", "C"):
            self.blocks += ["base." + k for k in ("query", "key", "value", "menu_norm", "pool_score")]
        if encoder is not None:
            self.blocks += ["encoder", "fusion"]
        for name in self.blocks:
            self.get_submodule(name).requires_grad_(True)

    def inventory(self):
        return {k: p.numel() for k, p in self.named_parameters() if p.requires_grad}

    def forward(self, inputs, semantics=None):
        ids, mask = inputs["card_ids"], inputs["mask"]
        self.drop_counts = (0, 0)
        if self.training and self.dropout:
            ids, dropped = drop_ids(ids, mask, self.dropout)
            self.drop_counts = (dropped.sum(), (mask & (inputs["card_ids"] > 0)).sum())
        if self.encoder is None:
            if semantics is not None:
                raise ValueError("unexpected semantics")
            return self.base.policy_distribution(**inputs)
        if semantics is None:
            raise ValueError("missing semantics")
        z = self.encoder(semantics["tokens"], semantics["token_mask"],
                         semantics["dense"], semantics["present"]).float()
        present = semantics["present"]
        if "inverse" in semantics:
            # Encode each unique public program once per update. Gather preserves gradients.
            take = semantics["inverse"]
            z = z[:,0][take]
            present = present[:,0][take]
        present = present & mask
        if z.shape != (*mask.shape, 64) or not torch.isfinite(z).all():
            raise ValueError("semantic output")
        # Invert the production restore permutation, including internal padding.
        x, ids, legal, cats, restore = self.base.canonical_menu(
            inputs["candidates"], ids, mask, inputs["categories"])
        index = torch.arange(x.size(1), device=x.device, dtype=torch.float32).expand_as(legal)
        take = restore(index).abs().argsort(1)[:, :x.size(1)]
        row = torch.arange(len(x), device=x.device)[:, None]
        view = _Menu(self.base, self.fusion, z[row, take], present[row, take])
        lp, cp, within, v = arena.ArenaNet.policy_distribution(
            view, inputs["states"], x, ids, categories=cats, mask=legal,
            yesno_v1=inputs.get("yesno_v1"))
        return restore(lp), cp, restore(within), v
