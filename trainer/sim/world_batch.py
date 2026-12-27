"""CPU rollout scheduling. Never batch across candidates or games."""
from collections import Counter, defaultdict
from copy import deepcopy
import math

import torch
from torch import nn

import arena
import live_search as ls


class RowLinear(nn.Linear):
    """Keep the serial GEMV/GEMM input shape for each world's linear projection."""

    def forward(self, x):
        if x.size(0) <= 1:
            return super().forward(x)
        return torch.cat([nn.functional.linear(row, self.weight, self.bias)
                          for row in x.split(1)], dim=0)


def supports_v4(model):
    """Only the frozen FP32 CPU inference contract validated for LiveSearch v4."""
    return (type(model) is arena.ArenaNetV3 and not model.training
            and model.feature_schema_version == arena.FEATURE_SCHEMA_V3
            and model.action_encoding == arena.ACTION_ENCODING_VERSION
            and model.policy_arch_version == arena.POLICY_ARCH_HIERARCHICAL_V1
            and all(not p.requires_grad and p.device.type == "cpu" and p.dtype == torch.float32
                    for p in model.parameters()))


def cpu_model(reference):
    if type(reference) is not arena.ArenaNetV3 or reference.training or any(
            p.device.type != 'cpu' or p.dtype != torch.float32 for p in reference.parameters()):
        raise ValueError("requires frozen CPU FP32 ArenaNetV3")
    model = deepcopy(reference).requires_grad_(False)
    for mod in model.modules():
        if type(mod) is nn.Linear:
            mod.__class__ = RowLinear
    return model


class WorldBatch:
    def __init__(self, model, *, batch_values, check=None):
        self.model = model
        self.batch_values = batch_values
        self.check = check
        self.counts = Counter()

    def answer(self, driver, req, audit):
        before = driver.decision_sources.copy()
        ans = yield from driver.answer_steps(req)
        delta = driver.decision_sources - before
        if sum(delta.values()) != 1 or next(iter(delta))[1] not in ("forced", "model"):
            raise RuntimeError("unaccounted batch answer")
        if audit is not None:
            audit["answers"].append([req["p"], req["t"], next(iter(delta))[1]])
        if self.check:
            self.check.answer(req, ans)
        return ans

    def policy(self, requests):
        grouped = defaultdict(list)
        answers = {}
        for i, req in requests.items():
            if not req.get("actor_only") or req["category_mix_eps"] != 0:
                raise ValueError("requires greedy search policy")
            # Equal widths avoid padding and its reduction-order differences.
            grouped[req["candidates"].size(1), req["yesno_v1"] is None,
                    req["card_ids"] is None].append(i)
        for indices in grouped.values():
            inputs = [requests[i] for i in indices]
            if len(indices) == 1:
                result = self.model.policy_distribution(**inputs[0])
                self.counts["actor", 1] += 1
                answers[indices[0]] = result
                if self.check:
                    self.check.policy(inputs[0], result)
                continue
            fields = dict(inputs[0])
            for key in ("states", "candidates", "card_ids", "categories", "mask", "yesno_v1"):
                if fields[key] is not None:
                    fields[key] = torch.cat([item[key] for item in inputs])
            output = self.model.policy_distribution(**fields)
            self.counts["actor", len(indices)] += 1
            for pos, i in enumerate(indices):
                row = tuple(t[pos:pos+1] for t in output[:3]) + (None,)
                if self.check:
                    self.check.policy(requests[i], row)
                answers[i] = row
        return answers

    def run(self, steps):
        ready = dict.fromkeys(range(len(steps)))
        values = [None] * len(steps)
        try:
            while ready:
                requests = {}
                for i, result in ready.items():
                    if self.check:
                        self.check.index = i
                    try:
                        requests[i] = steps[i].send(result)
                    except StopIteration as done:
                        values[i] = done.value
                    except (ls.PublicFrameMismatch, ls.CandidateMismatch) as exc:
                        values[i] = exc
                ready = self.policy(requests)
        finally:
            for step in steps:
                step.close()
        leaves = [i for i,v in enumerate(values) if isinstance(v, torch.Tensor)]
        if leaves:
            states = torch.stack([values[i] for i in leaves])
            scores = self.model.critic(self.model.critic_encoder(states)).flatten()
            if self.check:
                self.check.value(states, scores)
            self.counts["critic", len(leaves)] += 1
            for i,v in zip(leaves, scores.tolist(), strict=True):
                values[i] = -v
        return values


class BatchSearchMixin:
    """Use only on explicitly configured v4 searchers with six independent states."""

    def _candidate_values(self, frame, ci, base_seed):
        if self.k_det != 6 or not torch.is_inference_mode_enabled():
            raise ValueError("six-world inference only")
        records = []
        steps = []
        for offset in range(1, self.k_det + 1):
            seed = base_seed + offset
            rec = dict(index=ci, seed=seed, answers=[], applied=False, prefix=False)
            records.append(rec)
            steps.append(self._branch_steps(frame, ci, seed, rec, self.batch))
        values = self.batch.run(steps)
        for rec, v in zip(records, values, strict=True):
            if hasattr(self, "branches"):
                self.branches.append(rec)
            rec["steps"] = len(rec["answers"])
            if isinstance(v, Exception):
                rec["error"] = "candidate" if isinstance(v, ls.CandidateMismatch) else "illegal_frame"
                raise v
            if v is None:
                rec.setdefault("error", "unmatched")
            elif not math.isfinite(v):
                raise ValueError("nonfinite branch")
            rec["value"] = v
            yield v


class SixWorldSearcher(BatchSearchMixin, ls.LiveWithinTurnSearcher):
    """Six-world search for frozen CPU v3. Construct once per search seat."""

    def __init__(self, model, db, me_deck_ids, op_deck_ids, *, batch_values=True):
        super().__init__(model, db, me_deck_ids, op_deck_ids, k_det=6, max_cands=5)
        self.batch = WorldBatch(cpu_model(self.model), batch_values=batch_values)

    @torch.inference_mode()
    def select_action(self, frame, wire_res):
        return super().select_action(frame, wire_res)
