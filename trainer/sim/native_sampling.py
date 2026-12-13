"""CPU-only isolated behavior policy. No global RNG or parameter updates."""
import base64
import math

import torch

VERSION = "masked-categorical-cpu-v1"


class Sampler:
    def __init__(self, seed):
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("invalid sampler seed")
        self.seed = seed
        self.rng = torch.Generator(device="cpu").manual_seed(seed)

    def state(self):
        return base64.b64encode(bytes(self.rng.get_state().tolist())).decode("ascii")

    def sample(self, frame, prediction):
        scores = torch.tensor(prediction["logits"], dtype=torch.float64)
        mask = torch.tensor(prediction["mask"], dtype=torch.bool)
        if (scores.ndim != 1 or scores.shape != mask.shape or len(scores) != len(frame["actions"])
                or not mask.any() or not torch.isfinite(scores).all()):
            raise ValueError("invalid distribution")
        masked = scores.masked_fill(~mask, -torch.inf)
        probs = masked.softmax(0)
        before = self.state()
        forced = int(mask.sum()) == 1
        i = int(probs.argmax()) if forced else int(torch.multinomial(probs, 1, generator=self.rng).item())
        info = dict(version=VERSION, seed=self.seed, rng_before=before, rng_after=self.state(),
                    source="forced" if forced else "model", probability=probs[i].item(),
                    log_prob=masked.log_softmax(0)[i].item(), torch_version=str(torch.__version__))
        return dict(prediction, index=i, action=frame["actions"][i], behavior=info,
                    candidate_order=frame["actions"])

    def verify(self, frame, row, fresh):
        from native_arena import _same_wire_value
        expected = self.sample(frame, fresh)
        for field in ("behavior", "candidate_order", "index", "action", "mask", "logits"):
            if not _same_wire_value(row.get(field), expected[field]):
                raise ValueError("sampling mismatch: " + field)
        # Independent normalization, separate from multinomial and torch.softmax.
        scores = [v for v, ok in zip(fresh["logits"], fresh["mask"]) if ok]
        top = max(scores)
        z = math.fsum(math.exp(v - top) for v in scores)
        lp = (fresh["logits"][row["index"]] - top) - math.log(z)
        if (not math.isclose(lp, row["behavior"]["log_prob"], abs_tol=1e-12, rel_tol=1e-12)
                or not math.isclose(math.exp(lp), row["behavior"]["probability"], rel_tol=1e-12)):
            raise ValueError("behavior normalization")
