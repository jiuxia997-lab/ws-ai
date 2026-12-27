"""Opt-in incremental v4 search. Only proposal generation changes."""
import time
import torch
from r186_net import Proposal, features, models, legacy, create as historical
from r186_data import OUT as OLD, init, read, load, r, legal

OUT = OLD.parent/"r187"
SHA = "6e6613b42edd42daa16e295f2322b96fcae69ce86522792d05273e2c7567fdd8"
MARGINS = (1., 1.5)


def prepare():
    init()
    path = OLD/"probe-D.pt"
    assert r.digest(path) == SHA == read(OLD/"probe-fit.json")["D"]["sha"]
    state = load(path)
    assert all(torch.isfinite(t).all() for t in state.values())
    net = Proposal(len(state["mean"]))
    net.load_state_dict(state)
    models["D"] = net.eval().requires_grad_(False)


def budget(order, scores, base):
    peak = max(scores[j] for j in base)
    return sum(scores[j]-peak >= margin for j, margin in zip(order, MARGINS))


class Incremental(legacy.V5):
    @torch.inference_mode()
    def _propose_candidates(self, frame, probs):
        base = r.WorldChecked._propose_candidates(self, frame, probs)
        self.width = len(base)
        self.extra_ms = self.gate_ms = 0.
        self.ranking = {}
        if frame["t"] != "main_action" or not base:
            return base
        start = time.perf_counter_ns()
        sync = dict(frame["sync"], moves=self._moves_this_turn)
        if self._last_move_pair:
            sync["last"] = dict(zip(("from", "to"), self._last_move_pair))
        ids = [i for i in legal(dict(frame, sync=sync)) if self.prior["mask"][i]]
        assert set(base) <= set(ids)
        rest = [i for i in ids if i not in base]
        if not rest:
            return base
        n = 2 if self.name == "D" else 1
        if self.name != "F":
            x = features(self.view, self.prior, ids, self.db)
            net = models["D"]
            scores = net(x[None], torch.ones(1, len(ids), dtype=torch.bool))[0]
            assert torch.isfinite(scores).all()
            self.ranking = dict(zip(ids, scores.tolist()))
            keys = {j:x[i,:len(net.mean)].numpy().tobytes() for i,j in enumerate(ids)}
            order = sorted(rest, key=lambda j:(self.ranking[j], keys[j]), reverse=True)
            if self.name in "EG":
                t = time.perf_counter_ns()
                n = budget(order, self.ranking, base)
                self.gate_ms = (time.perf_counter_ns()-t)/1e6
        if self.name in "FG":
            order = sorted(rest, key=lambda i:-probs[i])
        self.proposed = base + order[:n]
        self.extra_ms = (time.perf_counter_ns()-start)/1e6
        return self.proposed


def create(spec, p, name, structure="D"):
    if name in ("A", "B"):
        return historical(spec, p, "A" if name=="A" else "E", "D")
    assert name in ("C","D","E","F","G")
    return Incremental(r._MODEL, r._DB, r._DECK_IDS[spec[p]], r._DECK_IDS[spec[3-p]], name, "D")
