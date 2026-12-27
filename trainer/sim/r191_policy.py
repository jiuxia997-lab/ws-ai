"""Frozen CPU actors, public observations and R190 checkpoint contracts."""
import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import arena
import r190_model
import r190_semantics as sem
import yesno_policy as yn

ROOT = Path(__file__).resolve().parents[2]
PARENT = "c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86"
SOURCE = Path("D:/temp/ws-d11-native-9bfda18/r171/decoupled_heads/r171c_v3_H_yn_all3.pt")
ENGINEERING = "ENGINEERING_ONLY"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def base(net):
    return net.base if isinstance(net, r190_model.Student) else net


def parent():
    require(sha(SOURCE) == PARENT, "parent SHA")
    return arena.build_model_from_checkpoint(arena.load_checkpoint(SOURCE)).eval()


def architecture(net):
    return digest([type(net).__name__, base(net).card_vocab, base(net).yesno_mode,
                   [(k, list(v.shape), str(v.dtype)) for k,v in net.state_dict().items()]])


def state_hash(net):
    h = hashlib.sha256(architecture(net).encode())
    for t in net.state_dict().values():
        require(torch.isfinite(t).all(), "nonfinite snapshot")
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def semantic_pin(index):
    if index is None:
        return None
    meta = sem.get_semantic_metadata(index)
    require(index["vocab"] == sem.dsl.VOCAB and index["rows"] and
            meta == sem.get_semantic_metadata({"vocab":sem.dsl.VOCAB}), "semantic schema")
    return dict(meta=meta, content=digest(index))


def construct(config, index):
    model = parent()
    mode = config["mode"]
    require((mode in ("B","C")) == (index is not None), "semantic model mismatch")
    if mode == "H_yn_all3":
        return model
    encoder = None
    if index is not None:
        require(config["semantic"] == semantic_pin(index)["meta"], "semantic metadata")
        encoder = sem.SemanticEncoder(len(index["vocab"]))
    return r190_model.Student(model, mode, config["targets"], encoder, config.get("dropout"))


def load_weights(net, weights):
    expected = net.state_dict()
    require(weights.keys() == expected.keys() and all(
        t.dtype == expected[k].dtype and t.shape == expected[k].shape and torch.isfinite(t).all()
        for k,t in weights.items()), "checkpoint tensors")
    net.load_state_dict(weights, strict=True)


def research(path, expected_sha, index_path=None, *, engineering=False):
    require(sha(path) == expected_sha, "research SHA")
    data = torch.load(path, map_location="cpu", weights_only=True)
    h = data["header"]
    cfg = h["config"]
    require(h["version"] == r190_model.VERSION and h["parent"] == PARENT and
            h["width"] == 192 and h["input_schema"] == 2 and h["source"] == SOURCE.name
            and h["fingerprint"] == digest(cfg) and h["engineering_only"] is engineering
            and cfg["mode"] in r190_model.MODES, "research metadata")
    index = None
    if cfg["mode"] in ("B","C"):
        require(index_path and sha(index_path) == cfg["index_sha256"] == h["pins"]["index"],
                "semantic index SHA")
        index = sem.load_semantic_index(index_path)
    net = construct(cfg,index)
    require(tuple(h["card_vocab"]) == net.base.card_vocab and h["trainable"] == net.inventory(),
            "research architecture")
    load_weights(net, data["model"])
    return net, cfg, index


def project(eng, req, actions, model, kind=None):
    state, choices = arena.observe(eng, req, actions, action_encoding=model.action_encoding,
                                   feature_schema_version=model.feature_schema_version)
    local = {}
    def token(uid):
        return None if uid is None else local.setdefault(uid, len(local))
    menu = [dict(kind=a.kind, card=(a.card or {}).get("id"), slot=a.slot, ability=a.ability_index,
                 destination=a.destination, skip=a.skip, source=a.source, target=token(a.target),
                 instance=token(a.instance), amount=a.amount) for a in actions]
    return dict(state=state.tolist(), candidates=choices.tolist(), actions=menu,
                categories=arena.action_categories(kind or req["t"], actions),
                mask=[True]*len(menu), yesno=yn.live(model, eng, req))


def validate(x):
    n = len(x["mask"])
    require(set(x) == {"state","candidates","categories","mask","actions","yesno"} and
            n and any(x["mask"]) and all(type(m) is bool for m in x["mask"]) and
            len(x["state"]) == 128 and len(x["candidates"]) == len(x["categories"]) ==
            len(x["actions"]) == n and all(len(c)==120 for c in x["candidates"]) and
            all(type(c) is int and 0 <= c < arena.NUM_ACTION_CATEGORIES for c in x["categories"])
            and all(set(a)==set("kind card slot ability destination skip source target instance amount".split())
                    for a in x["actions"]), "public schema")
    if x["yesno"] is not None:
        yn.validate(x["yesno"])
    digest(x)


def forward(net, xs, index=None):
    device = next(net.parameters()).device
    for x in xs:
        validate(x)
    def pad(values, dtype=torch.long):
        return torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(v,dtype=dtype,device=device) for v in values],batch_first=True)
    lookup = base(net).card_lookup
    obs = yn.batch([x["yesno"] for x in xs])
    args = dict(states=torch.tensor([x["state"] for x in xs],device=device,dtype=torch.float32),
                candidates=pad([x["candidates"] for x in xs], torch.float32),
                categories=pad([x["categories"] for x in xs]),
                card_ids=pad([[lookup.get(a["card"],0) for a in x["actions"]] for x in xs]),
                mask=pad([x["mask"] for x in xs],torch.bool),
                yesno_v1=None if obs is None else obs.to(device))
    if isinstance(net,r190_model.Student):
        features = None
        if index is not None:
            features = {k:v.to(device) for k,v in sem.collate_semantics(
                sem.encode_menu(x,index) for x in xs).items()}
        lp,_,_,value = net(args,features)
    else:
        require(index is None,"unexpected semantic index")
        lp,_,_,value = net.policy_distribution(**args)
    mask = args["mask"]
    require(torch.isfinite(lp[mask]).all() and torch.isfinite(value).all(),"nonfinite policy")
    return lp.masked_fill(~mask,-torch.inf), value, mask


@dataclass(frozen=True)
class Snapshot:
    version: str
    generation: int
    mode: str
    weights: str
    structure: str
    semantic: dict | None
    _net: object
    _index: object

    @classmethod
    def freeze(cls, net, generation, mode, index=None):
        frozen = copy.deepcopy(net).cpu().eval().requires_grad_(False)
        require(type(generation) is int and generation >= 0 and
                ((mode == "H_yn_all3" and type(net) is arena.ArenaNetV3) or
                 (mode in r190_model.MODES and isinstance(net,r190_model.Student)
                  and (net.encoder is not None) == (mode in ("B","C"))))
                and (mode in ("B","C")) == (index is not None), "snapshot mode")
        pin = semantic_pin(index)
        weights = state_hash(frozen)
        version = digest([generation,mode,weights,pin])
        return cls(version,generation,mode,weights,architecture(frozen),pin,frozen,copy.deepcopy(index))

    def check(self):
        require(not self._net.training and not any(p.requires_grad for p in self._net.parameters())
                and state_hash(self._net) == self.weights and semantic_pin(self._index) == self.semantic
                and digest([self.generation,self.mode,self.weights,self.semantic]) == self.version,
                "snapshot changed")

    @torch.inference_mode()
    def infer(self,x):
        lp,v,_ = forward(self._net,[x],self._index)
        return lp[0].softmax(-1).tolist(), v.item()


def choose(snapshot, x, rng, search=None, frame=None):
    prior, critic = snapshot.infer(x)
    scores = {}
    if search is None:
        pick = torch.multinomial(torch.tensor(prior),1,generator=rng).item()
        behavior = prior[pick]
    else:
        search.branches = []
        pick, info = search.select_action(frame, {"probabilities":prior})
        require(not info.get("reason") and not any(b.get("error") for b in search.branches),
                "search failure")
        scores = info.get("scores",{})
        require(not info["searched"] or len(scores)>=2, "search coverage")
        behavior = None
    require(type(pick) is int and 0<=pick<len(prior) and x["mask"][pick], "illegal action")
    q = [scores.get(i) for i in range(len(prior))]
    return dict(prior=prior, critic=critic, pick=pick, behavior=behavior,
                source="model" if search is None else "v4", q=q,
                coverage=[v is not None for v in q], leaf=None)
