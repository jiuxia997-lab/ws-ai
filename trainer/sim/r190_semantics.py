"""R190-A public semantic interface. Only static features are cached."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

if __package__:
    from . import r190_dsl as dsl
else:
    import r190_dsl as dsl

SEMANTIC_SCHEMA = "r190_semantic_v1"
SEMANTIC_DIM = 64
SEMANTIC_DENSE_DIM = 48
SEMANTIC_MAX_TOKENS = 96
PAD_ID = 0
UNK_ID = 1


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _validate(vocab):
    if (vocab.get("PAD") != PAD_ID or vocab.get("UNK") != UNK_ID
            or any(type(i) is not int for i in vocab.values())
            or sorted(vocab.values()) != list(range(len(vocab)))):
        raise ValueError("invalid frozen vocabulary")


def get_semantic_metadata(index):
    vocab = index["vocab"]
    return dict(schema=SEMANTIC_SCHEMA, vocab_size=len(vocab), vocab_sha256=_digest(vocab),
                dense_dim=SEMANTIC_DENSE_DIM, max_tokens=SEMANTIC_MAX_TOKENS,
                output_dim=SEMANTIC_DIM, parser_version=dsl.PARSER_VERSION,
                feature_sha256=_digest([list(dsl.SCALES.items()), SEMANTIC_SCHEMA,
                                        dsl.PARSER_VERSION, SEMANTIC_MAX_TOKENS,
                                        sorted(dsl.VOCAB)]))


def build_semantic_index(card_db, *, allowed_ids=None, vocab=None):
    vocab = dict(dsl.VOCAB if vocab is None else vocab)
    _validate(vocab)
    rows = {}

    def encode(card, block=None):
        row = dsl.summarize(card, block)
        row["tokens"] = [vocab.get(w, UNK_ID) for w in row.pop("words")]
        if UNK_ID in row["tokens"] and not row["unknown"]:
            row["unknown"]["<vocab>"] = 1
            row["dense"][-2] = 1.
        return row

    for cid in sorted(set(card_db.cards if allowed_ids is None else allowed_ids)):
        card = card_db.get(cid)
        # CardDB.get synthesizes a blank Character on a miss.
        if card is None or getattr(card_db, "_missing", {}).get(cid) is card:
            continue
        hands = [b for b in card.blocks if b.label == "HandAction" and not b.granted]
        rows[cid] = dict(card=encode(card), hand=encode(card, hands[0]) if len(hands) == 1 else None, acts={
            str(i): encode(card, b) for i, b in enumerate(card.blocks) if b.label == "Act"})
    return dict(vocab=vocab, rows=rows)


def save_semantic_index(index, path):
    Path(path).write_bytes(_json(dict(index=index, metadata=get_semantic_metadata(index),
                                      sha256=_digest(index))).encode())


def load_semantic_index(path):
    payload = json.loads(Path(path).read_bytes())
    index = payload["index"]
    _validate(index["vocab"])
    if payload["sha256"] != _digest(index) or payload["metadata"] != get_semantic_metadata(index):
        raise ValueError("semantic index or schema mismatch")
    return index


def _empty(*shape):
    tokens = torch.zeros((*shape, SEMANTIC_MAX_TOKENS), dtype=torch.long)
    return dict(tokens=tokens, token_mask=torch.zeros_like(tokens, dtype=torch.bool),
                dense=torch.zeros((*shape, SEMANTIC_DENSE_DIM), dtype=torch.float32),
                present=torch.zeros(shape, dtype=torch.bool))


def encode_menu(x, index):
    actions = x.get("actions")
    if actions is None:
        return _empty(len(x["candidates"]))
    result = _empty(len(actions))
    for i, action in enumerate(actions):
        cid = action.get("card")
        if not isinstance(cid, str) or not cid:
            continue
        entry = index["rows"].get(cid)
        row = None
        if entry is not None:
            if action.get("kind") == "hand_action":
                if type(action.get("ability")) is int and action["ability"] == 0:
                    row = entry["hand"]
            elif action.get("kind") == "use_act":
                ability = action.get("ability")
                if type(ability) is int:
                    row = entry["acts"].get(str(ability))
            else:
                row = entry["card"]
        if row is None:
            reason = "MISSING" if entry is None else "UNRESOLVED"
            ids = [UNK_ID, index["vocab"].get(reason, UNK_ID)]
            result["dense"][i, -2] = 1
        else:
            ids = row["tokens"]
            result["dense"][i] = torch.tensor(row["dense"], dtype=torch.float32)
        result["tokens"][i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        result["token_mask"][i, :len(ids)] = True
        result["present"][i] = True
    return result


def collate_semantics(items, *, max_candidates=None):
    items = list(items)
    largest = max((len(item["present"]) for item in items), default=0)
    n = largest if max_candidates is None else max_candidates
    if n < largest:
        raise ValueError("max_candidates would drop candidates")
    out = _empty(len(items), n)
    for i, item in enumerate(items):
        size = len(item["present"])
        for key, value in out.items():
            value[i, :size] = item[key]
    return out


class SemanticEncoder(nn.Module):
    def __init__(self, vocab_size: int, output_dim: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 96, padding_idx=PAD_ID)
        self.position = nn.Parameter(torch.randn(SEMANTIC_MAX_TOKENS, 96) * .02)
        self.context = nn.Sequential(nn.Conv1d(96, 192, 3, padding=1), nn.GLU(dim=1))
        self.score = nn.Linear(96, 1)
        self.numeric = nn.Sequential(nn.Linear(48, 64), nn.SiLU())
        self.output = nn.Sequential(nn.Linear(160, 128), nn.SiLU(),
                                    nn.Linear(128, output_dim), nn.LayerNorm(output_dim))

    def forward(self, tokens, token_mask, dense, present):
        b, n, t = tokens.shape
        mask = token_mask.reshape(b*n, t, 1)
        seq = self.embedding(tokens.reshape(b*n, t)) + self.position[:t]
        seq = seq.masked_fill(~mask, 0)
        seq = seq + self.context(seq.transpose(1, 2)).transpose(1, 2)
        logits = self.score(seq).float().masked_fill(~mask, -1e9)
        weights = logits.softmax(1).masked_fill(~mask, 0)
        pooled = (weights * seq).sum(1).reshape(b, n, 96)
        result = self.output(torch.cat([pooled, self.numeric(dense)], dim=-1))
        return result.float().masked_fill(~present.unsqueeze(-1), 0)


def make_semantic_fixture():
    if __package__:
        from .cards import Card, Block
    else:
        from cards import Card, Block
    card = Card("fixture", blocks=[Block("Auto", "OnPlay", ["DrawCard 1"]),
                                   Block("Act", "1 RestSelf", ["Brainstorm 4"])])
    db = SimpleNamespace(cards={card.id: card})
    db.get = db.cards.get
    index = build_semantic_index(db)
    menus = [[dict(kind="play_char", card=card.id), dict(kind="pass", card=None)],
             [dict(kind="use_act", card=card.id, ability=1), dict(kind="play_event", card="missing"),
              dict(kind="pass", card=None), dict(kind="use_act", card=card.id, ability=9)]]
    features = collate_semantics(encode_menu({"actions": menu}, index) for menu in menus)
    return dict(features=features, candidate_mask=torch.tensor([[1,1,0,0],[1,1,1,1]], dtype=torch.bool),
                vocab_size=len(index["vocab"]), metadata=get_semantic_metadata(index))
