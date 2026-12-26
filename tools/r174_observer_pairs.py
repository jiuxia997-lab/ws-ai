"""Offline observer-v3 paired replay audit. Never writes samples or model weights."""
import hashlib
import json
from collections import Counter
from contextlib import contextmanager, nullcontext
from unittest.mock import patch

import r171_overnight_alphazero as az


@contextmanager
def perturb(eng, req, counts, *, disposable=False, include_faces=False):
    """Change hidden assignments only for the current observer, then undo."""
    gs = eng.gs
    seat = req["p"] - 1
    pinned = set(req.get("uids", []))
    context = getattr(eng, "_replay_choice", None)
    if context:
        pinned.update(c.uid for c in (*context[1], *context[3]))
    backups, swaps = [], []
    try:
        for p in gs.players:
            deck = p.deck.cards
            backups.append((deck, deck[:]))
            free = [i for i, known in enumerate(gs.known_decks[seat][p.idx]) if known is None]
            if len(free) > 1:
                counts["deck"] += 1
                for i, card in zip(free, [deck[j] for j in reversed(free)]):
                    deck[i] = card
            # A filtered menu also conveys negative evidence about unoffered cards.
            if context and context[2] and context[2][1] is p.deck:
                continue
            pool = [deck[i] for i in free if deck[i].uid not in pinned]
            stock = gs.trackers[p.idx].snapshot(p.stock.size)
            hidden = [("stock", [c for c,k in zip(p.stock.cards, stock) if k is None])]
            if include_faces:
                hidden.append(("memory", [c for c in p.memory.cards if not c.face_up]))
                hidden.append(("marker", [c for z in p.stage.values() if z.top and z.top.markers
                                          for c in z.top.markers.cards if not c.face_up]))
                counts["known_deck"] += len(deck) - len(free)
                counts["known_stock"] += sum(x is not None for x in stock)
                counts["own_deck" if p.idx == seat else "op_deck"] += int(len(free) > 1)
            if p.idx != seat:
                hidden.append(("hand", p.hand.cards))
            for zone, cards in hidden:
                pair = next(((c, d) for c in cards if c.uid not in pinned
                             for d in pool if c.id != d.id), None)
                if pair:
                    c, d = pair
                    pool.remove(d)
                    c.card, d.card = d.card, c.card
                    swaps.append(pair)
                    counts[zone] += 1
        yield
        if disposable:
            backups.clear()
            swaps.clear()
    finally:
        for c, d in reversed(swaps):
            c.card, d.card = d.card, c.card
        for deck, saved in backups:
            deck[:] = saved


def digest(obj):
    def default(v):
        if hasattr(v, "numpy"):
            v = v.numpy()
        if hasattr(v, "tobytes"):
            return [str(v.dtype), list(v.shape), v.tobytes().hex()]
        raise TypeError(type(v))
    return hashlib.sha256(json.dumps(obj, default=default, sort_keys=True).encode()).hexdigest()


def collect(spec, changed):
    original, sample = az._make_eng, az.ls.sample_replay_world
    counts, trace, branch = Counter(), [], []
    primary = None
    observe = az.a.observe
    features = []

    def capture(eng, req, actions, *args, **kwargs):
        result = observe(eng, req, actions, *args, **kwargs)
        if eng is primary:
            features.append((len(trace), digest(result)))
        return result

    def make(*args):
        nonlocal primary
        gs, eng = original(*args)
        if primary is None:
            primary = eng
            play = eng.play_game

            def observed(**kwargs):
                gen = play(**kwargs)
                req = next(gen)
                while req is not None:
                    with perturb(eng, req, counts) if changed else nullcontext():
                        ans = yield req
                        trace.append((req["p"], req["t"], digest(ans)))
                    try:
                        req = gen.send(ans)
                    except StopIteration:
                        return
            eng.play_game = observed
        return gs, eng

    def sampled(eng, req, decks, seed):
        if changed:
            # Disposable replay: retain the permutation until determinization.
            with perturb(eng, req, counts, disposable=True):
                pass
        sample(eng, req, decks, seed)
        branch.append((len(trace), seed, digest([[(c.uid, c.id) for c in zone.cards]
                    for p in eng.gs.players for zone in (p.deck, p.hand, p.stock)])))

    with (patch.object(az, "_make_eng", make), patch.object(az.ls, "sample_replay_world", sampled),
          patch.object(az.a, "observe", capture)):
        records, fb, searched, _, _, _, complete = az._collect_search_game(spec)
    if not complete or fb or len(records) != searched or not branch:
        raise ValueError(("incomplete trajectory", complete, fb, searched))
    if len(features) < searched or len(branch) != sum(len(r["q_values"]) for r in records) * spec[4]:
        raise ValueError("missing paired evidence")
    return trace, branch, records, features, counts


def verify(spec):
    ref = collect(spec, False)
    alt = collect(spec, True)
    for name, left, right in zip(("actions", "samples", "labels", "observations"), ref[:4], alt[:4]):
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            if digest(a) != digest(b):
                fields = [k for k in a if digest(a[k]) != digest(b[k])] if isinstance(a, dict) else []
                raise ValueError((name, i, fields))
    return dict(spec=spec, decisions=len(ref[0]), samples=len(ref[1]), roots=len(ref[2]),
                types=Counter(r["t"] for r in ref[2]), changes=alt[4], observations=len(ref[3]),
                hashes=[digest(x) for x in ref[:4]], matched=True)


if __name__ == "__main__":
    import sys
    az._init_search_worker(sys.argv[1])
    for spec in json.loads(sys.stdin.read()):
        try:
            print(json.dumps(verify(tuple(spec))), flush=True)
        except Exception as exc:
            print(json.dumps(dict(spec=spec, matched=False, error=repr(exc))), flush=True)
            raise
