"""R51 frozen-policy diagnostics. Read previously audited transitions only."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r47_c2_eval as c2
import arena
import cards
import python_acts

AUDITS = {
    'r49/R49-1': 'a2eb59dbe9091d4cd5e80458084a9b8229dd628530db19d932ba7b5b24cddcab',
    'r49/R49-2': 'a03ea6c2f8e282cd3fbe565cce3efcfb4d33111c4da09f4b381e27efb52d3294',
    'r50/A': '6ef1749d97148568d4ba4d9b6a3d669ef0ecf996978b04e1cf26d64ad146a737',
    'r50/B': 'f9b390ab58927ff062a29e4a36bd7bb98ad7d4c488449b57779d5231f12f474c',
}
TARGETS = ('use_act', 'play_event')
M3 = 'cba73d8c10a6ef7578dcadaf3e35d1f9ff899ac38a9d40c8361db8ccf58154ae'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, digest):
    blob = path.read_bytes()
    require(sha256(blob).hexdigest() == digest, str(path))
    return json.loads(blob)


def write(path, data):
    with path.open('x', encoding='utf8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)


def load_source(base, game):
    path = base / 'r49/R49-2/update/checkpoints/r49_2_tx_ppo_update_0003_candidate.pt'
    require(sha256(path.read_bytes()).hexdigest() == M3, 'M3 hash')
    db = cards.CardDB(game / 'Weiss Schwarz_Data/StreamingAssets/Cards')
    decks = arena.load_decks(db, game, ['tuizi', 'xingta'])
    sig = arena.effect_fingerprint(db, decks)
    net, _ = c2.strict_load_model(path, sig)
    return db, net.eval(), sig


def stream(base, signature, counts):
    for arm, (dirname, pin) in enumerate(AUDITS.items()):
        folder = base / dirname
        audit = checked(folder / 'audit/independent_audit_manifest.json', pin)
        manifest = checked(folder / 'data/manifest.json', audit['manifest_sha256'])
        require(audit['admitted'] and audit['replay_verified'] and not audit['failures_count']
                and audit['deck_signature'] == signature, 'audit')
        seen = set()
        total = main = 0
        for e in manifest['episodes']:
            data = checked(folder / 'data' / e['dataset_path'], e['dataset_sha256'])
            meta = data['meta']
            require(e['seed'] not in seen and meta['seed'] == e['seed']
                    and meta['episode_id'] == e['episode_id'] and meta['game_result'] in (-1, 1)
                    and meta['model_sha256'] == audit['checkpoint_sha256']
                    and len(data['transitions']) == e['transitions'], 'identity')
            seen.add(e['seed'])
            total += e['transitions']
            for t in data['transitions']:
                if t['decision_type'] != 'main_action':
                    continue
                main += 1
                require(len(t['menu']) == len(t['card_ids']) == len(t['candidates']) ==
                        len(t['categories']) == len(t['action_mask']) and all(t['action_mask'])
                        and 0 <= t['action'] < len(t['menu']), 'menu')
                require(all(arena.ACTION_CATEGORIES[j] == 'main_' + a[0]
                            for a, j in zip(t['menu'], t['categories'])), 'category')
                if any(a[0] in TARGETS for a in t['menu']):
                    yield arm, e, meta, t
        require(len(seen) == 512 and total == audit['transitions'], 'totals')
        counts[dirname] = dict(episodes=len(seen), transitions=total, main=main)
        print(dirname, counts[dirname], flush=True)


def definition(db, net, kind, cid, index):
    require(0 < cid <= len(net.card_vocab), 'OOV')
    card = db.get(net.card_vocab[cid - 1])
    if kind == 'use_act':
        blocks = [b for i, b in python_acts.bound_blocks(card) if i == index]
        require(len(blocks) == 1, 'unbound ability')
    else:
        blocks = [b for b in card.blocks if b.label in ('Effect', 'Event') and not b.granted]
        require(blocks and card.cat == 'Event', 'unresolved event')
    return dict(card=card.id, kind=kind, index=index, printed_cost=card.cost,
                blocks=[dict(arg=b.arg, body=b.body, condition=b.activation_requirement,
                             uses=b.uses_per_turn) for b in blocks])


def candidate_signal(encoded, hidden, categories, mask, cid):
    """Offline probe only. Shared state-conditioned mean/max pooling, excluding padding."""
    active = (categories == cid) & mask
    present = active.any(1, keepdim=True)
    count = active.sum(1, keepdim=True).clamp_min(1)
    valid = active.unsqueeze(-1)
    mean = encoded.masked_fill(~valid, 0.).sum(1) / count
    maximum = encoded.masked_fill(~valid, -torch.inf).amax(1)
    maximum = torch.where(present, maximum, torch.zeros_like(maximum))
    return torch.cat((mean * hidden, maximum * hidden), 1)


def check_residual(net, hidden, action, candidates, ids, categories, mask, reference):
    # A standalone zero vector, never attached to the policy. Test exact legacy parity.
    logits = net.category_head(hidden)
    w = hidden.new_zeros(2 * hidden.shape[-1])
    signals = {}
    for j in (1, 2):
        vec = candidate_signal(action, hidden, categories, mask, j)
        reverse = candidate_signal(action.flip(1), hidden, categories.flip(1), mask.flip(1), j)
        require(torch.allclose(vec, reverse, atol=1e-6), 'permutation')
        require(torch.isfinite(vec).all(), 'nonfinite signal')
        logits[:, j] += vec @ w
        signals[j] = vec
    outputs = arena.hierarchical_log_probs(
        logits, net.score_actions(hidden, candidates, ids), categories, mask)
    require(all(torch.equal(t, r) for t, r in zip(outputs, reference, strict=True)), 'zero-init parity')
    return signals


@torch.inference_mode()
def extract(base, game, out):
    db, model, sig = load_source(base, game)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    counts, catalog, columns = {}, {}, defaultdict(list)
    checked_frames = 0
    max_delta = 0.
    from itertools import islice
    it = stream(base, sig, counts)
    while batch := list(islice(it, 256)):
        traces = [t for *_, t in batch]
        state = torch.tensor([t['state'] for t in traces])
        def pad(name, dtype):
            return torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(t[name], dtype=dtype) for t in traces], batch_first=True)
        cand, ids, categories, mask = [pad(n, typ) for n, typ in (
            ('candidates', torch.float32), ('card_ids', torch.long),
            ('categories', torch.long), ('action_mask', torch.bool))]
        encoded = model.state_encoder(state)
        action = model.action_encoder(cand) + model.card_embedding(ids)
        def dist(c, i):
            return model.policy_distribution(state, c, i, categories=categories, mask=mask)
        lp, cl, within, _ = dist(cand, ids)
        signals = check_residual(model, encoded, action, cand, ids, categories, mask, (lp, cl, within))
        checked_frames += len(batch)
        # Representation ablation only. Keep original category labels, masks and states fixed.
        drop = (categories.eq(1) | categories.eq(2)) & mask
        alt_lp, alt_cl, _, _ = dist(cand.masked_fill(drop.unsqueeze(-1), 0), ids.masked_fill(drop, 0))
        require(torch.equal(cl, alt_cl), 'head visibility changed')
        catmask = cl.isfinite()
        for n, (arm, e, meta, t) in enumerate(batch):
            for kind in TARGETS:
                j = arena.ACTION_CATEGORIES.index('main_' + kind)
                ii = [k for k, a in enumerate(t['menu']) if a[0] == kind]
                if not ii:
                    continue
                delta = float((lp[n, ii].exp() - alt_lp[n, ii].exp()).abs().max())
                max_delta = max(delta, max(abs(float(v[n, ii].exp().sum() - cl[n, j].exp()))
                                           for v in (lp, alt_lp)))
                if len(ii) == 1:
                    require(delta == 0., 'singleton candidate dependence')
                keys = []
                for k in ii:
                    key = kind, t['card_ids'][k], t['menu'][k][5]
                    if key not in catalog:
                        catalog[key] = dict(number=len(catalog), **definition(db, model, *key))
                    keys.append(catalog[key]['number'])
                chosen = t['categories'][t['action']] == j
                # L2 norm of d log P(chosen action) / d w at w=0 for the shared residual.
                score = sum((int(t['categories'][t['action']] == c) - cl[n,c].exp()) * v[n]
                            for c, v in signals.items())
                emb = action[n, ii]
                row = dict(arm=arm, seed=e['seed'], deck=e['learner_deck'], kind=kind,
                           episode=e['episode_id'], seq=t['raw_seq'], selected=chosen,
                           advantage=t['advantage'], won=int(meta['game_result'] == 1),
                           prob=float(cl[n, j].exp()), delta=delta, n=len(ii),
                           score_norm=float(score.norm()), signal=signals[j][n].numpy(),
                           mask=catmask[n].numpy(), state=state[n].numpy(), hidden=encoded[n].numpy(),
                           mean=emb.mean(0).numpy(), maximum=emb.amax(0).numpy(),
                           tokens=','.join(map(str, sorted(keys))))
                for k, v in row.items():
                    columns[k].append(v)
    require(max_delta < 1e-5 and all(torch.equal(v, before[k]) for k,v in model.state_dict().items()),
            'mass/weights')
    require(sha256((base/'r49/R49-2/update/checkpoints/r49_2_tx_ppo_update_0003_candidate.pt').read_bytes()).hexdigest()==M3, 'checkpoint')
    out.mkdir(parents=True, exist_ok=True)
    with (out/'windows.npz').open('xb') as f:
        np.savez_compressed(f, **columns)
    write(out/'inventory.json', dict(signature=sig, counts=counts, catalog=list(catalog.values()),
                                    checked_frames=checked_frames, max_mass_error=max_delta, m3=M3))


def tags(defn):
    """Declaration features, not claims of execution; no ID, name or trajectory data."""
    f = set()
    for block in defn['blocks']:
        if block['condition']:
            f.add('requires_condition')
        if block['uses']:
            f.add('limited')
        costs = [block['arg'].split()]
        for line in block['body']:
            parts = line.split()
            if not parts or parts[0] in ('{', '}', 'Message', 'AIChoice', 'Wait'):
                continue
            cmd, *args = parts
            if cmd == 'PayCost':
                costs.append(args)
            if cmd in ('If', 'IfTarget', 'Repeat', 'PerClimax'):
                f.add('conditional')
            if cmd in ('RevealUpTo', 'TargetTop', 'Peek', 'Brainstorm'):
                f.add('deck_top')
            if cmd in ('MillOpponent', 'Mill', 'Brainstorm', 'Change', 'GainPower', 'RevealUpTo'):
                f.add(cmd)
            if cmd == 'SearchLocationForTargets' and args:
                f.add('search_' + args[0])
            if cmd in ('SearchDeck', 'SearchWaitingRoom'):
                f.add('search_' + cmd[6:])
            if cmd == 'MoveCard' and args:
                f.add('move_' + args[0])
            if 'HasTrait' in args:
                f.add('trait_filter')
            if cmd in ('ChooseCardsFromTargets', 'SearchLocationForTargets'):
                if args[int(cmd == 'SearchLocationForTargets'):][:1] == ['0']:
                    f.add('optional')
        if defn['kind'] == 'play_event' and defn['printed_cost']:
            f.add('stock')
        for cost in costs:
            if cost and cost[0].isdigit() and int(cost[0]):
                f.add('stock')
            for tok in ['Discard', 'RestSelf', 'SendSelf', 'Send', 'Memory', '&&&']:
                if tok in cost:
                    f.add('cost_' + tok)
    return f


def ridge(train, test, weights, labels, penalty=0.1):
    """Fixed diagnostic readout, centered on training games only. No policy parameters."""
    require(len(train) and np.isfinite(train).all() and penalty > 0, 'probe inputs')
    w = weights / weights.sum()
    x = train.astype(np.float64)
    avg = w @ x
    x -= avg
    sd = np.sqrt(w @ (x*x))
    valid = sd > 1e-7
    x = x[:, valid] / sd[valid]
    y = labels.astype(np.float64)
    mu = w @ y
    gram = x.T @ (w[:, None] * x)
    beta = np.linalg.solve(gram + penalty * np.eye(len(gram)), x.T @ (w[:, None] * (y - mu)))
    return mu + (test[:, valid] - avg[valid]) / sd[valid] @ beta


def weights(group):
    _, inv, count = np.unique(group, return_inverse=True, return_counts=True)
    return 1.0 / count[inv]


def compare_losses(losses, ids, pairs):
    """Cluster paired rollout arms by shared seed. Resample all windows of a seed together."""
    rng = np.random.default_rng(5101)
    unique = np.unique(ids)
    summary = {}
    for a, b in pairs:
        diff = losses[a] - losses[b]
        bootstrap = []
        for _ in range(40):
            idx = rng.integers(len(unique), size=(100, len(unique)))
            bootstrap.extend(diff[idx].mean(axis=1))
        summary[b+' vs '+a] = dict(gain=float(diff.mean()),
                                  interval=np.quantile(bootstrap, [.025, .975]).tolist())
    return summary


def seed_means(loss, group):
    _, inv = np.unique(group, return_inverse=True)
    return np.bincount(inv, weights=loss) / np.bincount(inv)


def probe(z, select, sem, names, identity, penalty):
    idx = np.flatnonzero(select)
    train = z['arm'][idx] < 2
    test = ~train
    seeds = z['seed'][idx]
    require(not set(seeds[train]) & set(seeds[test]), 'holdout leakage')
    # Same category, exposure count and deck are controls in every comparison.
    base = np.column_stack((z['hidden'][idx], z['mask'][idx], z['n'][idx], z['deck'][idx]=='tuizi'))
    pooled = np.column_stack((z['mean'][idx], z['maximum'][idx]))
    visible = np.column_stack((base, pooled))
    design = dict(state=base, candidate=visible, interaction=np.column_stack((base, z['signal'][idx])),
                  effect=np.column_stack((base, sem[idx])),
                  both=np.column_stack((visible, sem[idx])),
                  id_control=np.column_stack((visible, identity[idx])))
    y = np.column_stack((z['won'][idx], sem[idx]))
    wt = weights(seeds[train])
    losses, decoding, jack = {}, {}, {}
    for model, x in design.items():
        # Sigmoid-free least squares readout clipped to a probability range.
        prob = ridge(x[train], x[test], wt, y[train], penalty).clip(0,1)
        ls = (prob-y[test])**2
        losses[model] = seed_means(ls[:,0], seeds[test])
        if model in ('state','candidate'):
            decoding[model] = {name: float(seed_means(ls[:, j+1], seeds[test]).mean())
                               for j,name in enumerate(names)
                               if .05 <= np.mean(y[train,j+1]) <= .95 and .05 <= np.mean(y[test,j+1]) <= .95}
        jack[model] = {}
        for arm in (2,3):
            sel = z['arm'][idx][test] == arm
            jack[model][str(arm)] = float(seed_means(ls[sel,0],seeds[test][sel]).mean())
    return dict(fit_frames=int(train.sum()), test_frames=int(test.sum()), test_seeds=len(set(seeds[test])),
                outcome_brier={k:float(v.mean()) for k,v in losses.items()},
                by_test_arm=jack, tag_brier=decoding,
                paired=compare_losses(losses, seeds[test], [('state','candidate'),('state','effect'),('state','interaction'),
                    ('candidate','both'),('candidate','id_control'),('id_control','both')]))


def analyze(out):
    inventory = json.loads((out/'inventory.json').read_bytes())
    with np.load(out/'windows.npz', allow_pickle=False) as f:
        z = dict(f)
    catalog = inventory['catalog']
    ts = [tags(x) for x in catalog]
    names = sorted(set.union(*ts))
    enc = np.array([[t in row for t in names] for row in ts], dtype=float)
    bags = [list(map(int, s.split(','))) for s in z['tokens']]
    sem = np.stack([enc[row].max(axis=0) for row in bags])
    identity = np.stack([np.bincount(row, minlength=len(catalog)) for row in bags])
    report = dict(tags={str(i):sorted(row) for i,row in enumerate(ts)}, windows={}, probes={})
    for kind in TARGETS:
        hit = z['kind']==kind
        for deck in ('all','tuizi','xingta'):
            sel = hit if deck=='all' else hit & (z['deck']==deck)
            single = sel & (z['n']==1)
            multi = sel & ~single
            chosen = sel & z['selected']
            collisions = defaultdict(dict)
            for j in np.flatnonzero(sel):
                collisions[z['state'][j].tobytes(), z['mask'][j].tobytes()].setdefault(z['tokens'][j], int(j))
            examples = []
            for group in collisions.values():
                if len(group)>1:
                    indices = list(group.values())
                    examples.append(dict(rows=[(str(z['episode'][i]),int(z['seq'][i]),str(z['tokens'][i]),
                                               float(z['prob'][i])) for i in indices],
                                         signal_difference=float(np.linalg.norm(z['signal'][indices[0]]-z['signal'][indices[1]]))))
            report['windows'][kind+'/'+deck] = dict(
                n=int(sel.sum()), singleton=int(single.sum()), chosen=int(chosen.sum()),
                chosen_singleton=int((chosen & single).sum()),
                selected_singleton_signal=int((chosen & single & (z['score_norm']>0)).sum()),
                collisions=examples[:3],
                multi_changed=int((multi & (z['delta']>1e-7)).sum()),
                state_masks=len(collisions), same_state_mask_different_choices=sum(len(x)>1 for x in collisions.values()),
                selected_games=len(set(z['episode'][chosen])),
                selected_adv_mean=float(z['advantage'][chosen].mean()) if chosen.any() else None,
                by_arm=[dict(n=int((sel & (z['arm']==a)).sum()),
                             chosen=int((chosen & (z['arm']==a)).sum())) for a in range(4)])
        report['probes'][kind] = {str(p):probe(z, hit, sem, names, identity, p) for p in (.1,.01,1.)}
    write(out/'report.json',report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', required=True, type=Path)
    parser.add_argument('--game', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    extract(args.base, args.game, args.out)
    analyze(args.out)
