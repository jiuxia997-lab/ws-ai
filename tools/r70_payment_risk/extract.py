"""R70 offline evidence extraction. Run with trainer/sim on PYTHONPATH."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import yesno_policy as yn


def read(f):
    return json.loads(f.read_bytes())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def outcome(rec, row, tx):
    """Use actual paid prefix and terminal transition, never response alone."""
    if row['answer'] is not True:
        return 'declined'
    moves = [m[1:] for m in tx['moves']]
    if tx['paid'] != [True] or moves[:2] != [['stock','wr'], ['wr','clock']]:
        return 'unverified'
    if tx['returned']:
        return 'returned'
    if (rec['terminated'] and rec['reward'] == -1 and rec['rows'][-1]['parent'] == tx['id']
            and ['clock','level'] in moves[2:]):
        return 'loss'
    return 'unverified'


def extract(p, out):
    plan = read(out/'plan.json')
    for name, pin in plan['pins'].items():
        assert sha(p/name) == pin
    b = p/'r69/B'
    audit = read(b/'audit/independent_audit_manifest.json')
    assert audit['admitted'] and audit['replay_verified'] and audit['verified_episodes']==512
    assert sha(b/'data/manifest.json') == audit['manifest_sha256']
    points = []
    seen = {}
    def take(rec, group, selected=None):
        j = rec['job']
        assert rec['terminated'] and not rec['truncated'] and not rec.get('exception')
        seed = j['seed']
        assert seen.setdefault(seed, group)==group
        txs = {t['id']:t for t in rec['programs']}
        for w in rec['rows']:
            if w['t']!='yesno' or w['seat']!=j['seat'] or w['source']!='model':
                continue
            key = (seed,w['seq'])
            if selected is not None and key not in selected:
                continue
            v = yn.reconstruct(w, txs)
            if selected is None:
                assert tuple(w['yesno_v1'])==v
            if not v[0]:
                continue
            assert w['menu'][0][0]=='decline' and w['menu'][1][0]=='accept' and all(w['mask'])
            tx = txs[w['parent']]
            tag = outcome(rec,w,tx) if v[9] else 'other'
            info = selected[key] if selected is not None else {}
            points.append(dict(group=group,seed=seed,seq=w['seq'],deck=j['decks'][j['seat']-1],
                               tag=tag,vector=v,**info,**{k:w[k] for k in ('state','candidates','ids','mask','categories')}))
    for e in read(b/'data/manifest.json')['episodes']:
        f = b/'data'/e['raw_path']
        assert e['admitted'] and sha(f)==e['raw_sha256']
        take(read(f),'train')
    for pair in map(json.loads,(p/'r69/pairs.jsonl').read_bytes().splitlines()):
        f = p/'r69/eval'/('R69B'+str(pair['cond']['seed'])+'.json.gz')
        assert pair['arms']['B']['valid'] and sha(f)==pair['arms']['B']['sha']
        take(json.loads(gzip.decompress(f.read_bytes())),'eval')
    selected = {}
    for q in read(p/'r66/pairs.json'):
        selected[q['seed'],q['seq']] = dict(kind=q['kind'],win=q['Y']['win']-q['N']['win'],
                                            hand=q['Y'].get('parent_delta',{}).get('hand'))
    for _,s,i,*_ in read(p/'r66/terminal.json'):
        selected.setdefault((s,i),{})
    idx = {r['cond']['seed']:r['arms']['A']['sha'] for r in map(json.loads,(p/'r64/pairs.jsonl').read_bytes().splitlines())}
    for s in sorted({key[0] for key in selected}):
        f = p/f'r64/raw/R64A{s}.json.gz'
        assert sha(f)==idx[s]
        take(json.loads(gzip.decompress(f.read_bytes())),'fixed',selected)
    assert sum(r['group']=='fixed' for r in points)==len(selected)==106
    assert len(set((r['seed'],r['seq']) for r in points))==len(points)
    with (out/'points.json').open('x') as f:
        json.dump(points,f)


if __name__=='__main__':
    out = Path(sys.argv[1])
    extract(out.parent,out)
