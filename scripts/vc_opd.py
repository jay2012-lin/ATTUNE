import collections
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def _auc(pos, neg):
    if not pos or not neg:
        return 0.5
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))

def trust(rounds):
    ep, succ = collections.defaultdict(list), {}
    for r in rounds:
        for e in json.loads((ROOT / os.environ.get('VERITAS_DIR', 'runs/veritas') / f'scores/r{r}.json').read_text()):
            t = e['tlp_p'][e['a0']:] if e.get('a0') is not None else e['tlp_p']
            if t:
                ep[(e['dom'], e['ep'])].append(sum(t) / len(t))
                succ[e['ep']] = bool(e['succ']) and e['succ'] != 'False'
    lam = {}
    for d in sorted({k[0] for k in ep}):
        ks = [k for k in ep if k[0] == d]
        m = {k: sum(ep[k]) / len(ep[k]) for k in ks}
        a = _auc([m[k] for k in ks if succ[k[1]]], [m[k] for k in ks if not succ[k[1]]])
        lam[d] = max(0.0, 2 * a - 1)
    top = max(lam.values()) or 1.0
    return {d: v / top for d, v in lam.items()}, succ

if __name__ == '__main__':
    print(trust([1]))
    print(trust([1, 2])[0])

def region_trust(rounds, normalize=True):
    reg = {'th': collections.defaultdict(list), 'ac': collections.defaultdict(list)}
    succ, a0s = {}, {}
    for r in rounds:
        for e in json.loads((ROOT / os.environ.get('VERITAS_DIR', 'runs/veritas') / f'scores/r{r}.json').read_text()):
            a0 = int(e.get('a0') or 0)
            a0s[(e['ep'], str(e['i']))] = a0
            succ[e['ep']] = bool(e['succ']) and e['succ'] != 'False'
            for nm, t in (('th', e['tlp_p'][:a0]), ('ac', e['tlp_p'][a0:])):
                if t:
                    reg[nm][(e['dom'], e['ep'])].append(sum(t) / len(t))
    lam = {}
    for nm, D in reg.items():
        for d in sorted({k[0] for k in D}):
            ks = [k for k in D if k[0] == d]
            m = {k: sum(D[k]) / len(D[k]) for k in ks}
            a = _auc([m[k] for k in ks if succ[k[1]]], [m[k] for k in ks if not succ[k[1]]])
            lam[(d, nm)] = max(0.0, 2 * a - 1)
    top = (max(lam.values()) or 1.0) if normalize else 1.0
    return {k: v / top for k, v in lam.items()}, succ, a0s
