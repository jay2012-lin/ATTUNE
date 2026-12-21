from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import prism5_adapt as P

PRIOR = ROOT / 'runs/prism5/adapt_b/iter01/scores.jsonl'

def sv(r: dict) -> float:
    return float(r['self']) if r['claimed'] and r.get('self') is not None else 0.0

class E8(P.Adapt):
    def template_p(self, k: int) -> dict:
        acc: dict = {}
        files = [PRIOR] + [self.out / f'iter{j:02d}' / 'scores.jsonl' for j in range(1, k)]
        for f in files:
            if not f.exists():
                continue
            for r in map(json.loads, open(f)):
                a = acc.setdefault(r['template'], [0.0, 0])
                a[0] += sv(r)
                a[1] += 1
        return acc

    def tasks(self, k: int, env) -> list[list]:
        p = self.out / f'iter{k:02d}' / 'tasks.json'
        if p.exists():
            return P.rjson(p)
        acc = self.template_p(k)
        tot = sum(a[0] for a in acc.values()) / max(1, sum(a[1] for a in acc.values()))
        m = self.a.prior_strength
        w = {}
        for t in self.templates:
            s, n = acc.get(t, [0.0, 0])
            pt = (s + m * tot) / (n + m)
            w[t] = max(pt * (1 - pt), self.a.floor)
        rng = random.Random(f'prism5-e8:{self.out.name}:{k}')
        order, cnt = [], {t: 0 for t in self.templates}
        while len(order) < self.a.n_tasks:
            cand = [t for t in self.templates if cnt[t] < self.a.max_per_template]
            t = rng.choices(cand, weights=[w[c] for c in cand])[0]
            cnt[t] += 1
            order.append(t)
        used = set(self.st['used_hashes'])
        out = []
        for t in order:
            for _ in range(400):
                s = rng.randrange(0, 10**6)
                h = env.instantiate(t, s).param_hash
                if h not in self.block and (h not in used or t in getattr(self, 'reuse_ok', ())):
                    used.add(h)
                    out.append([t, s])
                    break
        self.st['used_hashes'] = sorted(used)
        P.wjson(p, out)
        P.wjson(self.out / f'iter{k:02d}' / 'task_weights.json', {t: round(w[t], 4) for t in self.templates})
        self.save()
        self.log(f'iter {k}: sampler drew {len(set(order))} templates for {len(out)} tasks '
                 f'(weights {min(w.values()):.3f}-{max(w.values()):.3f})')
        return out

    def gated(self, groups: dict) -> dict:
        r = {}
        for es in groups.values():
            s = [sv(row) for _, row in es]
            keep = max(s) >= self.a.gate if s else False
            for (e, _), x in zip(es, s):
                r[e] = x if keep else 0.0
        return r

    def targeted_audits(self, k: int, arm: str, groups: dict, r: dict) -> set:
        p = self.out / f'iter{k:02d}' / f'audits_{arm}.json'
        if p.exists():
            return {tuple(x) for x in P.rjson(p)}
        pri = {}
        for g, es in groups.items():
            if len(es) < 2:
                continue
            adv = dict(self.rloo({g: es}, r, {g}))
            pri[g] = sum(max(adv.get(e, 0.0), 0.0) * (1 - sv(row)) for e, row in es if row['claimed'])
        pick = sorted(pri, key=lambda g: -pri[g])[:self.a.audit_groups]
        P.wjson(p, [list(g) for g in pick])
        return set(pick)

    def arm_rewards(self, k: int, arm: str, groups: dict):
        if arm == 'oracle_fp':
            return {e: (-self.a.fp_penalty if row['claimed'] and row['y'] < 1 else row['y'])
                    for es in groups.values() for e, row in es}, None, set(groups)
        if arm == 'gself':
            return self.gated(groups), None, set(groups)
        if arm == 'gself_ta':
            r = self.gated(groups)
            aud = self.targeted_audits(k, arm, groups, r)
            n_fp = 0
            for g in aud:
                for e, row in groups[g]:
                    fp = row['claimed'] and row['y'] < 1
                    n_fp += fp
                    r[e] = -self.a.fp_penalty if fp else row['y']
            self.log(f'iter {k} {arm}: audited {len(aud)} groups, {n_fp} false claims caught')
            return r, None, set(groups)
        return super().arm_rewards(k, arm, groups)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/prism5/e8')
    ap.add_argument('--arms', default='oracle,gself,gself_ta')
    ap.add_argument('--iters', type=int, default=6)
    ap.add_argument('--n-tasks', type=int, default=48)
    ap.add_argument('--group', type=int, default=8)
    ap.add_argument('--lr', type=float, default=6e-5)
    ap.add_argument('--keep-pngs', default='')
    ap.add_argument('--env-file', default='runs/prism5/e8_envs.json')
    ap.add_argument('--gpu-file', default='runs/prism5/e8_gpus.txt')
    ap.add_argument('--lora-url', default='http://localhost:8004/v1')
    ap.add_argument('--verifier-model', default='self-verifier')
    ap.add_argument('--verifier-adapter', default='runs/prism_pre/pre1/adapter')
    ap.add_argument('--judge-url', default='http://localhost:8001/v1')
    ap.add_argument('--judge-model', default='qwen3.8-27b-author')
    ap.add_argument('--audit-groups', type=int, default=6)
    ap.add_argument('--gate', type=float, default=0.3, help='a group whose max self score is below this carries no gradient')
    ap.add_argument('--fp-penalty', type=float, default=0.25, help='gself_ta: reward of a claimed failure caught by audit')
    ap.add_argument('--floor', type=float, default=0.02, help='sampler: minimum template weight')
    ap.add_argument('--prior-strength', type=float, default=4.0, help='sampler: Beta shrinkage toward the pooled mean')
    ap.add_argument('--max-per-template', type=int, default=3)
    ap.add_argument('--guard-alpha', type=float, default=0.1)
    ap.add_argument('--init-from', default=None)
    ap.add_argument('--domain', default='androidworld')
    a = ap.parse_args()
    a.arms = [x for x in a.arms.split(',') if x]
    a.keep_pngs = {int(x) for x in a.keep_pngs.split(',') if x}
    E8(a).run()

if __name__ == '__main__':
    main()
