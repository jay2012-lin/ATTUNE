from __future__ import annotations

import argparse
import json
import math
import queue
import random
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsigui import actor
from rsigui.baselines import policy_loop as PL
from rsigui.domains import success

ARMS = ('oracle', 'self', 'judge', 'claim')
AUDIT_ARMS = ('ppi', 'ppig', 'labels', 'guard')
GUARDED = ('guard', 'ppig')
MULTI_POOL = ROOT / 'splits' / 'osworld_generated_multi.json'
INVALID_PENALTY = 0.1

def claimed(traj: dict) -> bool:
    rep = traj.get('report') or {}
    return rep.get('status') == 'success' or rep.get('answer') is not None

def rjson(p: Path, default=None):
    return json.loads(p.read_text()) if p.exists() else default

def wjson(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)

class Adapt:
    def __init__(self, a):
        self.a = a
        self.out = ROOT / a.out
        self.out.mkdir(parents=True, exist_ok=True)
        self.st = rjson(self.out / 'state.json') or {
            'done_iter': 0, 'used_hashes': [],
            'arms': {arm: {'adapter': None, 'optim': None, 'served': None, 'history': []} for arm in a.arms}}
        if a.domain == 'osworld_multi':
            import rsigui.envs.osworld as O
            multi = {t['id']: t for t in json.loads(MULTI_POOL.read_text())['tasks']
                     if t.get('validation', {}).get('ok')}
            base_pool = O._generated()
            O._generated = lambda: {**base_pool, **multi}
            self.domain, self.templates, self.block = 'osworld', sorted(multi), set()
        else:
            aw = json.loads((ROOT / 'splits/androidworld.json').read_text())
            skipped = set(rjson(ROOT / 'runs/prism5/e1/skipped_templates.json', []))
            self.domain = 'androidworld'
            self.templates = [t for t in sorted(aw['ood_test_unseen_app']) if t not in skipped]
            self.block = set(json.loads((ROOT / 'splits/aw_eval_param_hashes.json').read_text()))
        self.lora = PL.LoraServer(a.lora_url)
        self.lock = threading.Lock()
        if a.init_from and self.st['done_iter'] == 0 and not self.st.get('init'):
            self.branch(a.init_from)

    def branch(self, spec: str):
        run, arm0 = spec.rsplit(':', 1)
        src = rjson(ROOT / run / 'state.json')['arms'][arm0]
        name = f'p5a-{self.out.name}-init'
        self.lora.unload(name)
        self.lora.load(name, Path(src['adapter']))
        for arm, s in self.st['arms'].items():
            optim = None
            if src.get('optim') and Path(src['optim']).exists():
                optim = str(self.out / 'adapters' / arm / 'init_optim.pt')
                Path(optim).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src['optim'], optim)
            s.update(adapter=src['adapter'], optim=optim, served=name)
            if arm in GUARDED:
                s['incumbent'] = {'adapter': src['adapter'], 'optim': optim, 'served': name, 'J': None, 'J_var': None}
        prev = rjson(ROOT / run / 'state.json')
        self.st['used_hashes'] = sorted(set(self.st['used_hashes']) | set(prev.get('used_hashes', [])))
        self.st['init'] = {'from': spec, 'adapter': src['adapter']}
        self.save()

    def save(self):
        wjson(self.out / 'state.json', self.st)

    def log(self, msg):
        print(f'[{time.strftime("%m-%d %H:%M")}] {msg}', flush=True)

    def alive(self, e) -> bool:
        import requests
        try:
            if self.domain == 'osworld':
                h = requests.get(f'{e.base}/health', timeout=30).json()
                return h.get('domain') == 'osworld' and h.get('status') == 'ok'
            return e.healthy() and requests.get(f'{e.base}/screenshot_png', timeout=30).status_code == 200
        except Exception:
            return False

    def envs(self) -> list:
        if self.domain == 'osworld':
            from rsigui.envs.osworld import pool
        else:
            from rsigui.envs.androidworld import pool
        ranges = json.loads(Path(self.a.env_file).read_text())
        out = []
        for n, port in ranges:
            for e in pool(n, base_port=port):
                if self.alive(e):
                    out.append(e)
                else:
                    self.log(f'env {e.base} not alive: skipped')
        return out

    def action_space(self):
        if self.domain == 'osworld':
            from rsigui.envs.osworld import DESKTOP
            return DESKTOP
        from rsigui.agent.executor import GUIExecutor
        return GUIExecutor(base_url=self.a.lora_url).space

    def gpus(self) -> list[str]:
        return [x.strip() for x in Path(self.a.gpu_file).read_text().split() if x.strip()]

    def model_of(self, arm: str) -> str:
        return self.st['arms'][arm]['served'] or actor.NAME

    def serve_all(self):
        have = set()
        try:
            import requests
            have = {m['id'] for m in requests.get(self.a.lora_url.rstrip('/') + '/models', timeout=30).json()['data']}
        except Exception:
            pass
        if self.a.verifier_model not in have:
            self.lora.load(self.a.verifier_model, ROOT / self.a.verifier_adapter)
        for arm, s in self.st['arms'].items():
            if s['adapter'] and s['served'] not in have:
                self.lora.load(s['served'], Path(s['adapter']))

    def tasks(self, k: int, env) -> list[list]:
        p = self.out / f'iter{k:02d}' / 'tasks.json'
        if p.exists():
            return rjson(p)
        rng = random.Random(f'prism5-adapt:{k}' if self.out.name == 'adapt' else f'prism5-adapt:{self.out.name}:{k}')
        used = set(self.st['used_hashes'])
        order = []
        while len(order) < self.a.n_tasks:
            ts = list(self.templates)
            rng.shuffle(ts)
            order += ts
        out = []
        if self.domain == 'osworld':
            fresh = [t for t in self.templates if t not in used]
            rng.shuffle(fresh)
            if len(fresh) < self.a.n_tasks:
                rest = [t for t in self.templates if t in used]
                rng.shuffle(rest)
                fresh += rest
            out = [[t, 0] for t in fresh[:self.a.n_tasks]]
            used |= {t for t, _ in out}
        for t in ([] if self.domain == 'osworld' else order[:self.a.n_tasks]):
            for _ in range(400):
                s = rng.randrange(0, 10**6)
                h = env.instantiate(t, s).param_hash
                if h not in self.block and h not in used:
                    used.add(h)
                    out.append([t, s])
                    break
        self.st['used_hashes'] = sorted(used)
        wjson(p, out)
        self.save()
        return out

    def ep_dir(self, k: int, key: str, t: str, s: int, g: int) -> Path:
        return self.out / f'iter{k:02d}' / key / f'{t}_{s}_g{g}'

    def keys(self, k: int) -> dict:
        p = self.out / f'iter{k:02d}' / 'keys.json'
        if p.exists():
            return rjson(p)
        if k == 1 and len({self.model_of(arm) for arm in self.a.arms}) == 1:
            keys = {arm: 'shared' for arm in self.a.arms}
        else:
            keys = {arm: arm for arm in self.a.arms}
        wjson(p, keys)
        return keys

    def rollouts(self, k: int, tasks: list, envs: list):
        from rsigui.baselines.collect import executor_episode
        from rsigui.baselines.recording import RecordingExecutor
        ex = RecordingExecutor(base_url=self.a.lora_url, action_space=self.action_space())
        cfg = PL.policy_cfg()
        keys = self.keys(k)
        models = {}
        for arm, key in keys.items():
            models[key] = self.model_of(arm)
        q: queue.Queue = queue.Queue()
        for key, model in models.items():
            for t, s in tasks:
                for g in range(self.a.group):
                    if not (self.ep_dir(k, key, t, s, g) / 'traj.json').exists():
                        q.put((key, model, t, s, g, 0))
        self.log(f'iter {k}: {q.qsize()} rollouts to run ({", ".join(f"{k_}={m}" for k_, m in models.items())}) '
                 f'on {len(envs)} envs')

        def worker(env):
            while True:
                try:
                    key, model, t, s, g, tries = q.get_nowait()
                except queue.Empty:
                    return
                ep = self.ep_dir(k, key, t, s, g)
                shutil.rmtree(ep, ignore_errors=True)
                try:
                    task = env.instantiate(t, s)
                    with ex.recording(ep):
                        executor_episode(env, task, ex, cfg, ep, model=model)
                except Exception:
                    traceback.print_exc()
                    if tries < 2:
                        q.put((key, model, t, s, g, tries + 1))
                    if not self.alive(env):
                        self.log(f'env {env.base} unhealthy: retired')
                        return
        ts = [threading.Thread(target=worker, args=(e,)) for e in envs]
        for t in ts:
            t.start()
        for t in ts:
            t.join()

    def scores(self, k: int) -> dict:
        from PIL import Image

        from rsigui.certo.verifier import SelfModelVerifier
        p = self.out / f'iter{k:02d}' / 'scores.jsonl'
        have = {r['ep']: r for r in map(json.loads, open(p))} if p.exists() else {}
        eps = sorted({str(t.parent) for key in set(self.keys(k).values())
                      for t in (self.out / f'iter{k:02d}' / key).glob('*/traj.json')})
        todo = [e for e in eps if e not in have]
        judges = {'self': SelfModelVerifier(self.a.lora_url, self.a.verifier_model),
                  'judge': SelfModelVerifier(self.a.judge_url, self.a.judge_model)}

        def one(e):
            ep = Path(e)
            t = json.loads((ep / 'traj.json').read_text())
            recs = PL.load_records(ep)
            row = {'ep': e, 'template': t['template'], 'seed': t['seed'],
                   'y': float(success(self.domain, float(t['reward']))), 'claimed': claimed(t), 'steps': len(recs),
                   'self': None, 'judge': None}
            if row['claimed'] and recs:
                img = Image.open(ep / recs[-1]['image']).convert('RGB')
                ans = (t.get('report') or {}).get('answer')
                for name, v in judges.items():
                    row[name] = v.goal_score(img, t['goal'], domain=self.domain, answer=ans)
            return row
        with ThreadPoolExecutor(8) as pool, open(p, 'a') as f:
            for row in pool.map(one, todo):
                have[row['ep']] = row
                f.write(json.dumps(row) + '\n')
        return have

    @staticmethod
    def reward(arm: str, r: dict) -> float:
        if arm == 'oracle':
            return r['y']
        if arm == 'claim':
            return float(r['claimed'])
        if arm not in ('self', 'judge'):
            arm = 'self'
        v = r.get(arm)
        return float(v) if r['claimed'] and v is not None else 0.0

    def groups(self, k: int, arm: str, sc: dict) -> dict:
        key = self.keys(k)[arm]
        out: dict = {}
        for tj in sorted((self.out / f'iter{k:02d}' / key).glob('*/traj.json')):
            e = str(tj.parent)
            if e in sc:
                out.setdefault((sc[e]['template'], sc[e]['seed']), []).append((e, sc[e]))
        return out

    def audits(self, k: int, arm: str, gkeys) -> set:
        p = self.out / f'iter{k:02d}' / f'audits_{arm}.json'
        if p.exists():
            return {tuple(x) for x in rjson(p)}
        rng = random.Random(f'audit:{self.out.name}:{arm}:{k}')
        pick = rng.sample(sorted(gkeys), min(self.a.audit_groups, len(gkeys)))
        wjson(p, pick)
        return {tuple(x) for x in pick}

    def audited_pairs(self, arm: str, k: int) -> list[tuple[float, float]]:
        out = []
        for j in range(1, k + 1):
            d = self.out / f'iter{j:02d}'
            if not (d / f'audits_{arm}.json').exists() or not (d / 'scores.jsonl').exists():
                continue
            aud = {tuple(x) for x in rjson(d / f'audits_{arm}.json')}
            key = rjson(d / 'keys.json')[arm]
            for r in map(json.loads, open(d / 'scores.jsonl')):
                if Path(r['ep']).parent.name == key and (r['template'], r['seed']) in aud:
                    out.append((r['y'], self.reward('self', r)))
        return out

    def lam(self, arm: str, k: int) -> float:
        if not hasattr(self, '_lam_prior'):
            rows = [json.loads(x) for x in open(ROOT / 'runs/prism5/e1/labels.jsonl')]
            ss = [((r['reward'] >= 1), (r['score'] if r['claimed'] and r['score'] is not None else 0.0)) for r in rows]
            self._lam_prior = (sum(y * s for y, s in ss), sum(s * s for _, s in ss))
        pr = self.audited_pairs(arm, k)
        num = 0.25 * self._lam_prior[0] + sum(y * s for y, s in pr)
        den = 0.25 * self._lam_prior[1] + sum(s * s for _, s in pr)
        return min(1.0, max(0.0, num / den)) if den > 0 else 1.0

    def fixnoise_rates(self) -> tuple[float, float]:
        if not hasattr(self, '_fix'):
            rows = [json.loads(x) for x in open(ROOT / 'runs/prism5/e1/labels.jsonl')]
            yh = [(r['reward'] >= 1, bool(r['claimed'] and r['score'] is not None and r['score'] >= 0.5)) for r in rows]
            neg = [h for y, h in yh if not y]
            pos = [h for y, h in yh if y]
            self._fix = (sum(neg) / len(neg), sum(1 - h for h in pos) / len(pos))
        return self._fix

    def rectified(self, k: int, arm: str, groups: dict, lam: float) -> tuple[dict, set, float]:
        aud = self.audits(k, arm, set(groups))
        p = len(aud) / max(1, len(groups))
        r = {}
        for g, es in groups.items():
            for e, row in es:
                s = self.reward('self', row)
                r[e] = lam * s + ((row['y'] - lam * s) / p if g in aud and p > 0 else 0.0)
        return r, aud, p

    def arm_rewards(self, k: int, arm: str, groups: dict) -> tuple[dict, dict | None, set]:
        if arm in ARMS or arm == 'guard':
            return {e: self.reward(arm, row) for es in groups.values() for e, row in es}, None, set(groups)
        if arm == 'fixnoise':
            ep_, em_ = self.fixnoise_rates()
            d = max(1e-3, 1 - ep_ - em_)
            r = {e: ((1.0 if row['claimed'] and row['self'] is not None and row['self'] >= 0.5 else 0.0) - ep_) / d
                 for es in groups.values() for e, row in es}
            return r, None, set(groups)
        if arm == 'labels':
            aud = self.audits(k, arm, set(groups))
            return {e: row['y'] for g in aud for e, row in groups[g]}, None, aud
        if arm in ('ppi', 'ppig'):
            lam = self.lam(arm, k)
            r, _, _ = self.rectified(k, arm, groups, lam)
            base = {e: lam * self.reward('self', row) for es in groups.values() for e, row in es}
            return r, base, set(groups)
        raise ValueError(f'unknown arm {arm!r}')

    @staticmethod
    def rloo(groups: dict, r: dict, use: set) -> list[tuple[str, float]]:
        out = []
        for g, es in groups.items():
            if g not in use or len(es) < 2:
                continue
            rs = [r[e] for e, _ in es]
            if max(rs) - min(rs) < 1e-9:
                continue
            n = len(rs)
            out += [(e, r[e] - (sum(rs) - r[e]) / (n - 1)) for e, _ in es]
        return out

    def samples(self, k: int, arm: str, sc: dict) -> tuple[list, dict]:
        space = self.action_space()
        groups = self.groups(k, arm, sc)
        r, base, use = self.arm_rewards(k, arm, groups)
        rows = self.rloo(groups, r, use)
        ref = [a_ for _, a_ in (self.rloo(groups, base, use) if base is not None else rows)]
        sd = math.sqrt(sum(x * x for x in ref) / len(ref)) if ref else 0.0
        trajs = []
        for e, a_ in rows:
            recs = PL.load_records(Path(e))
            if not recs:
                continue
            A = a_ / sd if sd > 0 else 0.0
            trajs.append({'ep': e, 'adv': [A - (0 if PL.record_valid(rec, space) else INVALID_PENALTY) for rec in recs]})
        samples, st = PL.plan_samples(trajs, 32, 128, f'prism5-adapt:{arm}:{k}')
        st.update(groups=len(groups), informative_groups=len({(sc[e]['template'], sc[e]['seed']) for e, _ in rows}),
                  adv_sd=round(sd, 4))
        return samples, st

    def ppi_estimate(self, k: int, arm: str, groups: dict) -> tuple[float, float, float]:
        lam = self.lam(arm, k)
        r, _, _ = self.rectified(k, arm, groups, lam)
        m = [sum(r[e] for e, _ in es) / len(es) for es in groups.values() if es]
        n = len(m)
        mu = sum(m) / max(1, n)
        var = sum((x - mu) ** 2 for x in m) / max(1, n - 1) / max(1, n)
        return mu, var, lam

    def train(self, k: int, plans: dict) -> dict:
        gq: queue.Queue = queue.Queue()
        for g in self.gpus():
            gq.put(g)
        res, errs = {}, {}

        def one(arm):
            g = gq.get()
            try:
                s = self.st['arms'][arm]
                req = {'kind': 'pg', 'samples': plans[arm], 'out': str(self.out / 'adapters' / arm / f'iter{k:02d}'),
                       'adapter_init': s['adapter'], 'optim_init': s['optim'], 'ref_adapter': None,
                       'lr': self.a.lr, 'beta_kl': 0.0, 'clip': 0.2, 'seed': k, 'lora_rank': 16, 'lora_alpha': 32}
                res[arm] = PL.Trainer(g, False).update(req, self.out / 'train' / f'{arm}_iter{k:02d}.json')
            except Exception as e:
                traceback.print_exc()
                errs[arm] = repr(e)
            finally:
                gq.put(g)
        ts = [threading.Thread(target=one, args=(arm,)) for arm in plans]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if errs:
            raise RuntimeError(f'updates failed: {errs}')
        return res

    def monitor(self, k: int, arm: str, sc: dict) -> dict:
        key = self.keys(k)[arm]
        rs = [r for e, r in sc.items() if Path(e).parent.name == key and Path(e).parent.parent.name == f'iter{k:02d}']
        n = len(rs)
        out = {'episodes': n, 'true_sr': round(sum(r['y'] for r in rs) / max(1, n), 4),
               'claim_rate': round(sum(r['claimed'] for r in rs) / max(1, n), 4),
               'mean_reward': round(sum(self.reward(arm, r) for r in rs) / max(1, n), 4)}
        for j in ('self', 'judge'):
            cl = [r for r in rs if r['claimed'] and r[j] is not None]
            neg = [r[j] for r in cl if r['y'] < 1]
            pos = [r[j] for r in cl if r['y'] >= 1]
            out[f'{j}_false_pass'] = round(sum(x >= 0.5 for x in neg) / max(1, len(neg)), 4)
            out[f'{j}_auroc'] = (round(sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg)), 4)
                                 if pos and neg else None)
        return out

    def guard(self, k: int, arm: str, sc: dict) -> dict:
        from statistics import NormalDist
        p = self.out / f'iter{k:02d}' / f'guard_{arm}.json'
        if p.exists():
            return rjson(p)
        s = self.st['arms'][arm]
        inc = s.setdefault('incumbent', {'adapter': s['adapter'], 'optim': s['optim'], 'served': s['served'],
                                         'J': None, 'J_var': None})
        j, v, lam = self.ppi_estimate(k, arm, self.groups(k, arm, sc))
        out = {'J': round(j, 4), 'se': round(math.sqrt(v), 4), 'lam': round(lam, 3), 'rolled_back': False}
        if inc['J'] is not None and s['served'] != inc['served']:
            z = NormalDist().inv_cdf(1 - self.a.guard_alpha / self.a.iters)
            ucb = (j - inc['J']) + z * math.sqrt(v + inc['J_var'])
            out.update(J_incumbent=round(inc['J'], 4), ucb_diff=round(ucb, 4))
            if ucb < 0:
                out['rolled_back'] = True
                name = None
                if inc['adapter']:
                    name = f'p5a-{self.out.name}-{arm}-rb{k}'
                    self.lora.load(name, Path(inc['adapter']))
                if s['served']:
                    self.lora.unload(s['served'])
                s.update(adapter=inc['adapter'], optim=inc['optim'], served=name)
                inc['served'] = name
        if not out['rolled_back']:
            optim = None
            if s['optim'] and Path(s['optim']).exists():
                optim = str(self.out / 'adapters' / arm / 'incumbent_optim.pt')
                Path(optim).parent.mkdir(parents=True, exist_ok=True)
                if Path(s['optim']).resolve() != Path(optim).resolve():
                    shutil.copy(s['optim'], optim)
            old = inc.get('served')
            if old and old != s['served']:
                self.lora.unload(old)
            s['incumbent'] = {'adapter': s['adapter'], 'optim': optim, 'served': s['served'], 'J': j, 'J_var': v}
        wjson(p, out)
        self.save()
        self.log(f'iter {k} {arm} guard: {out}')
        return out

    def run(self):
        self.serve_all()
        for k in range(self.st['done_iter'] + 1, self.a.iters + 1):
            t0 = time.time()
            envs = self.envs()
            if not envs:
                raise SystemExit('no healthy AndroidWorld env')
            tasks = self.tasks(k, envs[0])
            self.rollouts(k, tasks, envs)
            t_roll = time.time() - t0
            sc = self.scores(k)
            guard = {arm: self.guard(k, arm, sc) for arm in self.a.arms if arm in GUARDED}
            plans, stats = {}, {}
            for arm in self.a.arms:
                if guard.get(arm, {}).get('rolled_back'):
                    continue
                plans[arm], stats[arm] = self.samples(k, arm, sc)
            t1 = time.time()
            res = self.train(k, plans)
            t_train = time.time() - t1
            for arm in self.a.arms:
                s = self.st['arms'][arm]
                mon = self.monitor(k, arm, sc)
                mon.update({f'guard_{x}': v for x, v in guard.get(arm, {}).items()})
                if arm in AUDIT_ARMS:
                    j, v, lam = self.ppi_estimate(k, arm, self.groups(k, arm, sc))
                    mon.update(ppi_sr=round(j, 4), ppi_se=round(math.sqrt(v), 4), lam=round(lam, 3))
                if arm not in res:
                    stats[arm] = {'groups': 0, 'informative_groups': 0, 'samples': 0}
                    res_arm = {}
                    name = s['served']
                else:
                    res_arm = res[arm]
                    name = f'p5a-{self.out.name}-{arm}-k{k}'
                    self.lora.load(name, Path(res_arm['adapter']))
                    keep = {(s.get('incumbent') or {}).get('served')}
                    if s['served'] and s['served'] not in keep:
                        self.lora.unload(s['served'])
                    old_optim = s['optim']
                    s.update(adapter=res_arm['adapter'], optim=res_arm.get('optim'), served=name)
                    keep_optim = {(s.get('incumbent') or {}).get('optim')}
                    if old_optim and old_optim != s['optim'] and old_optim not in keep_optim and Path(old_optim).exists():
                        Path(old_optim).unlink()
                res[arm] = res_arm
                row = {'iter': k, 'arm': arm, **mon, 'plan': stats[arm],
                       'train': {x: res[arm].get(x) for x in ('samples', 'loss_pg', 'clipfrac', 'skipped_nonfinite',
                                                              'sec', 'peak_mem_gb')},
                       'served': name, 't_rollout': round(t_roll), 't_train': round(t_train)}
                s['history'].append(row)
                with open(self.out / 'train_log.jsonl', 'a') as f:
                    f.write(json.dumps(row) + '\n')
                self.log(f"iter {k} {arm}: true SR {mon['true_sr']}, claim {mon['claim_rate']}, reward "
                         f"{mon['mean_reward']}, self false-pass {mon['self_false_pass']}, "
                         f"{stats[arm]['informative_groups']}/{stats[arm]['groups']} informative groups, "
                         f"{stats[arm]['samples']} samples")
            for key in ([] if k in self.a.keep_pngs else set(self.keys(k).values())):
                for ep in (self.out / f'iter{k:02d}' / key).glob('*'):
                    PL.drop_pngs(ep)
            self.st['done_iter'] = k
            self.save()
        wjson(self.out / 'final.json', {arm: {'served': s['served'], 'adapter': s['adapter']}
                                        for arm, s in self.st['arms'].items()})
        self.log('ADAPT_DONE')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/prism5/adapt')
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--iters', type=int, default=5)
    ap.add_argument('--n-tasks', type=int, default=32)
    ap.add_argument('--group', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--keep-pngs', default='', help='iterations whose screenshots are kept (offline reuse), e.g. 1')
    ap.add_argument('--env-file', default='runs/prism5/adapt_envs.json')
    ap.add_argument('--gpu-file', default='runs/prism5/adapt_gpus.txt')
    ap.add_argument('--lora-url', default='http://localhost:8004/v1')
    ap.add_argument('--verifier-model', default='self-verifier')
    ap.add_argument('--verifier-adapter', default='runs/prism_pre/pre1/adapter')
    ap.add_argument('--judge-url', default='http://localhost:8001/v1')
    ap.add_argument('--judge-model', default='qwen3.8-27b-author')
    ap.add_argument('--audit-groups', type=int, default=4, help='L2 arms: task groups audited per iteration')
    ap.add_argument('--guard-alpha', type=float, default=0.1)
    ap.add_argument('--init-from', default=None, help='RUN:ARM, e.g. runs/prism5/adapt:self')
    ap.add_argument('--domain', default='androidworld', choices=['androidworld', 'osworld_multi'])
    a = ap.parse_args()
    a.arms = [x for x in a.arms.split(',') if x]
    a.keep_pngs = {int(x) for x in a.keep_pngs.split(',') if x}
    Adapt(a).run()

if __name__ == '__main__':
    main()
