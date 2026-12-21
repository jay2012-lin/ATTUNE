from __future__ import annotations

import argparse
import json
import math
import os
import queue
import random
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from PIL import Image, ImageEnhance, ImageOps

from rsigui import actor, runtime
from rsigui.baselines import policy_loop as PL
from rsigui.domains import success

from prism5_adapt import INVALID_PENALTY, claimed, rjson, wjson
from prism6_p2b import DENSITY, FONT, adb

ARMS = {'oracle': set(), 'full': {'fp', 'eff', 'ui'}, 'full_noL1': {'eff', 'ui'}, 'full_noL2': {'fp', 'ui'},
        'full_noL3': {'fp', 'eff'}, 'oracle_fp': {'fp'}, 'oracle_eff': {'eff'}, 'oracle_ui': {'ui'}}
CLAIM_DOMAINS = {'androidworld', 'osworld', 'vwa_shopping'}
CONTINUOUS = {'crafter'}
FP_PENALTY = 0.25
EFF_EXTRA_FRAC, EFF_G1, EFF_EPOCHS = 1 / 3, 4, 2

def perturb_image(img: Image.Image, rng: random.Random) -> Image.Image:
    img = img.convert('RGB')
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.7, 1.3))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.7, 1.3))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.5, 1.5))
    if rng.random() < 0.3:
        img = ImageOps.invert(img)
    if rng.random() < 0.3:
        h, s, v = img.convert('HSV').split()
        d = rng.randrange(256)
        h = h.point(lambda x: (x + d) % 256)
        img = Image.merge('HSV', (h, s, v)).convert('RGB')
    return img

class PerturbedEnv:

    def __init__(self, env, seed: str):
        self._env, self._seed = env, seed

    def __getattr__(self, name):
        return getattr(self._env, name)

    def screen(self, *a, **k):
        s = self._env.screen(*a, **k)
        s.image = perturb_image(s.image, random.Random(self._seed))
        return s

class Multi:
    def __init__(self, a):
        self.a = a
        self.cfg = json.loads(Path(a.config).read_text())
        self.out = ROOT / a.out
        self.out.mkdir(parents=True, exist_ok=True)
        self.doms = list(self.cfg['domains'])
        self.G = self.cfg.get('group', 8)
        self.st = rjson(self.out / 'state.json') or {
            'done_iter': 0, 'used': {d: [] for d in self.doms},
            'arms': {arm: {'adapter': None, 'optim': None, 'served': None, 'history': []} for arm in a.arms}}
        self.lora = PL.LoraServer(a.lora_url)
        self.rts = {}

    def log(self, msg):
        print(f'[{time.strftime("%m-%d %H:%M")}] {msg}', flush=True)

    def save(self):
        wjson(self.out / 'state.json', self.st)

    def rt(self, d):
        if d not in self.rts:
            c = self.cfg['domains'][d]
            self.rts[d] = runtime.build(d, c['envs'], c['base_port'], self.a.lora_url)
        return self.rts[d]

    def model_of(self, arm):
        return self.st['arms'][arm]['served'] or actor.NAME

    def tasks(self, k: int, d: str, n: int, tag: str) -> list:
        p = self.out / f'iter{k:02d}' / d / f'tasks_{tag}.json'
        if p.exists():
            return rjson(p)
        rt = self.rt(d)
        rng = random.Random(f'prism6-multi:{self.out.name}:{d}:{tag}:{k}')
        used = set(map(tuple, self.st['used'][d]))
        ok = None
        if d == 'osworld' and os.environ.get('PRISM_BASELINE_SAMPLER') != '1':
            ok = {t['id'] for t in json.loads((ROOT / 'splits/osworld_generated.json').read_text())['tasks']
                  if t.get('validation', {}).get('ok')}
        w = self.template_w(k, d)
        top = max(w.values(), default=1.0)
        out = []
        for _ in range(200 * n):
            if len(out) == n:
                break
            t, s = rt.sample_train(rng)
            if (t, s) in used or (ok is not None and t not in ok):
                continue
            if w and rng.random() > w.get(t, top) / top:
                continue
            used.add((t, s))
            out.append([t, s])
        self.st['used'][d] = sorted(map(list, used))
        wjson(p, out)
        self.save()
        return out

    def template_w(self, k: int, d: str) -> dict:
        if d in ('crafter', 'osworld') or k == 1:
            return {}
        acc: dict = {}
        for j in range(1, k):
            for tj in (self.out / f'iter{j:02d}' / d).glob('*/*/traj.json'):
                t = json.loads(tj.read_text())
                a = acc.setdefault(t['template'], [0.0, 0])
                a[0] += float(success(d, float(t['reward'])))
                a[1] += 1
        tot = sum(a[0] for a in acc.values()) / max(1, sum(a[1] for a in acc.values()))
        return {t: max(((s + 4 * tot) / (n + 4)) * (1 - (s + 4 * tot) / (n + 4)), 0.02) for t, (s, n) in acc.items()}

    def key(self, k: int, arm: str) -> str:
        return 'shared' if k == 1 and not (ARMS[arm] & {'eff', 'ui'}) else arm

    def ep_dir(self, k, d, key, t, s, g) -> Path:
        return self.out / f'iter{k:02d}' / d / key / f"{str(t).replace('/', '__')}_{s}_g{g}"

    def ok(self, d, r: float) -> bool:
        return success(d, r) if d not in CONTINUOUS else r > 0

    def rollouts(self, k: int):
        from rsigui.baselines.collect import executor_episode
        from rsigui.baselines.recording import RecordingExecutor
        cfg = PL.policy_cfg()
        keys = {arm: self.key(k, arm) for arm in self.a.arms}
        wjson(self.out / f'iter{k:02d}' / 'keys.json', keys)
        models = {keys[arm]: self.model_of(arm) for arm in self.a.arms}
        fl = {keys[arm]: (ARMS[arm] if keys[arm] != 'shared' else set()) for arm in self.a.arms}
        threads = []
        stats = {}
        for d in self.doms:
            rt = self.rt(d)
            ex0 = rt.executor
            ex = RecordingExecutor(base_url=self.a.lora_url, max_tokens=ex0.max_tokens, temperature=ex0.temperature,
                                   settle_sec=ex0.settle_sec, image_side=ex0.image_side, action_space=ex0.space,
                                   history_window=ex0.history_window)
            n = self.cfg['domains'][d]['n_tasks']
            shared = self.tasks(k, d, n, 'shared')
            extra = self.tasks(k, d, max(1, round(n * EFF_EXTRA_FRAC)), 'extra')
            tl = {key: (shared + extra if 'eff' in f else shared) for key, f in fl.items()}
            budget = n * self.G
            effk = {key for key, f in fl.items() if 'eff' in f}
            uik = {key for key, f in fl.items() if 'ui' in f}
            q: queue.Queue = queue.Queue()
            lock = threading.Lock()
            ext = {key: set() for key in effk}
            inflight = [0]

            def done(key, t, s, g, d=d):
                return (self.ep_dir(k, d, key, t, s, g) / 'traj.json').exists()

            def y(key, t, s, g, d=d):
                r = json.loads((self.ep_dir(k, d, key, t, s, g) / 'traj.json').read_text())
                return float(r['reward'])

            def maybe_extend(key, t, s, d=d, q=q, lock=lock, ext=ext, tl=tl, budget=budget, done=done, y=y):
                with lock:
                    if (t, s) in ext[key] or not all(done(key, t, s, g) for g in range(EFF_G1)):
                        return
                    rs = [y(key, t, s, g) for g in range(EFF_G1)]
                    used = len(tl[key]) * EFF_G1 + len(ext[key]) * (self.G - EFF_G1)
                    if max(rs) - min(rs) > 1e-9 and used + self.G - EFF_G1 <= budget:
                        ext[key].add((t, s))
                        for g in range(EFF_G1, self.G):
                            if not done(key, t, s, g):
                                q.put((key, models[key], t, s, g, 0))

            for key in sorted(effk):
                for t, s in tl[key]:
                    if any(done(key, t, s, g) for g in range(EFF_G1, self.G)):
                        ext[key].add((t, s))
                for t, s in tl[key]:
                    for g in range(self.G if (t, s) in ext[key] else EFF_G1):
                        if not done(key, t, s, g):
                            q.put((key, models[key], t, s, g, 0))
                for t, s in tl[key]:
                    maybe_extend(key, t, s)
            for key in models:
                if key in effk:
                    continue
                for t, s in tl[key]:
                    for g in range(self.G):
                        if not done(key, t, s, g):
                            q.put((key, models[key], t, s, g, 0))
            self.log(f'iter {k} {d}: {q.qsize()} rollouts on {len(rt.envs)} envs')
            stats[d] = (tl, ext, effk)

            def worker(env, d=d, q=q, lock=lock, ex=ex, uik=uik, effk=effk, inflight=inflight,
                       maybe_extend=maybe_extend):
                perturbed = d == 'androidworld'
                while True:
                    try:
                        key, model, t, s, g, tries = q.get_nowait()
                    except queue.Empty:
                        if inflight[0] > 0:
                            time.sleep(5)
                            continue
                        break
                    with lock:
                        inflight[0] += key in effk
                    ep = self.ep_dir(k, d, key, t, s, g)
                    shutil.rmtree(ep, ignore_errors=True)
                    try:
                        e = env
                        if key in uik and d == 'androidworld':
                            rng = random.Random(f'ui:{k}:{t}:{s}:{g}')
                            adb(env, 'settings', 'put', 'system', 'font_scale', str(rng.choice(FONT)))
                            adb(env, 'wm', 'density', str(rng.choice(DENSITY)))
                            adb(env, 'cmd', 'uimode', 'night', 'yes' if rng.random() < 0.5 else 'no')
                            perturbed = True
                        elif d == 'androidworld' and perturbed:
                            adb(env, 'settings', 'put', 'system', 'font_scale', '1.0')
                            adb(env, 'wm', 'density', 'reset')
                            adb(env, 'cmd', 'uimode', 'night', 'no')
                            perturbed = False
                        if key in uik and d != 'androidworld':
                            e = PerturbedEnv(env, f'ui:{k}:{d}:{t}:{s}:{g}')
                        task = env.instantiate(t, s)
                        with ex.recording(ep):
                            executor_episode(e, task, ex, cfg, ep, model=model)
                        if key in effk and g < EFF_G1:
                            maybe_extend(key, t, s)
                    except Exception:
                        traceback.print_exc()
                        if tries < 2:
                            q.put((key, model, t, s, g, tries + 1))
                        time.sleep(60)
                    with lock:
                        inflight[0] -= key in effk
                if d == 'androidworld' and perturbed:
                    try:
                        adb(env, 'settings', 'put', 'system', 'font_scale', '1.0')
                        adb(env, 'wm', 'density', 'reset')
                        adb(env, 'cmd', 'uimode', 'night', 'no')
                    except Exception:
                        traceback.print_exc()
            threads += [threading.Thread(target=worker, args=(e,)) for e in rt.envs]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for d, (tl, ext, effk) in stats.items():
            for key in sorted(effk):
                self.log(f'iter {k} {d} {key}: {len(tl[key])} tasks, {len(ext[key])} groups extended')
        return keys

    def groups(self, k, d, key) -> dict:
        out: dict = {}
        for tj in sorted((self.out / f'iter{k:02d}' / d / key).glob('*/traj.json')):
            t = json.loads(tj.read_text())
            out.setdefault((t['template'], t['seed']), []).append((str(tj.parent), t))
        return out

    def reward(self, arm, d, t) -> float:
        r = float(t['reward'])
        y = r if d in CONTINUOUS else float(success(d, r))
        if 'fp' in ARMS[arm] and d in CLAIM_DOMAINS and claimed(t) and y < 1:
            return -FP_PENALTY
        return y

    def samples(self, k, arm, key) -> tuple[list, dict]:
        trajs, st = [], {}
        for d in self.doms:
            space = self.rt(d).executor.space
            rows = []
            gs = self.groups(k, d, key)
            for es in gs.values():
                if len(es) < 2:
                    continue
                rs = [self.reward(arm, d, t) for _, t in es]
                if max(rs) - min(rs) < 1e-9:
                    continue
                n = len(rs)
                rows += [(e, r - (sum(rs) - r) / (n - 1)) for (e, _), r in zip(es, rs)]
            sd = math.sqrt(sum(a * a for _, a in rows) / len(rows)) if rows else 0.0
            for e, a_ in rows:
                recs = PL.load_records(Path(e))
                if recs:
                    A = a_ / sd if sd > 0 else 0.0
                    trajs.append({'ep': e, 'adv': [A - (0 if PL.record_valid(rec, space) else INVALID_PENALTY)
                                                   for rec in recs]})
            ys = [float(success(d, float(t['reward']))) if d not in CONTINUOUS else float(t['reward'])
                  for es in gs.values() for _, t in es]
            st[d] = {'sr': round(sum(ys) / max(1, len(ys)), 4), 'episodes': len(ys),
                     'informative': len({Path(e).name.rsplit('_g', 1)[0] for e, _ in rows}), 'groups': len(gs)}
        samples, pst = PL.plan_samples(trajs, int(os.environ.get('PRISM_KMAX', 32)), 128, f'prism6-multi:{arm}:{k}')
        if 'eff' in ARMS[arm] and samples:
            n_mb = 1 + max(s['mb'] for s in samples)
            samples = samples + [{**s, 'mb': s['mb'] + e * n_mb} for e in range(1, EFF_EPOCHS) for s in samples]
        st['samples'] = len(samples)
        return samples, st

    def train(self, k, plans) -> dict:
        gq: queue.Queue = queue.Queue()
        for g in [x.strip() for x in Path(self.a.gpu_file).read_text().split() if x.strip()]:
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

    def run(self):
        have = set()
        try:
            import requests
            have = {m['id'] for m in requests.get(self.a.lora_url.rstrip('/') + '/models', timeout=30).json()['data']}
        except Exception:
            pass
        for s in self.st['arms'].values():
            if s['adapter'] and s['served'] not in have:
                self.lora.load(s['served'], Path(s['adapter']))
        for k in range(self.st['done_iter'] + 1, self.a.iters + 1):
            t0 = time.time()
            keys = self.rollouts(k)
            plans, stats = {}, {}
            for arm in self.a.arms:
                plans[arm], stats[arm] = self.samples(k, arm, keys[arm])
            res = self.train(k, plans)
            for arm in self.a.arms:
                s = self.st['arms'][arm]
                name = f'p6m-{self.out.name}-{arm}-k{k}'
                self.lora.load(name, Path(res[arm]['adapter']))
                if s['served']:
                    self.lora.unload(s['served'])
                old = s['optim']
                s.update(adapter=res[arm]['adapter'], optim=res[arm].get('optim'), served=name)
                if old and old != s['optim'] and Path(old).exists():
                    Path(old).unlink()
                row = {'iter': k, 'arm': arm, 'domains': {d: stats[arm][d] for d in self.doms},
                       'samples': stats[arm]['samples'], 'served': name, 'sec': round(time.time() - t0)}
                s['history'].append(row)
                with open(self.out / 'train_log.jsonl', 'a') as f:
                    f.write(json.dumps(row) + '\n')
                self.log(f"iter {k} {arm}: " + ', '.join(f"{d} SR {stats[arm][d]['sr']} "
                                                        f"({stats[arm][d]['informative']}/{stats[arm][d]['groups']})"
                                                        for d in self.doms))
            for d in self.doms:
                for key in set(keys.values()):
                    for ep in (self.out / f'iter{k:02d}' / d / key).glob('*'):
                        PL.drop_pngs(ep)
            self.st['done_iter'] = k
            self.save()
        wjson(self.out / 'final.json', {arm: {'served': s['served'], 'adapter': s['adapter']}
                                        for arm, s in self.st['arms'].items()})
        self.log('ADAPT_DONE')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--arms', default='oracle,full')
    ap.add_argument('--iters', type=int, default=4)
    ap.add_argument('--lr', type=float, default=6e-5)
    ap.add_argument('--gpu-file', required=True)
    ap.add_argument('--lora-url', default='http://localhost:8004/v1')
    a = ap.parse_args()
    a.arms = [x for x in a.arms.split(',') if x]
    Multi(a).run()

if __name__ == '__main__':
    main()
