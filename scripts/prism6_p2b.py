from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
import threading
import traceback
import queue
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import prism5_adapt as P
import prism5_e8 as E
import prism6_p2
from prism6_p2 import P2

PL = P.PL
CHECKER_ARMS = ('oracle', 'oracle_reg', 'oracle_ui', 'oracle_eff')
FONT = [0.85, 1.0, 1.15, 1.3]
DENSITY = [360, 420, 480]
REG_BETA = 1.0
EFF_EXTRA, EFF_G1, EFF_EPOCHS = 16, 4, 2
OWN_KEYS = ('oracle_ui', 'oracle_eff')

def adb(env, *cmd: str) -> None:
    name = f'rsigui_aw_{urlparse(env.base).port - 15000}'
    subprocess.run(['docker', 'exec', name, 'adb', 'shell', *cmd], timeout=60, capture_output=True, check=True)

class P2b(P2):
    @staticmethod
    def reward(arm: str, r: dict) -> float:
        if arm in CHECKER_ARMS or arm == 'oracle_fp':
            return r['y']
        return P.Adapt.reward(arm, r)

    def arm_rewards(self, k: int, arm: str, groups: dict):
        if arm in CHECKER_ARMS:
            return {e: row['y'] for es in groups.values() for e, row in es}, None, set(groups)
        return super().arm_rewards(k, arm, groups)

    def keys(self, k: int) -> dict:
        p = self.out / f'iter{k:02d}' / 'keys.json'
        if p.exists():
            return P.rjson(p)
        keys = super().keys(k)
        for arm in OWN_KEYS:
            if arm in keys:
                keys[arm] = arm
        P.wjson(p, keys)
        return keys

    def draw(self, k: int, env, w: dict, n: int, seed: str) -> list:
        rng = random.Random(seed)
        order, cnt = [], {t: 0 for t in self.templates}
        while len(order) < n:
            cand = [t for t in self.templates if cnt[t] < self.a.max_per_template]
            t = rng.choices(cand, weights=[w[c] for c in cand])[0]
            cnt[t] += 1
            order.append(t)
        used = set(self.st['used_hashes'])
        out = []
        for t in order:
            for _ in range(400):
                s = rng.randrange(0, 10**6)
                h_ = env.instantiate(t, s).param_hash
                if h_ not in self.block and h_ not in used:
                    used.add(h_)
                    out.append([t, s])
                    break
        self.st['used_hashes'] = sorted(used)
        self.save()
        return out

    def eff_tasks(self, k: int, env, shared: list) -> list:
        p = self.out / f'iter{k:02d}' / 'tasks_oracle_eff.json'
        if p.exists():
            return P.rjson(p)
        w = P.rjson(self.out / f'iter{k:02d}' / 'task_weights.json')
        out = shared + self.draw(k, env, w, EFF_EXTRA, f'prism6-p2b-eff:{self.out.name}:{k}')
        P.wjson(p, out)
        return out

    def samples(self, k: int, arm: str, sc: dict):
        samples, st = super().samples(k, arm, sc)
        if arm == 'oracle_eff' and samples:
            n_mb = 1 + max(s['mb'] for s in samples)
            samples = samples + [{**s, 'mb': s['mb'] + e * n_mb} for e in range(1, EFF_EPOCHS) for s in samples]
            st.update(epochs=EFF_EPOCHS, minibatches=n_mb * EFF_EPOCHS)
        return samples, st

    def reg_tasks(self, k: int, env, shared: list) -> list:
        p = self.out / f'iter{k:02d}' / 'tasks_oracle_reg.json'
        if p.exists():
            return P.rjson(p)
        if k == 1:
            return shared
        hist: dict = {}
        for j in range(1, k):
            d = self.out / f'iter{j:02d}'
            key = P.rjson(d / 'keys.json')['oracle_reg']
            for r in map(json.loads, open(d / 'scores.jsonl')):
                if Path(r['ep']).parent.name == key:
                    hist.setdefault(r['template'], {}).setdefault(j, []).append(r['y'])
        allys = [y for h in hist.values() for ys in h.values() for y in ys]
        tot = sum(allys) / max(1, len(allys))
        m = self.a.prior_strength
        w, reg = {}, {}
        for t in self.templates:
            h = hist.get(t, {})
            ys = [y for v in h.values() for y in v]
            pt = (sum(ys) + m * tot) / (len(ys) + m)
            its = sorted(h)
            sr = {j: sum(h[j]) / len(h[j]) for j in its}
            reg[t] = max(0.0, max(sr[j] for j in its[:-1]) - sr[its[-1]]) if len(its) >= 2 else 0.0
            w[t] = max(pt * (1 - pt), self.a.floor) + REG_BETA * reg[t]
        out = self.draw(k, env, w, self.a.n_tasks, f'prism6-p2b-reg:{self.out.name}:{k}')
        P.wjson(p, out)
        P.wjson(self.out / f'iter{k:02d}' / 'reg_weights.json',
                {t: {'w': round(w[t], 4), 'regress': round(reg[t], 3)} for t in self.templates})
        self.save()
        self.log(f'iter {k} oracle_reg: {sum(x > 0 for x in reg.values())} regressed templates, '
                 f'drew {len({t for t, _ in out})} templates')
        return out

    def rollouts(self, k: int, tasks: list, envs: list):
        import time

        from rsigui.baselines.collect import executor_episode
        from rsigui.baselines.recording import RecordingExecutor
        ex = RecordingExecutor(base_url=self.a.lora_url, action_space=self.action_space())
        cfg = PL.policy_cfg()
        keys = self.keys(k)
        models, tlist = {}, {}
        for arm, key in keys.items():
            models[key] = self.model_of(arm)
            tlist[key] = (self.reg_tasks(k, envs[0], tasks) if arm == 'oracle_reg' else
                          self.eff_tasks(k, envs[0], tasks) if arm == 'oracle_eff' else tasks)
        ui_keys = {key for arm, key in keys.items() if arm == 'oracle_ui' and key != 'shared'}
        eff = keys.get('oracle_eff')
        budget = self.a.n_tasks * self.a.group
        lock = threading.Lock()
        ext: set = set()
        inflight = [0]
        q: queue.Queue = queue.Queue()

        def done(key, t, s, g) -> bool:
            return (self.ep_dir(k, key, t, s, g) / 'traj.json').exists()

        def y(t, s, g) -> float:
            r = json.loads((self.ep_dir(k, eff, t, s, g) / 'traj.json').read_text())
            return float(P.success(self.domain, float(r['reward'])))

        def maybe_extend(t, s):
            with lock:
                if (t, s) in ext or not all(done(eff, t, s, g) for g in range(EFF_G1)):
                    return
                n_ok = sum(y(t, s, g) for g in range(EFF_G1))
                used = len(tlist[eff]) * EFF_G1 + len(ext) * (self.a.group - EFF_G1)
                if 0 < n_ok < EFF_G1 and used + self.a.group - EFF_G1 <= budget:
                    ext.add((t, s))
                    for g in range(EFF_G1, self.a.group):
                        if not done(eff, t, s, g):
                            q.put((eff, models[eff], t, s, g, 0))

        if eff:
            for t, s in tlist[eff]:
                if any(done(eff, t, s, g) for g in range(EFF_G1, self.a.group)):
                    ext.add((t, s))
            for t, s in tlist[eff]:
                for g in range(self.a.group if (t, s) in ext else EFF_G1):
                    if not done(eff, t, s, g):
                        q.put((eff, models[eff], t, s, g, 0))
            for t, s in tlist[eff]:
                maybe_extend(t, s)
        for key, model in models.items():
            if key == eff:
                continue
            for t, s in tlist[key]:
                for g in range(self.a.group):
                    if not done(key, t, s, g):
                        q.put((key, model, t, s, g, 0))
        self.log(f'iter {k}: {q.qsize()} rollouts to run ({", ".join(f"{k_}={m}" for k_, m in models.items())}) '
                 f'on {len(envs)} envs')
        ui_log = self.out / f'iter{k:02d}' / 'ui_perturb.jsonl'

        def restore(env):
            adb(env, 'settings', 'put', 'system', 'font_scale', '1.0')
            adb(env, 'wm', 'density', 'reset')
            adb(env, 'cmd', 'uimode', 'night', 'no')

        def worker(env):
            perturbed = True
            while True:
                try:
                    key, model, t, s, g, tries = q.get_nowait()
                except queue.Empty:
                    if inflight[0] > 0:
                        time.sleep(5)
                        continue
                    break
                with lock:
                    inflight[0] += key == eff
                ep = self.ep_dir(k, key, t, s, g)
                shutil.rmtree(ep, ignore_errors=True)
                try:
                    if key in ui_keys:
                        rng = random.Random(f'ui:{k}:{t}:{s}:{g}')
                        ui = {'font': rng.choice(FONT), 'density': rng.choice(DENSITY), 'night': rng.random() < 0.5}
                        adb(env, 'settings', 'put', 'system', 'font_scale', str(ui['font']))
                        adb(env, 'wm', 'density', str(ui['density']))
                        adb(env, 'cmd', 'uimode', 'night', 'yes' if ui['night'] else 'no')
                        perturbed = True
                        with lock, open(ui_log, 'a') as f:
                            f.write(json.dumps({'ep': str(ep), **ui}) + '\n')
                    elif perturbed:
                        restore(env)
                        perturbed = False
                    task = env.instantiate(t, s)
                    with ex.recording(ep):
                        executor_episode(env, task, ex, cfg, ep, model=model)
                    if key == eff and g < EFF_G1:
                        maybe_extend(t, s)
                except Exception:
                    traceback.print_exc()
                    if tries < 2:
                        q.put((key, model, t, s, g, tries + 1))
                    if not self.alive(env):
                        self.log(f'env {env.base} unhealthy: retired')
                        with lock:
                            inflight[0] -= key == eff
                        return
                with lock:
                    inflight[0] -= key == eff
            if perturbed:
                try:
                    restore(env)
                except Exception:
                    traceback.print_exc()
        ts = [threading.Thread(target=worker, args=(e,)) for e in envs]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if eff:
            self.log(f'iter {k} oracle_eff: {len(tlist[eff])} tasks, {len(ext)} groups extended to G={self.a.group}, '
                     f'{len(tlist[eff]) * EFF_G1 + len(ext) * (self.a.group - EFF_G1)} rollouts')

def main():
    E.E8 = P2b
    E.main()

if __name__ == '__main__':
    main()
