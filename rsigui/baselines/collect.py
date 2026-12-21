from __future__ import annotations

import json
import queue
import re
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path

from rsigui.core.rollout import EpisodeConfig, _seed_key

class Budget:

    def __init__(self, path: Path, total: int):
        self.path, self.total = Path(path), total
        self._lock = threading.Lock()
        self.used = json.loads(self.path.read_text()).get('used', {}) if self.path.exists() else {}

    def spent(self) -> int:
        return sum(self.used.values())

    def remaining(self) -> int:
        return self.total - self.spent()

    def charge(self, domain: str) -> bool:
        with self._lock:
            if self.spent() >= self.total:
                return False
            self.used[domain] = self.used.get(domain, 0) + 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({'total': self.total, 'used': self.used}, indent=1))
            return True

def episode_dir(root: Path, domain: str, template: str, seed: int, k: int) -> Path:
    return Path(root) / f"{domain}__{re.sub(r'[^A-Za-z0-9_.-]+', '-', str(template))}_{seed}_r{k}"

def executor_episode(env, task, executor, cfg: EpisodeConfig, out_dir: Path, procedure: str | None = None,
                     model: str | None = None) -> dict:
    domain = getattr(env, 'domain', 'androidworld')
    out_dir.mkdir(parents=True, exist_ok=True)
    env.start(task)
    budget = max(1, int(cfg.budget_factor * task.step_budget))
    t0 = time.time()
    model0 = executor.model
    if model:
        executor = _with_model(executor, model)
    rep = executor.run(env, task.goal, budget, procedure=procedure, sampling=cfg.exec_sampling,
                       seed_key=_seed_key(cfg, domain, task))
    if rep.answer:
        env.answer(rep.answer)
    score = env.score(task)
    traj = {'kind': 'executor', 'domain': domain, 'template': task.template, 'seed': task.seed, 'goal': task.goal,
            'param_hash': task.param_hash, 'reward': score, 'executor_steps': len(rep.steps), 'step_budget': budget,
            'model': model or model0, 'procedure': procedure, 'wall_sec': round(time.time() - t0, 1),
            'report': rep.to_json()}
    env.finish(task)
    (out_dir / 'traj.json').write_text(json.dumps(traj, ensure_ascii=False, indent=1))
    return traj

class _with_model:

    def __init__(self, executor, model):
        self._e, self.model = executor, model

    def run(self, *a, **k):
        import copy
        e = copy.copy(self._e)
        e.model = self.model
        return e.run(*a, **k)

    def __getattr__(self, name):
        return getattr(self._e, name)

def collect(rts: dict, jobs: dict, ledger: Budget, out_root: Path, cfg: EpisodeConfig, model: str | None = None,
            procedure_for: Callable | None = None, record: bool = False) -> list[Path]:
    queues = {d: queue.Queue() for d in jobs}
    for d, js in jobs.items():
        for j in js:
            queues[d].put(j)
    done, lock = [], threading.Lock()

    def worker(d, env):
        while True:
            try:
                template, seed, k = queues[d].get_nowait()
            except queue.Empty:
                return
            ep = episode_dir(out_root, d, template, seed, k)
            try:
                task = env.instantiate(template, seed)
                proc = procedure_for(d, task) if procedure_for else None
                ex = rts[d].executor
                if record:
                    with ex.recording(ep):
                        executor_episode(env, task, ex, cfg, ep, proc, model)
                else:
                    executor_episode(env, task, ex, cfg, ep, proc, model)
                if not ledger.charge(d):
                    print(f'[{d}] budget exhausted: {ep.name} discarded', flush=True)
                    return
                with lock:
                    done.append(ep)
            except Exception:
                traceback.print_exc()
                if not env.healthy():
                    queues[d].put((template, seed, k))
                    print(f'[{d}] env {getattr(env, "base", env)} unhealthy: retired, {ep.name} requeued', flush=True)
                    return

    ts = [threading.Thread(target=worker, args=(d, e)) for d in jobs for e in rts[d].envs]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return sorted(done)
