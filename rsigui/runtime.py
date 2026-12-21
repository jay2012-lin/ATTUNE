from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from rsigui import actor as _actor
from rsigui.agent.executor import GUIExecutor

ROOT = Path(__file__).resolve().parent.parent
EXECUTOR_URL = _actor.EXECUTOR_URL

@dataclass
class DomainRuntime:
    domain: str
    envs: list
    executor: GUIExecutor
    sample_train: Callable[[random.Random], tuple[str, int]]
    val_items: list[tuple[str, int]]
    split_items: Callable[[str], list[tuple[str, int]]]
    meta: dict = field(default_factory=dict)

def _aw_items(aw: dict, split: str) -> list[tuple[str, int]]:
    if split == 'val':
        return [(x['template'], x['seed']) for x in aw['val']]
    if split == 'iid_new_instance':
        return [(x['template'], x['seed']) for x in aw['iid_eval']['new_instance']]
    d = {'iid_unseen_template': aw['iid_eval']['unseen_template'], 'ood_test_unseen_app': aw['ood_test_unseen_app']}[split]
    return [(t, s) for t, seeds in sorted(d.items()) for s in seeds]

def _androidworld(n_envs: int, base_port: int, executor_url: str, step_budget: int | None = None) -> DomainRuntime:
    from rsigui.envs.androidworld import pool, wait_ready
    aw = json.loads((ROOT / 'splits/androidworld.json').read_text())
    block = set(json.loads((ROOT / 'splits/aw_eval_param_hashes.json').read_text()))
    envs = wait_ready(pool(n_envs, base_port=base_port))
    probe = envs[0]
    templates = aw['train_pool']['templates']

    def sample(rng: random.Random) -> tuple[str, int]:
        while True:
            t, s = rng.choice(templates), rng.randrange(0, 10**6)
            if probe.instantiate(t, s).param_hash not in block:
                return t, s

    return DomainRuntime('androidworld', envs, GUIExecutor(base_url=executor_url), sample,
                         _aw_items(aw, 'val'), lambda split: _aw_items(aw, split))

def _game(domain: str):
    def build_game(n_envs: int, base_port: int, executor_url: str, step_budget: int | None = None) -> DomainRuntime:
        from rsigui.envs import games
        from rsigui.envs.androidworld import wait_ready
        envs = wait_ready(games.pool(n_envs, domain, base_port=base_port, step_budget=step_budget))
        executor = GUIExecutor(base_url=executor_url, action_space=games.ACTION_SPACES[domain],
                               history_window=16, settle_sec=0.0)

        def sample(rng: random.Random) -> tuple[str, int]:
            return games.train_sampler(domain, rng, env=envs[0])

        val = games.split_items('val', domain) if domain in ('crafter', 'babaisai') else []
        return DomainRuntime(domain, envs, executor, sample, val, lambda split: games.split_items(split, domain))
    return build_game

def _web(site: str):
    def build_web(n_envs: int, base_port: int, executor_url: str, step_budget: int | None = None) -> DomainRuntime:
        import dataclasses
        from rsigui.envs import web
        envs = web.wait_ready(web.pool(n_envs, site, first=base_port))
        executor = GUIExecutor(base_url=executor_url, action_space=dataclasses.replace(web.WEB, answer_ends=True))
        if site == 'shopping':
            train = web.split_items('train')
            return DomainRuntime(web.SITE_DOMAIN[site], envs, executor, lambda rng: rng.choice(train),
                                 web.split_items('val'), web.split_items)
        return DomainRuntime(web.SITE_DOMAIN[site], envs, executor, _no_training, [], web.split_items)
    return build_web

def _no_training(rng):
    raise RuntimeError('OOD-only domain: no training tasks')

def _osworld(n_envs: int, base_port: int, executor_url: str, step_budget: int | None = None) -> DomainRuntime:
    from rsigui.envs import osworld as O
    envs = O.wait_ready(O.pool(n_envs, base_port=base_port))
    generated = O.split_items('generated')
    return DomainRuntime('osworld', envs, GUIExecutor(base_url=executor_url, action_space=O.DESKTOP),
                         lambda rng: rng.choice(generated), O.split_items('val'), O.split_items)

def _mobileworld(n_envs: int, base_port: int, executor_url: str, step_budget: int | None = None) -> DomainRuntime:
    from rsigui.envs import mobileworld as M
    kw = {'step_budget': step_budget} if step_budget else {}
    envs = M.wait_ready(M.pool(n_envs, base_port=base_port, **kw))
    return DomainRuntime('mobileworld', envs, GUIExecutor(base_url=executor_url), _no_training, [], M.split_items)

BUILDERS: dict[str, Callable[..., DomainRuntime]] = {
    'androidworld': _androidworld,
    'osworld': _osworld,
    'crafter': _game('crafter'),
    'babaisai': _game('babaisai'),
    'minihack': _game('minihack'),
    'vwa_shopping': _web('shopping'),
    'webarena_reddit': _web('reddit'),
    'webarena_shopping_admin': _web('shopping_admin'),
    'mobileworld': _mobileworld,
}

EVAL_STEP_BUDGET = {'crafter': 2000}

def build(domain: str, n_envs: int, base_port: int, executor_url: str = EXECUTOR_URL,
          step_budget: int | None = None) -> DomainRuntime:
    if domain not in BUILDERS:
        raise KeyError(f'no runtime for domain {domain!r} (known: {sorted(BUILDERS)})')
    return BUILDERS[domain](n_envs, base_port, executor_url, step_budget)
