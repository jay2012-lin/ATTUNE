from __future__ import annotations

import base64
import hashlib
import io
import json
import time
from functools import lru_cache
from pathlib import Path

import requests
from PIL import Image

from rsigui.envs.androidworld import wait_ready
from rsigui.envs.base import Screen, Task

ROOT = Path(__file__).resolve().parents[2]
BASE_PORT = 26801
MAX_STEPS = 50
DEVICE = 'emulator-5554'
ACTION_KEYS = ('action_type', 'x', 'y', 'text', 'direction', 'app_name', 'goal_status',
               'start_x', 'start_y', 'end_x', 'end_y')
AW_APPS = {'Calendar', 'Messages', 'Gallery', 'Settings', 'Camera'}

def param_hash(template: str) -> str:
    return 'mw:' + hashlib.md5(template.encode()).hexdigest()[:16]

class MobileWorldEnv:
    domain = 'mobileworld'

    def __init__(self, base_url: str, device: str = DEVICE, step_budget: int = MAX_STEPS,
                 settle_sec: float = 1.0, timeout: float = 600.0, answer_ends: bool = True):
        self.base = base_url.rstrip('/')
        self.device, self.step_budget = device, step_budget
        self.settle_sec, self.timeout, self.answer_ends = settle_sec, timeout, answer_ends
        self.last_reason: str | None = None
        self.done = False

    def _get(self, path: str, body=None, timeout: float | None = None, **params):
        r = requests.get(self.base + path, params=params, json=body, timeout=timeout or self.timeout)
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, body=None, timeout: float | None = None):
        r = requests.post(self.base + path, json=body, timeout=timeout or self.timeout)
        r.raise_for_status()
        return r.json()

    def _step(self, action: dict):
        return self._post('/step', {'device': self.device, 'action': action}, timeout=120)

    def healthy(self) -> bool:
        try:
            self._post('/init', {'device': self.device}, timeout=60)
            self._step({'action_type': 'navigate_home'})
            return self.screen(with_elements=False).image.size[0] > 0
        except Exception:
            return False

    def instantiate(self, template: str, seed: int = 0) -> Task:
        goal = self._get('/task/goal', task_name=template, timeout=60)
        meta = self._get('/task/metadata', task_name=template, timeout=60)
        return Task(domain=self.domain, template=template, seed=0, goal=goal, param_hash=param_hash(template),
                    step_budget=self.step_budget, key=template,
                    meta={'tags': meta.get('tags', []), 'apps': meta.get('apps', [])})

    def start(self, task: Task) -> None:
        self.last_reason, self.done = None, False
        self._post('/init', {'device': self.device}, timeout=60)
        body = {'task_name': task.template, 'req_device': self.device}
        try:
            self._post('/task/init', body)
        except requests.RequestException:
            time.sleep(20)
            self._post('/task/init', body)
        time.sleep(self.settle_sec)

    def score(self, task: Task) -> float:
        d = self._get('/task/eval', {'task_name': task.template, 'req_device': self.device})
        self.last_reason = d.get('reason')
        return min(1.0, max(0.0, float(d.get('score') or 0.0)))

    def finish(self, task: Task) -> None:
        try:
            self._post('/task/tear_down', {'task_name': task.template, 'req_device': self.device})
        finally:
            self._step({'action_type': 'navigate_home'})

    def screen(self, with_elements: bool = True) -> Screen:
        d = self._get('/screenshot', device=self.device, return_b64='true', prefix='rsig', timeout=120)
        img = Image.open(io.BytesIO(base64.b64decode(d['b64_png']))).convert('RGB')
        pkg = None
        if with_elements:
            try:
                pkg = str(self._get('/state', device=self.device, timeout=60).get('current_activity') or '') or None
            except requests.RequestException:
                pass
        return Screen(image=img, context=pkg, activity=pkg)

    def act(self, action: dict) -> None:
        a = {k: v for k, v in action.items() if k in ACTION_KEYS and v is not None}
        if a.get('action_type') in ('input_text', 'scroll'):
            x, y = a.pop('x', None), a.pop('y', None)
            if a['action_type'] == 'input_text' and x is not None:
                self._step({'action_type': 'click', 'x': x, 'y': y})
        self._step(a)
        if a.get('action_type') == 'answer' and self.answer_ends:
            self.done = True

    def answer(self, text: str) -> None:
        self.act({'action_type': 'answer', 'text': text})

    def ui_xml(self) -> str:
        return self._get('/xml', device=self.device, mode='uia', return_content='true', prefix='rsig',
                         timeout=120)['content']

def pool(n: int, base_port: int = BASE_PORT, host: str = 'localhost', **kw) -> list[MobileWorldEnv]:
    return [MobileWorldEnv(f'http://{host}:{base_port + i}', **kw) for i in range(n)]

@lru_cache(maxsize=1)
def _splits() -> dict:
    return json.loads((ROOT / 'splits/mobileworld.json').read_text())

def task_meta(template: str) -> dict:
    return _splits()['tasks'][template]

def lang(template: str) -> str:
    return 'cn' if 'lang-cn' in task_meta(template)['task_tags'] else 'en'

def aw_overlap(template: str) -> bool:
    return bool(AW_APPS & set(task_meta(template)['app_names']))

def split_items(split_name: str = 'ood_gui_only', language: str | None = None) -> list[tuple[str, int]]:
    if split_name.endswith(('_en', '_cn')):
        split_name, language = split_name[:-3], split_name[-2:]
    return [(t, 0) for t in _splits()[split_name] if language is None or lang(t) == language]
