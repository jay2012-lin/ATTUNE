from __future__ import annotations

import io
import time
from dataclasses import dataclass, field

import requests
from PIL import Image

from rsigui.envs.base import Screen

@dataclass
class TaskHandle:
    key: str
    template: str
    seed: int
    goal: str
    param_hash: str
    complexity: float
    params: dict = field(default_factory=dict)

    domain: str = 'androidworld'

    @property
    def step_budget(self) -> int:
        return int(10 * self.complexity)

class AWEnv:
    domain = 'androidworld'

    def __init__(self, base_url: str, timeout: float = 600.0):
        self.base = base_url.rstrip('/')
        self.timeout = timeout

    def _get(self, path: str, **params):
        r = requests.get(self.base + path, params=params, timeout=self.timeout)
        r.raise_for_status()
        return r

    def _post(self, path: str, body=None, **params):
        r = requests.post(self.base + path, params=params, json=body, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def healthy(self) -> bool:
        try:
            if self._get('/health').json().get('status') != 'success':
                return False
            self._post('/reset', go_home=True)
            return True
        except Exception:
            return False

    def instantiate(self, template: str, seed: int) -> TaskHandle:
        d = self._post('/rsig/instantiate', template=template, seed=seed)
        return TaskHandle(key=d['key'], template=template, seed=seed, goal=d['goal'],
                          param_hash=d['param_hash'], complexity=d['complexity'], params=d['params'])

    def start(self, task: TaskHandle) -> None:
        self._post('/reset', go_home=True)
        self._post('/rsig/initialize', key=task.key)

    def score(self, task: TaskHandle) -> float:
        return float(self._get('/rsig/score', key=task.key).json()['score'])

    def finish(self, task: TaskHandle) -> None:
        try:
            self._post('/rsig/tear_down', key=task.key)
        finally:
            self._post('/reset', go_home=True)

    def screen(self, with_elements: bool = True) -> Screen:
        img = Image.open(io.BytesIO(self._get('/screenshot_png').content)).convert('RGB')
        activity, elements = None, []
        if with_elements:
            d = self._get('/ui_elements').json()
            activity, elements = d.get('activity'), d.get('elements', [])
        return Screen(image=img, activity=activity, elements=elements)

    def act(self, action: dict) -> None:
        self._post('/execute_action', body=action)

    def answer(self, text: str) -> None:
        self.act({'action_type': 'answer', 'text': text})

def wait_ready(envs: list[AWEnv], timeout: float = 1800) -> list[AWEnv]:
    t0 = time.time()
    ready: list[AWEnv] = []
    while time.time() - t0 < timeout:
        ready = [e for e in envs if e.healthy()]
        if len(ready) == len(envs):
            break
        time.sleep(10)
    return ready

def pool(n: int, base_port: int = 15000, host: str = 'localhost') -> list[AWEnv]:
    return [AWEnv(f'http://{host}:{base_port + i}') for i in range(n)]
