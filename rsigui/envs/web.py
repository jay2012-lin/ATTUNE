from __future__ import annotations

import base64
import hashlib
import io
import json
import time
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

import requests
from PIL import Image

from rsigui.agent.executor import ActionSpace
from rsigui.domains import DOMAINS, DomainSpec
from rsigui.envs.base import Screen, Task

ROOT = Path(__file__).resolve().parents[2]
VWA_CONFIGS = ROOT / 'third_party/visualwebarena/config_files/vwa/test_shopping.raw.json'
WAV_DATASET = ROOT / 'third_party/webarena-verified/assets/dataset/webarena-verified.json'
SPLITS = ROOT / 'splits/web.json'

STEP_BUDGET = 30
SITE_DOMAIN = {'shopping': 'vwa_shopping', 'reddit': 'webarena_reddit', 'shopping_admin': 'webarena_shopping_admin'}
SERVER_PORT = {'shopping': 17900, 'reddit': 17950, 'shopping_admin': 17970}

for _site in ('reddit', 'shopping_admin'):
    DOMAINS.setdefault(SITE_DOMAIN[_site], DomainSpec(SITE_DOMAIN[_site], 'gui-web', 'a web-browsing agent',
                                                      'in the web browser', 'page'))

WAV_RESPONSE = ('When the task is done, use the answer action with a JSON object: {"task_type": "RETRIEVE" | '
                '"MUTATE" | "NAVIGATE", "status": "SUCCESS" | "NOT_FOUND_ERROR" | "ACTION_NOT_ALLOWED_ERROR" | '
                '"PERMISSION_DENIED_ERROR" | "DATA_VALIDATION_ERROR" | "UNKNOWN_ERROR", "retrieved_data": [the '
                'requested values] for RETRIEVE tasks, otherwise null, "error_details": null}.')

BROWSER_USE = {
    "type": "function", "function": {
        "name": "browser_use",
        "description": "Use a mouse and keyboard to interact with a web browser that shows one web site (there is "
                       "no address bar; the current URL is given in the observation).\n"
                       "* The screen's resolution is 999x999.\n* Click links, buttons and fields at their centre.",
        "parameters": {"type": "object", "required": ["action"], "properties": {
            "action": {"type": "string", "enum": ["click", "type", "key", "scroll", "select", "go_back", "goto",
                                                  "wait", "answer", "terminate"],
                       "description": "click: (x, y); type: text into the field at coordinate (replacing its "
                                      "content) or into the focused field, press_enter to submit; key: keys such "
                                      "as Enter, Escape or ctrl+a; scroll: up/down (at coordinate); select: choose "
                                      "the option `text` of the drop-down at coordinate; go_back: previous page; "
                                      "goto: open a URL or path of this site; answer: report the information asked "
                                      "for; terminate: end the task."},
            "coordinate": {"type": "array"}, "text": {"type": "string"}, "press_enter": {"type": "boolean"},
            "keys": {"type": "string"}, "direction": {"type": "string", "enum": ["up", "down"]},
            "url": {"type": "string"}, "time": {"type": "number"},
            "status": {"type": "string", "enum": ["success", "failure"]}}}}}

_ALIASES = {'left_click': 'click', 'tap': 'click', 'input': 'type', 'press': 'key', 'hotkey': 'key',
            'key_press': 'key', 'navigate': 'goto', 'open_url': 'goto', 'back': 'go_back', 'swipe': 'scroll'}

def to_web_action(args: dict, width: int, height: int) -> dict | None:
    a = _ALIASES.get(args.get('action'), args.get('action'))

    def xy():
        c = args.get('coordinate') or []
        if len(c) == 4:
            c = [(c[0] + c[2]) / 2, (c[1] + c[3]) / 2]
        return {'x': round(float(c[0]) / 999 * width), 'y': round(float(c[1]) / 999 * height)}

    if a == 'click':
        return {'action_type': 'click', **xy()}
    if a == 'type':
        return {'action_type': 'type', 'text': str(args.get('text', '')),
                'press_enter': bool(args.get('press_enter', False)), **(xy() if args.get('coordinate') else {})}
    if a == 'key':
        k = args.get('keys') or args.get('text') or args.get('key') or ''
        return {'action_type': 'key', 'keys': '+'.join(k) if isinstance(k, list) else str(k)}
    if a == 'scroll':
        d = args.get('direction', 'down')
        return {'action_type': 'scroll', 'direction': d if d in ('up', 'down') else 'down',
                **(xy() if args.get('coordinate') else {})}
    if a == 'select':
        return {'action_type': 'select', 'text': str(args.get('text', '')), **xy()}
    if a == 'go_back':
        return {'action_type': 'go_back'}
    if a == 'goto':
        return {'action_type': 'goto', 'url': str(args.get('url') or args.get('text') or '')}
    if a == 'wait':
        return {'action_type': 'wait', 'time': min(float(args.get('time', 2)), 10)}
    if a == 'answer':
        return {'action_type': 'answer', 'text': str(args.get('text', ''))}
    if a == 'terminate':
        return None
    raise ValueError(f'unknown action {a!r}')

WEB = ActionSpace('browser_use', BROWSER_USE, to_web_action,
                  preamble='You operate a web browser to complete a task on one web site. When the task has input '
                           'images, they are shown in a panel on the right of the screenshot (not part of the page).')

@lru_cache(maxsize=None)
def _vwa_tasks() -> dict:
    return {t['task_id']: t for t in json.loads(VWA_CONFIGS.read_text())}

@lru_cache(maxsize=None)
def _wav_tasks() -> dict:
    return {t['task_id']: t for t in json.loads(WAV_DATASET.read_text())}

def task_site(template: str) -> str:
    src, tid = template.split('/')
    if src == 'vwa_shopping':
        return 'shopping'
    return _wav_tasks()[int(tid)]['sites'][0]

def make_task(template: str, seed: int = 0) -> Task:
    src, tid = template.split('/')
    tid = int(tid)
    if src == 'vwa_shopping':
        c = _vwa_tasks()[tid]
        images = c.get('image') or []
        images = [images] if isinstance(images, str) else images
        goal = c['intent']
        meta = {'source': 'vwa', 'task_id': tid, 'site': 'shopping', 'eval_types': c['eval']['eval_types'],
                'images': images, 'intent_template_id': c['intent_template_id']}
        domain = 'vwa_shopping'
    elif src == 'webarena':
        c = _wav_tasks()[tid]
        site = c['sites'][0]
        goal = f"{c['intent']}\n{WAV_RESPONSE}"
        meta = {'source': 'wav', 'task_id': tid, 'site': site, 'eval_types': [e['evaluator'] for e in c['eval']],
                'images': [], 'intent_template_id': c['intent_template_id']}
        domain = SITE_DOMAIN[site]
    else:
        raise ValueError(f'unknown web task {template!r}')
    ph = hashlib.sha1(json.dumps([template, c['intent'], c['eval']], sort_keys=True).encode()).hexdigest()[:16]
    return Task(domain=domain, template=template, seed=seed, goal=goal, param_hash=ph, step_budget=STEP_BUDGET,
                key=template, meta=meta)

def split_items(split_name: str) -> list[tuple[str, int]]:
    s = json.loads(SPLITS.read_text())
    if split_name.startswith('ood_'):
        return [(f"webarena/{t['task_id']}", 0) for t in s['ood_test'][split_name[4:]]]
    key = {'train': 'train_pool'}.get(split_name, split_name)
    return [(f"vwa_shopping/{t['task_id']}", 0) for t in s[key]['tasks']]

class WebEnv:
    def __init__(self, base_url: str, site: str = 'shopping', timeout: float = 900.0):
        self.base = base_url.rstrip('/')
        self.site, self.domain = site, SITE_DOMAIN[site]
        self.timeout = timeout
        self.last_score: dict = {}

    def _call(self, path: str, body: dict | None = None) -> dict:
        r = requests.post(self.base + path, json=body or {}, timeout=self.timeout)
        if r.status_code != 200:
            try:
                msg = r.json().get('error', r.text)
            except ValueError:
                msg = r.text
            raise RuntimeError(f'web server {self.base}{path}: {msg}')
        return r.json()

    def status(self) -> dict:
        return requests.get(self.base + '/health', timeout=30).json()

    def healthy(self) -> bool:
        try:
            return bool(self._call('/healthy').get('ok'))
        except Exception:
            return False

    def instantiate(self, template: str, seed: int = 0) -> Task:
        t = make_task(template, seed)
        if t.meta['site'] != self.site:
            raise ValueError(f'{template} runs on {t.meta["site"]}, this env serves {self.site}')
        return t

    def start(self, task: Task) -> None:
        self.last_score = {}
        self._call('/start', {'source': task.meta['source'], 'task_id': task.meta['task_id']})

    def score(self, task: Task) -> float:
        self.last_score = self._call('/score')
        return float(self.last_score['score'])

    def finish(self, task: Task) -> None:
        self._call('/finish')

    def screen(self, with_elements: bool = False) -> Screen:
        d = self._call('/screen', {'with_elements': with_elements})
        img = Image.open(io.BytesIO(base64.b64decode(d['png']))).convert('RGB')
        u = urlparse(d['url'])
        path = u.path + (f'?{u.query}' if u.query else '')
        return Screen(image=img, context=d['kind'], text=f"Page: {d['title']} | URL: {path}",
                      elements=d.get('elements', []))

    def act(self, action: dict) -> None:
        self._call('/act', action)

    def answer(self, text: str) -> None:
        self._call('/answer', {'text': text})

def pool(n: int, site: str = 'shopping', first: int = 0, host: str = 'localhost') -> list[WebEnv]:
    return [WebEnv(f'http://{host}:{SERVER_PORT[site] + i}', site) for i in range(first, first + n)]

def wait_ready(envs: list[WebEnv], timeout: float = 900) -> list[WebEnv]:
    t0, ready = time.time(), []
    while time.time() - t0 < timeout:
        ready = [e for e in envs if e.healthy()]
        if len(ready) == len(envs):
            break
        time.sleep(10)
    return ready
