from __future__ import annotations

import io
import json
import re
import time
from functools import lru_cache
from hashlib import sha1
from pathlib import Path

import requests
from PIL import Image

from rsigui.agent.executor import ActionSpace
from rsigui.envs.base import Screen, Task

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / 'third_party' / 'OSWorld' / 'evaluation_examples' / 'examples'
SPLITS = ROOT / 'splits' / 'osworld.json'
GENERATED = ROOT / 'splits' / 'osworld_generated.json'
STEP_BUDGET = 30
BASE_PORT = 18000

WINDOW_APPS = {
    'google-chrome': 'chrome', 'libreoffice-calc': 'libreoffice_calc', 'libreoffice-writer': 'libreoffice_writer',
    'libreoffice-impress': 'libreoffice_impress', 'libreoffice-startcenter': 'libreoffice', 'soffice': 'libreoffice',
    'thunderbird': 'thunderbird', 'gnome-terminal-server': 'terminal', 'org.gnome.nautilus': 'files',
    'gedit': 'gedit', 'code': 'vs_code', 'gimp': 'gimp', 'vlc': 'vlc', 'gnome-control-center': 'settings',
    'gnome-shell': 'desktop', 'desktop': 'desktop'}
INFEASIBLE = re.compile(r'\b(infeasible|not (?:be )?(?:possible|feasible)|impossible|cannot be (?:done|completed)|'
                        r'unable to (?:complete|do))\b', re.I)

@lru_cache(maxsize=1)
def _generated() -> dict:
    return {t['id']: t for t in json.loads(GENERATED.read_text())['tasks']} if GENERATED.exists() else {}

@lru_cache(maxsize=1)
def _original_apps() -> dict:
    s = json.loads(SPLITS.read_text())
    return {it['id']: it['app'] for k in ('iid_eval', 'val', 'ood_unseen_app', 'ood_multi_apps') for it in s[k]}

def load_task_config(task_id: str) -> tuple[dict, str]:
    if task_id in _generated():
        t = _generated()[task_id]
        return t, t['snapshot']
    app = _original_apps().get(task_id)
    if app is None:
        raise KeyError(f'unknown OSWorld task {task_id}')
    return json.loads((EXAMPLES / app / f'{task_id}.json').read_text()), app

def split_items(split_name: str) -> list[tuple[str, int]]:
    if split_name in ('generated', 'train'):
        return [(t, 0) for t in sorted(_generated())]
    return [(it['id'], 0) for it in json.loads(SPLITS.read_text())[split_name]]

class OSWorldEnv:
    domain = 'osworld'

    def __init__(self, base_url: str, timeout: float = 900.0):
        self.base = base_url.rstrip('/')
        self.timeout = timeout
        self._app = None

    def _get(self, path: str):
        r = requests.get(self.base + path, timeout=self.timeout)
        r.raise_for_status()
        return r

    def _post(self, path: str, body=None) -> dict:
        r = requests.post(self.base + path, json=body if body is not None else {}, timeout=self.timeout)
        if r.status_code >= 400:
            raise RuntimeError(f'{self.base}{path}: {r.status_code} {r.text[:500]}')
        return r.json()

    def healthy(self) -> bool:
        try:
            h = self._get('/health').json()
            return h.get('domain') == 'osworld' and h.get('status') == 'ok' and self._post('/reset')['status'] == 'ok'
        except Exception:
            return False

    def instantiate(self, template: str, seed: int = 0) -> Task:
        cfg, app = load_task_config(template)
        h = sha1(json.dumps({k: cfg.get(k) for k in ('instruction', 'config', 'evaluator')},
                            sort_keys=True).encode()).hexdigest()[:16]
        return Task(domain=self.domain, template=template, seed=seed, goal=cfg['instruction'], param_hash=h,
                    step_budget=STEP_BUDGET, key=f'{template}:{seed}',
                    meta={'app': app, 'config': cfg, 'generated': template in _generated(),
                          'checker': cfg.get('checker', 'osworld')})

    def start(self, task: Task) -> None:
        self._app = task.meta['app']
        self._post('/start', task.meta['config'])

    def score(self, task: Task) -> float:
        return float(self._post('/score')['score'])

    def finish(self, task: Task) -> None:
        self._app = None
        self._post('/finish')

    def screen(self, with_elements: bool = False) -> Screen:
        img = Image.open(io.BytesIO(self._get('/screenshot').content)).convert('RGB')
        try:
            w = self._get('/window').json()
            ctx = WINDOW_APPS.get(w['wm_class'].lower(), w['wm_class'].lower() or 'desktop')
        except Exception:
            ctx = self._app
        return Screen(image=img, context=ctx)

    def act(self, action: dict) -> None:
        if action.get('action_type') == 'answer':
            return self.answer(action.get('text', ''))
        self._post('/act', action)

    def answer(self, text: str) -> None:
        if INFEASIBLE.search(text or ''):
            self._post('/act', {'action_type': 'FAIL'})

    def execute(self, command, shell: bool = False) -> dict:
        return self._post('/exec', {'command': command, 'shell': shell})

def wait_ready(envs: list[OSWorldEnv], timeout: float = 900) -> list[OSWorldEnv]:
    t0 = time.time()
    ready: list[OSWorldEnv] = []
    while time.time() - t0 < timeout:
        ready = [e for e in envs if e.healthy()]
        if len(ready) == len(envs):
            break
        time.sleep(10)
    return ready

def pool(n: int, base_port: int = BASE_PORT, host: str = 'localhost') -> list[OSWorldEnv]:
    return [OSWorldEnv(f'http://{host}:{base_port + i}') for i in range(n)]

COMPUTER_USE = {
    "type": "function", "function": {
        "name": "computer_use",
        "description": "Use a mouse and keyboard to interact with an Ubuntu desktop computer.\n"
                       "* The screen's resolution is 999x999.\n"
                       "* Some applications take time to start or process actions; wait and check the next "
                       "screenshot if nothing seems to happen.\n"
                       "* Click buttons, links and icons at the centre of the element.",
        "parameters": {"type": "object", "required": ["action"], "properties": {
            "action": {"type": "string", "enum": ["left_click", "double_click", "triple_click", "right_click",
                                                  "middle_click", "mouse_move", "left_click_drag", "type", "key",
                                                  "scroll", "hscroll", "wait", "answer", "terminate"],
                       "description": "left/double/triple/right/middle_click, mouse_move: at coordinate; "
                                      "left_click_drag: drag from the current pointer position (or from "
                                      "coordinate2 if given) to coordinate; type: text at the keyboard focus; "
                                      "key: press keys together, e.g. keys=['ctrl', 's']; scroll/hscroll: "
                                      "wheel at coordinate, pixels > 0 scrolls up/right; wait: time seconds; "
                                      "answer: report information asked for; terminate: end the sub-task."},
            "coordinate": {"type": "array"}, "coordinate2": {"type": "array"},
            "keys": {"type": "array"}, "text": {"type": "string"}, "pixels": {"type": "number"},
            "time": {"type": "number"}, "status": {"type": "string", "enum": ["success", "failure"]}}}}}

KEY_ALIASES = {'control': 'ctrl', 'return': 'enter', 'escape': 'esc', 'super': 'win', 'meta': 'win', 'cmd': 'win',
               'command': 'win', 'windows': 'win', 'arrowup': 'up', 'arrowdown': 'down', 'arrowleft': 'left',
               'arrowright': 'right', 'page_up': 'pageup', 'page_down': 'pagedown', 'pgup': 'pageup',
               'pgdn': 'pagedown', 'del': 'delete', 'bksp': 'backspace', 'spacebar': 'space', ' ': 'space',
               'option': 'alt', 'caps_lock': 'capslock', 'print_screen': 'printscreen'}

def _keys(args: dict) -> list[str]:
    ks = args.get('keys') or args.get('key') or args.get('text') or []
    if isinstance(ks, str):
        ks = re.split(r'\s*\+\s*', ks.strip()) if len(ks.strip()) > 1 else [ks]
    return [KEY_ALIASES.get(str(k).strip().lower(), str(k).strip().lower()) for k in ks if str(k).strip() or k == ' ']

def to_desktop_action(args: dict, width: int, height: int) -> dict | None:
    a = args.get('action')

    def xy(key='coordinate'):
        c = args.get(key) or []
        if len(c) == 4:
            c = [(c[0] + c[2]) / 2, (c[1] + c[3]) / 2]
        x, y = float(c[0]), float(c[1])
        return min(width - 1, max(0, round(x / 999 * width))), min(height - 1, max(0, round(y / 999 * height)))

    def cmd(s: str) -> dict:
        return {'command': s}

    if a in ('left_click', 'click'):
        return cmd('pyautogui.click({}, {})'.format(*xy()))
    if a == 'double_click':
        return cmd('pyautogui.doubleClick({}, {})'.format(*xy()))
    if a == 'triple_click':
        return cmd('pyautogui.tripleClick({}, {})'.format(*xy()))
    if a == 'right_click':
        return cmd('pyautogui.rightClick({}, {})'.format(*xy()))
    if a == 'middle_click':
        return cmd('pyautogui.middleClick({}, {})'.format(*xy()))
    if a == 'mouse_move':
        return cmd('pyautogui.moveTo({}, {})'.format(*xy()))
    if a in ('left_click_drag', 'drag'):
        x, y = xy()
        if args.get('coordinate2'):
            (x0, y0), (x, y) = (xy('coordinate'), xy('coordinate2')) if a == 'drag' else (xy('coordinate2'), (x, y))
            pre = f'pyautogui.moveTo({x0}, {y0}); '
        else:
            pre = ''
        return cmd(pre + f'pyautogui.dragTo({x}, {y}, duration=0.5, button="left")')
    if a == 'type':
        return cmd(f'pyautogui.write({args.get("text", "")!r}, interval=0.02)')
    if a == 'key':
        ks = _keys(args)
        if not ks:
            raise ValueError('key: no keys')
        return cmd(f'pyautogui.press({ks[0]!r})' if len(ks) == 1 else f'pyautogui.hotkey({", ".join(map(repr, ks))})')
    if a in ('scroll', 'hscroll'):
        px = args.get('pixels')
        if px is None:
            d = str(args.get('direction', 'down')).lower()
            px = 5 if d in ('up', 'right') else -5
        px = float(px)
        clicks = int(max(-30, min(30, px / 100 if abs(px) >= 100 else px))) or (1 if px > 0 else -1)
        pre = 'pyautogui.moveTo({}, {}); '.format(*(xy() if args.get('coordinate') else (width // 2, height // 2)))
        return cmd(pre + (f'pyautogui.scroll({clicks})' if a == 'scroll' else f'pyautogui.hscroll({clicks})'))
    if a == 'wait':
        return {'action_type': 'WAIT', 'seconds': min(10.0, float(args.get('time') or 2))}
    if a == 'answer':
        return {'action_type': 'answer', 'text': args.get('text', '')}
    if a == 'terminate':
        return {'action_type': 'FAIL'} if args.get('status') == 'failure' else None
    raise ValueError(f'unknown action {a!r}')

DESKTOP = ActionSpace('computer_use', COMPUTER_USE, to_desktop_action,
                      preamble="You control an Ubuntu 22.04 desktop (GNOME) with a mouse and keyboard. The user's password is "
                               "'password' (for sudo).")
