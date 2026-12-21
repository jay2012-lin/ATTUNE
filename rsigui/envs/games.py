from __future__ import annotations

import base64
import hashlib
import io
import json
import random
from functools import lru_cache
from pathlib import Path

import requests
from PIL import Image

from rsigui.agent.executor import ActionSpace
from rsigui.envs.androidworld import wait_ready
from rsigui.envs.base import Screen, Task

ROOT = Path(__file__).resolve().parents[2]

CRAFTER_STEPS = 300
BABA_STEPS = 100
MINIHACK_STEPS = 100
BALROG_MAX_STEPS = {'crafter': 2000, 'babaisai': 100, 'minihack': 100}

BASE_PORT = {'crafter': 16000, 'babaisai': 16050, 'minihack': 16100}
IMAGE_TARGET = 768

CRAFTER_ACTIONS = ['Noop', 'Move West', 'Move East', 'Move North', 'Move South', 'Do', 'Sleep', 'Place Stone',
                   'Place Table', 'Place Furnace', 'Place Plant', 'Make Wood Pickaxe', 'Make Stone Pickaxe',
                   'Make Iron Pickaxe', 'Make Wood Sword', 'Make Stone Sword', 'Make Iron Sword']
BABA_ACTIONS = ['idle', 'up', 'right', 'down', 'left']
MINIHACK_ACTIONS = ['north', 'east', 'south', 'west', 'northeast', 'southeast', 'southwest', 'northwest',
                    'far north', 'far east', 'far south', 'far west', 'far northeast', 'far southeast',
                    'far southwest', 'far northwest', 'up', 'down', 'wait', 'more', 'apply', 'close', 'open', 'eat',
                    'force', 'kick', 'loot', 'pickup', 'pray', 'puton', 'quaff', 'search', 'zap']

def game_space(name: str, actions: list[str], game: str, preamble: str) -> ActionSpace:
    tool = {"type": "function", "function": {
        "name": name,
        "description": f"Take one action in {game}. The game manual in the observation describes each action.",
        "parameters": {"type": "object", "required": ["action"], "properties": {
            "action": {"type": "string", "enum": actions + ['terminate'],
                       "description": "the game action; terminate: stop (only when the game is over)."},
            "status": {"type": "string", "enum": ["success", "failure"]}}}}}

    def to_action(args: dict, width: int, height: int) -> dict | None:
        a = args.get('action')
        if a == 'terminate':
            return None
        if not isinstance(a, str) or not a:
            raise ValueError(f'no action in {args!r}')
        return {'action': a}

    return ActionSpace(name, tool, to_action, preamble)

_KEEP = 'The game does not end when a sub-goal is reached: keep playing until the step budget runs out, ' \
        'and use terminate only when the observation says GAME OVER.'
CRAFTER_SPACE = game_space(
    'crafter_action', CRAFTER_ACTIONS, 'Crafter',
    'You play Crafter, a top-down 2D survival game (the bottom of the image shows health, food, drink, energy '
    'and inventory). Each tool call is one game action. ' + _KEEP)
BABA_SPACE = game_space(
    'baba_action', BABA_ACTIONS, 'Baba Is AI',
    'You play Baba Is AI, a grid puzzle where rules are text blocks (e.g. BABA IS YOU, DOOR IS WIN) that you '
    'change by pushing them. Each tool call moves the object that IS YOU one cell (idle: wait). '
    'Use terminate only when the observation says GAME OVER.')
MINIHACK_SPACE = game_space(
    'minihack_action', MINIHACK_ACTIONS, 'MiniHack',
    'You play MiniHack, a NetHack level shown as tiles (you are the hero). Each tool call is one game command. '
    'Use terminate only when the observation says GAME OVER.')
ACTION_SPACES = {'crafter': CRAFTER_SPACE, 'babaisai': BABA_SPACE, 'minihack': MINIHACK_SPACE}

def upscale(img: Image.Image, target: int = IMAGE_TARGET) -> Image.Image:
    k = max(1, round(target / max(img.size)))
    return img if k == 1 else img.resize((img.width * k, img.height * k), Image.NEAREST)

class GameEnv:
    domain = ''
    default_template = ''
    default_budget = 100

    def __init__(self, base_url: str, step_budget: int | None = None, manual: bool = True, timeout: float = 120.0):
        self.base = base_url.rstrip('/')
        self.step_budget = step_budget or self.default_budget
        self.manual, self.timeout = manual, timeout
        self.done = False

    def _get(self, path: str, **params) -> dict:
        r = requests.get(self.base + path, params=params, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, body=None) -> dict:
        r = requests.post(self.base + path, json=body or {}, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def healthy(self) -> bool:
        try:
            if self._get('/health').get('status') != 'success':
                return False
            self._post('/start', {'template': self.default_template, 'seed': 0})
            self._get('/screen', manual=0)
            return True
        except Exception:
            return False

    def instantiate(self, template: str, seed: int, step_budget: int | None = None) -> Task:
        d = self._post('/instantiate', {'template': template, 'seed': int(seed)})
        return Task(domain=self.domain, template=template, seed=int(seed), goal=d['goal'],
                    param_hash=d['param_hash'], step_budget=step_budget or self.step_budget,
                    key=f'{template}:{seed}', meta={'balrog_max_steps': d['max_steps']})

    def start(self, task: Task) -> None:
        self._post('/start', {'template': task.template, 'seed': task.seed})
        self.done = False

    def score(self, task: Task) -> float:
        return float(self._get('/score')['score'])

    def stats(self) -> dict:
        return self._get('/score')

    def finish(self, task: Task) -> None:
        self._post('/finish')

    def layout_hash(self, template: str, seed: int) -> str:
        return self._post('/layout_hash', {'template': template, 'seed': int(seed)})['param_hash']

    def screen(self, with_elements: bool = False) -> Screen:
        d = self._get('/screen', manual=int(self.manual))
        self.done = d['done']
        img = Image.open(io.BytesIO(base64.b64decode(d['image']))).convert('RGB')
        return Screen(image=upscale(img), context=d['context'], text=d['text'])

    def act(self, action: dict) -> None:
        self.done = self._post('/act', {'action': action['action']})['done']

    def answer(self, text: str) -> None:
        pass

class CrafterEnv(GameEnv):
    domain = 'crafter'
    default_template = 'crafter'
    default_budget = CRAFTER_STEPS

class BabaEnv(GameEnv):
    domain = 'babaisai'
    default_template = 'env/goto_win'
    default_budget = BABA_STEPS

class MiniHackEnv(GameEnv):
    domain = 'minihack'
    default_template = 'MiniHack-Corridor-R3-v0'
    default_budget = MINIHACK_STEPS

ENV_CLASSES = {'crafter': CrafterEnv, 'babaisai': BabaEnv, 'minihack': MiniHackEnv}

def pool(n: int, domain: str, base_port: int | None = None, host: str = 'localhost', **kw) -> list[GameEnv]:
    base = BASE_PORT[domain] if base_port is None else base_port
    return [ENV_CLASSES[domain](f'http://{host}:{base + i}', **kw) for i in range(n)]

@lru_cache(maxsize=1)
def _splits() -> dict:
    return json.loads((ROOT / 'splits/balrog.json').read_text())

@lru_cache(maxsize=1)
def baba_blocklist() -> frozenset:
    return frozenset(json.loads((ROOT / 'splits/baba_eval_layout_hashes.json').read_text()))

def split_items(split_name: str, domain: str) -> list[tuple[str, int]]:
    d = _splits()[split_name][domain]
    if isinstance(d, list):
        return [(domain, int(s)) for s in d]
    return [(t, int(s)) for t, seeds in d.items() for s in seeds]

def seed_hash(template: str, seed: int) -> str:
    return f'{template}:' + hashlib.md5(f'{template}:{seed}'.encode()).hexdigest()[:16]

def train_sampler(domain: str, rng: random.Random, env: GameEnv | None = None) -> tuple[str, int]:
    tp = _splits()['train_pool'][domain]
    lo, hi = tp['seed_range']
    if domain == 'crafter':
        return 'crafter', rng.randrange(lo, hi)
    if domain != 'babaisai':
        raise ValueError(f'no training pool for {domain}')
    blocked = baba_blocklist()
    while True:
        t, s = rng.choice(tp['tasks']), rng.randrange(lo, hi)
        if _baba_hash(t, s, env) not in blocked:
            return t, s

def _baba_hash(template: str, seed: int, env: GameEnv | None) -> str:
    if env is not None:
        return env.layout_hash(template, seed)
    import sys
    sys.path.insert(0, str(ROOT / 'scripts'))
    from baba_layout_blocklist import layout_hash
    return layout_hash(template, seed)
