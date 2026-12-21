from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import random
import re
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
import warnings

warnings.filterwarnings('ignore')

import numpy as np
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG = os.path.join(ROOT, 'third_party/BALROG/balrog/config/config.yaml')

DEFAULT_TASK = {'crafter': 'crafter', 'babaisai': 'env/goto_win', 'minihack': 'MiniHack-Corridor-R3-v0'}

def balrog_config(seed=None):
    cfg = OmegaConf.load(CONFIG)
    cfg.agent.max_image_history = 1
    cfg.envs.crafter_kwargs.seed = seed
    return cfg

def clean_instruction(text: str) -> str:
    text = text.replace('In a moment I will present a history of actions and observations from the game.', '')
    text = re.sub(r'\n*PLAY!\s*$', '', text.strip())
    return re.sub(r'\n{3,}', '\n\n', text).strip()

def baba_layout_hash(task: str, seed: int) -> str:
    import baba
    env = baba.make(task)
    env.reset(seed=seed)
    return f'{task}:' + hashlib.md5(np.asarray(env.unwrapped.grid.encode()).tobytes()).hexdigest()[:16]

def seed_hash(template: str, seed: int) -> str:
    return f'{template}:' + hashlib.md5(f'{template}:{seed}'.encode()).hexdigest()[:16]

def seed_globals(seed: int):
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)

class Game:
    domain = ''

    def __init__(self):
        self.env, self.template, self.seed = None, None, None
        self.obs, self.done, self.reason, self.note, self.steps = None, False, '', '', 0

    def make(self, template, seed):
        raise NotImplementedError

    def goal(self, template) -> str:
        raise NotImplementedError

    def param_hash(self, template, seed) -> str:
        return seed_hash(template, seed)

    def context(self) -> str:
        raise NotImplementedError

    def end_reason(self, reward, terminated, truncated) -> str:
        return 'the game ended'

    def max_steps(self, template) -> int:
        raise NotImplementedError

    def progression(self) -> float:
        return float(self.stats().get('progression', 0.0) or 0.0)

    def stats(self) -> dict:
        return dict(self.env.get_stats()) if self.env is not None else {}

    def lang_actions(self) -> list[str]:
        return list(self.env.env.language_action_space)

    def default_action(self) -> str:
        return self.env.env.default_action

    def start(self, template, seed):
        self.make(template, seed)
        self.template, self.seed = template, seed
        self.done, self.reason, self.note, self.steps = False, '', '', 0

    def act(self, action: str) -> dict:
        if self.done:
            return {'done': True, 'reward': 0.0, 'ignored': True}
        self.note = ''
        if action not in self.lang_actions():
            self.note = (f'Your previous action "{action}" is not a valid action in this game. '
                         f'Defaulted to action: {self.default_action()}. Valid actions: {", ".join(self.lang_actions())}.')
            action = self.default_action()
        obs, reward, term, trunc, info = self.env.step(action)
        self.obs, self.steps = obs, self.steps + 1
        self.after_step(reward, term, trunc)
        if term or trunc:
            self.done, self.reason = True, self.end_reason(reward, term, trunc)
        return {'done': self.done, 'reward': float(reward)}

    def after_step(self, reward, term, trunc):
        pass

    def image(self):
        return self.obs['image']

    def screen(self, manual: bool) -> dict:
        buf = io.BytesIO()
        self.image().save(buf, format='PNG')
        t = self.obs['text']
        parts = []
        if self.done:
            parts.append(f'GAME OVER: {self.reason}. The episode has ended and actions have no effect any more: '
                         f'call terminate.')
        if self.note:
            parts.append(self.note)
        parts += [x.strip() for x in (t.get('short_term_context'), t.get('long_term_context')) if x and x.strip()]
        if manual:
            parts.append('Game manual:\n' + clean_instruction(self.env.get_instruction_prompt()))
        return {'image': base64.b64encode(buf.getvalue()).decode(), 'text': '\n\n'.join(parts),
                'context': 'game over' if self.done else self.context(), 'done': self.done}

class CrafterGame(Game):
    domain = 'crafter'

    def make(self, template, seed):
        from balrog.environments import make_env
        self.env = make_env('crafter', 'default', balrog_config(seed))
        seed_globals(seed)
        self.obs, _ = self.env.reset()

    def goal(self, template):
        return 'Play Crafter. Your goal is to get as far as possible by completing all the achievements.'

    def max_steps(self, template):
        return int(balrog_config().envs.crafter_kwargs.max_episode_steps)

    def context(self):
        return 'day' if self.env.env.gym_env.env._world.daylight >= 0.5 else 'night'

    def end_reason(self, reward, term, trunc):
        return 'you died' if self.env.env.gym_env.env._player.health <= 0 else "the game's step limit was reached"

class BabaGame(Game):
    domain = 'babaisai'
    _cache: dict = {}

    def make(self, template, seed):
        from balrog.environments import make_env
        if template not in self._cache:
            self._cache[template] = make_env('babaisai', template, balrog_config())
        self.env = self._cache[template]
        seed_globals(seed)
        self.obs = self.wrapper().reset(seed=seed)

    def wrapper(self):
        return self.env.env.gym_env

    def goal(self, template):
        return ('Win this Baba Is You level. Your goal is usually to reach an object defined as WIN, '
                'but this can be changed.')

    def param_hash(self, template, seed):
        return baba_layout_hash(template, seed)

    def max_steps(self, template):
        import baba
        return int(baba.make(template).max_steps)

    def rules(self) -> list[str]:
        return sorted(r for r in self.wrapper().get_ruleset().split('\n') if r)

    def context(self):
        return ', '.join(self.rules()) or 'no rules'

    def after_step(self, reward, term, trunc):
        if 'IS YOU rule was broken' in (self.obs['text'].get('long_term_context') or ''):
            seed_globals(self.seed)
            self.obs = self.wrapper().reset(seed=self.seed)
            self.note = 'No object IS YOU any more, so the level was restarted from the beginning.'

    def end_reason(self, reward, term, trunc):
        if reward > 0:
            return 'you won the level'
        if reward < 0:
            return 'you lost the level'
        return "the game's step limit was reached"

class MiniHackGame(Game):
    domain = 'minihack'
    _cache: dict = {}

    def make(self, template, seed):
        from balrog.environments import make_env
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                pass
        self.env = make_env('minihack', template, balrog_config())
        self.env.env.gym_env.unwrapped.seed(seed, seed, False)
        seed_globals(seed)
        self.obs, _ = self.env.reset()

    def goal(self, template):
        t = template.lower()
        if 'corridor' in t:
            return 'Play MiniHack. Your goal is to explore the level and reach the stairs down.'
        if 'quest' in t:
            return ('Play MiniHack. Your goal is to explore the level, fight monsters, and navigate rooms and '
                    'mazes to ultimately reach the stairs down.')
        if 'boxoban' in t:
            return 'Play Boxoban in MiniHack. Your goal is to push the boulders onto the fountains on the map.'
        return 'Play MiniHack. Your goal is to get as far as possible in the game.'

    def max_steps(self, template):
        return int(balrog_config().envs.minihack_kwargs.max_episode_steps)

    def context(self):
        return self.template.removeprefix('MiniHack-').removesuffix('-v0')

    def image(self, tile: int = 16, min_cols: int = 21):
        img = self.obs['image']
        cols = np.flatnonzero(np.asarray(img).max(axis=(0, 2)) > 0) // tile
        n = img.width // tile
        lo, hi = (int(cols.min()) - 1, int(cols.max()) + 2) if len(cols) else (0, n)
        if hi - lo < min_cols:
            lo -= (min_cols - (hi - lo)) // 2
            hi = lo + min_cols
        lo, hi = max(0, min(lo, n - min_cols)), min(n, max(hi, min_cols))
        return img.crop((lo * tile, 0, hi * tile, img.height))

    def stats(self):
        s = super().stats()
        return {k: (v if isinstance(v, (int, float, str, type(None))) else str(v)) for k, v in s.items()}

    def end_reason(self, reward, term, trunc):
        return 'you reached the goal' if self.progression() >= 1.0 else 'the game ended (death or step limit)'

GAMES = {'crafter': CrafterGame, 'babaisai': BabaGame, 'minihack': MiniHackGame}

def serve(domain: str, port: int, host: str = '127.0.0.1'):
    game = GAMES[domain]()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _route(self, method):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            n = int(self.headers.get('Content-Length') or 0)
            body = json.loads(self.rfile.read(n) or b'{}') if n else {}
            try:
                self._send(200, self.handle_route(method, u.path, q, body))
            except Exception as e:
                self._send(500, {'status': 'error', 'error': f'{type(e).__name__}: {e}'[:500]})

        def handle_route(self, method, path, q, body):
            if path == '/health':
                return {'status': 'success', 'domain': domain, 'pid': os.getpid()}
            if path == '/instantiate':
                t, s = body['template'], int(body['seed'])
                return {'goal': game.goal(t), 'param_hash': game.param_hash(t, s), 'max_steps': game.max_steps(t)}
            if path == '/layout_hash':
                return {'param_hash': game.param_hash(body['template'], int(body['seed']))}
            if path == '/start':
                game.start(body['template'], int(body['seed']))
                return {'status': 'success'}
            if game.obs is None:
                raise RuntimeError('no game started')
            if path == '/screen':
                return game.screen(manual=q.get('manual', '1') != '0')
            if path == '/act':
                return game.act(body['action'])
            if path == '/score':
                return {'score': game.progression(), 'stats': game.stats(), 'steps': game.steps, 'done': game.done}
            if path == '/finish':
                return {'status': 'success'}
            raise KeyError(path)

        def do_GET(self):
            self._route('GET')

        def do_POST(self):
            self._route('POST')

    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    srv = HTTPServer((host, port), Handler)
    t0 = time.time()
    game.start(DEFAULT_TASK[domain], 0)
    print(f'games_server {domain} on {host}:{port} (pid {os.getpid()}, warm-up {time.time() - t0:.1f}s)', flush=True)
    srv.serve_forever()

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', required=True, choices=sorted(GAMES))
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--host', default='127.0.0.1')
    a = ap.parse_args()
    serve(a.domain, a.port, a.host)
