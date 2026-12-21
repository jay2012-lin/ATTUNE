from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

from openai import OpenAI
from PIL import Image

from rsigui.agent.executor import _b64, downscale
from rsigui.certo.stats import conformal_threshold, gate_selectivity

GOAL_Q = ('You are checking whether a {where} task is complete.\nTask: {goal}\n'
          'Look only at the current screen{obs}. Is the task fully accomplished right now (every part of it, and the '
          'result is visible or saved)? Answer with exactly one word: Yes or No.')
PRED_Q = ('Look only at the current screen{obs}.\nStatement: {pred}\n'
          'Is this statement true right now? Answer with exactly one word: Yes or No.')
_YES = ('yes', 'Yes', 'YES', ' yes', ' Yes')
_NO = ('no', 'No', 'NO', ' no', ' No')

class ProgressVerifier:
    def __init__(self, base_url: str, model: str, image_side: int = 768, timeout: float = 120):
        self.client = OpenAI(base_url=base_url, api_key='EMPTY', timeout=timeout)
        self.model, self.image_side = model, image_side
        self.calls = 0
        self._lock = threading.Lock()

    def _ask(self, image: Image.Image, question: str) -> float:
        msgs = [{'role': 'user', 'content': [
            {'type': 'text', 'text': question},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + _b64(downscale(image, self.image_side))}}]}]
        with self._lock:
            self.calls += 1
        r = self.client.chat.completions.create(
            model=self.model, messages=msgs, max_tokens=1, temperature=0.0, logprobs=True, top_logprobs=10,
            extra_body={'chat_template_kwargs': {'enable_thinking': False}})
        c = r.choices[0]
        try:
            top = c.logprobs.content[0].top_logprobs
            py = sum(math.exp(t.logprob) for t in top if t.token in _YES)
            pn = sum(math.exp(t.logprob) for t in top if t.token in _NO)
            if py + pn > 0:
                return py / (py + pn)
        except (AttributeError, IndexError, TypeError):
            pass
        txt = (c.message.content or '').strip().lower()
        return 0.95 if txt.startswith('yes') else 0.05

    @staticmethod
    def _obs(text: str | None) -> str:
        return '' if not text else f' (and this text observation: {text[:1200]})'

    def goal_score(self, image: Image.Image, goal: str, text: str | None = None, where: str = 'GUI') -> float:
        return self._ask(image, GOAL_Q.format(goal=goal, obs=self._obs(text), where=where))

    def predicate_scores(self, image: Image.Image, preds: list[str], text: str | None = None) -> list[float]:
        return [self._ask(image, PRED_Q.format(pred=p, obs=self._obs(text))) for p in preds]

class Calibrator:

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else None
        self.rows: list[dict] = []
        if self.path and self.path.exists():
            self.rows = [json.loads(x) for x in open(self.path)]
        self._lock = threading.Lock()

    def add(self, family: str, score: float, ok: bool, where: str = '') -> None:
        row = {'family': family, 'score': float(score), 'ok': bool(ok), 'where': where, 't': time.time()}
        with self._lock:
            self.rows.append(row)
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, 'a') as f:
                    f.write(json.dumps(row) + '\n')

    def threshold(self, family: str, alpha: float, min_selectivity: float = 0.7) -> dict:
        neg = [r['score'] for r in self.rows if r['family'] == family and not r['ok']]
        pos = [r['score'] for r in self.rows if r['family'] == family and r['ok']]
        tau = conformal_threshold(neg, alpha)
        sel = gate_selectivity(pos, tau)
        on = tau is not None and len(pos) >= 5 and sel >= min_selectivity
        return {'family': family, 'tau': tau if on else None, 'tau_raw': tau, 'alpha': alpha, 'n_neg': len(neg),
                'n_pos': len(pos), 'selectivity': round(sel, 3), 'gate': on}

SELF_Q = ('You are checking whether a {where} task is complete.\nTask: {goal}\n{ans}'
          'Look only at the current screen. Is the task fully accomplished right now (every part of it, and the result is '
          'visible or saved)? Answer with exactly one word: Yes or No.')
SELF_WHERE = {'androidworld': 'phone', 'mobileworld': 'phone', 'osworld': 'computer desktop',
              'vwa_shopping': 'web shopping', 'webarena_shopping_admin': 'web shop admin', 'webarena_reddit': 'web forum'}

class SelfModelVerifier(ProgressVerifier):

    def __init__(self, base_url: str, model: str = 'self-verifier', image_side: int = 768, timeout: float = 120):
        super().__init__(base_url, model, image_side, timeout)

    def _ask_first(self, image: Image.Image, question: str) -> float:
        img = image.convert('RGB')
        img.thumbnail((self.image_side, self.image_side))
        msgs = [{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + _b64(img)}},
            {'type': 'text', 'text': question}]}]
        with self._lock:
            self.calls += 1
        r = self.client.chat.completions.create(
            model=self.model, messages=msgs, max_tokens=1, temperature=0.0, logprobs=True, top_logprobs=20,
            extra_body={'chat_template_kwargs': {'enable_thinking': False}})
        c = r.choices[0]
        try:
            top = c.logprobs.content[0].top_logprobs
            py = sum(math.exp(t.logprob) for t in top if t.token.strip().lower() == 'yes')
            pn = sum(math.exp(t.logprob) for t in top if t.token.strip().lower() == 'no')
            if py + pn > 0:
                return py / (py + pn)
        except (AttributeError, IndexError, TypeError):
            pass
        return 0.95 if (c.message.content or '').strip().lower().startswith('yes') else 0.05

    def goal_score(self, image: Image.Image, goal: str, text: str | None = None, where: str = 'GUI',
                   domain: str | None = None, answer: str | None = None) -> float:
        ans = f'The agent submitted this answer: {str(answer)[:300]}\n' if answer else ''
        w = SELF_WHERE.get(domain or '', where)
        return self._ask_first(image, SELF_Q.format(where=w, goal=goal[:600], ans=ans))
