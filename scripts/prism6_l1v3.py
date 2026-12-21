from __future__ import annotations

import json
import math
import os
import threading
from collections import deque

from PIL import Image

TAU = {'androidworld': 0.01, 'osworld': 0.05, 'vwa_shopping': 0.09}
TAU_DEFAULT = 0.05
MAX_CONT = 2
STUCK_N, STUCK_WIN = 3, 6
MISSING_Q = ('You are checking a {where} agent\'s work. Goal: {goal}\n{ans}Looking at the current screen, the task is NOT '
             'complete yet. In one short sentence, state concretely what is still missing or wrong (for example a '
             'field not filled, a change not saved, a wrong item, a wrong or incomplete answer). Reply with that '
             'sentence only.')
NOTE = ('Your own check of the current screen says the task is NOT complete yet. What is still missing or wrong: '
        '{missing} Do not stop now: fix exactly that, then finish the task.')
STUCK_NOTE = ('[Progress check] You have repeated the same action {n} times in your last steps and the task is still '
              'not done. That approach is not working: do something different (another element, scroll, go back, '
              'another menu or route).')
_lock = threading.Lock()

def _b64(img: Image.Image) -> str:
    import base64
    import io
    b = io.BytesIO()
    img.save(b, format='PNG')
    return base64.b64encode(b.getvalue()).decode()

def tau(domain: str) -> float:
    return float(os.environ.get(f'PRISM_L1_TAU_{domain.upper()}', TAU.get(domain, TAU_DEFAULT)))

def _msgs(env, text: str) -> list:
    img = env.screen(with_elements=False).image.convert('RGB')
    img.thumbnail((768, 768))
    return [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + _b64(img)}},
                                         {'type': 'text', 'text': text}]}]

def ask(executor, env, goal: str, answer: str | None, sample: bool) -> tuple[float, str]:
    from rsigui.certo.verifier import SELF_Q, SELF_WHERE
    dom = getattr(env, 'domain', 'androidworld')
    ans = f'The agent submitted this answer: {str(answer)[:300]}\n' if answer else ''
    q = SELF_Q.format(where=SELF_WHERE.get(dom, 'GUI'), goal=goal[:600], ans=ans)
    r = executor.client.chat.completions.create(
        model=executor.model, messages=_msgs(env, q), max_tokens=1, temperature=1.0 if sample else 0.0,
        logprobs=True, top_logprobs=20, extra_body={'chat_template_kwargs': {'enable_thinking': False}})
    c = r.choices[0]
    p = None
    try:
        top = c.logprobs.content[0].top_logprobs
        py = sum(math.exp(t.logprob) for t in top if t.token.strip().lower() == 'yes')
        pn = sum(math.exp(t.logprob) for t in top if t.token.strip().lower() == 'no')
        p = py / (py + pn) if py + pn > 0 else None
    except (AttributeError, IndexError, TypeError):
        pass
    said = 'yes' if (c.message.content or '').strip().lower().startswith('yes') else 'no'
    return (p if p is not None else (0.95 if said == 'yes' else 0.05)), said

def missing(executor, env, goal: str, answer: str | None, sample: bool) -> str:
    from rsigui.certo.verifier import SELF_WHERE
    dom = getattr(env, 'domain', 'androidworld')
    ans = f'The agent submitted this answer: {str(answer)[:300]}\n' if answer else ''
    q = MISSING_Q.format(where=SELF_WHERE.get(dom, 'GUI'), goal=goal[:600], ans=ans)
    r = executor.client.chat.completions.create(
        model=executor.model, messages=_msgs(env, q), max_tokens=60, temperature=1.0 if sample else 0.0,
        extra_body={'chat_template_kwargs': {'enable_thinking': False}})
    return ' '.join((r.choices[0].message.content or '').split())[:300]

def install(should, training: bool, tau_fn=None) -> None:
    from rsigui.agent import executor as X
    if getattr(X.GUIExecutor.run, '_l1', False):
        return
    orig = X.GUIExecutor.run
    shadow = os.environ.get('PRISM_L1_SHADOW') == '1'
    tf = tau_fn or (lambda ex, d: tau(d))

    def run(self, env, goal, max_steps, procedure=None, skill_id=None, prior=None, sampling=None, seed_key=None):
        rep = orig(self, env, goal, max_steps, procedure, skill_id, prior, sampling, seed_key)
        if not should(self):
            return rep
        dom = getattr(env, 'domain', 'androidworld')
        loc = getattr(self, '_local', None)
        rec_dir, rec_i = (getattr(loc, 'dir', None), getattr(loc, 'i', 0)) if (training and loc is not None) \
            else (None, 0)
        t = tf(self, dom)
        rows = []
        for i in range(MAX_CONT + 1):
            if not (rep.status == 'success' or rep.answer is not None):
                break
            cur_i = getattr(loc, 'i', 0) if rec_dir is not None else 0
            try:
                if rec_dir is not None:
                    cdir = rec_dir / ('check' if i == 0 else f'check{i}')
                    cdir.mkdir(exist_ok=True)
                    loc.dir, loc.i = cdir, 0
                p, said = ask(self, env, goal, rep.answer, sample=training)
            except Exception as e:
                print(f'[l1v3] check failed: {e!r}'[:200], flush=True)
                break
            finally:
                if rec_dir is not None:
                    loc.dir, loc.i = rec_dir, cur_i
            left = max_steps - len(rep.steps)
            cont = bool(p < t and left > 0 and i < MAX_CONT and not shadow)
            row = {'goal': goal[:200], 'seed_key': seed_key, 'domain': dom, 'k': i, 'p_yes': round(p, 4),
                   'said': said, 'tau': t, 'steps': len(rep.steps), 'left': left, 'answer': rep.answer,
                   'continued': cont}
            rows.append(row)
            if not cont:
                break
            cur_i = getattr(loc, 'i', 0) if rec_dir is not None else 0
            try:
                if rec_dir is not None:
                    (rec_dir / f'check_miss{i}').mkdir(exist_ok=True)
                    loc.dir, loc.i = rec_dir / f'check_miss{i}', 0
                miss = missing(self, env, goal, rep.answer, sample=training)
            except Exception as e:
                miss = 'unknown - re-check every requirement of the goal.'
                print(f'[l1v3] missing failed: {e!r}'[:200], flush=True)
            finally:
                if rec_dir is not None:
                    loc.dir, loc.i = rec_dir, cur_i
            row['missing'] = miss
            hist = list(prior or []) + [st.summary for st in rep.steps]
            proc = ((procedure.strip() + '\n') if procedure else '') + NOTE.format(missing=miss)
            rep2 = orig(self, env, goal, left, proc, skill_id, hist, sampling, seed_key)
            rep.steps += rep2.steps
            rep.status = rep2.status
            rep.answer = rep2.answer if rep2.answer is not None else rep.answer
            rep.tokens_in += rep2.tokens_in
            rep.tokens_out += rep2.tokens_out
            rep.wall_sec += rep2.wall_sec
            row.update(after_status=rep.status, after_steps=len(rep.steps))
        if rows and rec_dir is not None:
            (rec_dir / 'check' / 'check.json').write_text(json.dumps({**rows[0], 'n_checks': len(rows),
                                                                       'n_cont': sum(r['continued'] for r in rows)}))
        elif rows and os.environ.get('PRISM_L1_LOG'):
            with _lock, open(os.environ['PRISM_L1_LOG'], 'a') as f:
                for r in rows:
                    f.write(json.dumps(r) + '\n')
        return rep
    run._l1 = True
    X.GUIExecutor.run = run

class StuckEnv:

    def __init__(self, env, log: str | None = None, key: str = ''):
        self._env, self._acts, self._note, self._log, self._key = env, deque(maxlen=STUCK_WIN), None, log, key

    def __getattr__(self, name):
        return getattr(self._env, name)

    def act(self, a):
        k = repr(a)
        self._acts.append(k)
        n = sum(1 for x in self._acts if x == k)
        if n >= STUCK_N:
            self._note = STUCK_NOTE.format(n=n)
            self._acts.clear()
            if self._log:
                with _lock, open(self._log, 'a') as f:
                    f.write(json.dumps({'key': self._key, 'action': k[:200], 'n': n}) + '\n')
        return self._env.act(a)

    def screen(self, *a, **k):
        s = self._env.screen(*a, **k)
        if self._note:
            s.text = ((s.text + '\n') if s.text else '') + self._note
            self._note = None
        return s
