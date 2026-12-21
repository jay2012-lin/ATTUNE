from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

K = 4
TEMP = 0.7
_lock = threading.Lock()

def _same(a: dict | None, b: dict | None) -> bool:
    if not a or not b or a.get('action') != b.get('action'):
        return False
    if a.get('action') in ('answer', 'terminate'):
        return False
    ca, cb = a.get('coordinate'), b.get('coordinate')
    if isinstance(ca, list) and isinstance(cb, list) and len(ca) == 2 and len(cb) == 2:
        try:
            if abs(float(ca[0]) - float(cb[0])) > 40 or abs(float(ca[1]) - float(cb[1])) > 40:
                return False
        except (TypeError, ValueError):
            return False
    elif (ca is None) != (cb is None):
        return False
    return all(str(a.get(k, '')) == str(b.get(k, '')) for k in ('text', 'direction', 'key', 'keys'))

class _State:
    def __init__(self):
        self.h = None
        self.h_before = None
        self.last = None
        self.pending = None
        self.changed = True

class Env:
    def __init__(self, env, st: _State):
        self._env, self._st = env, st

    def __getattr__(self, name):
        return getattr(self._env, name)

    def screen(self, *a, **k):
        s = self._env.screen(*a, **k)
        try:
            h = hashlib.md5(s.image.convert('L').resize((160, 100)).tobytes()).hexdigest()
        except Exception:
            h = None
        st = self._st
        st.h = h
        if st.h_before is not None:
            st.changed = h != st.h_before
            st.h_before = None
        return s

    def act(self, a):
        st = self._st
        st.last, st.h_before = st.pending, st.h
        return self._env.act(a)

class _Completions:
    def __init__(self, orig, st: _State, log: Path | None, key: str):
        self._orig, self._st, self._log, self._key = orig, st, log, key

    def _state(self):
        return self._st, self._key

    def create(self, **kw):
        from rsigui.agent.executor import parse_tool_call
        r = self._orig.create(**kw)
        st, key = self._state()

        def args_of(resp):
            try:
                return parse_tool_call(resp.choices[0].message.content or '')[2]
            except Exception:
                return None
        a = args_of(r)
        if st.last is not None and not st.changed and _same(a, st.last):
            tried = []
            for j in range(K):
                kw2 = {**kw, 'temperature': TEMP, 'seed': (kw.get('seed') or 0) * 7 + j + 1}
                r2 = self._orig.create(**kw2)
                a2 = args_of(r2)
                tried.append(a2)
                if a2 is not None and not _same(a2, st.last):
                    r.usage.prompt_tokens += r2.usage.prompt_tokens
                    r.usage.completion_tokens += r2.usage.completion_tokens
                    r, a = r2, a2
                    break
            if self._log is not None:
                with _lock, open(self._log, 'a') as f:
                    f.write(json.dumps({'key': key, 'last': st.last, 'tried': tried, 'chosen': a},
                                       ensure_ascii=False, default=str) + '\n')
        st.pending = a
        return r

class _Chat:
    def __init__(self, comp):
        self.completions = comp

class _Client:
    def __init__(self, client, comp):
        self._client, self.chat = client, _Chat(comp)

    def __getattr__(self, name):
        return getattr(self._client, name)

_tl = threading.local()

class _TLCompletions(_Completions):
    def __init__(self, orig, log, key=''):
        super().__init__(orig, None, log, key)

    def _state(self):
        return _tl.st, getattr(_tl, 'key', '')

    def create(self, **kw):
        if getattr(_tl, 'st', None) is None:
            return self._orig.create(**kw)
        return super().create(**kw)

def wrap(env, executor, log: Path | None = None, key: str = ''):
    st = _State()
    _tl.st, _tl.key = st, key
    rc = executor.client.chat.completions
    if hasattr(rc, '_owner'):
        if not isinstance(rc._inner, _TLCompletions):
            rc._inner = _TLCompletions(rc._inner, log)
    elif not isinstance(rc, _TLCompletions):
        executor.client = _Client(executor.client, _TLCompletions(rc, log))
    return Env(env, st)

def install(log: Path | None = None) -> None:
    from rsigui.agent import executor as X
    if getattr(X.GUIExecutor.run, '_norepeat', False):
        return
    orig = X.GUIExecutor.run

    def run(self, env, goal, max_steps, procedure=None, skill_id=None, prior=None, sampling=None, seed_key=None):
        e = wrap(env, self, log, key=str(seed_key))
        try:
            return orig(self, e, goal, max_steps, procedure, skill_id, prior, sampling, seed_key)
        finally:
            _tl.st = None
    run._norepeat = True
    X.GUIExecutor.run = run
