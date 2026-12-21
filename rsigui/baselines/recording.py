from __future__ import annotations

import base64
import io
import json
import threading
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

from rsigui.agent.executor import GUIExecutor

class _Completions:
    def __init__(self, inner, owner: 'RecordingExecutor'):
        self._inner, self._owner = inner, owner

    def create(self, **kw):
        r = self._inner.create(**kw)
        d = getattr(self._owner._local, 'dir', None)
        if d is not None:
            self._owner._write(d, kw['messages'], r.choices[0].message.content or '', r.choices[0].finish_reason)
        return r

class _Chat:
    def __init__(self, inner, owner):
        self.completions = _Completions(inner.completions, owner)

class _Client:
    def __init__(self, inner, owner):
        self._inner, self.chat = inner, _Chat(inner.chat, owner)

    def __getattr__(self, name):
        return getattr(self._inner, name)

class RecordingExecutor(GUIExecutor):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._local = threading.local()
        self.client = _Client(self.client, self)

    @contextmanager
    def recording(self, out_dir: Path):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self._local.dir, self._local.i = out_dir, 0
        try:
            yield out_dir
        finally:
            self._local.dir = None

    def _write(self, d: Path, messages: list, raw: str, finish: str | None = None) -> None:
        i = self._local.i
        self._local.i += 1
        msgs, img_name = [], None
        for m in messages:
            if isinstance(m['content'], str):
                msgs.append({'role': m['role'], 'content': m['content']})
                continue
            parts = []
            for p in m['content']:
                if p['type'] == 'image_url':
                    img_name = f'step_{i:03d}.png'
                    data = p['image_url']['url'].split(',', 1)[1]
                    Image.open(io.BytesIO(base64.b64decode(data))).save(d / img_name)
                    parts.append({'type': 'image'})
                else:
                    parts.append(p)
            msgs.append({'role': m['role'], 'content': parts})
        with open(d / 'steps.jsonl', 'a') as f:
            f.write(json.dumps({'i': i, 'messages': msgs, 'image': img_name, 'raw': raw, 'finish': finish}, ensure_ascii=False) + '\n')

def load_steps(d: Path) -> list[dict]:
    p = Path(d) / 'steps.jsonl'
    return [json.loads(line) for line in open(p)] if p.exists() else []
