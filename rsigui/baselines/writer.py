from __future__ import annotations

import base64
import io
import json
import threading
import time
from pathlib import Path

from openai import OpenAI
from PIL import Image

from rsigui.sampling import JUDGE_MAX_TOKENS, WRITER, WRITER_MAX_TOKENS, WRITER_RETRY_MAX_TOKENS, request_kwargs

WRITER_URL, WRITER_MODEL = 'http://localhost:8001/v1', 'qwen3.8-27b-author'

def image_part(img: Image.Image, max_side: int = 1280) -> dict:
    img = img.convert('RGB')
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()}}

class Writer:
    def __init__(self, ledger: Path | None = None, role: str = 'writer', judge: bool = False,
                 base_url: str = WRITER_URL, model: str = WRITER_MODEL, timeout: float = 1800):
        self.client = OpenAI(base_url=base_url, api_key='EMPTY', timeout=timeout)
        self.model, self.role, self.judge = model, role, judge
        self.ledger = Path(ledger) if ledger else None
        self._lock = threading.Lock()

    def chat(self, messages: list[dict], images: list[Image.Image] | None = None, n: int = 1) -> str | list[str]:
        if images:
            last = dict(messages[-1])
            content = last['content'] if isinstance(last['content'], list) else [{'type': 'text', 'text': last['content']}]
            last['content'] = content + [image_part(i) for i in images]
            messages = messages[:-1] + [last]
        kw, xb = request_kwargs(WRITER)
        caps = [JUDGE_MAX_TOKENS] if self.judge else [WRITER_MAX_TOKENS, WRITER_RETRY_MAX_TOKENS]
        for cap in caps:
            t0 = time.time()
            r = self.client.chat.completions.create(model=self.model, messages=messages, max_tokens=cap, n=n,
                                                    reasoning_effort=WRITER['reasoning_effort'], extra_body=xb, **kw)
            truncated = any(c.finish_reason == 'length' for c in r.choices)
            self._log(r.usage, cap, truncated, time.time() - t0)
            if not truncated:
                break
        outs = [(c.message.content or '').strip() for c in r.choices]
        return outs if n > 1 else outs[0]

    def _log(self, usage, cap, truncated, sec):
        if not self.ledger:
            return
        row = {'role': self.role, 'prompt_tokens': usage.prompt_tokens, 'completion_tokens': usage.completion_tokens,
               'cap': cap, 'truncated': truncated, 'sec': round(sec, 2), 't': time.time()}
        with self._lock:
            self.ledger.parent.mkdir(parents=True, exist_ok=True)
            with open(self.ledger, 'a') as f:
                f.write(json.dumps(row) + '\n')

def ledger_summary(path: Path) -> dict:
    rows = [json.loads(line) for line in open(path)] if Path(path).exists() else []
    by: dict[str, dict] = {}
    for r in rows:
        b = by.setdefault(r['role'], {'calls': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'truncated': 0})
        b['calls'] += 1
        b['prompt_tokens'] += r['prompt_tokens']
        b['completion_tokens'] += r['completion_tokens']
        b['truncated'] += int(r['truncated'])
    return by
