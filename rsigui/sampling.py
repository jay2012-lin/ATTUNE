from __future__ import annotations

import hashlib

EXEC_TRAIN = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20}
POLICY_TRAIN = {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1}
TEST = {'temperature': 0.7, 'top_p': 0.8, 'top_k': 20}

WRITER = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0, 'reasoning_effort': 'medium'}
WRITER_MAX_TOKENS = 8192
WRITER_RETRY_MAX_TOKENS = 16000
JUDGE_MAX_TOKENS = 4096
JUDGE_VOTES = 3

def request_kwargs(s: dict) -> dict:
    out = {'temperature': s['temperature'], 'top_p': s['top_p'], 'presence_penalty': 0.0}
    extra = {k: s[k] for k in ('top_k', 'min_p') if k in s}
    return out, extra

def seed_for(*parts) -> int:
    return int(hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()[:8], 16) % (2**31 - 1)
