from __future__ import annotations

import base64
import hashlib
import json
import threading
from pathlib import Path

import numpy as np

MODELS = {'qwen3-embedding-0.6b': ('Qwen/Qwen3-Embedding-0.6B', 'last', 1024),
          'all-mpnet-base-v2': ('sentence-transformers/all-mpnet-base-v2', 'mean', 384)}

def pack(v: np.ndarray) -> str:
    return base64.b64encode(np.asarray(v, dtype=np.float16).tobytes()).decode()

def unpack(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float16).astype(np.float32)

class Embedder:
    def __init__(self, name: str = 'qwen3-embedding-0.6b', device: str = 'cpu', cache: Path | None = None,
                 batch: int = 16, threads: int = 8):
        self.name = name
        self.repo, self.pooling, self.max_len = MODELS[name]
        self.device, self.batch, self.threads = device, batch, threads
        self.cache_path = Path(cache) if cache else None
        self._cache: dict[str, np.ndarray] = {}
        if self.cache_path and self.cache_path.exists():
            for line in open(self.cache_path):
                r = json.loads(line)
                self._cache[r['k']] = unpack(r['v'])
        self._model = self._tok = None
        self._lock = threading.Lock()

    def _load(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        if self.device == 'cpu':
            torch.set_num_threads(self.threads)
        side = 'left' if self.pooling == 'last' else 'right'
        self._tok = AutoTokenizer.from_pretrained(self.repo, padding_side=side, local_files_only=True)
        self._model = AutoModel.from_pretrained(self.repo, local_files_only=True).to(self.device).eval()

    def _key(self, text: str, instruction: str | None) -> str:
        return hashlib.sha1(f'{self.name}|{instruction or ""}|{text}'.encode()).hexdigest()

    def encode(self, texts: list[str], instruction: str | None = None) -> np.ndarray:
        keys = [self._key(t, instruction) for t in texts]
        with self._lock:
            todo = [i for i, k in enumerate(keys) if k not in self._cache]
            if todo:
                if self._model is None:
                    self._load()
                inputs = [texts[i] if not instruction else f'Instruct: {instruction}\nQuery: {texts[i]}' for i in todo]
                vecs = np.concatenate([self._forward(inputs[j:j + self.batch]) for j in range(0, len(inputs), self.batch)])
                rows = []
                for i, v in zip(todo, vecs):
                    self._cache[keys[i]] = v
                    rows.append(json.dumps({'k': keys[i], 'v': pack(v)}))
                if self.cache_path:
                    self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(self.cache_path, 'a') as f:
                        f.write('\n'.join(rows) + '\n')
            out = np.stack([self._cache[k] for k in keys]) if keys else np.zeros((0, 1), np.float32)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)

    def _forward(self, texts: list[str]) -> np.ndarray:
        import torch
        b = self._tok(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors='pt')
        b = {k: v.to(self.device) for k, v in b.items()}
        with torch.no_grad():
            h = self._model(**b).last_hidden_state
        if self.pooling == 'last':
            v = h[:, -1]
        else:
            m = b['attention_mask'][..., None].to(h.dtype)
            v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        v = torch.nn.functional.normalize(v.float(), p=2, dim=1)
        return v.cpu().numpy().astype(np.float32)
