from __future__ import annotations

import json
import os
from pathlib import Path

ACTORS = {
    'qwen3.5-9b': {'path': os.path.join(os.environ.get('MODEL_DIR', 'models'), 'Qwen3.5-9B'), 'url': 'http://localhost:8000/v1'},
    'qwen3.5-4b': {'path': os.path.join(os.environ.get('MODEL_DIR', 'models'), 'Qwen3.5-4B'), 'url': 'http://localhost:8010/v1'},
}
DEFAULT = 'qwen3.5-9b'

NAME = (os.environ.get('RSIGUI_ACTOR') or DEFAULT).strip().lower()
if NAME not in ACTORS:
    raise ValueError(f'RSIGUI_ACTOR={NAME!r}: allowed {sorted(ACTORS)}')
MODEL_PATH = ACTORS[NAME]['path']
TOKENIZER_PATH = MODEL_PATH
EXECUTOR_URL = os.environ.get('RSIGUI_EXECUTOR_URL') or ACTORS[NAME]['url']

def actor_of_path(path: str | None) -> str | None:
    if not path:
        return None
    p = os.path.normpath(str(path))
    for name, a in ACTORS.items():
        if p == os.path.normpath(a['path']):
            return name
    return None

def adapter_actor(adapter_dir) -> str | None:
    try:
        cfg = json.loads((Path(adapter_dir) / 'adapter_config.json').read_text())
    except (OSError, ValueError):
        return None
    return actor_of_path(cfg.get('base_model_name_or_path'))

def check_adapter(adapter_dir) -> None:
    a = adapter_actor(adapter_dir)
    if a is not None and a != NAME:
        raise SystemExit(f'{adapter_dir} is a {a} adapter but RSIGUI_ACTOR={NAME}')

def check_run_dir(run: Path) -> None:
    run = Path(run)
    f = run / 'actor.json'
    if f.exists():
        try:
            owner = json.loads(f.read_text()).get('actor')
        except ValueError:
            owner = None
    else:
        owner = DEFAULT if (run / 'config.json').exists() else None
    if owner is not None and owner != NAME:
        raise SystemExit(f'{run} is a {owner} run but RSIGUI_ACTOR={NAME}: use another --run-dir')
    if not f.exists():
        tmp = run / '.actor.json.tmp'
        tmp.write_text(json.dumps({'actor': owner or NAME, 'model_path': ACTORS[owner or NAME]['path']}, indent=1))
        os.replace(tmp, f)

def shell() -> str:
    return '\n'.join(f'{k}={v}' for k, v in (('ACTOR_NAME', NAME), ('ACTOR_MODEL_PATH', MODEL_PATH),
                                            ('ACTOR_TOKENIZER_PATH', TOKENIZER_PATH),
                                            ('ACTOR_EXECUTOR_URL', EXECUTOR_URL)))

if __name__ == '__main__':
    import sys
    if '--shell' in sys.argv[1:]:
        print(shell())
    else:
        print(json.dumps({'name': NAME, 'model_path': MODEL_PATH, 'tokenizer_path': TOKENIZER_PATH,
                          'executor_url': EXECUTOR_URL}, indent=1))
