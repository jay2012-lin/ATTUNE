from __future__ import annotations

import hashlib
import json
import os
import queue
import random
import re
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path

from PIL import Image

from rsigui.baselines.collect import executor_episode
from rsigui import actor as _actor
from rsigui.baselines.writer import ledger_summary
from rsigui.core.rollout import EpisodeConfig
from rsigui.domains import DOMAINS, family_of, success

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_9B = _actor.TOKENIZER_PATH
VAL_QUERIES = 16
FRAME_SIDE = 768

def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.tmp{os.getpid()}.{threading.get_ident()}')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    tmp.replace(path)

def read_json(path: Path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default

def parse_json(text: str) -> dict | None:
    text = re.sub(r'```(?:json)?', '', text or '')
    start = text.find('{')
    while start >= 0:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                esc = (c == '\\') and not esc
                if c == '"' and not esc:
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
                if depth == 0:
                    chunk = text[start:i + 1]
                    for cand in (chunk, re.sub(r',\s*([}\]])', r'\1', chunk)):
                        try:
                            return json.loads(cand)
                        except json.JSONDecodeError:
                            pass
                    break
        start = text.find('{', start + 1)
    return None

_tok, _tok_lock = None, threading.Lock()

def count_tokens(text: str) -> int:
    global _tok
    if not text:
        return 0
    with _tok_lock:
        if _tok is None:
            from transformers import AutoTokenizer
            _tok = AutoTokenizer.from_pretrained(TOKENIZER_9B)
        return len(_tok(text, add_special_tokens=False)['input_ids'])

def load_config(path: Path) -> dict:
    return json.loads(Path(path).read_text())

def build_runtimes(cfg: dict, executor_url: str) -> dict:
    from rsigui import runtime
    rts = {}
    for d, c in cfg['domains'].items():
        rts[d] = runtime.build(d, c['envs'], c['base_port'], executor_url, step_budget=c.get('step_budget'))
        print(f'[{d}] {len(rts[d].envs)} envs ready', flush=True)
    return rts

def training_stream(rts: dict, cfg: dict, n_per_domain: int, path: Path) -> dict[str, list[list]]:
    old = read_json(path)
    if old and all(len(old.get(d, [])) >= n_per_domain for d in rts):
        return {d: old[d][:n_per_domain] for d in rts}
    domains = list(cfg['domains'])
    q = {d: cfg['domains'][d].get('queries', 1) for d in domains}
    vq_every, vq_k = cfg.get('vq_every', 10), cfg.get('vq_queries_per_domain', 2)
    rng = random.Random(f"{cfg.get('seed', 0)}:0")
    out = {d: [] for d in domains}
    step = 0
    while any(len(out[d]) < n_per_domain for d in domains):
        step += 1
        for d in domains:
            out[d] += [list(rts[d].sample_train(rng)) for _ in range(q[d])]
        if step % vq_every == 0:
            for d in domains:
                rng.sample(rts[d].val_items, min(vq_k, len(rts[d].val_items)))
    out = {d: v[:n_per_domain] for d, v in out.items()}
    write_json(path, out)
    return out

_MANUAL = re.compile(r'\n+Game manual:.*', re.S)

def _thumb_hash(img: Image.Image) -> str:
    return hashlib.md5(img.convert('L').resize((96, 96)).tobytes()).hexdigest()

def _small(img: Image.Image) -> Image.Image:
    img = img.convert('RGB')
    if max(img.size) > FRAME_SIDE:
        img = img.copy()
        img.thumbnail((FRAME_SIDE, FRAME_SIDE))
    return img

class CaptureEnv:

    def __init__(self, env):
        self._env, self.root, self._cap = env, None, None

    def __getattr__(self, name):
        return getattr(self._env, name)

    def start(self, task):
        self._env.start(task)
        self._cap = {'template': task.template, 'seed': task.seed, 'texts': [], 'hashes': [], 'frames': {},
                     'nochange': None, 'prev': None}

    def screen(self, with_elements: bool = False):
        s = self._env.screen(with_elements=with_elements)
        c = self._cap
        if c is not None:
            h = _thumb_hash(s.image)
            i = len(c['hashes'])
            if i == 0:
                c['frames']['first'] = _small(s.image)
            elif c['nochange'] is None and h == c['hashes'][-1]:
                c['nochange'] = i
                c['frames']['before'] = c['prev']
                c['frames']['after'] = _small(s.image)
            c['hashes'].append(h)
            c['prev'] = _small(s.image) if c['nochange'] is None else None
            c['texts'].append(_MANUAL.sub('', s.text)[:1500] if s.text else None)
        return s

    def finish(self, task):
        c, self._cap = self._cap, None
        try:
            if c is not None and self.root is not None:
                try:
                    s = self._env.screen(with_elements=False)
                    c['frames']['final'] = _small(s.image)
                    c['final_text'] = _MANUAL.sub('', s.text)[:1500] if s.text else None
                except Exception:
                    pass
                d = Path(self.root) / f"{re.sub(r'[^A-Za-z0-9_.-]+', '-', str(task.template))}_{task.seed}_{uuid.uuid4().hex[:8]}"
                d.mkdir(parents=True, exist_ok=True)
                for k, img in c['frames'].items():
                    if img is not None:
                        img.save(d / f'{k}.jpg', quality=85)
                write_json(d / 'cap.json', {'template': c['template'], 'seed': c['seed'], 'n_screens': len(c['hashes']),
                                            'nochange_step': c['nochange'], 'texts': c['texts'],
                                            'final_text': c.get('final_text'), 't': time.time()})
        finally:
            self._env.finish(task)

def wrap_envs(rts: dict) -> dict:
    raw = {}
    for d, rt in rts.items():
        raw[d] = list(rt.envs)
        rt.envs = [CaptureEnv(e) for e in rt.envs]
    return raw

def attach_captures(eps: list[Path], cap_root: Path) -> None:
    cap_root = Path(cap_root)
    if not cap_root.exists():
        return
    caps = []
    for d in cap_root.iterdir():
        c = read_json(d / 'cap.json')
        if c:
            caps.append((c['t'], str(c['template']), int(c['seed']), c['n_screens'], d))
    caps.sort()
    for ep in eps:
        if (ep / 'capture').exists() or not (ep / 'traj.json').exists():
            continue
        t = json.loads((ep / 'traj.json').read_text())
        cands = [c for c in caps if c[1] == str(t['template']) and c[2] == int(t['seed'])]
        best = [c for c in cands if c[3] == t['executor_steps']] or cands
        if best:
            caps.remove(best[0])
            shutil.move(str(best[0][4]), str(ep / 'capture'))
    shutil.rmtree(cap_root, ignore_errors=True)

def drop_images(ep: Path) -> None:
    for p in (Path(ep) / 'capture').glob('*.jpg'):
        p.unlink()

def _step_line(i: int, s: dict, style: str) -> tuple[str, str]:
    args = json.dumps(s.get('args'), ensure_ascii=False) if s.get('args') is not None else 'none (unparsable output)'
    err = f" error: {s['error']}" if s.get('error') else ''
    key = f"{s.get('summary')}|{args}|{err}"
    if style == 'tags':
        return key, f"<think>\n{s.get('thought') or ''}\n</think>\n<action>\n{s.get('summary') or ''} {args}{err}\n</action>"
    return key, f"Step {i}: Thought: {s.get('thought') or ''} | Action: {s.get('summary') or ''} | args: {args}{err}"

def render_episode(ep: Path, style: str = 'lines', max_lines: int = 80, obs_snapshots: int = 5,
                   obs_chars: int = 700) -> tuple[str, list[Image.Image], dict]:
    ep = Path(ep)
    traj = json.loads((ep / 'traj.json').read_text())
    rep = traj['report']
    steps = rep.get('steps', [])
    blocks, i = [], 0
    while i < len(steps):
        key, line = _step_line(i + 1, steps[i], style)
        j = i + 1
        while j < len(steps) and _step_line(j + 1, steps[j], style)[0] == key:
            j += 1
        if j - i > 1:
            line = (line.replace(f'Step {i + 1}:', f'Steps {i + 1}-{j} (the same action {j - i} times):', 1)
                    if style == 'lines' else line + f'\n(repeated {j - i} times in a row: steps {i + 1}-{j})')
        blocks.append(line)
        i = j
    if len(blocks) > max_lines:
        blocks = blocks[:30] + [f'... ({len(blocks) - max_lines} more lines omitted) ...'] + blocks[-(max_lines - 30):]
    cap = read_json(ep / 'capture' / 'cap.json', {}) or {}
    out = [f"Task goal: {traj['goal']}",
           f"\nExecutor steps ({len(steps)} taken, step budget {traj['step_budget']}):",
           '\n\n'.join(blocks) if style == 'tags' else '\n'.join(blocks) or '(no steps)',
           f"\nExecutor end status: {rep.get('status')} (success/failure = the executor ended the task itself; budget = "
           f"ran out of steps; env_done = the game ended; error = every step failed)"]
    if rep.get('answer'):
        out.append(f"Answer submitted: {rep['answer']}")
    texts = cap.get('texts') or []
    if any(texts):
        n = len(texts)
        idx = sorted({0, *[round(k * (n - 1) / max(1, obs_snapshots - 1)) for k in range(obs_snapshots)]})
        out.append('\nText observations (as the executor saw them, game manual omitted):')
        for k in idx:
            if texts[k]:
                out.append(f'[before step {k + 1}]\n{texts[k][:obs_chars]}')
        if cap.get('final_text'):
            out.append(f"[final, after the last step]\n{cap['final_text'][:obs_chars]}")
    images, names = [], []
    nc = cap.get('nochange_step')
    for k, label in (('first', 'the first screen'),
                     ('before', f'the screen before step {nc}, whose action changed nothing visible'),
                     ('after', f'the screen after step {nc}'), ('final', 'the final screen after the last step')):
        p = ep / 'capture' / f'{k}.jpg'
        if p.exists() and len(images) < 4:
            images.append(Image.open(p).convert('RGB'))
            names.append(label)
    if images:
        out.append('\nAttached screenshots, in order: ' + '; '.join(f'({j + 1}) {n}' for j, n in enumerate(names)) + '.')
    return '\n'.join(out), images, traj

def outcome(traj: dict) -> tuple[bool, str]:
    d = traj.get('domain', 'androidworld')
    r = float(traj['reward'])
    ok = success(d, r)
    thr = DOMAINS[d].success_at
    graded = f' (graded progress score; success means >= {thr})' if thr < 1 else ''
    return ok, f"environment check: reward={r:.3f}{graded} -> {'SUCCESS' if ok else 'FAILURE'}"

EVAL_SPLITS = {'androidworld': ('val', 'iid_new_instance', 'iid_unseen_template', 'ood_test_unseen_app'),
               'osworld': ('val', 'iid_eval', 'ood_unseen_app', 'ood_multi_apps'),
               'vwa_shopping': ('val', 'iid_eval', 'ood_reddit', 'ood_shopping_admin'),
               'crafter': ('val', 'iid_eval'), 'babaisai': ('val', 'iid_eval')}

def _words(text: str) -> list[str]:
    return re.findall(r'[a-z0-9]+', (text or '').lower())

def _ngrams(text: str, n: int) -> set:
    w = _words(text)
    return {' '.join(w[i:i + n]) for i in range(len(w) - n + 1)}

def gold_values(goal: str) -> set[str]:
    vals = set()
    for pair in re.findall(r'"([^"]{3,})"|\'([^\']{3,})\'', goal):
        vals.update(x for x in pair if x)
    vals.update(re.findall(r'\b\d[\d.:/-]{1,}\b', goal))
    vals.update(re.findall(r'\b[A-Z][a-z]+(?: [A-Z][a-z]+)+\b', goal))
    return {v for v in vals if len(v) >= 2}

def eval_texts(rts: dict, raw_envs: dict, path: Path) -> dict[str, list[str]]:
    cached = read_json(path, {}) or {}
    for d, rt in rts.items():
        if d in cached:
            continue
        texts = set()
        for sp in EVAL_SPLITS.get(d, ('val',)):
            try:
                items = rt.split_items(sp)
            except Exception:
                continue
            for t, s in dict.fromkeys(map(tuple, items)):
                try:
                    if sp.startswith('ood_') and d == 'vwa_shopping':
                        from rsigui.envs import web
                        texts.add(web.make_task(t, s).goal)
                    else:
                        texts.add(raw_envs[d][0].instantiate(t, s).goal)
                except Exception:
                    pass
        cached[d] = sorted(texts)
        write_json(path, cached)
    return cached

class LeakFilter:
    def __init__(self, eval_text: dict[str, list[str]], n: int = 8, log: Path | None = None):
        self.n, self.log = n, Path(log) if log else None
        self.eval_grams = {g for ts in eval_text.values() for t in ts for g in _ngrams(t, n)}
        self.train_grams: set = set()
        self.gold: set = set()
        self.answers: set = set()
        self._lock = threading.Lock()

    def add_training(self, domain: str, template: str, seed: int, goal: str) -> None:
        with self._lock:
            self.train_grams |= _ngrams(goal, self.n)
            if not family_of(domain).startswith('game-'):
                self.gold |= gold_values(goal)
            if domain == 'vwa_shopping':
                self.answers |= vwa_answers(template)

    def check(self, text: str, where: str = '') -> str | None:
        low = text.lower()
        reason = None
        for v in self.gold:
            if (v.lower() in low) if not v[0].isdigit() else re.search(rf'(?<![\d.]){re.escape(v)}(?![\d])', text):
                reason = f'training value {v!r}'
                break
        if reason is None:
            for a in self.answers:
                if a.lower() in low:
                    reason = f'VWA reference answer {a!r}'
                    break
        if reason is None:
            hit = (_ngrams(text, self.n) & self.eval_grams) - self.train_grams
            if hit:
                reason = f'eval-instruction {self.n}-gram {sorted(hit)[0]!r}'
        if reason and self.log:
            with self._lock, open(self.log, 'a') as f:
                f.write(json.dumps({'where': where, 'reason': reason, 'text': text[:500], 't': time.time()}) + '\n')
        return reason

def vwa_answers(template: str) -> set[str]:
    try:
        from rsigui.envs import web
        c = web._vwa_tasks()[int(str(template).split('/')[-1])]
    except Exception:
        return set()
    out = set()

    def walk(x):
        if isinstance(x, str):
            if len(x.strip()) >= 3:
                out.add(x.strip())
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
    walk((c.get('eval') or {}).get('reference_answers'))
    return out

class Store:

    def __init__(self, run: Path, method: str):
        self.run, self.method = Path(run), method
        self._lock = threading.Lock()

    def vdir(self, k: int) -> Path:
        return self.run / 'versions' / f'v{k}'

    def write(self, k: int, family: str, files: dict[str, str], injected: str | None, extra: dict | None = None) -> None:
        d = self.vdir(k)
        d.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (d / name).write_text(text)
        with self._lock:
            m = read_json(d / 'manifest.json', {'method': self.method, 'version': k, 'families': {}})
            m['families'][family] = {'files': {n: hashlib.sha256(t.encode()).hexdigest() for n, t in files.items()},
                                     'tokens_9b': count_tokens(injected or ''), 'written': time.time(), **(extra or {})}
            write_json(d / 'manifest.json', m)

    def freeze(self, chosen: dict[str, int], selection: dict) -> Path:
        out = self.run / 'artifact'
        tmp = self.run / 'artifact.tmp'
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        man = {'method': self.method, 'frozen': time.time(), 'families': {}, 'selection': selection}
        for fam, k in chosen.items():
            m = (read_json(self.vdir(k) / 'manifest.json', {}) or {}).get('families', {}).get(fam)
            if not m:
                man['families'][fam] = {'version': k, 'files': {}, 'tokens_9b': 0}
                continue
            for name in m['files']:
                shutil.copy(self.vdir(k) / name, tmp / name)
            man['families'][fam] = {**m, 'version': k}
        write_json(tmp / 'manifest.json', man)
        (tmp / 'FINAL').write_text(json.dumps({'frozen': man['frozen']}))
        shutil.rmtree(out, ignore_errors=True)
        tmp.replace(out)
        return out

def require_frozen(d: Path) -> dict:
    d = Path(d)
    if not (d / 'FINAL').exists():
        raise RuntimeError(f'{d} is not a frozen artifact (no FINAL marker): run the training driver to completion')
    return json.loads((d / 'manifest.json').read_text())

def val_queries(rt, seed: int, n: int) -> list[tuple]:
    items = rt.val_items
    return [tuple(x) for x in random.Random(f'{seed}:{rt.domain}').sample(items, min(n, len(items)))]

def validate(run: Path, domain: str, envs: list, executor, items: list[tuple], procedure, tag: str) -> dict:
    out_dir = Path(run) / 'val' / domain / tag
    cfg = EpisodeConfig()
    q: queue.Queue = queue.Queue()
    for it in items:
        q.put(it)
    res, lock = {}, threading.Lock()

    def worker(env):
        while True:
            try:
                t, s = q.get_nowait()
            except queue.Empty:
                return
            ep = out_dir / f"{re.sub(r'[^A-Za-z0-9_.-]+', '-', str(t))}_{s}"
            try:
                if (ep / 'traj.json').exists():
                    traj, fresh = json.loads((ep / 'traj.json').read_text()), False
                else:
                    task = env.instantiate(t, s)
                    proc = procedure(task) if callable(procedure) else procedure
                    traj, fresh = executor_episode(env, task, executor, cfg, ep, proc), True
                with lock:
                    res[f'{t}|{s}'] = float(traj['reward'])
                    if fresh:
                        with open(Path(run) / 'val_log.jsonl', 'a') as f:
                            f.write(json.dumps({'domain': domain, 'tag': tag, 'template': t, 'seed': s,
                                                'reward': traj['reward'], 'steps': traj['executor_steps'],
                                                'wall_sec': traj['wall_sec'], 't': time.time()}) + '\n')
            except Exception:
                traceback.print_exc()
                if not env.healthy():
                    q.put((t, s))
                    print(f'[{domain}] val env {getattr(env, "base", env)} unhealthy: retired', flush=True)
                    return

    ts = [threading.Thread(target=worker, args=(e,)) for e in envs]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    rs = list(res.values())
    return {'mean': sum(rs) / len(rs) if rs else None, 'rewards': res, 'n': len(rs)}

def select_best(scores: list[tuple[int, float | None]]) -> int:
    best_k, best = scores[0][0], scores[0][1]
    for k, s in scores[1:]:
        if s is not None and (best is None or s > best):
            best_k, best = k, s
    return best_k

def prune_envs(rt, raw: list) -> None:
    keep = [i for i, e in enumerate(raw) if e.healthy()]
    if len(keep) < len(raw):
        print(f'[{rt.domain}] retiring {len(raw) - len(keep)} unhealthy env(s)', flush=True)
    rt.envs[:] = [rt.envs[i] for i in keep]
    raw[:] = [raw[i] for i in keep]
    if not raw:
        raise RuntimeError(f'[{rt.domain}] no healthy environment left')

class Clock:

    def __init__(self, path: Path):
        self.path = Path(path)
        self.prev = (read_json(self.path, {}) or {}).get('wall_sec', 0.0)
        self.t0 = time.time()

    def total(self) -> float:
        return self.prev + time.time() - self.t0

    def save(self) -> None:
        write_json(self.path, {'wall_sec': round(self.total(), 1)})

def write_summary(run: Path, method: str, budget, clock: Clock, extra: dict) -> dict:
    run = Path(run)
    val = [json.loads(x) for x in open(run / 'val_log.jsonl')] if (run / 'val_log.jsonl').exists() else []
    led = ledger_summary(run / 'writer_ledger.jsonl')
    n_traj = budget.spent()
    calls = sum(v['calls'] for v in led.values())
    tok_in = sum(v['prompt_tokens'] for v in led.values())
    tok_out = sum(v['completion_tokens'] for v in led.values())
    s = {'method': method, 'budget_total': budget.total, 'train_trajectories': budget.used, 'train_trajectories_total': n_traj,
         'val_episodes': {d: sum(1 for v in val if v['domain'] == d) for d in sorted({v['domain'] for v in val})},
         'val_episodes_total': len(val), 'writer_27b': led,
         'writer_27b_total': {'calls': calls, 'prompt_tokens': tok_in, 'completion_tokens': tok_out,
                              'per_trajectory': {'calls': round(calls / max(1, n_traj), 3),
                                                 'prompt_tokens': round(tok_in / max(1, n_traj)),
                                                 'completion_tokens': round(tok_out / max(1, n_traj))}},
         'wall_sec': round(clock.total(), 1), **extra}
    write_json(run / 'summary.json', s)
    clock.save()
    return s

class RunCtx:

    def __init__(self, method: str, run_dir: Path, config: Path | None, executor_url: str):
        from rsigui.baselines.collect import Budget
        from rsigui.core.rollout import train_config
        self.method, self.run = method, Path(run_dir).resolve()
        self.run.mkdir(parents=True, exist_ok=True)
        _actor.check_run_dir(self.run)
        stored = self.run / 'config.json'
        if stored.exists():
            self.cfg = load_config(stored)
            if config and load_config(config) != self.cfg:
                print(f'note: {stored} differs from {config}; resuming with the run\'s own config', flush=True)
        else:
            if not config:
                raise SystemExit('--config is required for a new run')
            self.cfg = load_config(config)
            write_json(stored, self.cfg)
        self.clock = Clock(self.run / 'clock.json')
        self.rts = build_runtimes(self.cfg, executor_url)
        self.raw = wrap_envs(self.rts)
        total = self.cfg.get('total_trajectories', 3000)
        self.quota = self.cfg.get('per_domain', total // len(self.rts))
        self.ledger = Budget(self.run / 'budget.json', total)
        self.train_cfg = train_config()
        self.leak = LeakFilter(eval_texts(self.rts, self.raw, self.run / 'leak_eval_texts.json'),
                               log=self.run / 'leak_log.jsonl')
        for p in (self.run / 'rollouts').glob('**/traj.json'):
            self.note([p.parent])
        self.store = Store(self.run, method)
        self.seed = self.cfg.get('seed', 0)

    def left(self, d: str) -> int:
        return self.quota - self.ledger.used.get(d, 0)

    def note(self, eps: list[Path]) -> None:
        for ep in eps:
            t = read_json(Path(ep) / 'traj.json')
            if t:
                self.leak.add_training(t['domain'], t['template'], t['seed'], t['goal'])

    def wave(self, d: str, jobs: list[tuple], out_dir: Path, procedure_for) -> list[Path]:
        from rsigui.baselines.collect import collect, episode_dir
        rt = self.rts[d]
        todo = [j for j in jobs if not (episode_dir(out_dir, d, *j) / 'traj.json').exists()]
        if todo:
            cap = Path(out_dir) / f'_cap_{uuid.uuid4().hex[:6]}'
            for e in rt.envs:
                e.root = cap
            got = collect({d: rt}, {d: todo}, self.ledger, out_dir, self.train_cfg, procedure_for=procedure_for)
            attach_captures(got, cap)
            self.note(got)
            if len(got) < len(todo):
                prune_envs(rt, self.raw[d])
        return [p for j in jobs if (p := episode_dir(out_dir, d, *j)).joinpath('traj.json').exists()]
