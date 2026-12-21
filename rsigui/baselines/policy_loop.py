from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
try:
    from rsigui import actor as _actor
except ImportError:
    sys.path.insert(0, str(ROOT))
    from rsigui import actor as _actor
MODEL_PATH = _actor.MODEL_PATH
PYTHON = ROOT / 'envs/venv/train/bin/python'
TORCHRUN = ROOT / 'envs/venv/train/bin/torchrun'
BASE_MODEL = _actor.NAME
_MANUAL = re.compile(r'\n+Game manual:.*', re.S)

def policy_cfg():
    from rsigui.core.rollout import EpisodeConfig
    from rsigui.sampling import POLICY_TRAIN
    return EpisodeConfig(exec_sampling=dict(POLICY_TRAIN), router_sampling=dict(POLICY_TRAIN), fixed_seed=False)

def clone_executor(ex, cls=None, **extra):
    from rsigui.baselines.recording import RecordingExecutor
    cls = cls or RecordingExecutor
    base_url = str(ex.client.base_url).rstrip('/')
    return cls(base_url=base_url, model=extra.pop('model', ex.model), max_tokens=ex.max_tokens,
               temperature=ex.temperature, settle_sec=ex.settle_sec, image_side=ex.image_side,
               action_space=ex.space, history_window=ex.history_window, **extra)

def recording_runtimes(ctx, cls=None, per_domain_kw=None) -> dict:
    plain = {}
    for d, rt in ctx.rts.items():
        plain[d] = rt.executor
        rt.executor = clone_executor(rt.executor, cls, **((per_domain_kw or {}).get(d, {})))
    return plain

def wave_all(ctx, jobs: dict, out_dir: Path, cfg, model: str | None = None, procedure_for=None, rts: dict | None = None,
             attempts: int = 2) -> dict[str, list[Path]]:
    from rsigui.baselines.collect import collect, episode_dir
    from rsigui.baselines.common import prune_envs
    rts = rts or ctx.rts
    out_dir = Path(out_dir)
    for _ in range(attempts):
        todo = {}
        for d, js in jobs.items():
            js = [j for j in js if not (episode_dir(out_dir, d, *j) / 'traj.json').exists()]
            js = js[:max(0, ctx.left(d))]
            if js and rts[d].envs:
                todo[d] = js
        if not todo:
            break
        for d, js in todo.items():
            for j in js:
                shutil.rmtree(episode_dir(out_dir, d, *j), ignore_errors=True)
        got = collect({d: rts[d] for d in todo}, todo, ctx.ledger, out_dir, cfg, model=model,
                      procedure_for=procedure_for, record=True)
        ctx.note(got)
        for d, js in todo.items():
            if sum(1 for p in got if p.name.startswith(f'{d}__')) < len(js):
                prune_envs(ctx.rts[d], ctx.raw[d])
    return {d: [p for j in js if (p := episode_dir(out_dir, d, *j)).joinpath('traj.json').exists()]
            for d, js in jobs.items()}

def drop_pngs(ep: Path, keep_last: bool = True) -> None:
    pngs = sorted(Path(ep).glob('step_*.png'))
    for p in (pngs[:-1] if keep_last else pngs):
        p.unlink(missing_ok=True)

def load_records(ep: Path) -> list[dict]:
    from rsigui.baselines.recording import load_steps
    rows = load_steps(ep)
    starts = [j for j, r in enumerate(rows) if r['i'] == 0]
    return rows[starts[-1]:] if starts else rows

def tool_call(raw: str) -> tuple[str | None, dict | None]:
    m = re.search(r'<tool_call>\s*(\{.*\})\s*</tool_call>', raw or '', re.S)
    if not m:
        return None, None
    try:
        call = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None, None
    if not isinstance(call, dict) or not isinstance(call.get('arguments', {}), dict):
        return None, None
    return call.get('name'), call.get('arguments', {})

def record_valid(rec: dict, space, extra_tools: tuple = ()) -> bool:
    from rsigui.agent.executor import parse_tool_call
    try:
        _, _, args = parse_tool_call(rec.get('raw') or '')
    except Exception:
        return False
    name, _ = tool_call(rec.get('raw') or '')
    if name in extra_tools:
        return True
    if args.get('action') == 'terminate':
        return True
    try:
        space.to_action(args, 1000, 1000)
        return True
    except Exception:
        return False

def record_text(rec: dict) -> str:
    for m in rec['messages']:
        if m['role'] == 'user':
            c = m['content']
            return c if isinstance(c, str) else '\n'.join(p.get('text', '') for p in c if p.get('type') == 'text')
    return ''

def record_obs(rec: dict, chars: int = 200) -> str:
    t = record_text(rec)
    if 'Current observation:' not in t:
        return ''
    return _MANUAL.sub('', t.split('Current observation:', 1)[1]).strip()[:chars]

def step_lines(ep: Path, obs_chars: int = 0, last: int | None = None, principle_ids: bool = False) -> list[str]:
    traj = json.loads((Path(ep) / 'traj.json').read_text())
    steps = traj['report'].get('steps', [])
    recs = load_records(ep) if obs_chars else []
    idx = range(len(steps))
    if last:
        idx = idx[-last:]
    out = []
    for i in idx:
        s = steps[i]
        args = json.dumps(s.get('args'), ensure_ascii=False) if s.get('args') is not None else 'none (unparsable output)'
        line = f"Step {i + 1}: Thought: {s.get('thought') or ''} | Action: {s.get('summary') or ''} | args: {args}"
        if s.get('error'):
            line += f" | error: {s['error']}"
        if principle_ids and (s.get('args') or {}).get('principle_ids'):
            line += f" | retrieved principles: {s['args']['principle_ids']}"
        if obs_chars and i + 1 < len(recs):
            o = record_obs(recs[i + 1], obs_chars)
            if o:
                line += f' | observation after: {o}'
        out.append(line)
    return out

def last_image(ep: Path):
    from PIL import Image
    pngs = sorted(Path(ep).glob('step_*.png'))
    return Image.open(pngs[-1]).convert('RGB') if pngs else None

def plan_samples(trajs: list[dict], k_max: int | None, mini_batch: int | None, seed: str) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    out = []
    for t in trajs:
        T = len(t['adv'])
        if T == 0:
            continue
        idx = list(range(T)) if not k_max or T <= k_max else sorted(rng.sample(range(T), k_max))
        w = T / len(idx)
        out += [{'ep': str(t['ep']), 'i': i, 'adv': float(t['adv'][i]), 'w': w} for i in idx]
    rng.shuffle(out)
    B = mini_batch or max(1, len(out))
    for j, s in enumerate(out):
        s['mb'] = j // B
    stats = {'samples': len(out), 'minibatches': (len(out) + B - 1) // B if out else 0,
             'nonzero_adv_samples': sum(1 for s in out if s['adv'] != 0.0), 'trajectories': len(trajs)}
    return out, stats

LORA_HELP = ('The actor server at {base} has no runtime LoRA loading (/v1/load_lora_adapter is not routed). '
             'The trained policy is served as a LoRA on that server, so restart it with LORA=1, e.g. '
             '`CUDA_VISIBLE_DEVICES=<gpu> LORA=1 scripts/serve_9b.sh` (sets VLLM_ALLOW_RUNTIME_LORA_UPDATING=True and '
             '--enable-lora --max-lora-rank 64 --max-loras 4), then re-run the same command: the run resumes. '
             '(--dry-run skips the GPU update and the hot-load.)')

class LoraUnavailable(RuntimeError):
    pass

class LoraServer:
    def __init__(self, url: str):
        self.base = url.rsplit('/v1', 1)[0].rstrip('/')

    def _post(self, route: str, payload: dict, timeout: float) -> requests.Response:
        r = requests.post(f'{self.base}/v1/{route}', json=payload, timeout=timeout)
        if r.status_code == 404:
            try:
                missing = r.json().get('detail') == 'Not Found'
            except ValueError:
                missing = True
            if missing:
                raise LoraUnavailable(LORA_HELP.format(base=self.base))
        return r

    def check(self) -> None:
        self._post('unload_lora_adapter', {'lora_name': '__rsigui_lora_probe__'}, 30)

    def load(self, name: str, path: Path) -> None:
        if (Path(path) / 'DRY_RUN').exists():
            raise LoraUnavailable(f'{path} is a --dry-run placeholder, not an adapter: a dry-run run directory cannot '
                                  f'be resumed for real training; start a new --run-dir')
        _actor.check_adapter(path)
        r = self._post('load_lora_adapter', {'lora_name': name, 'lora_path': str(Path(path).resolve())}, 600)
        if r.status_code == 400 and 'already been loaded' in r.text:
            self.unload(name)
            r = self._post('load_lora_adapter', {'lora_name': name, 'lora_path': str(Path(path).resolve())}, 600)
        if r.status_code >= 400:
            raise RuntimeError(f'loading LoRA {name} from {path} failed: HTTP {r.status_code} {r.text[:500]}')

    def unload(self, name: str | None) -> None:
        if not name or name == BASE_MODEL:
            return
        try:
            self._post('unload_lora_adapter', {'lora_name': name}, 120)
        except Exception as e:
            print(f'note: unloading {name} failed: {e!r}'[:300], flush=True)

def lora_name(method: str, run: Path, step: int) -> str:
    return f'{method}-{Path(run).name}-s{step}-{int(time.time()) % 100000}'

class Trainer:

    def __init__(self, train_gpus: str | None, dry_run: bool, model_path: str = MODEL_PATH):
        self.gpus = [g for g in (train_gpus or '').split(',') if g.strip()]
        self.dry_run, self.model_path = dry_run, model_path
        if not dry_run and not self.gpus:
            raise SystemExit('--train-gpus is required unless --dry-run (e.g. --train-gpus 4,5, an NVLink pair)')

    def update(self, request: dict, req_path: Path) -> dict:
        out = Path(request['out'])
        if (out / 'DONE').exists():
            return json.loads((out / 'result.json').read_text())
        request = {**request, 'model_path': self.model_path}
        from rsigui.baselines.common import write_json
        write_json(req_path, request)
        if self.dry_run:
            res = dry_run_update(request)
        else:
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': ','.join(self.gpus), 'PYTHONPATH': str(ROOT),
                   'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '8'}
            log = Path(req_path).with_suffix('.log')
            cmd = [str(TORCHRUN), '--standalone', '--nproc_per_node', str(len(self.gpus)),
                   str(Path(__file__).resolve()), 'worker', '--request', str(req_path)]
            print(f'[trainer] {" ".join(cmd)} (GPUs {",".join(self.gpus)}, log {log})', flush=True)
            with open(log, 'a') as f:
                rc = subprocess.run(cmd, env=env, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT).returncode
            if rc != 0 or not (out / 'DONE').exists():
                raise RuntimeError(f'policy update failed (exit {rc}); see {log}')
            res = json.loads((out / 'result.json').read_text())
        return res

def _load_sample(s: dict, cache: dict):
    from PIL import Image

    from rsigui.train.policy_grad import Step
    ep = s['ep']
    if ep not in cache:
        cache.clear()
        cache[ep] = load_records(Path(ep))
    rec = cache[ep][s['i']]
    msgs = [dict(m) for m in rec['messages']]
    if s.get('system') is not None:
        msgs[0] = {'role': 'system', 'content': s['system']}
    img = Image.open(Path(ep) / rec['image']).convert('RGB')
    if s.get('raw') is not None:
        return Step(messages=msgs, image=img, raw=s['raw'])
    return Step(messages=msgs, image=img, raw=rec['raw'], truncated=rec.get('finish') == 'length')

def dry_run_update(req: dict) -> dict:
    from transformers import AutoProcessor

    from rsigui.train.policy_grad import ExecutorPolicy
    t0 = time.time()
    stub = ExecutorPolicy.__new__(ExecutorPolicy)
    stub.processor, stub.device = AutoProcessor.from_pretrained(req['model_path']), 'cpu'
    cache, tok_mb, n_tok, empty = {}, {}, [], 0
    for s in req['samples']:
        step = _load_sample(s, cache)
        enc, sl = stub._encode(step)
        n = sl.stop - sl.start
        if n <= 1:
            empty += 1
        n_tok.append(n)
        tok_mb[s['mb']] = tok_mb.get(s['mb'], 0.0) + s.get('w', 1.0) * n
    coefs = [s.get('w', 1.0) * s.get('adv', 1.0) / tok_mb[s['mb']] for s in req['samples']]
    out = Path(req['out'])
    (out / 'policy').mkdir(parents=True, exist_ok=True)
    (out / 'policy' / 'DRY_RUN').write_text('placeholder adapter written by --dry-run (no GPU update)\n')
    res = {'dry_run': True, 'kind': req['kind'], 'samples': len(req['samples']),
           'minibatches': len(tok_mb), 'epochs': req.get('epochs', 1),
           'response_tokens': {'sum': sum(n_tok), 'mean': round(sum(n_tok) / max(1, len(n_tok)), 1),
                               'max': max(n_tok, default=0)},
           'empty_response_spans': empty, 'tokens_per_minibatch': {str(k): round(v, 1) for k, v in sorted(tok_mb.items())},
           'max_abs_coef': max((abs(c) for c in coefs), default=0.0),
           'adapter': str(out / 'policy'), 'sec': round(time.time() - t0, 1)}
    (out / 'result.json').write_text(json.dumps(res, indent=1))
    (out / 'DONE').write_text('dry-run\n')
    return res

def _worker(req_path: Path) -> None:
    import torch
    import torch.distributed as dist

    from rsigui.train.policy_grad import ExecutorPolicy, PGConfig
    req = json.loads(Path(req_path).read_text())
    local = int(os.environ.get('LOCAL_RANK', '0'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    torch.cuda.set_device(local)
    torch.backends.cuda.enable_cudnn_sdp(False)
    if world > 1:
        from datetime import timedelta
        dist.init_process_group('nccl', timeout=timedelta(hours=2), device_id=torch.device(f'cuda:{local}'))
    rank = dist.get_rank() if world > 1 else 0
    t0 = time.time()
    cfg = PGConfig(lr=req['lr'], beta_kl=req.get('beta_kl', 0.0), max_grad_norm=req.get('max_grad_norm', 1.0),
                   seed=req.get('seed', 0), lora_rank=req.get('lora_rank', 16), lora_alpha=req.get('lora_alpha', 32))
    pol = ExecutorPolicy(req['model_path'], cfg, device=f'cuda:{local}', adapter_init=req.get('adapter_init'))
    if req.get('optim_init') and Path(req['optim_init']).exists():
        pol.opt.load_state_dict(torch.load(req['optim_init'], map_location=f'cuda:{local}'))
        for g in pol.opt.param_groups:
            g['lr'] = cfg.lr
    ref_adapter = req.get('ref_adapter')
    if ref_adapter:
        pol.model.load_adapter(ref_adapter, adapter_name='ref', is_trainable=False)
        pol.model.set_adapter('policy')

    def allsum(vals: list[float]) -> list[float]:
        t = torch.tensor(vals, dtype=torch.float64, device=f'cuda:{local}')
        if world > 1:
            dist.all_reduce(t)
        return t.tolist()

    def ref_lp(enc, sl):
        with torch.no_grad():
            if ref_adapter:
                pol.model.set_adapter('ref', inference_mode=True)
                try:
                    return pol._token_logprobs(enc, sl).detach()
                finally:
                    pol.model.set_adapter('policy')
            return pol._token_logprobs(enc, sl, adapter=False).detach()

    def safe_step(stats: dict) -> None:
        pol.allreduce_grads()
        norm = float(torch.nn.utils.clip_grad_norm_(pol.params, cfg.max_grad_norm))
        if math.isfinite(norm):
            pol.opt.step()
        else:
            stats['skipped_nonfinite'] += 1
        pol.opt.zero_grad(set_to_none=True)
        stats['grad_norms'].append(round(norm, 4) if math.isfinite(norm) else None)

    samples, cache = req['samples'], {}
    stats = {'grad_norms': [], 'skipped_nonfinite': 0, 'loss_pg': 0.0, 'kl': 0.0, 'clipfrac_num': 0.0,
             'tokens_scored': 0.0}
    if req['kind'] == 'sft':
        B = req.get('mini_batch', 16)
        for e in range(req.get('epochs', 1)):
            order = list(range(len(samples)))
            random.Random(f"{req.get('seed', 0)}:sft:{e}").shuffle(order)
            for m0 in range(0, len(order), B):
                mb = [samples[j] for j in order[m0:m0 + B]]
                mine = mb[rank::world]
                steps = [_load_sample(s, cache) for s in mine]
                tok = allsum([float(sum(pol.n_tokens(st) for st in steps))])[0] or 1.0
                for st in steps:
                    lp = pol.backward_step(st, 1.0 / tok)
                    stats['loss_pg'] += -lp / tok
                safe_step(stats)
    else:
        clip, beta = req.get('clip', 0.2), cfg.beta_kl
        n_mb = 1 + max((s['mb'] for s in samples), default=-1)
        mine = [[s for s in samples if s['mb'] == m][rank::world] for m in range(n_mb)]
        tok = [0.0] * n_mb
        aux = {}
        cap = int(os.environ.get('RSIGUI_MAX_SAMPLE_TOKENS', '0') or 0)
        stats['skipped_long'] = 0
        for m in range(n_mb):
            for s in mine[m]:
                st = _load_sample(s, cache)
                enc, sl = pol._encode(st)
                if cap and enc['input_ids'].shape[1] > cap:
                    stats['skipped_long'] += 1
                    continue
                tok[m] += s['w'] * (sl.stop - sl.start)
                need_grad = s['adv'] != 0.0 or beta > 0
                if not need_grad:
                    continue
                a = {}
                if beta > 0:
                    a['ref'] = ref_lp(enc, sl).cpu()
                if m > 0 and s['adv'] != 0.0:
                    with torch.no_grad():
                        a['old'] = pol._token_logprobs(enc, sl).detach().cpu()
                aux[(s['ep'], s['i'])] = a
        tok = [max(1.0, t) for t in allsum(tok)]
        for m in range(n_mb):
            for s in mine[m]:
                a = aux.get((s['ep'], s['i']))
                if a is None:
                    continue
                st = _load_sample(s, cache)
                enc, sl = pol._encode(st)
                lp = pol._token_logprobs(enc, sl)
                loss = lp.new_zeros(())
                if s['adv'] != 0.0:
                    old = a['old'].to(lp.device) if 'old' in a else lp.detach()
                    ratio = torch.exp(lp - old)
                    A = s['adv']
                    pg = -torch.minimum(ratio * A, torch.clamp(ratio, 1 - clip, 1 + clip) * A)
                    loss = loss + pg.sum()
                    stats['loss_pg'] += float(pg.sum()) * s['w'] / tok[m]
                    stats['clipfrac_num'] += float(((ratio - 1).abs() > clip).float().sum())
                if beta > 0:
                    d = a['ref'].to(lp.device) - lp
                    kl = torch.exp(d) - d - 1
                    loss = loss + beta * kl.sum()
                    stats['kl'] += float(kl.sum()) * s['w'] / tok[m]
                stats['tokens_scored'] += float(lp.numel())
                (loss * s['w'] / tok[m]).backward()
            safe_step(stats)
    red = allsum([stats['loss_pg'], stats['kl'], stats['clipfrac_num'], stats['tokens_scored']])
    if rank == 0:
        out = Path(req['out'])
        adapter = pol.save(out)
        torch.save(pol.opt.state_dict(), out / 'optim.pt')
        res = {'kind': req['kind'], 'samples': len(samples), 'world': world, 'loss_pg': red[0], 'kl': red[1],
               'clipfrac': red[2] / max(1.0, red[3]), 'tokens_scored': red[3], 'grad_norms': stats['grad_norms'],
               'skipped_nonfinite': stats['skipped_nonfinite'], 'adapter': str(adapter), 'optim': str(out / 'optim.pt'),
               'sec': round(time.time() - t0, 1),
               'peak_mem_gb': round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        (out / 'result.json').write_text(json.dumps(res, indent=1))
        (out / 'DONE').write_text(str(time.time()))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()

def artifact_lora(d: Path) -> dict:
    from rsigui.baselines.common import require_frozen
    require_frozen(d)
    return json.loads((Path(d) / 'policy.json').read_text())

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    w = sub.add_parser('worker')
    w.add_argument('--request', required=True)
    lo = sub.add_parser('load-lora', help="load a frozen artifact's adapter into the actor server")
    lo.add_argument('--artifact', required=True)
    lo.add_argument('--name', required=True)
    lo.add_argument('--executor-url', default=_actor.EXECUTOR_URL)
    a = ap.parse_args()
    if a.cmd == 'worker':
        _worker(Path(a.request))
    else:
        p = artifact_lora(Path(a.artifact))
        if p.get('dry_run'):
            raise SystemExit(f'{a.artifact} was frozen by a --dry-run (placeholder adapter): nothing to load')
        if not p.get('adapter'):
            print(f'the selected snapshot is the base model: evaluate with --model {BASE_MODEL}')
            return
        LoraServer(a.executor_url).load(a.name, Path(p['adapter']))
        print(f'loaded {p["adapter"]} as {a.name}; evaluate with scripts/eval_method.py --model {a.name}')

if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    main()

__all__ = ['policy_cfg', 'clone_executor', 'recording_runtimes', 'wave_all', 'drop_pngs', 'load_records', 'tool_call',
           'record_valid', 'record_text', 'record_obs', 'step_lines', 'last_image', 'plan_samples', 'LoraServer',
           'LoraUnavailable', 'lora_name', 'Trainer', 'dry_run_update', 'artifact_lora']
