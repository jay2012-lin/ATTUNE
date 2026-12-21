from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TORCHRUN = ROOT / 'envs/venv/train/bin/torchrun'

def launch(req_path: Path, gpus: str) -> dict:
    from rsigui.baselines.policy_loop import MODEL_PATH
    req = json.loads(Path(req_path).read_text())
    out = Path(req['out'])
    if (out / 'DONE').exists():
        return json.loads((out / 'result.json').read_text())
    req.setdefault('model_path', MODEL_PATH)
    Path(req_path).write_text(json.dumps(req))
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': gpus, 'PYTHONPATH': str(ROOT), 'TOKENIZERS_PARALLELISM': 'false',
           'OMP_NUM_THREADS': '8'}
    log = Path(req_path).with_suffix('.log')
    cmd = [str(TORCHRUN), '--standalone', '--nproc_per_node', str(len(gpus.split(','))), str(Path(__file__).resolve()),
           'worker', '--request', str(req_path)]
    print(f'[kto] {" ".join(cmd)} (GPUs {gpus}, log {log})', flush=True)
    with open(log, 'a') as f:
        rc = subprocess.run(cmd, env=env, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not (out / 'DONE').exists():
        raise RuntimeError(f'KTO update failed (exit {rc}); see {log}')
    return json.loads((out / 'result.json').read_text())

def worker(req_path: Path) -> None:
    import torch
    import torch.distributed as dist

    from rsigui.baselines.policy_loop import _load_sample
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
    cfg = PGConfig(lr=req['lr'], beta_kl=0.0, max_grad_norm=req.get('max_grad_norm', 1.0), seed=req.get('seed', 0),
                   lora_rank=req.get('lora_rank', 16), lora_alpha=req.get('lora_alpha', 32))
    pol = ExecutorPolicy(req['model_path'], cfg, device=f'cuda:{local}', adapter_init=req.get('adapter_init'))
    mode = req.get('mode', 'kto')
    if mode == 'kto':
        pol.model.load_adapter(req['ref_adapter'], adapter_name='ref', is_trainable=False)
        pol.model.set_adapter('policy')
    beta = float(req.get('beta', 0.1))
    samples = req['samples']
    n_d = sum(1 for s in samples if s['label'] > 0)
    n_u = sum(1 for s in samples if s['label'] < 0)
    lam_u = min(2.0, max(0.5, n_d / max(1, n_u)))

    def allsum(vals):
        t = torch.tensor(vals, dtype=torch.float64, device=f'cuda:{local}')
        if world > 1:
            dist.all_reduce(t)
        return t.tolist()

    cache: dict = {}
    refs: dict = {}

    def ref_sum(st) -> float:
        enc, sl = pol._encode(st)
        with torch.no_grad():
            pol.model.set_adapter('ref', inference_mode=True)
            try:
                return float(pol._token_logprobs(enc, sl).sum())
            finally:
                pol.model.set_adapter('policy')

    order = list(range(len(samples)))
    B = req.get('mini_batch', 16)
    cap = int(os.environ.get('RSIGUI_MAX_SAMPLE_TOKENS', '0') or 0)
    stats = {'skipped_long': 0, 'grad_norms': [], 'skipped': 0, 'loss': 0.0, 'r_d': 0.0, 'r_u': 0.0, 'n_d': 0, 'n_u': 0}
    z0 = 0.0
    for e in range(req.get('epochs', 1)):
        random.Random(f"{req.get('seed', 0)}:kto:{e}").shuffle(order)
        for m0 in range(0, len(order), B):
            mb = order[m0:m0 + B]
            mine = mb[rank::world]
            wsum = allsum([float(sum(samples[j].get('w', 1.0) * (1.0 if samples[j]['label'] > 0 else lam_u)
                                     for j in mb if j in mine))])[0] or 1.0
            wtok = 1.0
            if mode in ('wsft', 'opd'):
                wtok = allsum([float(sum(samples[j].get('w', 1.0) * pol.n_tokens(_load_sample(samples[j], cache))
                                         for j in mine))])[0] or 1.0
            rs = []
            for j in mine:
                s = samples[j]
                st = _load_sample(s, cache)
                if cap and pol._encode(st)[0]['input_ids'].shape[1] > cap:
                    stats['skipped_long'] += 1
                    continue
                if mode == 'opd' and s.get('neg'):
                    enc, sl = pol._encode(st)
                    lp = pol._token_logprobs(enc, sl)
                    la = lp[int(s.get('a0') or 0):]
                    loss = s.get('w', 1.0) * (-torch.log1p(-la.exp().clamp(max=0.999))).sum() / wtok
                    loss.backward()
                    stats['loss'] += float(loss)
                    continue
                if mode == 'opd' and 'tlp' not in s:
                    enc, sl = pol._encode(st)
                    loss = -s.get('w', 1.0) * pol._token_logprobs(enc, sl).sum() / wtok
                    loss.backward()
                    stats['loss'] += float(loss)
                    continue
                if mode == 'opd':
                    enc, sl = pol._encode(st)
                    ids = enc['input_ids'][0, sl].tolist()
                    if ids != s['ids']:
                        stats['skipped'] += 1
                        continue
                    lp = pol._token_logprobs(enc, sl)
                    tlp = torch.tensor(s['tlp'], dtype=lp.dtype, device=lp.device)
                    adv = (tlp - lp.detach()).clamp(-float(req.get('adv_clip', 10)), float(req.get('adv_clip', 10)))
                    if s.get('pos_only'):
                        adv = adv.clamp(min=0.0)
                    if s.get('a0') is not None and (s.get('aw', 1.0) != 1.0 or s.get('tw0', 1.0) != 1.0):
                        tw = torch.full_like(adv, float(s.get('tw0', 1.0)))
                        tw[int(s['a0']):] = float(s.get('aw', 1.0))
                        adv = adv * tw
                    loss = -s.get('w', 1.0) * (adv * lp).sum() / wtok
                    loss.backward()
                    stats['loss'] += float(loss)
                    stats['r_d'] += float((lp.detach() - tlp).sum())
                    stats['n_d'] += len(ids)
                    continue
                if mode == 'wsft':
                    enc, sl = pol._encode(st)
                    lp = pol._token_logprobs(enc, sl)
                    loss = -s.get('w', 1.0) * lp.sum() / wtok
                    loss.backward()
                    stats['loss'] += float(loss)
                    continue
                if j not in refs:
                    refs[j] = ref_sum(st)
                enc, sl = pol._encode(st)
                lp = pol._token_logprobs(enc, sl).sum()
                r = lp - refs[j]
                if s['label'] > 0:
                    loss = 1.0 - torch.sigmoid(beta * (r - z0))
                    lam = 1.0
                    stats['r_d'] += float(r)
                    stats['n_d'] += 1
                else:
                    loss = 1.0 - torch.sigmoid(beta * (z0 - r))
                    lam = lam_u
                    stats['r_u'] += float(r)
                    stats['n_u'] += 1
                (loss * lam * s.get('w', 1.0) / wsum).backward()
                stats['loss'] += float(loss) * lam * s.get('w', 1.0) / wsum
                rs.append(float(r))
            pol.allreduce_grads()
            norm = float(torch.nn.utils.clip_grad_norm_(pol.params, cfg.max_grad_norm))
            if math.isfinite(norm):
                pol.opt.step()
            else:
                stats['skipped'] += 1
            pol.opt.zero_grad(set_to_none=True)
            stats['grad_norms'].append(round(norm, 4) if math.isfinite(norm) else None)
            tot = allsum([sum(rs), float(len(rs))])
            if tot[1] > 0:
                z0 = max(0.0, 0.9 * z0 + 0.1 * tot[0] / tot[1])
    red = allsum([stats['loss'], stats['r_d'], stats['r_u'], float(stats['n_d']), float(stats['n_u']),
                  float(stats['skipped_long'])])
    if rank == 0:
        out = Path(req['out'])
        adapter = pol.save(out)
        res = {'kind': mode, 'samples': len(samples), 'desirable': n_d, 'undesirable': n_u, 'lambda_u': lam_u,
               'beta': beta, 'world': world, 'loss_sum': red[0], 'mean_r_desirable': red[1] / max(1.0, red[3]),
               'mean_r_undesirable': red[2] / max(1.0, red[4]), 'z0_final': z0, 'grad_norms': stats['grad_norms'],
               'skipped_nonfinite': stats['skipped'], 'skipped_long': red[5], 'adapter': str(adapter), 'optim': None,
               'sec': round(time.time() - t0, 1), 'peak_mem_gb': round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        (out / 'result.json').write_text(json.dumps(res, indent=1))
        (out / 'DONE').write_text(str(time.time()))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['launch', 'worker'])
    ap.add_argument('--request', required=True)
    ap.add_argument('--gpus', default='0')
    a = ap.parse_args()
    if a.cmd == 'launch':
        print(json.dumps({k: v for k, v in launch(Path(a.request), a.gpus).items() if k != 'grad_norms'}), flush=True)
    else:
        worker(Path(a.request))

if __name__ == '__main__':
    main()
