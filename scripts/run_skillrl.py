from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rsigui import actor

from rsigui.baselines import policy_loop as PL
from rsigui.baselines import skillrl as S
from rsigui.baselines.common import (RunCtx, read_json, select_best, training_stream, val_queries, validate,
                                     write_json, write_summary)
from rsigui.baselines.embed import Embedder
from rsigui.baselines.writer import WRITER_MODEL, WRITER_URL, Writer
from rsigui.core.rollout import train_config
from rsigui.domains import family_of, success

DEFAULTS = {
    'group': 8, 'steps': None,
    'collect': 40, 'demo': {'osworld': 20, 'vwa_shopping': 20},
    'demo_url': 'http://localhost:8003/v1', 'demo_model': 'qwen3.8-27b',
    'lr': 1e-5, 'beta_kl': 0.01, 'clip': 0.2, 'mini_batch': 128, 'max_steps_per_traj': 32, 'invalid_penalty': 0.1,
    'lora_rank': 16, 'lora_alpha': 32,
    'sft': {'epochs': 2, 'lr': 1e-4, 'mini_batch': 16, 'max_steps_per_traj': 32},
    'evolve_every': 5, 'evolve_window': 5, 'evolve_threshold': 0.4, 'evolve_failures': 10,
    'val_every': 10, 'val_queries': 16, 'distill_workers': 8,
}

def params(cfg: dict) -> dict:
    p = {**DEFAULTS, **cfg.get('skillrl', {})}
    p['sft'] = {**DEFAULTS['sft'], **cfg.get('skillrl', {}).get('sft', {})}
    return p

def plan(ctx, p) -> dict:
    out = {'A': {}, 'B': {}}
    for d in ctx.rts:
        b = int(p['demo'].get(d, 0)) if isinstance(p['demo'], dict) else 0
        out['B'][d] = b
        out['A'][d] = max(0, int(p['collect']) - b)
    fit = min((ctx.quota - out['A'][d] - out['B'][d]) // p['group'] for d in ctx.rts)
    out['steps'] = int(p['steps']) if p['steps'] is not None else fit
    if out['steps'] > fit:
        raise SystemExit(f'skillrl.steps={out["steps"]} does not fit the per-domain quota {ctx.quota} (max {fit})')
    return out

class Run:
    def __init__(self, args):
        self.args = args
        self.ctx = RunCtx('skillrl', Path(args.run_dir), Path(args.config) if args.config else None, args.executor_url)
        self.run = self.ctx.run
        self.p = params(self.ctx.cfg)
        self.plan = plan(self.ctx, self.p)
        self.st = read_json(self.run / 'state.json') or {'phase': 'collect', 'step': 0, 'adapter': None, 'optim': None,
                                                          'ref_adapter': None, 'vals': {}, 'evolved': [], 'snapshots': []}
        self.plain = PL.recording_runtimes(self.ctx)
        self.writer = {r: Writer(self.run / 'writer_ledger.jsonl', role=r, base_url=args.writer_url, model=args.writer_model)
                       for r in ('distiller', 'bank_builder', 'sft_rewriter', 'updater')}
        self.emb = Embedder(S.EMBED_MODEL, device=args.embed_device, cache=self.run / 'embed_cache_qwen.jsonl')
        self.retr = S.Retriever(self.emb)
        self.trainer = PL.Trainer(args.train_gpus, args.dry_run, args.model_path)
        self.server = PL.LoraServer(args.executor_url)
        self.lora = None
        self._rlock = threading.Lock()
        steps = self.plan['steps']
        n = steps + max(self.plan['A'][d] + self.plan['B'][d] for d in self.ctx.rts)
        self.stream = training_stream(self.ctx.rts, self.ctx.cfg, n, self.run / 'stream.json')
        print(f"SkillRL: {len(self.ctx.rts)} domains, quota {self.ctx.quota}/domain, A {self.plan['A']}, B {self.plan['B']}, "
              f"{steps} RL steps x {self.p['group']} rollouts, dry_run={args.dry_run}", flush=True)

    def save(self):
        write_json(self.run / 'state.json', self.st)
        self.ctx.clock.save()

    def fams(self) -> list[str]:
        return sorted({family_of(d) for d in self.ctx.rts})

    def bank_path(self, step: int, fam: str) -> Path:
        return self.run / 'bank' / f'step{step:04d}' / f'{fam}.json'

    def banks(self, step: int) -> dict:
        return {f: read_json(self.bank_path(step, f)) or S.empty_bank(f) for f in self.fams()}

    def latest_banks(self) -> dict:
        steps = sorted(int(p.name[4:]) for p in (self.run / 'bank').glob('step*') if p.is_dir())
        out = {}
        for f in self.fams():
            for s in reversed(steps):
                if self.bank_path(s, f).exists():
                    out[f] = read_json(self.bank_path(s, f))
                    break
            out.setdefault(f, S.empty_bank(f))
        return out

    def procedure_for(self, banks: dict, log: bool = True):
        def proc(d, task):
            r = self.retr.retrieve(banks[family_of(d)], d, task.template, task.goal)
            if log:
                with self._rlock, open(self.run / 'retrievals.jsonl', 'a') as f:
                    f.write(json.dumps({'domain': d, 'template': task.template, 'seed': task.seed, 'category': r['task_type'],
                                        'general': [s.get('skill_id') for s in r['general_skills']],
                                        'task': [s.get('skill_id') for s in r['task_specific_skills']],
                                        't': time.time()}) + '\n')
            return S.format_for_prompt(r)
        return proc

    def serve(self, adapter: str | None, step: int) -> None:
        if self.args.dry_run or not adapter:
            return
        name = PL.lora_name('skillrl', self.run, step)
        self.server.load(name, Path(adapter))
        self.server.unload(self.lora)
        self.lora = name
        print(f'[serve] {adapter} loaded as {name}', flush=True)

    def model(self) -> str | None:
        return self.lora

    def collect_stage(self):
        A, B, steps = self.plan['A'], self.plan['B'], self.plan['steps']
        jobs = {d: [(t, s, j) for j, (t, s) in enumerate(self.stream[d][steps:steps + A[d]])] for d in self.ctx.rts if A[d]}
        if jobs:
            got = PL.wave_all(self.ctx, jobs, self.run / 'collect', train_config())
            print(f"[A] collection: { {d: len(v) for d, v in got.items()} }", flush=True)
        bj = {d: [(t, s, j) for j, (t, s) in enumerate(self.stream[d][steps + A[d]:steps + A[d] + B[d]])]
              for d in self.ctx.rts if B[d]}
        if bj:
            demo_rts = {d: SimpleNamespace(envs=self.ctx.rts[d].envs, domain=d, executor=self._demo_executor(d))
                        for d in bj}
            got = PL.wave_all(self.ctx, bj, self.run / 'demo', train_config(), rts=demo_rts)
            print(f"[B] 27B demonstrations: { {d: len(v) for d, v in got.items()} }", flush=True)

    def _demo_executor(self, d):
        from rsigui.baselines.recording import RecordingExecutor
        ex = self.plain[d]
        return RecordingExecutor(base_url=self.p['demo_url'], model=self.p['demo_model'], max_tokens=ex.max_tokens,
                                 temperature=ex.temperature, settle_sec=ex.settle_sec, image_side=ex.image_side,
                                 action_space=ex.space, history_window=ex.history_window)

    def stage_episodes(self) -> list[tuple[str, Path]]:
        out = []
        for sub in ('collect', 'demo'):
            for p in sorted((self.run / sub).glob('*__*')):
                if (p / 'traj.json').exists():
                    out.append((json.loads((p / 'traj.json').read_text())['domain'], p))
        return out

    def distill_stage(self):
        eps = self.stage_episodes()

        def one(de):
            d, ep = de
            if not (ep / 'memory.json').exists():
                write_json(ep / 'memory.json', S.distill(self.writer['distiller'], ep, d))
            return read_json(ep / 'memory.json')
        with ThreadPoolExecutor(self.p['distill_workers']) as ex:
            mems = list(ex.map(one, eps))
        by_fam: dict[str, list] = {}
        for m in mems:
            by_fam.setdefault(family_of(m['domain']), []).append(m)
        for fam in self.fams():
            if not self.bank_path(0, fam).exists():
                bank = S.build_bank(self.writer['bank_builder'], fam, by_fam.get(fam, []), self.ctx.leak)
                write_json(self.bank_path(0, fam), bank)
                b = bank
                print(f"[distill] {fam}: {len(b['general_skills'])} general, "
                      f"{sum(len(v) for v in b['task_specific_skills'].values())} task-specific in "
                      f"{len(b['task_specific_skills'])} categories, {len(b['common_mistakes'])} mistakes "
                      f"(from {len(by_fam.get(fam, []))} trajectories)", flush=True)

    def sft_stage(self):
        import random
        banks = self.banks(0)
        sp = self.p['sft']
        samples = []
        for d, ep in self.stage_episodes():
            traj = json.loads((ep / 'traj.json').read_text())
            if not success(d, float(traj['reward'])):
                continue
            recs = PL.load_records(ep)
            if not recs or len(recs) != len(traj['report']['steps']):
                print(f'[sft] {ep.name}: {len(recs)} records vs {len(traj["report"]["steps"])} steps: skipped', flush=True)
                continue
            T, k = len(recs), sp['max_steps_per_traj']
            idx = list(range(T)) if T <= k else sorted(random.Random(f'sft:{ep.name}').sample(range(T), k))
            task = SimpleNamespace(template=traj['template'], seed=traj['seed'], goal=traj['goal'])
            proc = S.procedure_text(banks[family_of(d)], self.retr, d, task)
            cache = ep / 'sft.json'
            if not cache.exists():
                th = S.rewrite_thoughts(self.writer['sft_rewriter'], ep, d, proc, idx)
                write_json(cache, {'thoughts': {str(i): t for i, t in th.items()}, 'idx': idx})
            th = {int(i): t for i, t in read_json(cache)['thoughts'].items()}
            for i in idx:
                r = recs[i]
                samples.append({'ep': str(ep), 'i': i, 'w': 1.0, 'mb': 0,
                                'system': S.with_procedure(r['messages'][0]['content'], proc),
                                'raw': S.replace_thought(r['raw'], th[i]) if i in th else r['raw'],
                                'rewritten': i in th})
        print(f'[sft] {len(samples)} step samples ({sum(s["rewritten"] for s in samples)} rewritten) from '
              f'{len({s["ep"] for s in samples})} successful trajectories', flush=True)
        if not samples:
            print('[sft] no successful collection/demonstration trajectory: SFT skipped (RL starts from the base model, '
                  'KL reference = base)', flush=True)
            return None
        req = {'kind': 'sft', 'samples': samples, 'out': str(self.run / 'adapters' / 'sft'), 'lr': sp['lr'],
               'epochs': sp['epochs'], 'mini_batch': sp['mini_batch'], 'seed': self.ctx.seed,
               'lora_rank': self.p['lora_rank'], 'lora_alpha': self.p['lora_alpha']}
        res = self.trainer.update(req, self.run / 'train' / 'sft.json')
        print(f'[sft] done: {json.dumps({k: v for k, v in res.items() if k != "tokens_per_minibatch"})[:600]}', flush=True)
        return res['adapter']

    def rl_step(self, k: int):
        t0 = time.time()
        G = self.p['group']
        banks = self.latest_banks()
        jobs = {}
        for d in self.ctx.rts:
            if self.ctx.left(d) >= G or (self.run / 'rollouts' / f'step{k:04d}').exists():
                t, s = self.stream[d][k - 1]
                jobs[d] = [(t, s, r) for r in range(G)]
        out = self.run / 'rollouts' / f'step{k:04d}'
        eps = PL.wave_all(self.ctx, jobs, out, PL.policy_cfg(), model=self.model(), procedure_for=self.procedure_for(banks))
        t_roll = time.time() - t0
        trajs, gstats = [], {}
        for d, es in eps.items():
            if len(es) < 2:
                gstats[d] = {'episodes': len(es), 'skipped': 'fewer than 2 rollouts'}
                continue
            rows, st = S.step_advantages(es, self.ctx.rts[d].executor.space, self.p['invalid_penalty'])
            trajs += rows
            gstats[d] = {'episodes': len(es), **st}
        samples, sstats = PL.plan_samples(trajs, self.p['max_steps_per_traj'], self.p['mini_batch'], f'{self.ctx.seed}:{k}')
        req = {'kind': 'pg', 'samples': samples, 'out': str(self.run / 'adapters' / f'step{k:04d}'),
               'adapter_init': self.st['adapter'], 'optim_init': self.st['optim'], 'ref_adapter': self.st['ref_adapter'],
               'lr': self.p['lr'], 'beta_kl': self.p['beta_kl'], 'clip': self.p['clip'], 'seed': self.ctx.seed,
               'lora_rank': self.p['lora_rank'], 'lora_alpha': self.p['lora_alpha']}
        t1 = time.time()
        res = self.trainer.update(req, self.run / 'train' / f'step{k:04d}.json')
        t_train = time.time() - t1
        prev_adapter_dir = Path(self.st['adapter']).parent if self.st['adapter'] and 'step' in Path(self.st['adapter']).parent.name else None
        prev_optim = self.st['optim']
        self.st['adapter'], self.st['optim'] = res['adapter'], res.get('optim')
        self.serve(self.st['adapter'], k)
        for es in eps.values():
            for ep in es:
                PL.drop_pngs(ep)
        evo = self.evolve(k) if k % self.p['evolve_every'] == 0 and k not in self.st['evolved'] else None
        snap = k % self.p['val_every'] == 0 or k == self.plan['steps']
        if snap:
            self.snapshot(k)
        if prev_adapter_dir and prev_adapter_dir.exists():
            ps = int(prev_adapter_dir.name[4:])
            if ps not in self.st['snapshots']:
                shutil.rmtree(prev_adapter_dir, ignore_errors=True)
        if prev_optim and prev_optim != self.st['optim'] and Path(prev_optim).exists():
            Path(prev_optim).unlink()
        row = {'step': k, 'groups': gstats, 'samples': sstats, 'train': {kk: v for kk, v in res.items()
                                                                           if kk not in ('tokens_per_minibatch',)},
               'evolution': evo, 'snapshot': snap, 'used': dict(self.ctx.ledger.used), 'lora': self.lora,
               't_rollout': round(t_roll), 't_train': round(t_train), 'sec': round(time.time() - t0)}
        with open(self.run / 'train_log.jsonl', 'a') as f:
            f.write(json.dumps(row) + '\n')
        means = {d: round(sum(g['rewards']) / len(g['rewards']), 3) for d, g in gstats.items() if g.get('rewards')}
        print(f"[step {k}] reward {means}, {sstats['samples']} samples ({sstats['nonzero_adv_samples']} non-zero) in "
              f"{sstats['minibatches']} mini-batches, rollout {row['t_rollout']}s, train {row['t_train']}s", flush=True)

    def evolve(self, k: int) -> dict:
        lo = max(1, k - self.p['evolve_window'] + 1)
        banks = self.latest_banks()
        report = {}
        for fam in self.fams():
            stats: dict[str, list] = {}
            for s in range(k, lo - 1, -1):
                for tj in sorted((self.run / 'rollouts' / f'step{s:04d}').glob('*/traj.json')):
                    t = json.loads(tj.read_text())
                    if family_of(t['domain']) != fam:
                        continue
                    c = S.bucket(t['domain'], t['template'], t['goal'])
                    stats.setdefault(c, []).append((success(t['domain'], float(t['reward'])), tj.parent, t['domain']))
            rates = {c: sum(o for o, _, _ in v) / len(v) for c, v in stats.items() if v}
            low = [c for c, r in rates.items() if r < self.p['evolve_threshold']]
            fails = [(ep, d) for c in low for o, ep, d in stats[c] if not o][:self.p['evolve_failures']]
            added, dropped = [], []
            if fails:
                ex = [S.failure_example(ep, d) for ep, d in fails]
                added, dropped = S.update_skills(self.writer['updater'], banks[fam], ex, self.ctx.leak, f'{fam}:evolve{k}')
            write_json(self.bank_path(k, fam), banks[fam])
            report[fam] = {'rates': {c: round(r, 3) for c, r in rates.items()}, 'low': low, 'failures': len(fails),
                           'added': [s['skill_id'] for s in added], 'leak_dropped': len(dropped),
                           'general_skills': len(banks[fam]['general_skills'])}
            with open(self.run / 'evolution_log.jsonl', 'a') as f:
                f.write(json.dumps({'step': k, 'family': fam, **report[fam], 'new_skills': added, 'dropped': dropped,
                                    't': time.time()}) + '\n')
        self.st['evolved'].append(k)
        self.save()
        print(f'[evolve {k}] ' + '; '.join(f"{f}: low {r['low']} +{len(r['added'])}" for f, r in report.items()), flush=True)
        return report

    def snapshot(self, k: int):
        banks = self.latest_banks() if k > 0 else self.banks(0)
        if k not in self.st['snapshots']:
            for fam, bank in banks.items():
                self.ctx.store.write(k, fam, {f'{fam}.json': json.dumps(bank, indent=1, ensure_ascii=False)},
                                     S.max_injected(bank),
                                     extra={'general': len(bank['general_skills']),
                                            'task_specific': sum(len(v) for v in bank['task_specific_skills'].values()),
                                            'mistakes': len(bank['common_mistakes']), 'step': k})
            pol = {'step': k, 'adapter': self.st['adapter'], 'base_model': PL.BASE_MODEL, 'dry_run': self.args.dry_run,
                   'lora_rank': self.p['lora_rank'], 'served_as_during_training': self.lora}
            self.ctx.store.write(k, '_policy', {'policy.json': json.dumps(pol, indent=1)}, None)
            self.st['snapshots'].append(k)
            self.save()
        if str(k) in self.st['vals']:
            return
        res = {}
        for d in self.ctx.rts:
            ex = copy.copy(self.plain[d])
            if self.lora:
                ex.model = self.lora
            vq = val_queries(self.ctx.rts[d], self.ctx.seed, self.p['val_queries'])
            bank = banks[family_of(d)]
            r = validate(self.run, d, self.ctx.raw[d], ex, vq, lambda task, d=d, bank=bank: S.procedure_text(bank, self.retr, d, task),
                         f's{k}')
            res[d] = r['mean']
        ms = [v for v in res.values() if v is not None]
        self.st['vals'][str(k)] = {'domains': res, 'mean': sum(ms) / len(ms) if ms else None}
        self.save()
        print(f'[val s{k}] {res} -> mean {self.st["vals"][str(k)]["mean"]}', flush=True)

    def go(self):
        if not self.args.dry_run:
            self.server.check()
        if self.st['phase'] == 'collect':
            self.collect_stage()
            self.st['phase'] = 'distill'
            self.save()
        if self.st['phase'] == 'distill':
            self.distill_stage()
            self.st['phase'] = 'sft'
            self.save()
        if self.st['phase'] == 'sft':
            a = self.sft_stage()
            self.st.update({'adapter': a, 'ref_adapter': a, 'optim': None, 'phase': 'rl'})
            for _, ep in self.stage_episodes():
                PL.drop_pngs(ep)
            self.save()
        self.serve(self.st['adapter'], self.st['step'])
        if self.st['phase'] == 'rl':
            self.snapshot(0)
            while self.st['step'] < self.plan['steps']:
                k = self.st['step'] + 1
                self.rl_step(k)
                self.st['step'] = k
                self.save()
            self.st['phase'] = 'select'
            self.save()
        return self.finish()

    def finish(self):
        scores = sorted((int(k), v['mean']) for k, v in self.st['vals'].items())
        k = select_best(scores)
        chosen = {fam: k for fam in self.fams()}
        chosen['_policy'] = k
        out = self.ctx.store.freeze(chosen, {'step': k, 'val': {s: v for s, v in self.st['vals'].items()},
                                             'rule': 'earliest best mean of the domain val means'})
        self.st['phase'] = 'done'
        self.save()
        pol = json.loads((out / 'policy.json').read_text())
        fams = {f: {kk: v for kk, v in m.items() if kk != 'files'}
                for f, m in json.loads((out / 'manifest.json').read_text())['families'].items()}
        s = write_summary(self.run, 'skillrl', self.ctx.ledger, self.ctx.clock,
                          {'artifact': str(out), 'chosen_step': k, 'policy': pol, 'families': fams,
                           'vals': self.st['vals'], 'plan': self.plan, 'params': self.p, 'dry_run': self.args.dry_run})
        print(json.dumps({kk: s[kk] for kk in ('artifact', 'chosen_step', 'train_trajectories', 'val_episodes_total',
                                               'writer_27b_total', 'wall_sec')}, indent=1))
        return s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None, help='R2Flow-format JSON (required for a new run; stored in the run dir)')
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--train-gpus', default=None, help='GPUs of the policy update, e.g. 4,5 (DDP over the pair)')
    ap.add_argument('--dry-run', action='store_true', help='everything except the GPU update and the LoRA hot-load')
    ap.add_argument('--executor-url', default=actor.EXECUTOR_URL)
    ap.add_argument('--writer-url', default=WRITER_URL)
    ap.add_argument('--writer-model', default=WRITER_MODEL)
    ap.add_argument('--model-path', default=PL.MODEL_PATH)
    ap.add_argument('--embed-device', default='cpu')
    args = ap.parse_args()
    try:
        Run(args).go()
    except PL.LoraUnavailable as e:
        raise SystemExit(f'ERROR: {e}')
    except Exception:
        traceback.print_exc()
        raise SystemExit('run failed (re-run the same command to resume)')

if __name__ == '__main__':
    main()
