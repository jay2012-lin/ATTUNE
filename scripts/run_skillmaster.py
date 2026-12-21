from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import shutil
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rsigui import actor
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

from rsigui.baselines import policy_loop as PL
from rsigui.baselines import skillmaster as M
from rsigui.baselines import skillrl as S
from rsigui.baselines.common import RunCtx, read_json, select_best, training_stream, write_json, write_summary
from rsigui.baselines.embed import Embedder
from rsigui.baselines.writer import WRITER_MODEL, WRITER_URL, Writer
from rsigui.domains import family_of

_spec = importlib.util.spec_from_file_location('run_skillrl', ROOT / 'scripts' / 'run_skillrl.py')
RS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RS)

DEFAULTS = {
    **{k: v for k, v in RS.DEFAULTS.items() if k not in ('evolve_every', 'evolve_window', 'evolve_threshold',
                                                         'evolve_failures')},
    'cold_start_from': 'runs/baselines_rsi/skillrl', 'review_sft_max': None,
    'probe_k': M.PROBE_K, 'gamma_wl': M.GAMMA_WL, 'review_weight': M.REVIEW_WEIGHT, 'max_candidates': 1,
    'review_workers': 16, 'max_steps_per_traj': 32,
}

def params(cfg: dict) -> dict:
    own = cfg.get('skillmaster', {})
    p = {**DEFAULTS, **{k: v for k, v in cfg.get('skillrl', {}).items() if k in ('demo_url', 'demo_model')}, **own}
    p['sft'] = {**DEFAULTS['sft'], **own.get('sft', {})}
    return p

class Run(RS.Run):

    def __init__(self, args):
        self.args = args
        self.ctx = RunCtx('skillmaster', Path(args.run_dir), Path(args.config) if args.config else None,
                          args.executor_url)
        self.run = self.ctx.run
        self.p = params(self.ctx.cfg)
        self.plan = RS.plan(self.ctx, {**self.p, 'steps': None})
        self.max_steps = min(self.plan['steps'], int(self.p['steps'])) if self.p['steps'] is not None else self.plan['steps']
        self.st = read_json(self.run / 'state.json') or {
            'phase': 'cold_start', 'cs_phase': 'collect', 'cold_start': None, 'charged': False, 'step': 0,
            'adapter': None, 'optim': None, 'ref_adapter': None, 'action_sft': None, 'vals': {}, 'snapshots': []}
        self.plain = PL.recording_runtimes(self.ctx)
        self.writer = {r: Writer(self.run / 'writer_ledger.jsonl', role=r, base_url=args.writer_url, model=args.writer_model)
                       for r in ('distiller', 'bank_builder', 'sft_rewriter', 'review_sft')}
        self.emb = Embedder(S.EMBED_MODEL, device=args.embed_device, cache=self.run / 'embed_cache_qwen.jsonl')
        self.retr = M.Retriever(self.emb)
        self.trainer = PL.Trainer(args.train_gpus, args.dry_run, args.model_path)
        self.server = PL.LoraServer(args.executor_url)
        self.reviewer = M.ReviewLLM(args.executor_url)
        self.lora = None
        import threading
        self._rlock = threading.Lock()
        n = self.plan['steps'] + max(self.plan['A'][d] + self.plan['B'][d] for d in self.ctx.rts)
        self.stream = training_stream(self.ctx.rts, self.ctx.cfg, n, self.run / 'stream.json')
        self.src = self._cold_start_source()
        if self.src is not None:
            self.ctx.note([ep for _, ep in self.source_episodes()])
        print(f"SkillMaster: {len(self.ctx.rts)} domains, quota {self.ctx.quota}/domain, cold start "
              f"{'shared from ' + str(self.src) if self.src else 'own (A ' + str(self.plan['A']) + ', B ' + str(self.plan['B']) + ')'}, "
              f"<= {self.max_steps} RL steps x {self.p['group']} rollouts (+ <= {2 * self.p['probe_k']} probes per domain), "
              f"dry_run={args.dry_run}", flush=True)

    def serve(self, adapter: str | None, step: int) -> None:
        if self.args.dry_run or not adapter:
            return
        name = PL.lora_name('skillmaster', self.run, step)
        self.server.load(name, Path(adapter))
        self.server.unload(self.lora)
        self.lora = name
        print(f'[serve] {adapter} loaded as {name}', flush=True)

    def banks_before(self, k: int) -> dict:
        steps = sorted((int(p.name[4:]) for p in (self.run / 'bank').glob('step*') if p.is_dir()), reverse=True)
        out = {}
        for f in self.fams():
            for s in steps:
                if s < k and self.bank_path(s, f).exists():
                    out[f] = read_json(self.bank_path(s, f))
                    break
            out.setdefault(f, S.empty_bank(f))
        return out

    def left_ok(self, d: str, n: int) -> bool:
        return self.ctx.left(d) >= n

    def _cold_start_source(self) -> Path | None:
        if self.st.get('cold_start') == 'own':
            return None
        src = self.p.get('cold_start_from')
        if not src:
            return None
        src = (ROOT / src).resolve() if not Path(src).is_absolute() else Path(src)
        ok = (src / 'adapters' / 'sft' / 'DONE').exists() and all(
            (src / 'bank' / 'step0000' / f'{f}.json').exists() for f in self.fams()) and \
            (read_json(src / 'state.json', {}) or {}).get('phase') in ('rl', 'select', 'done')
        if ok:
            from rsigui import actor
            sft = (read_json(src / 'adapters' / 'sft' / 'result.json', {}) or {}).get('adapter')
            owner = actor.adapter_actor(sft) if sft else None
            if owner is not None and owner != actor.NAME:
                raise SystemExit(f'cold_start_from {src} is a {owner} SkillRL run but RSIGUI_ACTOR={actor.NAME}: '
                                 f'set "skillmaster": {{"cold_start_from": <a {actor.NAME} SkillRL run>}} in the config')
        if not ok:
            if self.st.get('cold_start') == 'shared':
                raise SystemExit(f'the shared cold start {src} is no longer complete')
            print(f'note: {src} has no finished SkillRL cold start (bank/step0000 for every family + adapters/sft): '
                  f'this run does the cold start itself', flush=True)
            return None
        return src

    def source_episodes(self) -> list[tuple[str, Path]]:
        if self.src is None:
            return self.stage_episodes()
        out = []
        for sub in ('collect', 'demo'):
            for p in sorted((self.src / sub).glob('*__*')):
                if (p / 'traj.json').exists():
                    d = json.loads((p / 'traj.json').read_text())['domain']
                    if d in self.ctx.rts:
                        out.append((d, p))
        return out

    def cold_start(self):
        if self.src is not None:
            self.st['cold_start'] = 'shared'
            for f in self.fams():
                if not self.bank_path(0, f).exists():
                    write_json(self.bank_path(0, f), read_json(self.src / 'bank' / 'step0000' / f'{f}.json'))
            if not self.st['charged']:
                n = {}
                for d, _ in self.source_episodes():
                    self.ctx.ledger.charge(d)
                    n[d] = n.get(d, 0) + 1
                self.st['charged'] = True
                print(f'[cold start] shared with {self.src}: initial SkillBank + action SFT adapter reused; '
                      f'{n} trajectories charged to this budget', flush=True)
            sft = json.loads((self.src / 'adapters' / 'sft' / 'result.json').read_text())
            self.st['action_sft'] = sft['adapter']
            self.save()
            return
        self.st['cold_start'] = 'own'
        if self.st['cs_phase'] == 'collect':
            self.collect_stage()
            self.st['cs_phase'] = 'distill'
            self.save()
        if self.st['cs_phase'] == 'distill':
            self.distill_stage()
            self.st['cs_phase'] = 'sft'
            self.save()
        if self.st['cs_phase'] == 'sft':
            self.st['action_sft'] = self.sft_stage()
            self.st['cs_phase'] = 'done'
            self.save()

    def review_sft_stage(self):
        banks = self.banks(0)
        eps = self.source_episodes()
        if self.p['review_sft_max'] is not None and len(eps) > self.p['review_sft_max']:
            eps = sorted(random.Random(f'{self.ctx.seed}:review_sft').sample(eps, int(self.p['review_sft_max'])),
                         key=lambda x: str(x[1]))
        root = self.run / 'review_sft'

        def one(de):
            d, ep = de
            out = root / ep.name
            if (out / 'steps.jsonl').exists():
                return 'kept'
            if (out / 'rejected.json').exists():
                return 'rejected'
            fam = family_of(d)
            ctx = M.review_context(ep, d, banks[fam], self.retr, self.ctx.rts[d].executor.space)
            tries = []
            for _ in range(2):
                msgs = ctx['messages']
                try:
                    raw = self.writer['review_sft'].chat([msgs[0], {'role': 'user', 'content': msgs[1]['content'][0]['text']}],
                                                         images=[ctx['image']])
                except Exception as e:
                    raw = ''
                    print(f'[review sft] {ep.name}: 27B call failed {e!r}'[:300], flush=True)
                res = M.parse_review(raw, None, ctx, banks[fam], self.ctx.leak, self.ctx.rts[d].executor.space,
                                     f'{fam}:review_sft')
                tries.append({'raw': raw[:3000], 'status': res['status'], 'flags': res['flags']})
                if res['status'] in ('kept', 'added', 'updated') and not res['flags']:
                    M.write_review_record(out, msgs, ctx['image'], raw, 'stop',
                                          {'source': str(ep), 'tool': res['tool'], 'status': res['status']})
                    return 'kept'
            write_json(out / 'rejected.json', {'source': str(ep), 'tries': tries})
            return 'rejected'

        with ThreadPoolExecutor(self.p['distill_workers']) as ex:
            outs = list(ex.map(one, eps))
        samples = [{'ep': str(p.parent), 'i': 0, 'w': 1.0, 'mb': 0} for p in sorted(root.glob('*/steps.jsonl'))]
        tools = {}
        for p in root.glob('*/steps.jsonl'):
            t = json.loads(p.read_text().splitlines()[0]).get('tool')
            tools[t] = tools.get(t, 0) + 1
        print(f'[review sft] {outs.count("kept")} valid 27B review calls of {len(eps)} trajectories ({tools})', flush=True)
        if not samples:
            return self.st['action_sft']
        sp = self.p['sft']
        req = {'kind': 'sft', 'samples': samples, 'out': str(self.run / 'adapters' / 'sft_review'),
               'adapter_init': self.st['action_sft'], 'lr': sp['lr'], 'epochs': sp['epochs'],
               'mini_batch': sp['mini_batch'], 'seed': self.ctx.seed, 'lora_rank': self.p['lora_rank'],
               'lora_alpha': self.p['lora_alpha']}
        res = self.trainer.update(req, self.run / 'train' / 'sft_review.json')
        print(f'[review sft] done: {json.dumps({k: v for k, v in res.items() if k != "tokens_per_minibatch"})[:600]}',
              flush=True)
        return res['adapter']

    def rl_step(self, k: int) -> bool:
        t0 = time.time()
        G, PK = self.p['group'], self.p['probe_k']
        banks = self.banks_before(k)
        out = self.run / 'rollouts' / f'step{k:04d}'
        jf = out / 'jobs.json'
        if not jf.exists():
            write_json(jf, {d: [list(self.stream[d][k - 1]) + [r] for r in range(G)]
                            for d in self.ctx.rts if self.left_ok(d, G)})
        jobs = {d: [tuple(j) for j in js] for d, js in read_json(jf).items()}
        eps = PL.wave_all(self.ctx, jobs, out, PL.policy_cfg(), model=self.lora, procedure_for=self.procedure_for(banks))
        t_roll = time.time() - t0

        t1 = time.time()
        model = self.lora or PL.BASE_MODEL
        reviews: dict[str, list] = {d: [None] * len(es) for d, es in eps.items()}

        def review(job):
            d, i, ep = job
            fam = family_of(d)
            space = self.ctx.rts[d].executor.space
            ctx = M.review_context(ep, d, banks[fam], self.retr, space)
            rd = ep / 'review'
            if not (rd / 'steps.jsonl').exists():
                try:
                    raw, finish = self.reviewer.ask(model, ctx['messages'], ctx['image'])
                except Exception as e:
                    print(f'[review] {ep.name}: {e!r}'[:300], flush=True)
                    return
                M.write_review_record(rd, ctx['messages'], ctx['image'], raw, finish)
            rec = PL.load_records(rd)[0]
            res = M.parse_review(rec['raw'], rec.get('finish'), ctx, banks[fam], self.ctx.leak, space, f'{fam}:review')
            reviews[d][i] = {'dir': rd, 'ep': ep, 'ctx': ctx, 'res': res}

        with ThreadPoolExecutor(self.p['review_workers']) as ex:
            list(ex.map(review, [(d, i, ep) for d, es in eps.items() for i, ep in enumerate(es)]))
        t_review = time.time() - t1

        t2 = time.time()
        pf = out / 'probes.json'
        if not pf.exists():
            plan = {}
            for d, rv in reviews.items():
                elig = [i for i, r in enumerate(rv) if r and r['res']['status'] in M.MUTATE]
                if not elig:
                    continue
                if not self.left_ok(d, 2 * PK):
                    plan[d] = {'skipped': f'budget: {self.ctx.left(d)} left < {2 * PK}', 'eligible': len(elig)}
                    continue
                rng = random.Random(f'{self.ctx.seed}:{k}:{d}:candidate')
                i = rng.choice(elig)
                t, s = jobs[d][0][:2]
                pr, how = M.sample_probes(self.ctx.rts[d], random.Random(f'{self.ctx.seed}:{k}:{d}:probes'), d, t, s,
                                          rv[i]['ctx']['goal'], PK, self.emb)
                plan[d] = {'candidate': i, 'episode': rv[i]['ep'].name, 'eligible': len(elig), 'probes': pr, 'how': how,
                           'edit': rv[i]['res']['edit']}
            write_json(pf, plan)
        plan = read_json(pf)
        cand = {d: v for d, v in plan.items() if 'candidate' in v}
        util = {}
        if cand:
            pj = {d: [(t, s, j) for j, (t, s) in enumerate(v['probes'])] for d, v in cand.items()}
            fam_new = {d: M.apply_edit(banks[family_of(d)], v['edit']) for d, v in cand.items()}
            probe_dir = self.run / 'probes' / f'step{k:04d}'
            res_old = PL.wave_all(self.ctx, pj, probe_dir / 'old', PL.policy_cfg(), model=self.lora,
                                  procedure_for=self._proc_from({d: banks[family_of(d)] for d in cand}))
            res_new = PL.wave_all(self.ctx, pj, probe_dir / 'new', PL.policy_cfg(), model=self.lora,
                                  procedure_for=self._proc_from(fam_new))
            for d in cand:
                old = {p.name: p for p in res_old.get(d, [])}
                new = {p.name: p for p in res_new.get(d, [])}
                both = sorted(set(old) & set(new))
                sc = lambda p: M.probe_score(json.loads((p / 'traj.json').read_text()))
                u = M.utility([sc(old[n]) for n in both], [sc(new[n]) for n in both], self.p['gamma_wl'])
                util[d] = {**u, 'pairs': len(both)}
                for p in list(old.values()) + list(new.values()):
                    PL.drop_pngs(p, keep_last=False)
        t_probe = time.time() - t2

        gf = out / 'gate.json'
        if not gf.exists():
            gate, new_banks = {}, {f: b for f, b in banks.items()}
            for d, v in cand.items():
                u = util[d]['utility']
                ok = u > 0 and util[d]['pairs'] > 0
                gate[d] = {'utility': u, 'approved': ok, 'edit': v['edit'], **util[d]}
                if ok:
                    fam = family_of(d)
                    new_banks[fam] = M.apply_edit(new_banks[fam], v['edit'])
                with open(self.run / 'skill_log.jsonl', 'a') as f:
                    f.write(json.dumps({'step': k, 'domain': d, 'family': family_of(d), 'episode': v['episode'],
                                        'committed': ok, **gate[d], 't': time.time()}, ensure_ascii=False) + '\n')
            for f, b in new_banks.items():
                write_json(self.bank_path(k, f), b)
            write_json(gf, gate)
        gate = read_json(gf)

        trajs, gstats = [], {}
        for d, es in eps.items():
            if len(es) < 2:
                gstats[d] = {'episodes': len(es), 'skipped': 'fewer than 2 rollouts'}
                continue
            rows, st = M.action_rows(es, self.ctx.rts[d].executor.space)
            trajs += rows
            items, rstat = [], {}
            ci = cand.get(d, {}).get('candidate')
            for i, r in enumerate(reviews[d]):
                if r is None:
                    continue
                u = gate[d]['utility'] if (d in gate and i == ci) else 0.0
                items.append((r['dir'], r['res']['shaping'] + u))
                key = f"{r['res']['tool']}:{r['res']['status']}"
                rstat[key] = rstat.get(key, 0) + 1
            trajs += M.review_rows(items, self.p['review_weight'])
            gstats[d] = {'episodes': len(es), **st, 'reviews': rstat,
                         'review_reward': [round(s, 3) for _, s in items], 'probe': plan.get(d),
                         'gate': {kk: gate[d][kk] for kk in ('utility', 'approved', 'pairs')} if d in gate else None}
        samples, sstats = PL.plan_samples(trajs, self.p['max_steps_per_traj'], self.p['mini_batch'], f'{self.ctx.seed}:{k}')
        req = {'kind': 'pg', 'samples': samples, 'out': str(self.run / 'adapters' / f'step{k:04d}'),
               'adapter_init': self.st['adapter'], 'optim_init': self.st['optim'], 'ref_adapter': self.st['ref_adapter'],
               'lr': self.p['lr'], 'beta_kl': self.p['beta_kl'], 'clip': self.p['clip'], 'seed': self.ctx.seed,
               'lora_rank': self.p['lora_rank'], 'lora_alpha': self.p['lora_alpha']}
        t3 = time.time()
        res = self.trainer.update(req, self.run / 'train' / f'step{k:04d}.json')
        t_train = time.time() - t3
        prev_dir = Path(self.st['adapter']).parent if self.st['adapter'] and 'step' in Path(self.st['adapter']).parent.name else None
        prev_optim = self.st['optim']
        self.st['adapter'], self.st['optim'] = res['adapter'], res.get('optim')
        self.save()
        self.serve(self.st['adapter'], k)
        for es in eps.values():
            for ep in es:
                PL.drop_pngs(ep)
        last = k >= self.max_steps or not any(self.left_ok(d, G) for d in self.ctx.rts)
        snap = k % self.p['val_every'] == 0 or last
        if snap:
            self.snapshot(k)
        if prev_dir and prev_dir.exists() and int(prev_dir.name[4:]) not in self.st['snapshots']:
            shutil.rmtree(prev_dir, ignore_errors=True)
        if prev_optim and prev_optim != self.st['optim'] and Path(prev_optim).exists():
            Path(prev_optim).unlink()
        lib = {f: {'general': len(b['general_skills']), 'task_specific': sum(len(v) for v in b['task_specific_skills'].values())}
               for f, b in self.banks_before(k + 1).items()}
        row = {'step': k, 'groups': gstats, 'samples': sstats,
               'train': {kk: v for kk, v in res.items() if kk != 'tokens_per_minibatch'}, 'library': lib,
               'snapshot': snap, 'last': last, 'used': dict(self.ctx.ledger.used), 'lora': self.lora,
               't_rollout': round(t_roll), 't_review': round(t_review), 't_probe': round(t_probe),
               't_train': round(t_train), 'sec': round(time.time() - t0)}
        with open(self.run / 'train_log.jsonl', 'a') as f:
            f.write(json.dumps(row, default=str) + '\n')
        means = {d: round(sum(g['rewards']) / len(g['rewards']), 3) for d, g in gstats.items() if g.get('rewards')}
        print(f"[step {k}] reward {means}, reviews { {d: g.get('reviews') for d, g in gstats.items()} }, gate "
              f"{ {d: (round(g['utility'], 3), g['approved']) for d, g in gate.items()} }, {sstats['samples']} samples, "
              f"rollout {row['t_rollout']}s, review {row['t_review']}s, probes {row['t_probe']}s, train {row['t_train']}s, "
              f"used {self.ctx.ledger.used}", flush=True)
        return last

    def _proc_from(self, by_domain: dict):
        def proc(d, task):
            return S.procedure_text(by_domain[d], self.retr, d, task)
        return proc

    def go(self):
        if not self.args.dry_run:
            self.server.check()
        if self.st['phase'] == 'cold_start':
            self.cold_start()
            self.st['phase'] = 'review_sft'
            self.save()
        if self.st['phase'] == 'review_sft':
            a = self.review_sft_stage()
            self.st.update({'adapter': a, 'ref_adapter': a, 'optim': None, 'phase': 'rl'})
            if self.src is None:
                for _, ep in self.stage_episodes():
                    PL.drop_pngs(ep)
            self.save()
        self.serve(self.st['adapter'], self.st['step'])
        if self.st['phase'] == 'rl':
            self.snapshot(0)
            G = self.p['group']
            while self.st['step'] < self.max_steps:
                k = self.st['step'] + 1
                if not (self.run / 'rollouts' / f'step{k:04d}' / 'jobs.json').exists() and \
                        not any(self.left_ok(d, G) for d in self.ctx.rts):
                    break
                last = self.rl_step(k)
                self.st['step'] = k
                self.save()
                if last:
                    break
            if self.st['step'] and self.st['step'] not in self.st['snapshots']:
                self.snapshot(self.st['step'])
            self.st['phase'] = 'select'
            self.save()
        return self.finish()

    def finish(self):
        scores = sorted((int(k), v['mean']) for k, v in self.st['vals'].items())
        k = select_best(scores)
        chosen = {fam: k for fam in self.fams()}
        chosen['_policy'] = k
        out = self.ctx.store.freeze(chosen, {'step': k, 'val': self.st['vals'],
                                             'rule': 'earliest best mean of the domain val means'})
        self.st['phase'] = 'done'
        self.save()
        pol = json.loads((out / 'policy.json').read_text())
        fams = {f: {kk: v for kk, v in m.items() if kk != 'files'}
                for f, m in json.loads((out / 'manifest.json').read_text())['families'].items()}
        s = write_summary(self.run, 'skillmaster', self.ctx.ledger, self.ctx.clock,
                          {'artifact': str(out), 'chosen_step': k, 'policy': pol, 'families': fams, 'vals': self.st['vals'],
                           'steps_done': self.st['step'], 'max_steps': self.max_steps, 'cold_start': self.st['cold_start'],
                           'cold_start_from': str(self.src) if self.src else None, 'params': self.p,
                           'dry_run': self.args.dry_run})
        print(json.dumps({kk: s[kk] for kk in ('artifact', 'chosen_step', 'steps_done', 'train_trajectories',
                                               'val_episodes_total', 'writer_27b_total', 'wall_sec')}, indent=1))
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
