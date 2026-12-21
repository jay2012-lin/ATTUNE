from __future__ import annotations

import json
import os
import random
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import prism6_gpulock
import prism6_l1 as L1
import prism6_multi as MU
from prism5_adapt import wjson
from rsigui.baselines import collect as COL
from rsigui.baselines import skillmaster as SM
from rsigui.baselines import skillrl as S

BUDGET = 600
MAX_CANDS = 4
PER_CAT = {'crafter': 40}
PER_CAT_DEFAULT = 12
LEAK = ROOT / 'runs/baselines_rsi/skillrl/leak_eval_texts.json'
AGENT = {'androidworld': 'a phone-use agent (Android apps)', 'osworld': 'a computer-use agent (Ubuntu desktop apps)',
         'vwa_shopping': 'a web agent on a shopping website', 'crafter': 'a game-playing agent in Crafter',
         'babaisai': 'a puzzle-game agent in Baba Is You'}
GATED = {'androidworld', 'osworld'}
BASE = {'eff', 'ui', 'skill'}
MU.ARMS.update({
    'joint_full': BASE | {'check', 'evolve'},
    'joint_noL1': BASE | {'evolve'},
    'joint_noL2': (BASE - {'eff'}) | {'check', 'evolve_all'},
    'joint_noL3': (BASE - {'ui'}) | {'check', 'evolve', 'gate_all'},
    'joint_base': {'eff', 'ui'},
})
EDIT_PROMPT = """You maintain the skill library of {agent}. Bucket: "{cat}".
Current skills of this bucket:
{skills}

Recent attempts of the agent on tasks of this bucket (checker outcome, goal, last steps):
{episodes}

Write ONE edit that would most help the agent succeed on new tasks of this bucket: either propose a new skill or update
one existing skill (by its skill_id). A skill is a short, general, reusable procedure (which screen, menu, button,
gesture or move, in what order, what to verify) - never task-specific values (names, numbers, dates, texts).
Return ONLY a JSON object:
{{"op": "propose" | "update", "skill_id": "<id, for update only>", "title": "3-6 words", "principle": "1-2
sentences", "when_to_apply": "1 sentence"}}"""

J = None
_orig_episode = COL.executor_episode

def family_of_safe(d: str) -> str | None:
    from rsigui.domains import family_of
    try:
        return family_of(d)
    except KeyError:
        return None

def flags(key: str) -> set:
    return MU.ARMS.get(key, set())

def pscore(d: str, tr: dict) -> float:
    if d in MU.CONTINUOUS:
        return float(tr['reward'])
    return SM.probe_score({**tr, 'domain': d})

def ok(d: str, r: float) -> bool:
    return MU.success(d, r) if d not in MU.CONTINUOUS else r > 0

class Joint(MU.Multi):
    def __init__(self, a):
        super().__init__(a)
        self.cs = self.cfg.get('cold_start')
        self.used0 = int(self.cs['used']) if self.cs else 0
        for d, c in self.cfg['domains'].items():
            total = c['n_tasks'] * self.G * a.iters + self.used0
            if total > BUDGET:
                raise SystemExit(f'{d}: cold start {self.used0} + {c["n_tasks"]} tasks x G {self.G} x {a.iters} '
                                 f'iterations = {total} > {BUDGET}')
        if self.cs:
            for arm, s in self.st['arms'].items():
                if s['adapter'] is None:
                    s.update(adapter=str(ROOT / self.cs['adapter']), optim=None,
                             served=f'p6j-{self.out.name}-{arm}-k0')
            self.save()
        self.sk = self.out / 'skills'
        self._banks: dict = {}
        emb = None
        if any(family_of_safe(d) in S.EMBEDDING_FAMILIES for d in self.doms):
            from rsigui.baselines.embed import Embedder
            emb = Embedder(S.EMBED_MODEL, device='cpu', cache=None)
        self._ret = S.Retriever(emb)
        self._lock = threading.Lock()
        self._build: threading.Thread | None = None
        if self.cs:
            from rsigui.domains import family_of
            for arm in a.arms:
                if 'skill' in flags(arm):
                    for d in self.doms:
                        p = self.bank_path(arm, d, 1)
                        if not p.exists():
                            p.parent.mkdir(parents=True, exist_ok=True)
                            p.write_text((ROOT / self.cs['bank'] / f'{family_of(d)}.json').read_text())

    def tasks(self, k: int, d: str, n: int, tag: str) -> list:
        if tag == 'extra':
            n = self.extra_n(k, d)
        return super().tasks(k, d, n, tag)

    def extra_n(self, k: int, d: str) -> int:
        n = self.cfg['domains'][d]['n_tasks']
        default = max(1, round(n * MU.EFF_EXTRA_FRAC))
        if k == 1:
            return default
        ext = tot = 0
        prev = self.out / f'iter{k - 1:02d}' / d
        keys = json.loads((self.out / f'iter{k - 1:02d}' / 'keys.json').read_text())
        for arm in self.a.arms:
            if 'eff' not in flags(arm):
                continue
            names = {p.name.rsplit('_g', 1)[0] for p in (prev / keys[arm]).glob('*_g*')}
            big = {p.name.rsplit('_g', 1)[0] for p in (prev / keys[arm]).glob('*_g*')
                   if int(p.name.rsplit('_g', 1)[1]) >= MU.EFF_G1}
            ext, tot = ext + len(big), tot + len(names)
        if not tot:
            return default
        r = ext / tot
        return int(min(n, max(1, round(n * (self.G / MU.EFF_G1) / (1 + r) - n))))

    def bank_path(self, arm, d, k) -> Path:
        return self.sk / arm / d / f'bank_k{k:02d}.json'

    def bank(self, arm, d, k) -> dict | None:
        p = self.bank_path(arm, d, k)
        if (arm, d, k) not in self._banks:
            if not p.exists():
                return None
            self._banks[(arm, d, k)] = json.loads(p.read_text())
        return self._banks[(arm, d, k)]

    def cands(self, arm, d, k) -> dict:
        p = self.sk / arm / d / f'cands_k{k:02d}.json'
        if ('c', arm, d, k) not in self._banks:
            if not p.exists():
                return {}
            self._banks[('c', arm, d, k)] = json.loads(p.read_text())
        return self._banks[('c', arm, d, k)]

    def text(self, bank, d, task, gate_all: bool) -> str | None:
        cat = S.category(d, task.template, task.goal)
        if not gate_all and d in GATED and (cat is None or cat not in bank['task_specific_skills']):
            return None
        return S.procedure_text(bank, self._ret, d, task)

    def skill_for(self, k, d, key, task, g) -> str | None:
        f = flags(key)
        bank = self.bank(key, d, k)
        if 'skill' not in f or bank is None:
            return None
        cat = S.bucket(d, task.template, task.goal)
        tgt = cat if cat in bank['task_specific_skills'] else 'general'
        cand = self.cands(key, d, k).get(tgt) if f & {'evolve', 'evolve_all'} else None
        if cand and g % 4 == 0:
            cond, txt = 'cand', self.text(cand['bank'], d, task, 'gate_all' in f)
        elif g % 2 == 0:
            cond, txt = 'cur', self.text(bank, d, task, 'gate_all' in f)
        else:
            cond, txt = 'none', None
        (self.sk / key / d).mkdir(parents=True, exist_ok=True)
        with self._lock, open(self.sk / key / d / f'cond_k{k:02d}.jsonl', 'a') as fh:
            fh.write(json.dumps({'t': task.template, 's': task.seed, 'g': g, 'cat': tgt, 'cond': cond,
                                 'injected': txt is not None}) + '\n')
        return txt

    def build_banks(self, k: int, keys: dict) -> None:
        from rsigui.baselines.common import LeakFilter, outcome
        from rsigui.baselines.writer import Writer
        from rsigui.domains import family_of
        jobs = [(arm, d) for arm in self.a.arms if 'skill' in flags(arm) for d in self.doms
                if not self.bank_path(arm, d, k + 1).exists()]

        def one(arm, d):
            out = self.sk / arm / d
            out.mkdir(parents=True, exist_ok=True)
            eps = sorted(p.parent for p in (self.out / f'iter{k:02d}' / d / keys[arm]).glob('*/traj.json')
                         if any(p.parent.glob('step_*.png')))
            random.Random(f'prism6-joint-bank:{arm}:{d}').shuffle(eps)
            by: dict = {}
            cap = PER_CAT.get(d, PER_CAT_DEFAULT)
            for ep in eps:
                t = json.loads((ep / 'traj.json').read_text())
                y, _ = outcome(t)
                lst = by.setdefault(S.bucket(d, t['template'], t['goal']), {True: [], False: []})[y]
                if len(lst) < cap:
                    lst.append((ep, t))
            pick = [x for v in by.values() for lst in v.values() for x in lst]
            leak = LeakFilter(json.loads(LEAK.read_text()), log=out / 'leak_log.jsonl')
            for ep, t in pick:
                leak.add_training(d, t['template'], t['seed'], t['goal'])
            writer = Writer(out / 'writer_ledger.jsonl', role='distiller')
            mp = out / 'memories.jsonl'
            have = {json.loads(x)['episode']: json.loads(x) for x in open(mp)} if mp.exists() else {}
            todo = [ep for ep, _ in pick if str(ep) not in have]
            with ThreadPoolExecutor(8) as ex, open(mp, 'a') as fh:
                for m in ex.map(lambda ep: S.distill(writer, ep, d), todo):
                    have[m['episode']] = m
                    fh.write(json.dumps(m) + '\n')
                    fh.flush()
            mems = [have[str(ep)] for ep, _ in pick if str(ep) in have and have[str(ep)].get('parsed')]
            bank = S.build_bank(Writer(out / 'writer_ledger.jsonl', role='builder'), family_of(d), mems, leak)
            self.bank_path(arm, d, k + 1).write_text(json.dumps(bank, indent=1, ensure_ascii=False))
            self.log(f'bank {arm} {d} k{k + 1:02d}: {len(eps)} episodes, {len(pick)} distilled, {len(mems)} memories, '
                     f"{len(bank['general_skills'])} general, {len(bank['task_specific_skills'])} buckets "
                     f"({sum(len(v) for v in bank['task_specific_skills'].values())} skills), "
                     f"{len(bank['common_mistakes'])} mistakes")
        with ThreadPoolExecutor(max(1, len(jobs))) as ex:
            for f in [ex.submit(one, arm, d) for arm, d in jobs]:
                f.result()

    def propose(self, k: int, arm: str, key_prev: str, d: str) -> None:
        p = self.sk / arm / d / f'cands_k{k:02d}.json'
        bank = self.bank(arm, d, k)
        if p.exists() or bank is None:
            return
        from rsigui.baselines.common import LeakFilter
        from rsigui.baselines.writer import Writer
        leak = LeakFilter(json.loads(LEAK.read_text()), log=self.sk / arm / d / 'leak_log.jsonl')
        by: dict = defaultdict(lambda: {True: [], False: []})
        ts = [(tj.parent, json.loads(tj.read_text()))
              for tj in sorted((self.out / f'iter{k - 1:02d}' / d / key_prev).glob('*/traj.json'))]
        rs = sorted(float(t['reward']) for _, t in ts)
        med = rs[len(rs) // 2] if rs else 0.0
        for ep, t in ts:
            cat = S.bucket(d, t['template'], t['goal'])
            tgt = cat if cat in bank['task_specific_skills'] else 'general'
            r = float(t['reward'])
            by[tgt][r >= med if d in MU.CONTINUOUS else ok(d, r)].append(ep)
        n = self.cfg['domains'][d]['n_tasks']
        cur = self.tasks(k, d, n, 'shared') + (self.tasks(k, d, max(1, round(n * MU.EFF_EXTRA_FRAC)), 'extra')
                                               if 'eff' in flags(arm) else [])
        present = set()
        for t, _ in cur:
            c = S.bucket(d, t, '')
            present.add(c if c in bank['task_specific_skills'] else 'general')
        top = [c for c in sorted(by, key=lambda c: -len(by[c][False])) if by[c][False] and c in present][:MAX_CANDS]
        writer = Writer(self.sk / arm / d / 'writer_ledger.jsonl', role='evolver')
        out = {}
        for cat in top:
            eps = by[cat][False][:2] + by[cat][True][:1]
            cur = bank['general_skills'] if cat == 'general' else bank['task_specific_skills'][cat]
            skills = '\n'.join(f"- {x.get('skill_id')}: {x.get('title')} - {x.get('principle')}" for x in cur)
            try:
                raw = writer.chat([{'role': 'user', 'content': EDIT_PROMPT.format(
                    agent=AGENT[d], cat=cat, skills=skills or '(none)',
                    episodes='\n\n'.join(self._ep_text(e, d) for e in eps))}])
                m = re.search(r'\{.*\}', str(raw), re.S)
                edit = json.loads(m.group(0)) if m else {}
            except Exception as e:
                self.log(f'propose {arm} {d} {cat}: {e!r}'[:200])
                continue
            if edit.get('op') not in ('propose', 'update') or not all(edit.get(x) for x in S.SKILL_KEYS):
                continue
            edit = {**{x: re.sub(r'\s+', ' ', str(edit[x])).strip() for x in S.SKILL_KEYS},
                    'op': edit['op'], 'category': cat, 'skill_id': str(edit.get('skill_id') or '')}
            if edit['op'] == 'update' and edit['skill_id'] not in {x.get('skill_id') for x in cur}:
                edit['op'] = 'propose'
            if leak.check('\n'.join(edit[x] for x in S.SKILL_KEYS), f'joint:{arm}:{d}:{cat}'):
                continue
            out[cat] = {'edit': edit, 'bank': SM.apply_edit(bank, edit)}
        wjson(p, out)
        self.log(f'iter {k} {arm} {d}: {len(out)} candidate edits ({", ".join(out)})')

    @staticmethod
    def _ep_text(ep: Path, d: str) -> str:
        t = json.loads((ep / 'traj.json').read_text())
        fx = S.failure_example(ep, d)
        steps = '\n'.join(f"  - {s['action'][:200]}" for s in fx['trajectory'][-8:])
        return f"[{'SUCCESS' if ok(d, float(t['reward'])) else 'FAILURE'}] {t['goal'][:300]}\n{steps}"

    def accept(self, k: int, arm: str, key: str, d: str) -> None:
        nxt = self.bank_path(arm, d, k + 1)
        bank = self.bank(arm, d, k)
        if nxt.exists() or bank is None:
            return
        bank = json.loads(json.dumps(bank))
        cond = {}
        cp = self.sk / arm / d / f'cond_k{k:02d}.jsonl'
        for r in (map(json.loads, open(cp)) if cp.exists() else []):
            cond[(r['t'], r['s'], r['g'])] = (r['cat'], r['cond'])
        log = []
        for cat, c in self.cands(arm, d, k).items():
            pairs = defaultdict(lambda: {'cand': [], 'cur': []})
            for (t, s, g), (cc, cd) in cond.items():
                ep = self.ep_dir(k, d, key, t, s, g) / 'traj.json'
                if cc == cat and cd in ('cand', 'cur') and ep.exists():
                    pairs[(t, s)][cd].append(pscore(d, json.loads(ep.read_text())))
            before = [sum(v['cur']) / len(v['cur']) for v in pairs.values() if v['cur'] and v['cand']]
            after = [sum(v['cand']) / len(v['cand']) for v in pairs.values() if v['cur'] and v['cand']]
            u = SM.utility(before, after)
            acc = 'evolve_all' in flags(arm) or u['utility'] > 0
            if acc:
                bank = SM.apply_edit(bank, c['edit'])
            log.append({'k': k, 'arm': arm, 'domain': d, 'cat': cat, 'edit': c['edit'], 'tasks': len(before),
                        **{x: u[x] for x in ('utility', 'win', 'lose', 'mean_delta')}, 'accepted': acc})
        nxt.write_text(json.dumps(bank, indent=1, ensure_ascii=False))
        with open(self.sk / 'evolution_log.jsonl', 'a') as fh:
            for r in log:
                fh.write(json.dumps(r, ensure_ascii=False) + '\n')
        if log:
            self.log(f'iter {k} {arm} {d}: {sum(r["accepted"] for r in log)}/{len(log)} edits accepted '
                     + ', '.join(f'{r["cat"]} u={r["utility"]:.2f} n={r["tasks"]}' for r in log))

    def rollouts(self, k: int):
        if self._build is not None:
            self._build.join()
            self._build = None
        prev = json.loads((self.out / f'iter{k - 1:02d}' / 'keys.json').read_text()) if k > 1 else {}
        ev = [arm for arm in self.a.arms if flags(arm) & {'evolve', 'evolve_all'}] if k >= 2 else []
        if ev:
            for d in self.doms:
                n = self.cfg['domains'][d]['n_tasks']
                self.tasks(k, d, n, 'shared')
                self.tasks(k, d, max(1, round(n * MU.EFF_EXTRA_FRAC)), 'extra')
            pairs = [(arm, d) for arm in ev for d in self.doms]
            with ThreadPoolExecutor(len(pairs)) as ex:
                list(ex.map(lambda p: self.propose(k, p[0], prev[p[0]], p[1]), pairs))
        keys = super().rollouts(k)
        for arm in self.a.arms:
            if flags(arm) & {'evolve', 'evolve_all'}:
                for d in self.doms:
                    self.accept(k, arm, keys[arm], d)
            elif 'skill' in flags(arm) and k >= 2:
                for d in self.doms:
                    if self.bank(arm, d, k) is not None and not self.bank_path(arm, d, k + 1).exists():
                        self.bank_path(arm, d, k + 1).write_text(self.bank_path(arm, d, k).read_text())
        if k == 1 and not self.cs and any('skill' in flags(arm) for arm in self.a.arms):
            self._build = threading.Thread(target=self.build_banks, args=(k, keys))
            self._build.start()
        self.budget_report(k, keys)
        return keys

    def budget_report(self, k, keys) -> None:
        row = {}
        for arm in self.a.arms:
            for d in self.doms:
                n = sum(len(list((self.out / f'iter{j:02d}' / d / json.loads(
                    (self.out / f'iter{j:02d}' / 'keys.json').read_text())[arm]).glob('*/traj.json')))
                        for j in range(1, k + 1))
                row[f'{arm}/{d}'] = n = n + self.used0
                if n > BUDGET:
                    raise SystemExit(f'budget exceeded: {arm} {d} {n} > {BUDGET}')
        wjson(self.out / f'iter{k:02d}' / 'budget.json', row)
        self.log(f'iter {k} trajectories so far incl. cold start {self.used0} (budget {BUDGET}/domain): ' + ', '.join(
            f'{x}={n}' for x, n in row.items() if x.startswith(self.a.arms[0] + '/')))

    def samples(self, k, arm, key):
        samples, st = super().samples(k, arm, key)
        if 'check' in flags(arm) and samples:
            n_mb = 1 + max(x['mb'] for x in samples)
            for d in self.doms:
                if d not in MU.CLAIM_DOMAINS:
                    continue
                eps = sorted(p.parent.parent for p in (self.out / f'iter{k:02d}' / d / key).glob('*/check/check.json'))
                extra, cst = L1.check_samples(eps, d, n_mb, f'joint-check:{arm}:{d}:{k}')
                samples = samples + extra
                st[d].update(cst)
            st['samples'] = len(samples)
        return samples, st

    def val_snapshot(self, j: int) -> None:
        import subprocess
        import prism6_joint_eval as JE
        vc = self.cfg['val']
        arms = list(self.a.arms)
        jobs = []
        for i, arm in enumerate(arms):
            snap = JE.make(self.out, arm, j)
            model = self.st['arms'][arm]['served']
            for d in self.doms:
                c = self.cfg['domains'][d]
                n = c['envs'] // len(arms)
                if n < 1:
                    continue
                out = self.out / 'val' / arm / f'k{j:02d}' / d
                cmd = [sys.executable, str(ROOT / 'scripts/prism6_joint_eval.py'), 'eval', '--artifact', str(snap),
                       '--model', model, '--domain', d, '--split', 'val', '--envs', str(n),
                       '--base-port', str(c['base_port'] + i * n), '--limit', str(vc['limit'][d]),
                       '--executor-url', self.a.lora_url, '--out', str(out)]
                jobs.append((arm, d, out, cmd))
        self.log(f'val k{j:02d}: {len(jobs)} evaluations')

        def one(job):
            arm, d, out, cmd = job
            out.mkdir(parents=True, exist_ok=True)
            with open(out / 'eval.log', 'a') as fh:
                return subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT).returncode
        with ThreadPoolExecutor(len(jobs)) as ex:
            rcs = list(ex.map(one, jobs))
        for arm in arms:
            means = {}
            for (a_, d, out, _), rc in zip(jobs, rcs):
                if a_ != arm or not (out / 'results.jsonl').exists():
                    continue
                rows = [json.loads(x) for x in open(out / 'results.jsonl')]
                rows = [r for r in rows if r.get('reward') is not None]
                if rows:
                    means[d] = 100 * sum(float(r['reward']) for r in rows) / len(rows)
            row = {'k': j, 'arm': arm, 'domains': {d: round(v, 2) for d, v in means.items()},
                   'mean': round(sum(means.values()) / len(means), 2) if means else None}
            with open(self.out / 'val_log.jsonl', 'a') as fh:
                fh.write(json.dumps(row) + '\n')
            self.log(f"val k{j:02d} {arm}: mean {row['mean']} " + ', '.join(f'{d} {v:.1f}' for d, v in means.items()))

    def train(self, k, plans) -> dict:
        ev = None
        vl = self.out / 'val_log.jsonl'
        done = {json.loads(x)['k'] for x in open(vl)} if vl.exists() else set()
        if self.cfg.get('val') and k - 1 not in done:
            def _val():
                try:
                    self.val_snapshot(k - 1)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    self.log(f'val k{k - 1:02d} failed: {e!r}'[:200])
            ev = threading.Thread(target=_val)
            ev.start()
        try:
            return self._train(k, plans)
        finally:
            if ev is not None:
                ev.join()

    def _train(self, k, plans) -> dict:
        if not self.cs:
            return super().train(k, plans)
        import queue
        import traceback
        gq: queue.Queue = queue.Queue()
        for g in [x.strip() for x in Path(self.a.gpu_file).read_text().split() if x.strip()]:
            gq.put(g)
        res, errs = {}, {}

        def one(arm):
            g = gq.get()
            try:
                s = self.st['arms'][arm]
                req = {'kind': 'pg', 'samples': plans[arm], 'out': str(self.out / 'adapters' / arm / f'iter{k:02d}'),
                       'adapter_init': s['adapter'], 'optim_init': s['optim'],
                       'ref_adapter': str(ROOT / self.cs['adapter']), 'lr': self.a.lr,
                       'beta_kl': float(self.cs.get('beta_kl', 0.01)), 'clip': 0.2, 'seed': k,
                       'lora_rank': 16, 'lora_alpha': 32}
                res[arm] = MU.PL.Trainer(g, False).update(req, self.out / 'train' / f'{arm}_iter{k:02d}.json')
            except Exception as e:
                traceback.print_exc()
                errs[arm] = repr(e)
            finally:
                gq.put(g)
        ts = [threading.Thread(target=one, args=(arm,)) for arm in plans]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if errs:
            raise RuntimeError(f'updates failed: {errs}')
        return res

    def run(self):
        if self.st['done_iter'] >= 1 and not self.cs:
            self.build_banks(1, json.loads((self.out / 'iter01' / 'keys.json').read_text()))
        super().run()

def executor_episode(env, task, executor, cfg, out_dir, procedure=None, model=None):
    parts = Path(out_dir).parts
    m = re.search(r'_g(\d+)$', parts[-1])
    if J is not None and procedure is None and m and parts[-4].startswith('iter'):
        procedure = J.skill_for(int(parts[-4][4:]), parts[-3], parts[-2], task, int(m.group(1)))
    return _orig_episode(env, task, executor, cfg, out_dir, procedure=procedure, model=model)

def _check_on(executor) -> bool:
    d = getattr(getattr(executor, '_local', None), 'dir', None)
    if d is None:
        return False
    p = Path(d)
    return 'check' in flags(p.parent.name) and p.parent.parent.name in MU.CLAIM_DOMAINS

def main():
    global J
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--arms', default='joint_full')
    ap.add_argument('--iters', type=int, default=5)
    ap.add_argument('--lr', type=float, default=6e-5)
    ap.add_argument('--gpu-file', required=True)
    ap.add_argument('--lora-url', default='http://localhost:8004/v1')
    a = ap.parse_args()
    a.arms = [x for x in a.arms.split(',') if x]
    if os.environ.get('PRISM_BASELINE_SAMPLER') != '1':
        raise SystemExit('the joint run uses the baselines\' task stream: set PRISM_BASELINE_SAMPLER=1')
    prism6_gpulock.install()
    L1.install(_check_on, training=True)
    COL.executor_episode = executor_episode
    J = Joint(a)
    J.run()

if __name__ == '__main__':
    main()
