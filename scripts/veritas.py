from __future__ import annotations
import os

import argparse
import json
import queue
import random
import re
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import prism13_pilot as P

V = ROOT / 'runs/veritas'
P.OUT = V
PILOT = ROOT / 'runs/prism13/pilot/eps'
PILOT_ARMS = ('raw', 'skill', 'amp', 'g_old', 'g_new', 'think', 'cs')
DOMS = ('androidworld', 'osworld', 'vwa_shopping', 'crafter', 'babaisai')
BUDGET = 600
COLD = ROOT / 'runs/baselines_rsi_4b/skillmaster/adapters/sft_review/policy'
T27 = os.path.join(os.environ.get('MODEL_DIR', 'models'), 'Qwen3.8-27B')
END = '<|im_end|>'
PROC_HDR = '\n# Procedure to follow for this sub-task\n'
HINDSIGHT_HDR = '\n# Verified solution of this exact task (a run that the environment checker accepted)\n'
MAX_STEPS = {'crafter': 16}
MAX_STEPS_DEFAULT = 40
OPD_CAP = {'crafter': 24}
OPD_CAP_DEFAULT = 40
LESSON_RE = re.compile(r'\n*# Lesson from your previous failed attempt at this exact task\n.*?(?=\n# |\Z)', re.S)
N_STUDENT = {'androidworld': 64, 'osworld': 56, 'vwa_shopping': 48, 'crafter': 40, 'babaisai': 44}
ENV_S = {'androidworld': (12, 15000), 'osworld': (10, 18000), 'vwa_shopping': (8, 0), 'crafter': (12, 16000),
         'babaisai': (12, 16050)}
ENV_T = {'androidworld': (12, 15012), 'osworld': (10, 18010), 'vwa_shopping': (8, 8), 'crafter': (12, 16012),
         'babaisai': (12, 16062)}

def ok(d: str, r: float) -> bool:
    return r >= (0.35 if d == 'crafter' else 1.0)

def counted_eps() -> list:
    out = [(PILOT, a) for a in PILOT_ARMS]
    if (V / 'eps').exists():
        out += [(V / 'eps', a.name) for a in sorted((V / 'eps').iterdir()) if a.is_dir()]
    return out

def ledger(verbose: bool = True) -> dict:
    tot = {d: 0 for d in DOMS}
    rows = []
    for root, arm in counted_eps():
        c = {d: len(list((root / arm / d).glob('*/traj.json'))) for d in DOMS}
        rows.append((f'{root.parent.name}/{arm}', c))
        for d in DOMS:
            tot[d] += c[d]
    if verbose:
        for n, c in rows:
            print(f'{n:22s} ' + ' '.join(f'{d[:5]} {c[d]:4d}' for d in DOMS))
        print(f'{"TOTAL":22s} ' + ' '.join(f'{d[:5]} {tot[d]:4d}' for d in DOMS) + f'   (budget {BUDGET})')
    return tot

def rerender(system: str, old_proc: str | None, new_proc: str | None) -> str:
    s = system
    if old_proc and old_proc.strip():
        blk = PROC_HDR + old_proc.strip() + '\n'
        if blk in s:
            s = s.replace(blk, '')
        else:
            i = s.find(PROC_HDR)
            s = s[:i] if i >= 0 else s
    elif PROC_HDR in s:
        s = s[:s.find(PROC_HDR)]
    return s + (PROC_HDR + new_proc.strip() + '\n' if new_proc and new_proc.strip() else '')

def _proc_fn(lib: Path):
    import prism6_joint_eval as JE
    return JE.load_artifact(lib)

def sft_samples(lib: Path, tag: str, extra_srcs: list = ()) -> list:
    proc_for = _proc_fn(lib)
    rng = random.Random('veritas-sft:' + tag)
    srcs = [(PILOT, a) for a in PILOT_ARMS] + [(V / 'eps', a) for a in extra_srcs]
    out, stats = [], {}
    for root, arm in srcs:
        for tj in sorted((root / arm).glob('*/*/traj.json')):
            ep = tj.parent
            if not (ep / 'steps.jsonl').exists():
                continue
            t = json.loads(tj.read_text())
            d = t['domain']
            st = stats.setdefault(d, [0, 0])
            st[0] += 1
            if not ok(d, float(t['reward'])):
                continue
            from rsigui.baselines.policy_loop import load_records
            recs = load_records(ep)
            idx = list(range(len(recs)))
            cap = MAX_STEPS.get(d, MAX_STEPS_DEFAULT)
            if len(idx) > cap:
                idx = sorted(rng.sample(idx, cap))
            new = proc_for(d, SimpleNamespace(template=t['template'], goal=t.get('goal', '')))
            for i in idx:
                m0 = recs[i]['messages'][0]
                if not isinstance(m0['content'], str):
                    continue
                sysn = rerender(LESSON_RE.sub('\n', m0['content']), t.get('procedure'), new)
                out.append({'ep': str(ep), 'i': recs[i]['i'], 'w': 1.0, 'mb': 0, 'label': 1, 'system': sysn})
            st[1] += 1
    print('sft sources (eps, successes):', json.dumps(stats), f'-> {len(out)} samples', flush=True)
    return out

def train(arm: str, gpus: str, samples: list, seed: int) -> None:
    import kto_worker
    req = {'mode': 'opd', 'samples': samples, 'out': str(V / 'adapters' / arm), 'adapter_init': str(COLD),
           'lr': 5e-5, 'epochs': 1, 'mini_batch': 16, 'seed': seed, 'lora_rank': 16, 'lora_alpha': 32,
           'adv_clip': 10, 'model_path': os.path.join(os.environ.get('MODEL_DIR', 'models'), 'Qwen3.5-4B')}
    rp = V / 'train' / f'{arm}.json'
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(req))
    n_opd = sum(1 for s in samples if 'tlp' in s)
    print(f'{arm}: {len(samples) - n_opd} SFT + {n_opd} OPD samples on GPUs {gpus}', flush=True)
    r = kto_worker.launch(rp, gpus)
    print(f'VERITAS_TRAINED {arm} {r.get("sec")} s skipped {r.get("skipped_nonfinite")}', flush=True)

def make_tasks(r: int) -> None:
    from rsigui import runtime
    p = V / f'tasks_r{r}.json'
    if p.exists():
        print('exists', p)
        return
    dev = {d: {tuple(x) for x in v} for d, v in json.loads(P.DEV.read_text()).items()}
    used: dict = {}
    for f in list((ROOT / 'runs/prism13/pilot').glob('tasks*.json')) + list(V.glob('tasks_r*.json')):
        if f.name == 'tasks_valdev.json':
            continue
        for d, v in json.loads(f.read_text()).items():
            used.setdefault(d, set()).update(tuple(x) for x in v)
    out = {}
    for d in DOMS:
        rt = runtime.build(d, 1, ENV_S[d][1], 'http://localhost:8040/v1')
        bad = dev.get(d, set()) | {tuple(x) for x in rt.split_items('val')}
        rng = random.Random(f'veritas-r{r}:{d}')
        fresh, old, seen = [], [], set()
        for _ in range(4000):
            k = tuple(rt.sample_train(rng))
            if k in seen or k in bad:
                continue
            seen.add(k)
            (old if k in used.get(d, set()) else fresh).append(list(k))
            if len(fresh) >= N_STUDENT[d]:
                break
        items = (fresh + old)[:N_STUDENT[d]]
        out[d] = items
        print(f'{d}: {len(items)} tasks ({min(len(fresh), len(items))} fresh)', flush=True)
    p.write_text(json.dumps(out, indent=0))

def student(r: int, url: str) -> None:
    P.T_MODEL = f'vt-s{r - 1}'
    P.collect_arm(url, f'vs{r}', list(DOMS), 1, dict(ENV_S), 0, V / f'lib{r - 1}', f'tasks_r{r}.json')
    (V / f'STUDENT_DONE_r{r}').write_text(str(time.time()))

def _student_result(r: int, d: str, tp, s):
    tj = P.ep_dir(f'vs{r}', d, tp, s, 0) / 'traj.json'
    return float(json.loads(tj.read_text())['reward']) if tj.exists() else None

def teacher(r: int, url: str, think_baba: int) -> None:
    import prism6_joint_eval as JE
    from rsigui import runtime
    from rsigui.baselines import policy_loop as PL
    from rsigui.baselines.collect import executor_episode
    P.T_MODEL = 'qwen3.8-27b-author'
    proc_for = JE.load_artifact(V / f'lib{r - 1}')
    cfg = PL.policy_cfg()
    tasks = json.loads((V / f'tasks_r{r}.json').read_text())
    arm = f'vt{r}'
    qs = {d: queue.Queue() for d in DOMS}
    queued = set()
    stop = threading.Event()

    def feeder():
        while True:
            fin = (V / f'STUDENT_DONE_r{r}').exists()
            for d in DOMS:
                for tp, s in tasks[d]:
                    k = (d, tp, s)
                    if k in queued:
                        continue
                    rs = _student_result(r, d, tp, s)
                    if rs is None:
                        continue
                    queued.add(k)
                    if not ok(d, rs) or d == 'crafter':
                        qs[d].put((tp, s, rs, 0))
            if fin:
                stop.set()
                return
            time.sleep(30)

    def worker(env, d, rt):
        ex = PL.clone_executor(rt.executor)
        if d == 'babaisai' and think_baba:
            P._thinking(ex, think_baba)
        while True:
            try:
                tp, s, rs, tries = qs[d].get(timeout=30)
            except queue.Empty:
                if stop.is_set() and qs[d].empty():
                    return
                continue
            try:
                task = env.instantiate(tp, s)
                base = (proc_for(d, task) or '').strip()
                if d not in ('vwa_shopping', 'crafter', 'babaisai'):
                    base = (base + '\n\n' if base else '') + P.SELF_CHECK
                e0 = P.ep_dir(arm, d, tp, s, 0)
                if not (e0 / 'traj.json').exists():
                    shutil.rmtree(e0, ignore_errors=True)
                    with ex.recording(e0):
                        executor_episode(env, task, ex, cfg, e0, base, P.T_MODEL)
                t0 = json.loads((e0 / 'traj.json').read_text())
                if d == 'crafter' or ok(d, float(t0['reward'])):
                    continue
                lesson = P.reflect(url, d, task.goal, e0)
                e1 = P.ep_dir(arm, d, tp, s, 1)
                shutil.rmtree(e1, ignore_errors=True)
                e1.mkdir(parents=True, exist_ok=True)
                proc1 = base + '\n\n# Lesson from your previous failed attempt at this exact task\n' + lesson
                with ex.recording(e1):
                    executor_episode(env, task, ex, cfg, e1, proc1, P.T_MODEL)
                (e1 / 'lesson.txt').write_text(lesson)
            except Exception:
                traceback.print_exc()
                if tries < 2:
                    qs[d].put((tp, s, rs, tries + 1))
                time.sleep(30)

    threads = [threading.Thread(target=feeder)]
    for d in DOMS:
        n_env, bp = ENV_T[d]
        rt = runtime.build(d, n_env, bp, url)
        threads += [threading.Thread(target=worker, args=(e, d, rt)) for e in rt.envs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    (V / f'TEACHER_DONE_r{r}').write_text(str(time.time()))
    print(f'VERITAS_TEACHER_DONE r{r}', flush=True)

def _solution_text(ep: Path, d: str) -> str:
    if d in ('babaisai', 'crafter'):
        import prism13_gskills as G
        return 'Actions: ' + G._actions(ep)
    rows = []
    for l in open(ep / 'steps.jsonl'):
        x = json.loads(l)
        raw = str(x.get('raw', ''))
        m = re.search(r'Action:\s*(.+?)\n', raw)
        c = re.search(r'<tool_call>\s*(\{.*\})\s*</tool_call>', raw, re.S)
        rows.append(f"step {x['i']}: {(m.group(1).strip() if m else '')[:160]} {(' '.join(c.group(1).split()) if c else '')[:200]}")
    s = '\n'.join(rows)
    return s if len(s) < 3000 else s[:1200] + '\n...\n' + s[-1700:]

def verified(r: int) -> dict:
    best: dict = {}
    roots = [(PILOT, a) for a in PILOT_ARMS] + [(V / 'eps', f'vt{k}') for k in range(1, r + 1)] + \
        [(V / 'eps', f'vs{k}') for k in range(1, r + 1)]
    for root, arm in roots:
        for tj in (root / arm).glob('*/*/traj.json'):
            if not (tj.parent / 'steps.jsonl').exists():
                continue
            t = json.loads(tj.read_text())
            d, rew = t['domain'], float(t['reward'])
            if not ok(d, rew):
                continue
            k = (d, str(t['template']), str(t['seed']))
            if k not in best or rew > best[k][1]:
                best[k] = (tj.parent, rew)
    return best

def score_jobs(r: int) -> list:
    from rsigui.baselines.policy_loop import load_records
    ver = verified(r)
    jobs = []
    for d in DOMS:
        for tj in sorted((V / 'eps' / f'vs{r}' / d).glob('*/traj.json')):
            ep = tj.parent
            if not (ep / 'steps.jsonl').exists():
                continue
            t = json.loads(tj.read_text())
            recs = [x for x in load_records(ep) if x.get('finish') != 'length' and x.get('raw')]
            cap = OPD_CAP.get(d, OPD_CAP_DEFAULT)
            if len(recs) > cap:
                recs = sorted(random.Random(f'vt:{ep.name}').sample(recs, cap), key=lambda x: x['i'])
            v = ver.get((d, str(t['template']), str(t['seed'])))
            sol = None
            if v is not None and Path(v[0]) != ep and (d != 'crafter' or v[1] > float(t['reward'])):
                sol = str(v[0])
            for x in recs:
                jobs.append({'ep': str(ep), 'i': x['i'], 'dom': d, 'succ': ok(d, float(t['reward'])),
                             'n_steps': int(t.get('executor_steps') or 0), 'sol': sol})
    return jobs

def score(r: int, shard: int, nshard: int, max_tokens: int) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from rsigui.baselines.policy_loop import _load_sample
    js = score_jobs(r)[shard::nshard]
    proc = AutoProcessor.from_pretrained(T27)
    tok = proc.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(T27, dtype=torch.bfloat16, device_map='cuda:0').eval()
    soltxt: dict = {}

    def lp_of(messages, st):
        pre = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        n_p = proc(text=[pre], images=[st.image], return_tensors='pt')['input_ids'].shape[1]
        enc = proc(text=[pre + st.raw + END], images=[st.image], return_tensors='pt')
        L = enc['input_ids'].shape[1]
        if L > max_tokens:
            return None, None
        enc = {k: v.to('cuda:0') for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc, use_cache=False, logits_to_keep=L - n_p + 1)
        ids = enc['input_ids'][0, n_p:]
        lg = out.logits[0].float()[:-1][: ids.numel()]
        return ids.tolist(), [round(float(x), 4) for x in torch.log_softmax(lg, -1).gather(1, ids[:, None]).squeeze(1)]

    cache, res, t0, st_ = {}, [], time.time(), {'long': 0, 'h': 0, 'h_misaligned': 0}
    for k, j in enumerate(js):
        st = _load_sample({'ep': j['ep'], 'i': j['i']}, cache)
        ids, tlp_p = lp_of(st.messages, st)
        if ids is None:
            st_['long'] += 1
            continue
        i_tc = st.raw.find('<tool_call>')
        a0 = len(tok(st.raw[:i_tc], add_special_tokens=False)['input_ids']) if i_tc > 0 else None
        rec = {**j, 'ids': ids, 'tlp_p': tlp_p, 'a0': a0, 'tlp_h': None}
        if j['sol']:
            if j['sol'] not in soltxt:
                soltxt[j['sol']] = _solution_text(Path(j['sol']), j['dom'])
            msgs = [dict(m) for m in st.messages]
            msgs[0] = {'role': 'system', 'content': msgs[0]['content'] + HINDSIGHT_HDR + soltxt[j['sol']] + '\n'}
            ids_h, tlp_h = lp_of(msgs, st)
            if ids_h == ids:
                rec['tlp_h'] = tlp_h
                st_['h'] += 1
            else:
                st_['h_misaligned'] += 1
        res.append(rec)
        if k % 100 == 0:
            print(f'shard {shard}: {k}/{len(js)} {time.time() - t0:.0f}s {st_}', flush=True)
    (V / 'scores').mkdir(parents=True, exist_ok=True)
    (V / 'scores' / f'r{r}.part{shard}.json').write_text(json.dumps(res))
    print(f'VERITAS_SHARD_DONE r{r} {shard} {len(res)} {st_}', flush=True)

def merge(r: int, nshard: int) -> None:
    allr = []
    for k in range(nshard):
        allr += json.loads((V / 'scores' / f'r{r}.part{k}.json').read_text())
    (V / 'scores' / f'r{r}.json').write_text(json.dumps(allr))
    by: dict = {}
    for x in allr:
        b = by.setdefault(x['dom'], {'n': 0, 'h': 0, 'act_p': [], 'act_h': []})
        b['n'] += 1
        a0 = x['a0'] if x['a0'] is not None else len(x['ids']) - 1
        b['act_p'] += x['tlp_p'][a0:-1]
        if x['tlp_h']:
            b['h'] += 1
            b['act_h'] += x['tlp_h'][a0:-1]
    for d, b in sorted(by.items()):
        mp = sum(b['act_p']) / max(1, len(b['act_p']))
        mh = sum(b['act_h']) / max(1, len(b['act_h']))
        print(f'r{r} {d:13s} steps {b["n"]:5d} hindsight {b["h"]:5d}  action-token teacher logprob plain {mp:.3f} '
              f'| hindsight {mh:.3f}', flush=True)
    print('VERITAS_SCORED', r, len(allr), flush=True)

def opd_samples(rs: list, kind: str, aw: float, tau: float, keep_after: int, w_succ: float, w: float) -> list:
    out = []
    for r in rs:
        allr = json.loads((V / 'scores' / f'r{r}.json').read_text())
        if kind == 'p':
            for x in allr:
                out.append({'ep': x['ep'], 'i': x['i'], 'w': w, 'mb': 0, 'label': 1, 'ids': x['ids'],
                            'tlp': x['tlp_p']})
            continue
        by: dict = {}
        for x in allr:
            if x['tlp_h']:
                by.setdefault(x['ep'], []).append(x)
        for ep, xs in by.items():
            xs.sort(key=lambda x: x['i'])
            cut = None
            for x in xs:
                a0 = x['a0'] if x['a0'] is not None else 0
                act = x['tlp_h'][a0:-1] or x['tlp_h']
                if sum(act) / len(act) < tau:
                    cut = x['i']
                    break
            for x in xs:
                if cut is not None and x['i'] > cut + keep_after:
                    continue
                out.append({'ep': x['ep'], 'i': x['i'], 'w': w * (w_succ if x['succ'] else 1.0), 'mb': 0,
                            'label': 1, 'ids': x['ids'], 'tlp': x['tlp_h'], 'a0': x['a0'], 'aw': aw})
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['ledger', 'sft0', 'train', 'tasks', 'student', 'teacher', 'score', 'merge'])
    ap.add_argument('--r', type=int, default=1)
    ap.add_argument('--url', default='http://localhost:8020/v1')
    ap.add_argument('--arm', default='s0')
    ap.add_argument('--kind', default='h')
    ap.add_argument('--gpus', default='0')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=7)
    ap.add_argument('--max-tokens', type=int, default=20000)
    ap.add_argument('--think-baba', type=int, default=4096)
    ap.add_argument('--aw', type=float, default=3.0)
    ap.add_argument('--tau', type=float, default=-1.5)
    ap.add_argument('--keep-after', type=int, default=2)
    ap.add_argument('--w-succ', type=float, default=0.5)
    ap.add_argument('--w', type=float, default=2.0)
    a = ap.parse_args()
    if a.cmd == 'ledger':
        ledger()
    elif a.cmd == 'sft0':
        s = sft_samples(V / 'lib0', 's0')
        (V / 'samples_s0.json').write_text(json.dumps(s))
    elif a.cmd == 'train':
        if a.arm == 's0':
            samples = json.loads((V / 'samples_s0.json').read_text())
        else:
            extra = [f'vt{k}' for k in range(1, a.r + 1)] + [f'vs{k}' for k in range(1, a.r + 1)]
            samples = sft_samples(V / f'lib{a.r}', a.arm, extra) + \
                opd_samples(list(range(1, a.r + 1)), a.kind, a.aw, a.tau, a.keep_after, a.w_succ, a.w)
        train(a.arm, a.gpus, samples, 1400 + a.r)
    elif a.cmd == 'tasks':
        make_tasks(a.r)
    elif a.cmd == 'student':
        student(a.r, a.url)
    elif a.cmd == 'teacher':
        teacher(a.r, a.url, a.think_baba)
    elif a.cmd == 'score':
        score(a.r, a.shard, a.nshard, a.max_tokens)
    else:
        merge(a.r, a.nshard)

if __name__ == '__main__':
    main()
