from __future__ import annotations

import argparse
import json
import queue
import random
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

OUT = ROOT / 'runs/prism13/pilot'
SNAP = ROOT / 'runs/prism12/joint/snapshots/j12/k03'
T_MODEL = 'qwen3.8-27b-author'
DEV = ROOT / 'splits/prism8_dev300.json'
ENVS = {'androidworld': (24, 15000), 'osworld': (20, 18000), 'crafter': (24, 16000), 'babaisai': (24, 16050),
        'vwa_shopping': (16, 0)}
ARMS = ('raw', 'skill')

def make_tasks(n: int) -> dict:
    from rsigui import runtime
    p = OUT / 'tasks.json'
    if p.exists():
        return json.loads(p.read_text())
    dev = {d: {tuple(x) for x in v} for d, v in json.loads(DEV.read_text()).items()}
    st = json.loads((ROOT / 'runs/prism12/joint/state.json').read_text())
    used = {d: {tuple(x) for x in v} for d, v in st.get('used', {}).items()}
    out = {}
    for d, (_, bp) in ENVS.items():
        rt = runtime.build(d, 1, bp, 'http://localhost:8040/v1')
        val = {tuple(x) for x in rt.split_items('val')}
        rng = random.Random(f'prism13-pilot:{d}')
        items, seen = [], set()
        for _ in range(500 * n):
            if len(items) == n:
                break
            k = tuple(rt.sample_train(rng))
            if k in seen or k in val or k in dev.get(d, set()) or k in used.get(d, set()):
                continue
            seen.add(k)
            items.append(list(k))
        out[d] = items
        print(f'{d}: {len(items)} tasks', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=0))
    return out

def ep_dir(arm, d, tp, s, g) -> Path:
    return OUT / 'eps' / arm / d / f"{str(tp).replace('/', '-')}_{s}_g{g}"

def collect(url: str, g_n: int, doms: list) -> None:
    import prism6_joint_eval as JE
    from rsigui import runtime
    from rsigui.baselines import policy_loop as PL
    from rsigui.baselines.collect import executor_episode
    proc_skill = JE.load_artifact(SNAP)
    cfg = PL.policy_cfg()
    tasks = json.loads((OUT / 'tasks.json').read_text())
    threads, n_jobs = [], {}
    for d in doms:
        n_env, bp = ENVS[d]
        q: queue.Queue = queue.Queue()
        for g in range(g_n):
            for tp, s in tasks[d]:
                for arm in ARMS:
                    if not (ep_dir(arm, d, tp, s, g) / 'traj.json').exists():
                        q.put((arm, tp, s, g, 0))
        n_jobs[d] = q.qsize()
        if not q.qsize():
            continue
        rt = runtime.build(d, n_env, bp, url)

        def worker(env, d=d, q=q, rt=rt):
            ex = PL.clone_executor(rt.executor)
            while True:
                try:
                    arm, tp, s, g, tries = q.get_nowait()
                except queue.Empty:
                    return
                ep = ep_dir(arm, d, tp, s, g)
                shutil.rmtree(ep, ignore_errors=True)
                try:
                    task = env.instantiate(tp, s)
                    proc = proc_skill(d, task) if arm == 'skill' else None
                    with ex.recording(ep):
                        executor_episode(env, task, ex, cfg, ep, proc, T_MODEL)
                except Exception:
                    traceback.print_exc()
                    if tries < 2:
                        q.put((arm, tp, s, g, tries + 1))
                    time.sleep(30)
        threads += [threading.Thread(target=worker, args=(e,)) for e in rt.envs]
    print(f'p13 pilot collect: {n_jobs}', flush=True)
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print('P13_PILOT_COLLECT_DONE', flush=True)

SELF_CHECK = """# Completion check (before you end the task)
Before action=terminate with status success, or before giving the final answer: look at the CURRENT screen and check
every requirement of the goal one by one (the right item / app / value / file, the change actually saved or applied,
nothing left half-done). Reaching a relevant screen is not completion. If any requirement is not visibly satisfied,
continue working instead of terminating."""

REFLECT = """You attempted the task below in a {env} environment and the environment's checker judged it NOT completed.
Task: {goal}

Your steps (thought / action per step):
{steps}

The image is the screen after your last step. In at most 5 short sentences: what went wrong (be concrete: which step,
which element, what was missing), and what exactly to do differently on the next attempt at this same task.
Reply with the lesson only."""

def _steps_text(ep: Path, cap: int = 6000) -> tuple[str, Path | None]:
    rows, last = [], None
    for l in open(ep / 'steps.jsonl'):
        r = json.loads(l)
        rows.append(f"[{r['i']}] " + ' '.join(str(r.get('raw', '')).split())[:400])
        last = ep / r['image'] if r.get('image') else last
    txt = '\n'.join(rows)
    return (txt if len(txt) <= cap else txt[:cap // 3] + '\n...\n' + txt[-2 * cap // 3:]), last

def reflect(url: str, d: str, goal: str, ep: Path) -> str:
    import base64
    import requests
    steps, img = _steps_text(ep)
    content = [{'type': 'text', 'text': REFLECT.format(env=d, goal=goal, steps=steps)}]
    if img is not None and img.exists():
        content.append({'type': 'image_url', 'image_url': {
            'url': 'data:image/png;base64,' + base64.b64encode(img.read_bytes()).decode()}})
    r = requests.post(f'{url}/chat/completions', timeout=600, json={
        'model': T_MODEL, 'messages': [{'role': 'user', 'content': content}], 'max_tokens': 1024, 'temperature': 0.7,
        'chat_template_kwargs': {'enable_thinking': False}})
    r.raise_for_status()
    return (r.json()['choices'][0]['message'].get('content') or '').strip()[:1500]

def amp(url: str, doms: list, arm: str = 'amp', bank: Path | None = None, tasks_file: str = 'tasks.json',
        envs: dict | None = None, no_check: tuple = (), think: dict | None = None) -> None:
    import prism6_joint_eval as JE
    from rsigui import runtime
    from rsigui.baselines import policy_loop as PL
    from rsigui.baselines.collect import executor_episode
    proc_skill = JE.load_artifact(bank or SNAP)
    envs = envs or ENVS
    think = think or {}
    cfg = PL.policy_cfg()
    tasks = json.loads((OUT / tasks_file).read_text())
    threads, n_jobs = [], {}
    for d in doms:
        n_env, bp = envs[d]
        q: queue.Queue = queue.Queue()
        for tp, s in tasks[d]:
            if not (ep_dir(arm, d, tp, s, 1) / 'traj.json').exists() and not (
                    (ep_dir(arm, d, tp, s, 0) / 'traj.json').exists()
                    and float(json.loads((ep_dir(arm, d, tp, s, 0) / 'traj.json').read_text())['reward']) >= 1):
                q.put((tp, s, 0))
        n_jobs[d] = q.qsize()
        if not q.qsize():
            continue
        rt = runtime.build(d, n_env, bp, url)

        def worker(env, d=d, q=q, rt=rt):
            ex = PL.clone_executor(rt.executor)
            if think.get(d):
                _thinking(ex, think[d])
            while True:
                try:
                    tp, s, tries = q.get_nowait()
                except queue.Empty:
                    return
                try:
                    task = env.instantiate(tp, s)
                    base = proc_skill(d, task)
                    base = (base or "").strip()
                    if d not in no_check:
                        base = (base.strip() + '\n\n' if base else '') + SELF_CHECK
                    e0 = ep_dir(arm, d, tp, s, 0)
                    if not (e0 / 'traj.json').exists():
                        shutil.rmtree(e0, ignore_errors=True)
                        with ex.recording(e0):
                            executor_episode(env, task, ex, cfg, e0, base, T_MODEL)
                    t0 = json.loads((e0 / 'traj.json').read_text())
                    if float(t0['reward']) >= 1:
                        continue
                    lesson = reflect(url, d, task.goal, e0)
                    e1 = ep_dir(arm, d, tp, s, 1)
                    shutil.rmtree(e1, ignore_errors=True)
                    e1.mkdir(parents=True, exist_ok=True)
                    (e1 / 'lesson.txt').write_text(lesson)
                    proc1 = base + '\n\n# Lesson from your previous failed attempt at this exact task\n' + lesson
                    with ex.recording(e1):
                        executor_episode(env, task, ex, cfg, e1, proc1, T_MODEL)
                    (e1 / 'lesson.txt').write_text(lesson)
                except Exception:
                    traceback.print_exc()
                    if tries < 2:
                        q.put((tp, s, tries + 1))
                    time.sleep(30)
        threads += [threading.Thread(target=worker, args=(e,)) for e in rt.envs]
    print(f'p13 {arm} collect: {n_jobs}', flush=True)
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f'P13_AMP_DONE {arm}', flush=True)

def _thinking(ex, max_tokens: int) -> None:
    ex.max_tokens = max_tokens
    comp = ex.client.chat.completions
    orig = comp.create

    def create(*a, **k):
        eb = dict(k.get('extra_body') or {})
        eb['chat_template_kwargs'] = {**eb.get('chat_template_kwargs', {}), 'enable_thinking': True}
        k['extra_body'] = eb
        return orig(*a, **k)
    comp.create = create

def collect_arm(url: str, arm: str, doms: list, g_n: int, envs: dict, think: int, bank: Path | None,
                tasks_file: str = 'tasks.json') -> None:
    import prism6_joint_eval as JE
    from rsigui import runtime
    from rsigui.baselines import policy_loop as PL
    from rsigui.baselines.collect import executor_episode
    proc_for = JE.load_artifact(bank or SNAP)
    cfg = PL.policy_cfg()
    tasks = json.loads((OUT / tasks_file).read_text())
    threads, n_jobs = [], {}
    for d in doms:
        n_env, bp = envs[d]
        q: queue.Queue = queue.Queue()
        for g in range(g_n):
            for tp, s in tasks[d]:
                if not (ep_dir(arm, d, tp, s, g) / 'traj.json').exists():
                    q.put((tp, s, g, 0))
        n_jobs[d] = q.qsize()
        if not q.qsize():
            continue
        rt = runtime.build(d, n_env, bp, url)

        def worker(env, d=d, q=q, rt=rt):
            ex = PL.clone_executor(rt.executor)
            if think:
                _thinking(ex, think)
            while True:
                try:
                    tp, s, g, tries = q.get_nowait()
                except queue.Empty:
                    return
                ep = ep_dir(arm, d, tp, s, g)
                shutil.rmtree(ep, ignore_errors=True)
                try:
                    task = env.instantiate(tp, s)
                    with ex.recording(ep):
                        executor_episode(env, task, ex, cfg, ep, proc_for(d, task), T_MODEL)
                except Exception:
                    traceback.print_exc()
                    if tries < 2:
                        q.put((tp, s, g, tries + 1))
                    time.sleep(30)
        threads += [threading.Thread(target=worker, args=(e,)) for e in rt.envs]
    print(f'p13 arm {arm} collect: {n_jobs}', flush=True)
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f'P13_ARM_DONE {arm}', flush=True)

def report2(arms=('raw', 'skill', 'amp'), tasks_file: str = '') -> None:
    tasks_file = tasks_file or ('tasks_games2.json' if all(a.startswith('g_') for a in arms) else 'tasks.json')
    tasks = json.loads((OUT / tasks_file).read_text())
    agg = {a: [0, 0, 0.0, 0] for a in arms}
    for d in tasks:
        line = [f'{d:13s}']
        for arm in arms:
            best, first, n = [], [], 0
            for tp, s in tasks[d]:
                rs = []
                for g in (0, 1):
                    p = ep_dir(arm, d, tp, s, g) / 'traj.json'
                    if p.exists():
                        rs.append(float(json.loads(p.read_text())['reward']))
                if not rs:
                    continue
                best.append(max(rs))
                first.append(rs[0])
                n += len(rs)
            m = 100 * sum(best) / max(1, len(best))
            line.append(f'{arm}: within-2 {m:5.1f} first {100 * sum(first) / max(1, len(first)):5.1f} '
                        f'(tasks {len(best)}, eps {n})')
            a = agg[arm]
            a[0] += len(best)
            a[1] += n
            a[2] += sum(best)
            a[3] += sum(first)
        print(' | '.join(line), flush=True)
    print('ALL          ' + ' | '.join(f'{k}: within-2 {100 * v[2] / max(1, v[0]):5.1f} first {100 * v[3] / max(1, v[0]):5.1f}'
                                       f' (eps {v[1]})' for k, v in agg.items()), flush=True)

def report() -> None:
    tasks = json.loads((OUT / 'tasks.json').read_text())
    tot = {a: [0.0, 0, 0, 0] for a in ARMS}
    for d in tasks:
        line = [f'{d:13s}']
        for arm in ARMS:
            by = {}
            for tj in (OUT / 'eps' / arm / d).glob('*/traj.json'):
                t = json.loads(tj.read_text())
                by.setdefault((t['template'], t['seed']), []).append(float(t['reward']))
            r = [x for v in by.values() for x in v]
            sr = 100 * sum(r) / len(r) if r else 0.0
            solved = sum(any(x >= 1 for x in v) for v in by.values())
            line.append(f'{arm}: SR {sr:5.1f} (n={len(r)}) best-of-G {solved}/{len(by)}')
            tot[arm][0] += sum(r)
            tot[arm][1] += len(r)
            tot[arm][2] += solved
            tot[arm][3] += len(by)
        print(' | '.join(line), flush=True)
    print('ALL          ' + ' | '.join(f'{a}: SR {100 * v[0] / max(1, v[1]):5.1f} (n={v[1]}) best-of-G {v[2]}/{v[3]}'
                                       for a, v in tot.items()), flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['tasks', 'collect', 'report', 'amp', 'report2', 'arm'])
    ap.add_argument('--arm', default='think')
    ap.add_argument('--think', type=int, default=0, help='thinking on with this max_tokens (0 = off)')
    ap.add_argument('--bank', default='', help='snapshot dir with the skill banks (default: v12 k03)')
    ap.add_argument('--envs', default='', help='d:n:port,... overrides ENVS')
    ap.add_argument('--arms', default='raw,skill,amp')
    ap.add_argument('--tasks', default='tasks.json')
    ap.add_argument('--no-check', default='', help='domains without the completion self-check')
    ap.add_argument('--think-doms', default='', help='d:max_tokens,... thinking on for these domains')
    ap.add_argument('--url', default='http://localhost:8040/v1')
    ap.add_argument('--n', type=int, default=24)
    ap.add_argument('--g', type=int, default=2)
    ap.add_argument('--doms', default=','.join(ENVS))
    a = ap.parse_args()
    if a.cmd == 'tasks':
        make_tasks(a.n)
    elif a.cmd == 'collect':
        collect(a.url, a.g, a.doms.split(','))
    elif a.cmd == 'amp':
        envs = dict(ENVS)
        for x in filter(None, a.envs.split(',')):
            d, n, bp = x.split(':')
            envs[d] = (int(n), int(bp))
        th = {x.split(':')[0]: int(x.split(':')[1]) for x in filter(None, a.think_doms.split(','))}
        amp(a.url, a.doms.split(','), a.arm if a.arm != 'think' else 'amp', Path(a.bank) if a.bank else None,
            a.tasks, envs, tuple(filter(None, a.no_check.split(','))), th)
    elif a.cmd == 'report2':
        report2(tuple(a.arms.split(',')))
    elif a.cmd == 'arm':
        envs = dict(ENVS)
        for x in filter(None, a.envs.split(',')):
            d, n, bp = x.split(':')
            envs[d] = (int(n), int(bp))
        collect_arm(a.url, a.arm, a.doms.split(','), a.g, envs, a.think, Path(a.bank) if a.bank else None, a.tasks)
    else:
        report()

if __name__ == '__main__':
    main()
