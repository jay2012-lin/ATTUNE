from __future__ import annotations

import os

os.environ.setdefault('VERITAS_DIR', 'runs/veritas5')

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
import prism13_pilot as P
import veritas as VT

V5 = ROOT / os.environ['VERITAS_DIR']
VT.V = V5
P.OUT = V5
VT.PILOT_ARMS = ()
DOMS = VT.DOMS
GUI = ('androidworld', 'osworld', 'vwa_shopping')
GAMES = ('crafter', 'babaisai')
PER_ROUND = 120
N_STU = 60
VT.N_STUDENT = {d: N_STU for d in DOMS}
COLD = VT.COLD
M4B = os.path.join(os.environ.get('MODEL_DIR', 'models'), 'Qwen3.5-4B')

def count(d: str) -> int:
    return len(list((V5 / 'eps').glob(f'*/{d}/*/traj.json')))

def ledger() -> dict:
    tot = {d: count(d) for d in DOMS}
    for arm in sorted((V5 / 'eps').iterdir()) if (V5 / 'eps').exists() else []:
        print(f'{arm.name:6s} ' + ' '.join(f'{d[:5]} {len(list((arm / d).glob("*/traj.json"))):4d}' for d in DOMS))
    print('TOTAL  ' + ' '.join(f'{d[:5]} {tot[d]:4d}' for d in DOMS) + f'   (budget {5 * PER_ROUND})', flush=True)
    return tot

def init() -> None:
    V5.mkdir(parents=True, exist_ok=True)
    lib0 = V5 / 'lib0f'
    if not lib0.exists():
        shutil.copytree(ROOT / 'runs/veritas/lib_empty', lib0)
    (V5 / 'adapters').mkdir(exist_ok=True)
    print('init ok', lib0, flush=True)

def student(r: int, url: str) -> None:
    P.T_MODEL = f'v5-s{r - 1}'
    P.collect_arm(url, f'vs{r}', list(DOMS), 1, dict(VT.ENV_S), 0, V5 / f'lib{r - 1}f', f'tasks_r{r}.json')
    (V5 / f'STUDENT_DONE_r{r}').write_text(str(time.time()))

def teacher(r: int, url: str, think_baba: int) -> None:
    import prism6_joint_eval as JE
    from rsigui import runtime
    from rsigui.baselines import policy_loop as PL
    from rsigui.baselines.collect import executor_episode
    P.T_MODEL = 'qwen3.8-27b-author'
    proc_for = JE.load_artifact(V5 / f'lib{r - 1}f')
    cfg = PL.policy_cfg()
    tasks = json.loads((V5 / f'tasks_r{r}.json').read_text())
    arm = f'vt{r}'
    qs = {d: queue.Queue() for d in DOMS}
    queued = set()
    stop = threading.Event()
    lock = threading.Lock()
    started = {d: 0 for d in DOMS}

    def take(d: str) -> bool:
        with lock:
            stu_left = sum(1 for tp, s in tasks[d] if VT._student_result(r, d, tp, s) is None)
            on_disk = count(d)
            done_t = len(list((V5 / 'eps' / arm / d).glob('*/traj.json')))
            if on_disk + (started[d] - done_t) + stu_left + 1 > PER_ROUND * r:
                return False
            started[d] += 1
            return True

    def feeder():
        while True:
            fin = (V5 / f'STUDENT_DONE_r{r}').exists()
            for d in DOMS:
                for tp, s in tasks[d]:
                    k = (d, tp, s)
                    if k in queued:
                        continue
                    rs = VT._student_result(r, d, tp, s)
                    if rs is None:
                        continue
                    queued.add(k)
                    if not VT.ok(d, rs) or d == 'crafter':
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
                    if not take(d):
                        continue
                    shutil.rmtree(e0, ignore_errors=True)
                    with ex.recording(e0):
                        executor_episode(env, task, ex, cfg, e0, base, P.T_MODEL)
                t0 = json.loads((e0 / 'traj.json').read_text())
                if d == 'crafter' or VT.ok(d, float(t0['reward'])):
                    continue
                if not take(d):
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
        n_env, bp = VT.ENV_T[d]
        rt = runtime.build(d, n_env, bp, url)
        threads += [threading.Thread(target=worker, args=(e, d, rt)) for e in rt.envs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    (V5 / f'TEACHER_DONE_r{r}').write_text(str(time.time()))
    print(f'V5_TEACHER_DONE r{r}', flush=True)

def _last_claim(ep: Path):
    from rsigui.baselines.policy_loop import load_records, tool_call
    recs = load_records(ep)
    if not recs:
        return None
    rec = recs[-1]
    fn, args = tool_call(rec.get('raw') or '')
    if not args or args.get('action') != 'terminate' or str(args.get('status', 'success')) != 'success':
        return None
    return rec

def claims(r: int, url: str | None) -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(M4B)
    neg, jobs = [], []
    for d in GUI:
        for tj in sorted((V5 / 'eps' / f'vs{r}' / d).glob('*/traj.json')):
            t = json.loads(tj.read_text())
            if VT.ok(d, float(t['reward'])) or int(t.get('executor_steps') or 0) >= int(t.get('step_budget') or 99):
                continue
            rec = _last_claim(tj.parent)
            if rec is None:
                continue
            raw = rec['raw']
            i_tc = raw.find('<tool_call>')
            a0 = len(tok(raw[:i_tc], add_special_tokens=False)['input_ids']) if i_tc > 0 else 0
            neg.append({'ep': str(tj.parent), 'i': rec['i'], 'w': 1.0, 'mb': 0, 'label': 1, 'neg': True, 'a0': a0})
            jobs.append((d, tj.parent, rec))
    pos = []
    if url and jobs:
        import requests
        from concurrent.futures import ThreadPoolExecutor

        import vc_opd_cf
        from rsigui.baselines.policy_loop import tool_call

        def one(j):
            d, ep, rec = j
            for _ in range(3):
                try:
                    q = requests.post(f'{url}/chat/completions', timeout=900, json={
                        'model': 'qwen3.8-27b-author', 'messages': vc_opd_cf._msgs_for_vllm(ep, rec),
                        'max_tokens': 1024, 'temperature': 0.3, 'top_p': 0.95,
                        'chat_template_kwargs': {'enable_thinking': False}})
                    q.raise_for_status()
                    txt = (q.json()['choices'][0]['message'].get('content') or '').strip()
                    if '<tool_call>' in txt and txt.rstrip().endswith('</tool_call>'):
                        _, args = tool_call(txt)
                        if args and args.get('action') not in ('terminate', 'answer'):
                            return {'ep': str(ep), 'i': rec['i'], 'w': 1.0, 'mb': 0, 'label': 1, 'raw': txt}
                        return None
                except Exception as e:
                    print('claims error', str(e)[:150], flush=True)
                    time.sleep(30)
            return None
        with ThreadPoolExecutor(32) as pool:
            pos = [x for x in pool.map(one, jobs) if x]
    (V5 / 'claims').mkdir(exist_ok=True)
    (V5 / 'claims' / f'r{r}.json').write_text(json.dumps({'neg': neg, 'pos': pos}))
    print(f'V5_CLAIMS r{r}: {len(neg)} false claims -> {len(pos)} teacher continuations '
          f'({ {d: sum(1 for j in jobs if j[0] == d) for d in GUI} })', flush=True)

def fmtaug(samples: list, r: int, cap: int = 300) -> list:
    import prism10_fmtaug as FA
    from rsigui.baselines.policy_loop import load_records, tool_call
    rng = random.Random(f'v5-fmtaug-r{r}')
    out_root = V5 / 'fmtaug' / f'r{r}'
    cache, new, src = {}, [], []
    for s in samples:
        if s.get('raw') is not None or 'tlp' in s or s.get('neg'):
            continue
        d = next((g for g in GUI if f'/{g}/' in s['ep']), None)
        if d is None:
            continue
        if s['ep'] not in cache:
            cache[s['ep']] = load_records(Path(s['ep']))
        rec = cache[s['ep']][s['i']]
        fn, args = tool_call(rec.get('raw') or '')
        if not args or args.get('action') not in ('answer', 'terminate'):
            continue
        if args['action'] == 'terminate' and args.get('status', 'success') != 'success':
            continue
        src.append((s, rec, fn, args))
    rng.shuffle(src)
    for s, rec, fn, args in src[: max(1, cap // FA.K_VAR)]:
        kind = 'info' if args['action'] == 'answer' else 'action'
        ans = str(args.get('text', '')).strip() if kind == 'info' else None
        thought = rec['raw'].split('<tool_call>')[0]
        thought = thought[:thought.rfind('Action:')].strip() if 'Action:' in thought else thought.strip()
        for v, (instr, mk) in enumerate(rng.sample(FA.FORMATS, FA.K_VAR)):
            msgs = json.loads(json.dumps(rec['messages']))
            user = msgs[-1]['content']
            ok = False
            for part in (user if isinstance(user, list) else []):
                if part.get('type') == 'text':
                    t2 = FA._insert(part['text'], instr)
                    if t2:
                        part['text'], ok = t2, True
                    break
            if not ok:
                continue
            if s.get('system') is not None:
                msgs[0] = {'role': 'system', 'content': s['system']}
            reply = json.dumps(mk(kind, ans), ensure_ascii=False)
            raw = (f'{thought}\nAction: Report the result in the format the task asks for.\n<tool_call>\n'
                   + json.dumps({'name': fn, 'arguments': {'action': 'answer', 'text': reply}}, ensure_ascii=False)
                   + '\n</tool_call>')
            d = out_root / f'{Path(s["ep"]).name}_{s["i"]}_v{v}'
            d.mkdir(parents=True, exist_ok=True)
            img = d / Path(rec['image']).name
            if not img.exists() and not img.is_symlink():
                os.symlink(Path(s['ep']) / rec['image'], img)
            (d / 'steps.jsonl').write_text(json.dumps({'i': 0, 'messages': msgs, 'image': img.name, 'raw': raw,
                                                       'finish': 'stop'}, ensure_ascii=False) + '\n')
            new.append({'ep': str(d), 'i': 0, 'w': 1.0, 'mb': 0, 'label': 1})
    print(f'fmtaug r{r}: {len(src)} completion steps -> {len(new)} format samples', flush=True)
    return new

def build(r: int) -> None:
    import vc_opd
    lib = V5 / f'lib{r}f'
    extra = [f'vt{k}' for k in range(1, r + 1)] + [f'vs{k}' for k in range(1, r + 1)]
    sft = VT.sft_samples(lib, f'v5r{r}', extra)
    opd = VT.opd_samples(list(range(1, r + 1)), 'p', 0, 0, 0, 1.0, 1.0)
    cl_neg, cl_pos = [], []
    for k in range(1, r + 1):
        p = V5 / 'claims' / f'r{k}.json'
        if p.exists():
            c = json.loads(p.read_text())
            cl_neg += c['neg']
            cl_pos += c['pos']
    fa = fmtaug(sft, r)
    common = sft + cl_neg + cl_pos + fa
    lam, succ, a0s = vc_opd.region_trust(list(range(1, r + 1)))
    print('region lambda', {f'{d[:5]}:{g}': round(v, 2) for (d, g), v in lam.items()}, flush=True)
    reg = []
    for s in opd:
        d = s['ep'].split('/eps/')[1].split('/')[1]
        key = (s['ep'], str(s['i']))
        th, ac = lam.get((d, 'th'), 0.0), lam.get((d, 'ac'), 0.0)
        if key not in a0s or (th <= 0 and ac <= 0):
            continue
        reg.append(dict(s, a0=a0s[key], tw0=th, aw=ac, pos_only=bool(succ.get(s['ep']))))
    nogame = [s for s in opd if not any(f'/{g}/' in s['ep'] for g in GAMES)]
    (V5 / 'train').mkdir(exist_ok=True)
    for v, smp, seed in (('P', opd, 1700), ('R', reg, 1701), ('D', nogame, 1702)):
        req = {'mode': 'opd', 'samples': common + smp, 'out': str(V5 / 'adapters' / f's{r}{v}'),
               'adapter_init': str(COLD), 'lr': 5e-5, 'epochs': 1, 'mini_batch': 16, 'seed': seed + 10 * r,
               'lora_rank': 16, 'lora_alpha': 32, 'adv_clip': 10, 'model_path': M4B}
        (V5 / 'train' / f's{r}{v}.json').write_text(json.dumps(req))
        print(f'V5_REQ s{r}{v}: SFT {len(sft)} claims -{len(cl_neg)}/+{len(cl_pos)} fmt {len(fa)} OPD {len(smp)}',
              flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['init', 'ledger', 'tasks', 'student', 'teacher', 'score', 'merge', 'claims',
                                    'build'])
    ap.add_argument('--r', type=int, default=1)
    ap.add_argument('--url', default='http://localhost:8020/v1')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=7)
    ap.add_argument('--max-tokens', type=int, default=20000)
    ap.add_argument('--think-baba', type=int, default=4096)
    a = ap.parse_args()
    if a.cmd == 'init':
        init()
    elif a.cmd == 'ledger':
        ledger()
    elif a.cmd == 'tasks':
        VT.make_tasks(a.r)
    elif a.cmd == 'student':
        student(a.r, a.url)
    elif a.cmd == 'teacher':
        teacher(a.r, a.url, a.think_baba)
    elif a.cmd == 'score':
        VT.verified = lambda r: {}
        VT.score(a.r, a.shard, a.nshard, a.max_tokens)
    elif a.cmd == 'merge':
        VT.merge(a.r, a.nshard)
    elif a.cmd == 'claims':
        claims(a.r, a.url)
    else:
        build(a.r)

if __name__ == '__main__':
    main()
