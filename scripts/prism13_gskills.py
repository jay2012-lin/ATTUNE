from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import prism13_pilot as P

SRC = P.SNAP
OUT = ROOT / 'runs/prism13/gbank'
EPS = P.OUT / 'eps'

PROMPT = """You are writing a skill library for an AI agent that plays {game}. The agent sees a text observation
(active rules and object positions relative to itself, or its inventory and surroundings) and moves one step at a time.
Below are episodes of the SAME agent on training levels of the category "{cat}": first SUCCESSFUL ones, then FAILED
ones. Each shows the initial observation, the action sequence and the outcome.

Compare them carefully. What did the successful episodes do that the failed ones did not? Where exactly did the
failed ones go wrong (wasted moves, pushed a rule block the wrong way, broke a needed rule, walked into a wall,
never formed the win rule, gave up, loops)?

Write {k} skills that would turn the failures into successes. Each skill must be CONCRETE and OPERATIONAL: an exact
procedure the agent can execute and check from its observation (e.g. which block to push from which side, in which
order, how to verify the rule formed, how to get around an obstacle), not generic advice like "plan ahead" or
"read the rules". Do not mention specific level seeds or coordinates of a single level.

Output ONLY a JSON list: [{{"title": "...", "principle": "...", "when_to_apply": "..."}}, ...]

{episodes}"""

CRAFTER_CAT = 'crafter'

def _first_obs(ep: Path) -> str:
    r = json.loads(open(ep / 'steps.jsonl').readline())
    for m in r['messages']:
        if m['role'] == 'user':
            c = m['content']
            txt = c if isinstance(c, str) else ' '.join(p.get('text', '') for p in c if p.get('type') == 'text')
            i = txt.find('Current observation:')
            txt = txt[i:] if i >= 0 else txt
            j = txt.find('Game manual:')
            return (txt[:j] if j > 0 else txt).strip()[:1500]
    return ''

def _actions(ep: Path) -> str:
    acts = []
    for l in open(ep / 'steps.jsonl'):
        raw = json.loads(l).get('raw', '')
        m = re.search(r'"action"\s*:\s*"([^"]+)"', raw)
        acts.append(m.group(1) if m else '?')
    out, prev, n = [], None, 0
    for a in acts + [None]:
        if a == prev:
            n += 1
            continue
        if prev is not None:
            out.append(prev + (f' x{n}' if n > 1 else ''))
        prev, n = a, 1
    s = ', '.join(out)
    return s if len(s) < 1500 else s[:500] + ' ... ' + s[-900:]

def episodes(d: str) -> list:
    out = []
    for arm in ('raw', 'skill', 'amp', 'think'):
        for tj in (EPS / arm / d).glob('*/traj.json'):
            if not (tj.parent / 'steps.jsonl').exists():
                continue
            t = json.loads(tj.read_text())
            out.append({'ep': tj.parent, 'template': t['template'], 'reward': float(t['reward']),
                        'steps': t.get('executor_steps')})
    return out

def _block(e: dict, d: str) -> str:
    res = (f"reward {e['reward']:.2f}" if d == 'crafter' else ('WON' if e['reward'] >= 1 else 'FAILED'))
    return (f"--- {res} ({e['steps']} steps)\nInitial observation:\n{_first_obs(e['ep'])}\n"
            f"Actions: {_actions(e['ep'])}\n")

def _ask(url: str, prompt: str) -> list:
    import requests
    for _ in range(3):
        r = requests.post(f'{url}/chat/completions', timeout=1800, json={
            'model': P.T_MODEL, 'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': 6000,
            'temperature': 0.6, 'top_p': 0.95, 'chat_template_kwargs': {'enable_thinking': False}})
        r.raise_for_status()
        txt = r.json()['choices'][0]['message'].get('content') or ''
        m = re.search(r'\[.*\]', txt, re.S)
        try:
            sk = json.loads(m.group(0)) if m else []
            sk = [s for s in sk if isinstance(s, dict) and s.get('title') and s.get('principle')]
            if sk:
                return sk
        except Exception:
            pass
    return []

def write(url: str, k: int, n_ex: int) -> None:
    from rsigui.baselines import skillrl as S
    OUT.mkdir(parents=True, exist_ok=True)
    for f in SRC.glob('*.json'):
        shutil.copy(f, OUT / f.name)
    meta = json.loads((OUT / 'meta.json').read_text())
    meta['note'] = 'v12 k03 banks; game families rewritten contrastively by scripts/prism13_gskills.py'
    (OUT / 'meta.json').write_text(json.dumps(meta, indent=1))
    rng = random.Random('p13-gskills')
    jobs = []
    eps = episodes('babaisai')
    by = {}
    for e in eps:
        cat = S.category('babaisai', e['template'], '')
        by.setdefault(cat, []).append(e)
    for cat, v in sorted(by.items(), key=lambda x: str(x[0])):
        win = [e for e in v if e['reward'] >= 1]
        lose = [e for e in v if e['reward'] < 1]
        rng.shuffle(win), rng.shuffle(lose)
        if not win and not lose:
            continue
        body = ''.join(_block(e, 'babaisai') for e in win[:n_ex] + lose[:n_ex])
        pr = PROMPT
        if not win:
            pr = PROMPT.replace('first SUCCESSFUL ones, then FAILED\nones.', 'all of them FAILED (no successful '
                                'episode exists yet).').replace(
                'What did the successful episodes do that the failed ones did not? ',
                'Reconstruct from the initial observation what the solution must be (which rule has to be formed or '
                'broken, by pushing which word blocks in which direction). ')
        jobs.append(('game-baba', cat, len(win), len(lose),
                     pr.format(game='Baba Is You (rules are text blocks "X IS Y" you can push)', cat=cat, k=k,
                               episodes=body)))
    ce = sorted(episodes('crafter'), key=lambda e: e['reward'], reverse=True)
    q = max(1, len(ce) // 4)
    top, bot = ce[:q], ce[-q:]
    for i in range(3):
        sel = rng.sample(top, min(n_ex, len(top))) + rng.sample(bot, min(n_ex, len(bot)))
        jobs.append(('game-crafter', f'crafter#{i}', len(top), len(bot),
                     PROMPT.replace('first SUCCESSFUL ones, then FAILED\nones', 'first the HIGHEST-reward ones, then '
                                    'the LOWEST-reward ones (reward = fraction of achievements unlocked)')
                     .format(game='Crafter (a 2D Minecraft-like survival game; reward = achievements unlocked)',
                             cat='crafter', k=k, episodes=''.join(_block(e, 'crafter') for e in sel))))
    print(f'{len(jobs)} writer calls', flush=True)
    with ThreadPoolExecutor(16) as pool:
        res = list(pool.map(lambda j: (j, _ask(url, j[4])), jobs))
    banks = {f: json.loads((OUT / f'{f}.json').read_text()) for f in ('game-baba', 'game-crafter')}
    crafter_new = []
    log = []
    for (fam, cat, nw, nl, _), sk in res:
        log.append({'family': fam, 'cat': cat, 'wins': nw, 'fails': nl, 'n_skills': len(sk)})
        print(f'{fam} {cat}: {nw} won / {nl} failed -> {len(sk)} skills', flush=True)
        if not sk:
            continue
        for i, s in enumerate(sk):
            s['skill_id'] = f"p13_{re.sub('[^a-z0-9]+', '_', str(cat).lower())[:24]}_{i:02d}"
        if fam == 'game-baba':
            old = banks[fam]['task_specific_skills'].get(cat, [])
            banks[fam]['task_specific_skills'][cat] = sk + old[:2]
        else:
            crafter_new += sk
    if crafter_new:
        seen, ded = set(), []
        for s in crafter_new:
            key = s['title'].strip().lower()
            if key not in seen:
                seen.add(key)
                ded.append(s)
        banks['game-crafter']['general_skills'] = ded[:12] + banks['game-crafter']['general_skills'][:3]
    for f, b in banks.items():
        b.setdefault('metadata', {})['p13_gskills'] = log
        (OUT / f'{f}.json').write_text(json.dumps(b, indent=1, ensure_ascii=False))
    print('P13_GSKILLS_DONE', flush=True)

def tasks(n: int) -> None:
    from rsigui import runtime
    p = P.OUT / 'tasks_games2.json'
    if p.exists():
        print('exists', p)
        return
    old = json.loads((P.OUT / 'tasks.json').read_text())
    dev = {dd: {tuple(x) for x in v} for dd, v in json.loads(P.DEV.read_text()).items()}
    st = json.loads((ROOT / 'runs/prism12/joint/state.json').read_text())
    used = {dd: {tuple(x) for x in v} for dd, v in st.get('used', {}).items()}
    out = {}
    for d in ('babaisai', 'crafter'):
        rt = runtime.build(d, 1, P.ENVS[d][1], 'http://localhost:8040/v1')
        val = {tuple(x) for x in rt.split_items('val')}
        bad = val | dev.get(d, set()) | used.get(d, set()) | {tuple(x) for x in old[d]}
        rng = random.Random(f'prism13-games2:{d}')
        items, seen = [], set()
        for _ in range(500 * n):
            if len(items) == n:
                break
            kk = tuple(rt.sample_train(rng))
            if kk in seen or kk in bad:
                continue
            seen.add(kk)
            items.append(list(kk))
        out[d] = items
        print(d, len(items), flush=True)
    p.write_text(json.dumps(out, indent=0))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['write', 'tasks'])
    ap.add_argument('--url', default='http://localhost:8040/v1')
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--n-ex', type=int, default=6)
    ap.add_argument('--n', type=int, default=48)
    a = ap.parse_args()
    if a.cmd == 'write':
        write(a.url, a.k, a.n_ex)
    else:
        tasks(a.n)

if __name__ == '__main__':
    main()
