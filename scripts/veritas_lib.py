from __future__ import annotations

import argparse
import os
import time
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

ROOTS = {'pilot': ROOT / 'runs/prism13/pilot/eps', 'v': ROOT / os.environ.get('VERITAS_DIR', 'runs/veritas') / 'eps'}
MODEL = 'qwen3.8-27b-author'
FAMS = {'androidworld': 'gui-mobile', 'osworld': 'gui-desktop', 'vwa_shopping': 'gui-web', 'crafter': 'game-crafter',
        'babaisai': 'game-baba'}
AGENT = {'gui-mobile': 'a GUI agent that operates an Android phone through screenshots (click / long_press / swipe / '
                       'type / answer / system_button / terminate)',
         'gui-desktop': 'a computer-use agent that operates an Ubuntu desktop (Chrome, LibreOffice, Thunderbird, '
                        'terminal, file manager) through screenshots with mouse and keyboard actions',
         'gui-web': 'a web agent that operates a shopping website (One Stop Market) through screenshots: search, '
                    'navigate categories, read product pages, cart / wishlist / review / account forms, and answers',
         'game-baba': 'an agent that plays Baba Is You (rules are text blocks "X IS Y" that can be pushed to form or '
                      'break rules) from a text observation of active rules and object positions',
         'game-crafter': 'an agent that plays Crafter (a 2D Minecraft-like survival game; reward = fraction of the '
                         '22 achievements unlocked) from a text observation of inventory and surroundings'}

TASK_PROMPT = """You are writing a skill library for {agent}.
Below are episodes of the agent on training tasks of the category "{cat}": first SUCCESSFUL ones, then FAILED ones
(the environment's checker decided). Each lists the goal (or initial observation) and the agent's steps.

Compare them carefully. What did the successful episodes do that the failed ones did not? Where exactly did the
failed ones go wrong (wrong element or screen, wrong order, missing confirmation / save, wrong format, premature
termination, loops, wasted moves)?

Write {k} skills that would turn the failures into successes. Each skill must be CONCRETE and OPERATIONAL (which
control / menu / key / move, in which order, and how to verify from the observation that it worked), not generic
advice. Do not copy task-specific values (names, numbers, coordinates, seeds) of a single task.

Output ONLY a JSON list: [{{"title": "...", "principle": "...", "when_to_apply": "..."}}, ...]

{episodes}"""

GENERAL_PROMPT = """You are writing the GENERAL skills of a skill library for {agent}.
Below are SUCCESSFUL and FAILED episodes of the agent across many task categories (the environment's checker decided).
Write {k} general skills that hold across categories and would have turned the failures into successes: concrete,
checkable procedures (how to act and how to verify), not platitudes. No task-specific values.

Output ONLY a JSON list: [{{"title": "...", "principle": "...", "when_to_apply": "..."}}, ...]

{episodes}"""

MISTAKE_PROMPT = """You are writing the COMMON MISTAKES section of a skill library for {agent}.
Below are FAILED episodes of the agent (the environment's checker decided). Identify the {k} most frequent and
costly root-cause mistakes. No task-specific values.

Output ONLY a JSON list: [{{"description": "...", "why_it_happens": "...", "how_to_avoid": "..."}}, ...]

{episodes}"""

def _gui_steps(ep: Path) -> str:
    rows = []
    for l in open(ep / 'steps.jsonl'):
        r = json.loads(l)
        rows.append(f"[{r['i']}] " + ' '.join(str(r.get('raw', '')).split())[:300])
    s = '\n'.join(rows)
    return s if len(s) < 2500 else s[:800] + '\n...\n' + s[-1600:]

def _game_block(ep: Path) -> str:
    import prism13_gskills as G
    return f"Initial observation:\n{G._first_obs(ep)}\nActions: {G._actions(ep)}"

def episodes(srcs: list) -> dict:
    out: dict = {}
    for s in srcs:
        root, arm = s.split(':')
        for d, fam in FAMS.items():
            for tj in sorted((ROOTS[root] / arm / d).glob('*/traj.json')):
                if not (tj.parent / 'steps.jsonl').exists():
                    continue
                t = json.loads(tj.read_text())
                r = float(t['reward'])
                out.setdefault(fam, []).append({'ep': tj.parent, 'd': d, 'template': t['template'],
                                                'goal': t.get('goal', ''), 'reward': r,
                                                'success': r >= (0.35 if d == 'crafter' else 1.0)})
    return out

def _block(e: dict, fam: str) -> str:
    head = (f"--- {'SUCCESS' if e['success'] else 'FAILED'}" +
            (f" (reward {e['reward']:.2f})" if fam == 'game-crafter' else ''))
    if fam.startswith('game'):
        return f"{head}\n{_game_block(e['ep'])}\n"
    return f"{head}\nGoal: {e['goal']}\n{_gui_steps(e['ep'])}\n"

def _ask(url: str, prompt: str, think: bool, keys: tuple) -> list:
    import requests
    for _ in range(3):
        try:
            r = requests.post(f'{url}/chat/completions', timeout=2400, json={
                'model': MODEL, 'messages': [{'role': 'user', 'content': prompt}],
                'max_tokens': 12000 if think else 6000, 'temperature': 0.6, 'top_p': 0.95,
                'chat_template_kwargs': {'enable_thinking': think}})
            r.raise_for_status()
            txt = r.json()['choices'][0]['message'].get('content') or ''
            m = re.search(r'\[.*\]', txt, re.S)
            sk = json.loads(m.group(0)) if m else []
            sk = [x for x in sk if isinstance(x, dict) and all(x.get(k) for k in keys)]
            if sk:
                return sk
        except Exception as e:
            print('writer error', str(e)[:200], flush=True)
            time.sleep(60)
    return []

def write(url: str, srcs: list, out: Path, k: int, n_ex: int) -> None:
    from rsigui.baselines import skillrl as S
    eps = episodes(srcs)
    rng = random.Random('veritas-lib:' + out.name)
    jobs = []
    for fam, v in sorted(eps.items()):
        agent = AGENT[fam]
        think = not fam.startswith('game')
        rng.shuffle(v)
        if fam == 'game-crafter':
            v = sorted(v, key=lambda e: -e['reward'])
            q = max(1, len(v) // 4)
            for i in range(3):
                sel = rng.sample(v[:q], min(n_ex, q)) + rng.sample(v[-q:], min(n_ex, q))
                for e in sel[:min(n_ex, q)]:
                    e['success'] = True
                for e in sel[min(n_ex, q):]:
                    e['success'] = False
                jobs.append((fam, 'general', f'crafter#{i}', GENERAL_PROMPT.format(
                    agent=agent, k=5, episodes=''.join(_block(e, fam) for e in sel)), False,
                    ('title', 'principle')))
        else:
            by: dict = {}
            for e in v:
                c = S.category(e['d'], e['template'], e['goal'])
                if c is not None:
                    by.setdefault(c, []).append(e)
            for c, xs in sorted(by.items()):
                w = [e for e in xs if e['success']][:n_ex]
                l = [e for e in xs if not e['success']][:n_ex]
                if not xs:
                    continue
                pr = TASK_PROMPT.format(agent=agent, cat=c, k=k, episodes=''.join(_block(e, fam) for e in w + l))
                if not w:
                    pr = pr.replace('first SUCCESSFUL ones, then FAILED ones', 'all of them FAILED (no success yet)')
                    pr = pr.replace('What did the successful episodes do that the failed ones did not? ',
                                    'Reconstruct from the observations what a correct solution must do. ')
                jobs.append((fam, 'task', c, pr, think, ('title', 'principle')))
            w = [e for e in v if e['success']][:n_ex + 2]
            l = [e for e in v if not e['success']][:n_ex + 2]
            jobs.append((fam, 'general', 'general', GENERAL_PROMPT.format(
                agent=agent, k=10, episodes=''.join(_block(e, fam) for e in w + l)), think, ('title', 'principle')))
        fails = [e for e in v if not e['success']][:2 * n_ex]
        jobs.append((fam, 'mistakes', 'mistakes', MISTAKE_PROMPT.format(
            agent=agent, k=8, episodes=''.join(_block(e, fam) for e in fails)), think,
            ('description', 'how_to_avoid')))
    print(f'{len(jobs)} writer calls over {sorted(eps)} ({ {f: len(v) for f, v in eps.items()} } episodes)', flush=True)
    with ThreadPoolExecutor(32) as pool:
        res = list(pool.map(lambda j: (j, _ask(url, j[3], j[4], j[5])), jobs))
    empty = sum(1 for _, sk in res if not sk)
    if empty > 0.2 * len(res):
        print(f'VERITAS_LIB_FAILED {empty}/{len(res)} writer calls returned nothing; no library written', flush=True)
        sys.exit(1)
    out.mkdir(parents=True, exist_ok=True)
    banks = {f: {'family': f, 'general_skills': [], 'task_specific_skills': {}, 'common_mistakes': [],
                 'metadata': {'source': srcs, 'writer': MODEL, 'log': []}} for f in eps}
    for (fam, kind, cat, _, _, _), sk in res:
        tag = re.sub('[^a-z0-9]+', '_', str(cat).lower())[:20]
        for i, s in enumerate(sk):
            s['mistake_id' if kind == 'mistakes' else 'skill_id'] = f'vt_{tag}_{i:02d}'
        b = banks[fam]
        if kind == 'task':
            if sk:
                b['task_specific_skills'][cat] = sk
        elif kind == 'general':
            b['general_skills'] += sk
        else:
            b['common_mistakes'] += sk
        b['metadata']['log'].append({'kind': kind, 'cat': cat, 'n': len(sk)})
        print(f'{fam} {kind} {cat}: {len(sk)}', flush=True)
    for f, b in banks.items():
        seen, ded = set(), []
        for s in b['general_skills']:
            key = s['title'].strip().lower()
            if key not in seen:
                seen.add(key)
                ded.append(s)
        b['general_skills'] = ded[:15]
        (out / f'{f}.json').write_text(json.dumps(b, indent=1, ensure_ascii=False))
    (out / 'meta.json').write_text(json.dumps({'families': sorted(banks), 'gate_all': True,
                                               'note': f'VERITAS library from {srcs} only'}, indent=1))
    print('VERITAS_LIB_DONE', out, flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://localhost:8040/v1')
    ap.add_argument('--src', default='pilot:raw,pilot:skill,pilot:amp,pilot:g_old,pilot:g_new,pilot:think,pilot:cs')
    ap.add_argument('--out', default='runs/veritas/lib0')
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--n-ex', type=int, default=6)
    a = ap.parse_args()
    write(a.url, a.src.split(','), ROOT / a.out, a.k, a.n_ex)
