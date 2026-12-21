from __future__ import annotations

import argparse
import os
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
import veritas_lib as VL

GUI = {'androidworld': 'gui-mobile', 'osworld': 'gui-desktop', 'vwa_shopping': 'gui-web'}
if os.environ.get('NAV_FAMS'):
    GUI = {d: f for d, f in GUI.items() if f in os.environ['NAV_FAMS'].split(',')}
BATCH = 8

NAV_PROMPT = """You are building a NAVIGATION MAP of {where} for {agent}.
Below are SUCCESSFUL episodes (the environment's checker confirmed the task was solved). Each lists the goal and the
agent's steps (its reasoning about the current screen and the action it took).

From them, reconstruct the app's screen graph:
- "screens": the distinct screens / dialogs / pages seen, each {{"name": short canonical name, "recognize": the visible
  cues that identify it}};
- "transitions": {{"from": screen name, "action": the generic action (which control / menu item / key, where it is on
  the screen, e.g. "tap the round + button bottom-right"), "to": screen name}};
- "routes": for each kind of goal, {{"intent": the goal with all task values abstracted (e.g. "create a new note with
  [Title] and [Body]"), "path": "Screen A -> (action) -> Screen B -> (action) -> ... -> how to verify it is done"}}.
Only include what the episodes actually show worked. Use no task-specific values (names, numbers, texts, dates).

Output ONLY a JSON object {{"screens": [...], "transitions": [...], "routes": [...]}}.

{episodes}"""

WHERE = {'gui-mobile': 'the Android app "{cat}"', 'gui-desktop': 'the Ubuntu desktop application "{cat}"',
         'gui-web': 'the One Stop Market shopping website'}

def _ask(url: str, prompt: str) -> dict:
    import requests
    for _ in range(3):
        try:
            r = requests.post(f'{url}/chat/completions', timeout=2400, json={
                'model': VL.MODEL, 'messages': [{'role': 'user', 'content': prompt}],
                'max_tokens': 14000, 'temperature': 0.4, 'top_p': 0.95,
                'chat_template_kwargs': {'enable_thinking': True}})
            r.raise_for_status()
            txt = r.json()['choices'][0]['message'].get('content') or ''
            m = re.search(r'\{.*\}', txt, re.S)
            g = json.loads(m.group(0)) if m else {}
            g = {k: [x for x in g.get(k, []) if isinstance(x, dict)] for k in ('screens', 'transitions', 'routes')}
            g['routes'] = [x for x in g['routes'] if x.get('intent') and x.get('path')]
            if g['routes']:
                return g
        except Exception as e:
            print('nav writer error', str(e)[:200], flush=True)
    return {'screens': [], 'transitions': [], 'routes': []}

def build(url: str, srcs: list, base: Path, out: Path) -> None:
    from rsigui.baselines import skillrl as S
    eps = VL.episodes(srcs)
    rng = random.Random('veritas-nav:' + out.name)
    jobs = []
    for d, fam in GUI.items():
        wins = [e for e in eps.get(fam, []) if e['success'] and e['d'] == d]
        best: dict = {}
        for e in wins:
            k = (e['template'], e['goal'])
            if k not in best or _nsteps(e) < _nsteps(best[k]):
                best[k] = e
        by: dict = {}
        for e in best.values():
            c = S.category(d, e['template'], e['goal']) if fam != 'gui-web' else 'site'
            if c is not None:
                by.setdefault(c, []).append(e)
        for c, xs in sorted(by.items()):
            rng.shuffle(xs)
            for i in range(0, len(xs), BATCH):
                pr = NAV_PROMPT.format(where=WHERE[fam].format(cat=c), agent=VL.AGENT[fam],
                                       episodes=''.join(VL._block(e, fam) for e in xs[i:i + BATCH]))
                jobs.append((fam, c, pr))
    print(f'{len(jobs)} nav writer calls', flush=True)
    with ThreadPoolExecutor(32) as pool:
        res = list(pool.map(lambda j: (j, _ask(url, j[2])), jobs))
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(base, out)
    nav: dict = {}
    for (fam, c, _), g in res:
        a = nav.setdefault(fam, {}).setdefault(c, {'screens': [], 'transitions': [], 'routes': []})
        for k in a:
            a[k] += g[k]
    (out / 'nav').mkdir(exist_ok=True)
    for fam, cats in nav.items():
        (out / 'nav' / f'{fam}.json').write_text(json.dumps(cats, indent=1, ensure_ascii=False))
        print(fam, {c: len(v['routes']) for c, v in cats.items()}, flush=True)
    meta = json.loads((out / 'meta.json').read_text())
    meta.update(nav=True, nav_src=srcs, note=meta.get('note', '') + ' + navigation map (veritas_nav.py)')
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print('VERITAS_NAV_DONE', out, flush=True)

def _nsteps(e: dict) -> int:
    return sum(1 for _ in open(e['ep'] / 'steps.jsonl'))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://localhost:8041/v1')
    ap.add_argument('--base', default='runs/veritas/lib0')
    ap.add_argument('--out', default='runs/veritas/lib0g')
    ap.add_argument('--src', default='pilot:raw,pilot:skill,pilot:amp,pilot:g_old,pilot:g_new,pilot:think,pilot:cs,'
                                     'v:vs1,v:vt1')
    a = ap.parse_args()
    build(a.url, a.src.split(','), ROOT / a.base, ROOT / a.out)
