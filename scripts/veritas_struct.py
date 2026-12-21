from __future__ import annotations

import argparse
import collections
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import veritas_lib as VL

NEED = {'Place Table': ['table'], 'Make Wood Pickaxe': ['table'], 'Make Wood Sword': ['table'],
        'Make Stone Pickaxe': ['table'], 'Make Stone Sword': ['table'], 'Place Furnace': ['table'],
        'Make Iron Pickaxe': ['table', 'furnace'], 'Make Iron Sword': ['table', 'furnace']}
KEEP_WORDS = {'is', 'you', 'win', 'stop', 'push', 'defeat', 'sink', 'hot', 'melt', 'open', 'shut', 'move'}

def _obs(r: dict) -> str:
    c = r['messages'][-1]['content']
    c = c if isinstance(c, str) else ' '.join(y.get('text', '') for y in c if isinstance(y, dict))
    i, j = c.find('Current observation:'), c.find('Game manual')
    return c[i:j if j > 0 else None]

def _act(raw) -> str | None:
    m = re.search(r'"action"\s*:\s*"([^"]+)"', raw or '')
    return m.group(1) if m else None

def _inv(o: str) -> dict:
    m = re.search(r'Your inventory:\n((?:- .*\n)+)', o)
    return {k: int(v) for k, v in re.findall(r'- (\w+): (\d+)', m.group(1))} if m else {}

def _dist(o: str, thing: str):
    m = re.findall(rf'- {thing} (\d+) steps? to', o)
    return min(map(int, m)) if m else None

def _p90(c: collections.Counter) -> int:
    xs = sorted(d for d, k in c.items() for _ in range(k) if d is not None)
    return xs[int(0.9 * (len(xs) - 1))] if xs else 1

def _eps(srcs: list, dom: str) -> list:
    out = []
    for s in srcs:
        root, arm = s.split(':')
        for tj in sorted((VL.ROOTS[root] / arm / dom).glob('*/traj.json')):
            if (tj.parent / 'steps.jsonl').exists():
                out.append((tj.parent, json.loads(tj.read_text())))
    return out

def crafter_cards(srcs: list) -> list:
    cost = collections.defaultdict(collections.Counter)
    tries, ok_n = collections.Counter(), collections.Counter()
    fail = collections.defaultdict(collections.Counter)
    reach = collections.defaultdict(collections.Counter)
    first = collections.defaultdict(list)
    eps = _eps(srcs, 'crafter')
    rew = sorted(float(t['reward']) for _, t in eps)
    top = rew[int(0.75 * len(rew))] if rew else 1.0
    for ep, t in eps:
        rows = [json.loads(l) for l in open(ep / 'steps.jsonl')]
        seen = set()
        for a, b in zip(rows, rows[1:]):
            x = _act(a.get('raw'))
            if not x:
                continue
            o = _obs(a)
            i0, i1 = _inv(o), _inv(_obs(b))
            d = {k: i1.get(k, 0) - i0.get(k, 0) for k in set(i0) | set(i1) if i1.get(k, 0) != i0.get(k, 0)}
            if float(t['reward']) >= top:
                for k, v in d.items():
                    if v > 0 and k not in seen:
                        seen.add(k)
                        first[k].append(a['i'])
            if x not in NEED:
                continue
            tries[x] += 1
            if d:
                ok_n[x] += 1
                cost[x][tuple(sorted((k, v) for k, v in d.items() if v < 0))] += 1
                for th in NEED[x]:
                    reach[(x, th)][_dist(o, th)] += 1
            else:
                miss = [th for th in NEED[x] if x != 'Place Table' and (_dist(o, th) is None or _dist(o, th) > 1)]
                fail[x]['no ' + '/'.join(miss) + ' next to you' if miss else 'materials missing or blocked'] += 1
    lines, pre = [], []
    for x in NEED:
        if not ok_n[x]:
            continue
        c = cost[x].most_common(1)[0][0]
        need = ', '.join(f'{-v} {k}' for k, v in c) or 'nothing'
        near = ' and '.join(f'{th} within {_p90(reach[(x, th)])} step(s)' for th in NEED[x] if x != 'Place Table')
        lines.append(f"{x}: uses {need}" + (f"; needs {near}" if near else ''))
        if tries[x] >= 20:
            f = fail[x].most_common(1)
            pre.append(f"{x}: {100 * (1 - ok_n[x] / tries[x]):.0f}% of {tries[x]} past attempts did nothing"
                       + (f" (mostly: {f[0][0]})" if f else ''))
    order = sorted(((sorted(v)[len(v) // 2], k) for k, v in first.items() if len(v) >= 3))
    cards = [
        {'title': 'Verified recipes (measured from the game, not guessed)',
         'principle': 'Exact costs and placement requirements observed in past play: ' + '; '.join(lines) +
                      '. Before a Make/Place action, check the inventory has these amounts and the required station '
                      'is listed in "You see" within reach; otherwise the action is wasted.',
         'when_to_apply': 'Before every Make ... or Place ... action.'},
        {'title': 'Where crafting attempts were wasted',
         'principle': '; '.join(pre) + '. Fix: walk back next to the table (and furnace) first, or place a new table '
                      'near the work area once you have the wood; then craft all items the inventory allows in a row.',
         'when_to_apply': 'Whenever you want to craft and the table / furnace is not 1 step away.'},
        {'title': 'Unlock order of the best past episodes',
         'principle': 'Items in the order the top-quartile episodes first obtained them (median step): ' +
                      ' -> '.join(f'{k} (~{s})' for s, k in order) +
                      '. Follow this ladder; each item enables the next. Do not terminate while a next rung is '
                      'reachable.',
         'when_to_apply': 'When deciding the next sub-goal.'}]
    print('crafter cards:', json.dumps(cards, indent=1)[:3000], flush=True)
    return cards

def _rules(o: str) -> set:
    m = re.search(r'Active rules:\n(.*?)\n\n', o, re.S)
    return set(m.group(1).strip().split('\n')) if m else set()

def _abstract(rule: str, objs: dict) -> str:
    out = []
    for w in rule.split():
        if w in KEEP_WORDS:
            out.append(w.upper())
        else:
            objs.setdefault(w, f'OBJ{len(objs) + 1}')
            out.append(objs[w])
    return ' '.join(out)

def baba_cards(srcs: list, url: str | None) -> tuple:
    from rsigui.baselines import skillrl as S
    n, w = collections.Counter(), collections.Counter()
    sol = collections.defaultdict(collections.Counter)
    nochange = collections.Counter()
    ex = []
    for ep, t in _eps(srcs, 'babaisai'):
        cat = S.category('babaisai', t['template'], t.get('goal', ''))
        n[cat] += 1
        rows = [json.loads(l) for l in open(ep / 'steps.jsonl')]
        prev, ev, objs = _rules(_obs(rows[0])), [], {}
        for r in rows[1:]:
            cur = _rules(_obs(r))
            ev += [f'break [{_abstract(x, objs)}]' for x in sorted(prev - cur)]
            ev += [f'form [{_abstract(x, objs)}]' for x in sorted(cur - prev)]
            prev = cur
        if float(t['reward']) >= 1:
            w[cat] += 1
            sol[cat][' then '.join(ev) or 'no rule change: just walk to the WIN object'] += 1
            if ev and len(ex) < 6:
                ex.append(ep)
        elif not ev:
            nochange[cat] += 1
    cards = {}
    for cat in n:
        fails = n[cat] - w[cat]
        if sol[cat]:
            how = '; '.join(f'{s} ({k}x)' for s, k in sol[cat].most_common(2))
            p = f'Solved {w[cat]} of {n[cat]} past attempts of this level type. What the solved ones did: {how}.'
        else:
            p = f'Never solved yet ({n[cat]} attempts). The level type name says what is required: "{cat}".'
        changes = any(not s.startswith('no rule change') for s in sol[cat]) or (
            not sol[cat] and ('make' in cat or 'break_stop' in cat))
        if changes and fails and nochange[cat] / fails > 0.5:
            p += (f' {100 * nochange[cat] / fails:.0f}% of the failed attempts never changed any rule - wandering '
                  'without pushing text blocks cannot solve this type. Plan the push first.')
        cards[cat] = {'title': 'What solves this level type (measured)', 'principle': p,
                      'when_to_apply': 'At the start of the level, before moving.'}
    push = None
    if url and ex:
        blocks = ''.join(VL._block({'ep': e, 'success': True, 'reward': 1.0}, 'game-baba') for e in ex)
        pr = ("Below are SOLVED Baba Is You levels where the agent changed a rule by pushing text blocks. Positions "
              "are relative to the agent ('2 step to the left and 4 step up'). Write ONE precise, general procedure "
              "for forming or breaking a rule 'A IS B' by pushing: how to compute from the relative positions which "
              "cell the agent must stand on to push a block in a direction (stand on the opposite side), how many "
              "moves to get there without pushing other blocks by accident, how to align three words in a row or a "
              "column, and how to verify from 'Active rules' that it worked. Include one short worked example with "
              "relative coordinates. No level-specific names.\nOutput ONLY a JSON list with one element: "
              '[{"title": "...", "principle": "...", "when_to_apply": "..."}]\n\n' + blocks)
        sk = VL._ask(url, pr, False, ('title', 'principle'))
        push = sk[0] if sk else None
    print('baba cards:', json.dumps(cards, indent=1)[:2500], '\npush:', json.dumps(push)[:1500], flush=True)
    return cards, push

def build(base: Path, out: Path, srcs: list, url: str | None) -> None:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(base, out)
    cc = crafter_cards(srcs)
    f = out / 'game-crafter.json'
    if f.exists():
        b = json.loads(f.read_text())
        b['task_specific_skills']['crafter'] = cc + b['task_specific_skills'].get('crafter', [])
        f.write_text(json.dumps(b, indent=1, ensure_ascii=False))
    bc, push = baba_cards(srcs, url)
    f = out / 'game-baba.json'
    if f.exists():
        b = json.loads(f.read_text())
        ts = b['task_specific_skills']
        for cat in set(ts) | set(bc):
            new = [bc[cat]] if cat in bc else []
            if push and not cat.endswith('goto_win'):
                new.append(push)
            ts[cat] = new + ts.get(cat, [])
        f.write_text(json.dumps(b, indent=1, ensure_ascii=False))
    meta = json.loads((out / 'meta.json').read_text())
    meta.update(struct=True, struct_src=srcs, note=meta.get('note', '') + ' + mined game cards (veritas_struct.py)')
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print('VERITAS_STRUCT_DONE', out, flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--src', default='pilot:raw,pilot:skill,pilot:amp,pilot:g_old,pilot:g_new,pilot:think,pilot:cs,'
                                     'v:vs1,v:vt1')
    ap.add_argument('--url', default=None)
    a = ap.parse_args()
    build(ROOT / a.base, ROOT / a.out, a.src.split(','), a.url)
