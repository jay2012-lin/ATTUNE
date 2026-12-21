from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import skillev.r2flow_evolution.author as au
import skillev.r2flow_evolution.phi as phi
import skillev.r2flow_evolution.skill_md as esm
import skillev.runtime.skill_md as rsm
from skillev.r2flow_evolution.types import (EdgeObs, EventVerifierObs, LibraryVersion, PhaseEvidence,
                                            TrajectoryObs, VerifierObs)

from rsigui.domains import DOMAINS, family_of, query_id, success

DOMAIN, FAMILY = 'androidworld', 'gui-mobile'

FAMILY_GUIDE = {
    'gui-mobile': ('a task on an Android phone',
                   'tap a point, long-press, type text into the focused field, swipe, press Back, Home or Enter, '
                   'wait, report requested information, or end with success or failure',
                   'phone apps: screen elements, gestures, confirmation dialogs, lists, menus, forms, dates and '
                   'times, files and folders',
                   'which kind of control to look for (menu icon, floating add button, search field, overflow '
                   'menu, Save or Done button), where it usually is'),
    'gui-desktop': ('a task on an Ubuntu desktop (office documents, spreadsheets, slides, e-mail, the browser, '
                    'the terminal and system settings)',
                    'click, double-click or right-click a point, drag, type text, press a key or a shortcut such '
                    'as ctrl+s, scroll, wait, report requested information, or end with success or failure',
                    'desktop applications: menus and submenus, toolbars, dialogs, cells, ranges and formulas, '
                    'text formatting, slides, mail folders, file save dialogs, keyboard shortcuts',
                    'which menu or toolbar holds the command, which keyboard shortcut does it, and how to confirm '
                    'a dialog'),
    'gui-web': ('a task on a shopping website in a web browser',
                'click a point, type text (optionally pressing Enter), press a key, scroll, go back, open a URL '
                'of the same site, wait, report requested information, or end with success or failure',
                'online shops: the search box, category menus, filters and sorting, product pages and their '
                'images, reviews, the cart, the wish list, the account pages, order history',
                'where on the page a control usually is, how to narrow a product list, and how to read the '
                'answer off the page'),
    'game-crafter': ('the survival game Crafter (a 2-D world seen from above)',
                     'one game action per step: move left, right, up or down, do (collect or attack what you '
                     'face), sleep, place stone, table, plant or furnace, make a wooden or stone or iron pickaxe '
                     'or sword, or noop',
                     'Crafter: resources (wood, stone, coal, iron, diamond, water, saplings), the crafting table '
                     'and furnace, tools, health, food, drink and energy, zombies, skeletons, day and night',
                     'what to collect first, what must be nearby to craft an item, and how to keep health, food, '
                     'drink and energy up'),
    'game-baba': ('the rule puzzle Baba Is AI (a grid of objects and word blocks)',
                  'one move per step: up, down, left or right (pushing blocks in the way), or idle',
                  'rule puzzles: word blocks that form rules such as "BABA IS YOU", "DOOR IS WIN" or "WALL IS '
                  'STOP", pushing word blocks to make or break a rule, the object you control, the WIN object, '
                  'distractor objects and rules',
                  'which rule to make or break, which word block to push from which side, and the order of moves'),
}

PREAMBLE = """You write SKILL.md files for the skill library of an agent that works on {what}.

# How a skill is used
- A Supervisor picks a skill for the task, and the full SKILL.md body is placed in the instructions of a
frozen executor model that then works on the whole task (or on what is left of it). At every step the
executor looks at the current screen and performs one action: {actions}. The executor follows the
procedure while it acts.
- The executor is a mid-sized vision-language model. It follows CONCRETE, screen-level instructions far
better than abstract advice: {concrete}, what to verify on the screen after an action, and when to change
approach or stop.

# What to write
1. Fix what the verifiers flagged. Each attempt with a skill was checked independently: did the executor
end with success inside its step budget, did the screen actually change, and did a judge looking at the
screens before and after agree that the goal was achieved. Address failure patterns that recur across the
rejected attempts (wrong control or object, typing into the wrong place, missing confirmation, loops of
the same action, ending before the result is visible, giving up too early).
2. Be concrete and executable in the vocabulary of {vocab}.
3. Stay general across tasks of this kind. Never hard-code names, numbers, file names, dates, messages or
other values of the training tasks below; a rule must also help on an unseen task.
4. Use the evidence: compare rejected and accepted attempts; repeated actions show loops.
5. Content, in this order: when the procedure applies; a short numbered procedure of concrete actions;
a final checklist the executor runs before it ends (each item a concrete thing visible on the screen).
6. Wording rules, checked automatically: address the executor as "you"; never use the words Supervisor,
caller or orchestrator; do not name the agent's functions by their identifiers; do not name benchmarks,
datasets, task ids or URLs.
7. Body layout, required by the parser:
INPUT: <the situation the procedure applies to>
OUTPUT: <what applying the procedure yields>

Procedure:
1. <concrete action>
2. <concrete action>

Final checklist:
- <concrete thing to verify before you end>
8. Size: keep the body under 300 words.
9. The frontmatter has exactly two keys: name (a short lowercase slug of letters, digits and hyphens) and
description (one line saying what the procedure does and when it applies).
"""

def preamble(family: str) -> str:
    what, actions, vocab, concrete = FAMILY_GUIDE[family]
    return PREAMBLE.format(what=what, actions=actions, vocab=vocab, concrete=concrete)

GUI_PREAMBLE = preamble('gui-mobile')
_current_families: tuple[str, ...] = ()

def patch_registrations(domains=None) -> None:
    domains = tuple(domains or DOMAINS)
    fams = set(rsm.TRANSFERABLE_FAMILIES)
    for d in domains:
        phi.BOOTSTRAP_DOMAIN_FAMILIES[d] = family_of(d)
        fams.add(family_of(d))
    for m in (rsm, esm, au):
        m.TRANSFERABLE_FAMILIES = frozenset(fams)
    original = getattr(au, '_rsigui_render_prompt', None) or au._render_prompt
    au._rsigui_render_prompt = original

    def render(candidate, plan, *a, **k):
        global _current_families
        _current_families = tuple(sorted({f for draft in plan.draft_families for f in draft}))
        return original(candidate, plan, *a, **k)

    def author_preamble():
        known = [f for f in _current_families if f in FAMILY_GUIDE] or ['gui-mobile']
        return '\n\n'.join(preamble(f) for f in known)

    au._render_prompt = render
    au.author_preamble = author_preamble
    au._PREAMBLE = GUI_PREAMBLE

def label_hash(raw: str) -> str:
    return hashlib.sha256(json.dumps({'label': raw}, separators=(',', ':'), sort_keys=True).encode()).hexdigest()

def _bucket_tokens(n: int) -> str:
    return 'le_1k' if n <= 1000 else ('k1_to_4k' if n <= 4000 else 'gt_4k')

def _bucket_turn(t: int) -> str:
    return 'le_3' if t <= 3 else ('h4_to_8' if t <= 8 else 'gt_8')

def _lagged(prev_status: str | None) -> str:
    return {None: 'none', 'success': 'success', 'error': 'tool_error'}.get(prev_status, 'other')

def _event_raw(ev: dict) -> str:
    args = dict(ev.get('arguments') or {})
    if 'subgoal' in args:
        args['subgoal'] = re.sub(r'\s+', ' ', args['subgoal'].strip().lower())
    return json.dumps({'u': ev['name'], 'args': args}, sort_keys=True, ensure_ascii=False)

def episodes(run: Path, since_step: int, until_step: int):
    for s in range(since_step + 1, until_step + 1):
        for ep in sorted((run / 'rollouts' / f'step{s:04d}').glob('*')):
            p = ep / 'traj.json'
            if not p.exists():
                continue
            r = ep / 'r2tb.json'
            yield s, ep, json.loads(p.read_text()), (json.loads(r.read_text()) if r.exists() else None)

def trajectory_obs(tid: str, traj: dict, r2tb: dict | None, n_visible: int, eta: float, eps: float):
    edges, vobs, eobs = [], [], []
    domain = traj.get('domain', 'androidworld')
    family = family_of(domain)
    res = (r2tb or {}).get('edge_residuals') or []
    prev_status = None
    tokens = 0
    turns = traj['turns']
    for i, t in enumerate(turns):
        step = i + 1
        ev = t['event']
        raw = _event_raw(ev)
        lab = label_hash(raw)
        pred = t['state_key']
        state = t['next_state_key'] + ('|end' if i == len(turns) - 1 else '')
        n_in = max(1, int(t.get('next_in_edges', 1)))
        in_edges = ((pred, lab),) + tuple((f'{state}-alt{k}', f'alt{k}') for k in range(1, n_in))
        sid = ev['arguments'].get('skill_id')
        if ev['name'] == 'invoke_skill' or (ev['name'] == 'run' and sid not in (None, 'none')):
            fn, skill = 'invoke_skill', sid
        else:
            fn, skill = ('gui_do' if ev['name'] == 'run' else ev['name']), None
        delta = float(res[i]) if i < len(res) else math.nan
        edges.append(EdgeObs(step, pred, state, in_edges, lab, fn, skill, 3 + n_visible, delta))
        usage = t.get('usage') or (0, 0)
        tokens += int(usage[0]) + int(usage[1]) + int((t.get('report') or {}).get('tokens_in', 0)) \
            + int((t.get('report') or {}).get('tokens_out', 0))
        z = (family, _lagged(prev_status), _bucket_tokens(int(usage[0])), _bucket_turn(step))
        v = t.get('verifier')
        if v and 'y' in v:
            y, c = float(v['y']), max(1e-3, min(1.0, float(v['confidence'])))
            if fn == 'invoke_skill':
                vobs.append(VerifierObs(tid, step, skill, z, y, c, True))
            else:
                eobs.append(EventVerifierObs(tid, step, 'tool', fn, z, y, c, True,
                                             tuple(sorted(v.get('components', {})))))
        prev_status = (t.get('report') or {}).get('status')
    reward = float(traj['reward'])
    obs = TrajectoryObs(tid, query_id(traj), domain, family, reward, (reward + eps) ** eta,
                        success(domain, reward), tokens, float(traj.get('wall_sec', 0.0)), tuple(edges))
    return obs, vobs, eobs

def make_build_evidence(run: Path, n_visible: int):
    def build(_run_root, library: LibraryVersion, *, phase, since_step, until_step, eta, epsilon, **_):
        trajs, ver, ever = [], [], []
        for s, ep, traj, r2tb in episodes(run, since_step, until_step):
            if not traj.get('turns'):
                continue
            o, v, e = trajectory_obs(f'step{s:04d}/{ep.name}', traj, r2tb, n_visible, eta, epsilon)
            trajs.append(o)
            ver += v
            ever += e
        return PhaseEvidence(phase, library, tuple(trajs), tuple(ver), eta, epsilon, until_step, tuple(ever))
    return build

def make_author_material(run: Path):
    def material(_run_root, *, since_step, until_step, forbidden, max_chars_per_field, exclude_query_ids):
        out = []
        for s, ep, traj, _ in episodes(run, since_step, until_step):
            qid = query_id(traj)
            domain = traj.get('domain', 'androidworld')
            family = family_of(domain)
            if qid in set(exclude_query_ids) or not traj.get('turns'):
                continue
            acts = Counter()
            steps = []
            for i, t in enumerate(traj['turns']):
                ev, rep, v = t['event'], t.get('report') or {}, t.get('verifier') or {}
                for st in rep.get('steps', []):
                    acts[json.dumps(st.get('args'), sort_keys=True)] += 1
                verdict = '' if 'y' not in v else (
                    f"independent check: {'ACCEPTED' if v['y'] >= 0.5 else 'REJECTED'}"
                    + (f" ({v['components'].get('subgoal-judge', {}).get('reason', '')})" if v.get('components') else ''))
                executor_out = None if not rep else (
                    f"status={rep.get('status')}, steps={rep.get('n_steps')}; actions: "
                    + '; '.join((x.get('summary') or json.dumps(x.get('args')))[:120] for x in rep.get('steps', [])[-10:]))
                sid = ev['arguments'].get('skill_id')
                fname = {'answer': 'submit_answer', 'run': 'execute task'}.get(ev['name'], ev['name'])
                args_m = {k: str(x)[:max_chars_per_field] for k, x in ev['arguments'].items()}
                if ev['name'] == 'run':
                    args_m = {'procedure': 'none' if sid in (None, 'none') else str(sid), 'task': traj['goal'][:500]}
                steps.append({'step_index': i + 1, 'function': fname, 'arguments': args_m,
                              'skill_id': None if sid in (None, 'none') else sid,
                              'executor_output': None if executor_out is None else executor_out[:max_chars_per_field],
                              'observation': verdict[:max_chars_per_field] or None,
                              'verifier': ({'y': v['y'], 'confidence': v['confidence'], 'gate_eligible': True}
                                           if sid not in (None, 'none') and 'y' in v else None),
                              'reasoning': (t.get('reasoning') or '')[:max_chars_per_field] or None})
            reward = float(traj['reward'])
            out.append({'trajectory_id': f'step{s:04d}/{ep.name}', 'query_id': qid, 'domain': domain,
                        'family': family, 'cluster': [family, family], 'query_text': traj['goal'],
                        'reward': reward, 'success': success(domain, reward), 'optimizer_step': s, 'position': 0,
                        'public_forbidden_sha256': [], 'diagnostics': [],
                        'episode': {'steps': len(steps), 'termination': 'finish' if traj.get('finished') else 'turn-limit',
                                    'repeated_actions': [[a, n] for a, n in acts.most_common(3) if n > 2]},
                        'steps': steps})
        return out
    return material

def make_gold_strings(run: Path):
    def gold(_run_root, since_step, until_step, **_):
        queries: dict[str, set] = {}
        for _, _, traj, _ in episodes(run, since_step, until_step):
            if family_of(traj.get('domain', 'androidworld')).startswith('game-'):
                continue
            g, vals = traj['goal'], set()
            for pair in re.findall(r'"([^"]{3,})"|\'([^\']{3,})\'', g):
                vals.update(x.strip() for x in pair if x)
            vals.update(re.findall(r'\b\d[\d.:/-]{1,}\b', g))
            vals.update(re.findall(r'\b[A-Z][a-z]+(?: [A-Z][a-z]+)+\b', g))
            for v in vals:
                if _specific(v):
                    queries.setdefault(v, set()).add(query_id(traj))
        return frozenset(v for v, qs in queries.items() if len(qs) < 3)
    return gold

_GOLD_STOP = frozenset('a an the and or of to in on at for with by from as is are be it this that these those '
                       'under over into onto two one three'.split())

def _specific(v: str) -> bool:
    if len(v) < 4 and not (sum(c.isdigit() for c in v) >= 3):
        return False
    words = re.findall(r'[A-Za-z]+', v)
    digits = sum(c.isdigit() for c in v)
    if not words:
        return digits >= 3
    return any(w.lower() not in _GOLD_STOP for w in words)
