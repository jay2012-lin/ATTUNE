from __future__ import annotations

import json
import re
import statistics
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from rsigui.baselines.common import outcome, parse_json, require_frozen
from rsigui.baselines.policy_loop import last_image, load_records, record_valid, step_lines
from rsigui.domains import DOMAINS, family_of, success

ROOT = Path(__file__).resolve().parents[2]
HEADER = '# Skills (retrieved from the skill bank)'
EMBED_MODEL = 'qwen3-embedding-0.6b'
EMBEDDING_FAMILIES = ('gui-web',)
TOP_K, TS_TOP_K, MISTAKES_K = 6, 6, 5
MAX_NEW_SKILLS = 3

FOCUS = {
    'gui-mobile': ['Navigation between apps, screens and menus', 'Finding and operating the right control',
                   'Text entry and form completion', 'State tracking and goal decomposition',
                   'Error recovery patterns', 'Verifying the result on the screen before finishing'],
    'gui-desktop': ['Window, menu and dialog navigation', 'Working with documents, cells, slides and files',
                    'Keyboard shortcuts versus mouse operation', 'State tracking and goal decomposition',
                    'Error recovery patterns', 'Verifying the result (saved, applied) before finishing'],
    'gui-web': ['Search, filtering and navigation between pages', 'Reading information off the page',
                'Forms, carts and account actions', 'State tracking and goal decomposition',
                'Error recovery patterns', 'Verifying the result before answering or finishing'],
    'game-crafter': ['Exploration and resource gathering', 'Crafting order and prerequisites',
                     'Survival (health, food, drink, energy)', 'Achievement planning', 'Avoiding wasted actions'],
    'game-baba': ['Reading the active rules from the text blocks', 'Pushing rule blocks to form or break rules',
                  'Path planning on the grid', 'Recognising distractor objects and rules', 'Avoiding loops and dead ends'],
}

@lru_cache(maxsize=1)
def _aw_apps() -> tuple[dict, list]:
    aw = json.loads((ROOT / 'splits/androidworld.json').read_text())
    tm = {t: (v.get('apps') or [None])[0] for t, v in aw['templates'].items()} if isinstance(aw['templates'], dict) else {}
    return tm, list(aw['train_apps'])

@lru_cache(maxsize=1)
def _osworld_apps() -> dict:
    out = {}
    g = ROOT / 'splits/osworld_generated.json'
    if g.exists():
        out.update({t['id']: t.get('snapshot') for t in json.loads(g.read_text()).get('tasks', [])})
    s = ROOT / 'splits/osworld.json'
    if s.exists():
        d = json.loads(s.read_text())
        for k in ('iid_eval', 'val', 'ood_unseen_app', 'ood_multi_apps'):
            out.update({it['id']: it.get('app') for it in d.get(k, [])})
    return out

def category(domain: str, template: str, goal: str) -> str | None:
    fam = family_of(domain)
    t = str(template)
    if fam == 'game-crafter':
        return 'crafter'
    if fam == 'game-baba':
        name = t.split('/')[-1]
        toks = [x for x in name.split('-') if not x.startswith('distr_') and x != 'irrelevant_rule']
        return '-'.join(toks) or name
    if fam == 'gui-mobile':
        tm, apps = _aw_apps()
        if t in tm and tm[t]:
            return tm[t]
        low = (goal or '').lower()
        for a in sorted(apps, key=len, reverse=True):
            if a in low:
                return a
        return None
    if fam == 'gui-desktop':
        return _osworld_apps().get(t)
    return None

def bucket(domain: str, template: str, goal: str) -> str:
    return category(domain, template, goal) or family_of(domain)

def _slug(s: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', s.lower()).strip('_')[:12] or 'cat'

def empty_bank(family: str) -> dict:
    return {'family': family, 'general_skills': [], 'task_specific_skills': {}, 'common_mistakes': [], 'metadata': {}}

def skill_text(s: dict) -> str:
    return '. '.join(v.strip() for v in (s.get('title', ''), s.get('principle', ''), s.get('when_to_apply', ''))
                     if isinstance(v, str) and v.strip())

class Retriever:

    def __init__(self, embedder=None):
        self.embedder = embedder
        self._lock = threading.Lock()
        self._cache: dict = {}

    def _emb(self, texts: list[str]) -> np.ndarray:
        return self.embedder.encode(texts)

    def retrieve(self, bank: dict, domain: str, template: str, goal: str) -> dict:
        fam = bank['family']
        mistakes = bank.get('common_mistakes', [])[:MISTAKES_K]
        general_all = bank.get('general_skills', [])
        if fam in EMBEDDING_FAMILIES and self.embedder is not None:
            q = self._emb([goal])[0]
            gen, task = [], []
            if general_all:
                s = self._emb([skill_text(x) for x in general_all]) @ q
                gen = [general_all[i] for i in np.argsort(-s, kind='stable')[:TOP_K]]
            ts = [x for v in bank.get('task_specific_skills', {}).values() for x in v]
            if ts:
                s = self._emb([skill_text(x) for x in ts]) @ q
                task = [ts[i] for i in np.argsort(-s, kind='stable')[:TS_TOP_K]]
            return {'general_skills': gen, 'task_specific_skills': task, 'mistakes_to_avoid': mistakes,
                    'task_type': 'task relevant', 'retrieval_mode': 'embedding'}
        cat = category(domain, template, goal)
        dyn = [s for s in general_all if str(s.get('skill_id', '')).startswith('dyn_')]
        static = [s for s in general_all if not str(s.get('skill_id', '')).startswith('dyn_')]
        gen = dyn + static[:max(0, TOP_K - len(dyn))]
        task = bank.get('task_specific_skills', {}).get(cat, [])[:TS_TOP_K] if cat else []
        return {'general_skills': gen, 'task_specific_skills': task, 'mistakes_to_avoid': mistakes,
                'task_type': cat or 'unknown', 'retrieval_mode': 'template'}

def format_for_prompt(r: dict) -> str | None:
    sections = []
    if r.get('general_skills'):
        lines = ['### General Principles']
        lines += [f"- **{s.get('title', '')}**: {s.get('principle', '')}" for s in r['general_skills']]
        sections.append('\n'.join(lines))
    if r.get('task_specific_skills'):
        title = ('### Task-Relevant Skills' if r.get('retrieval_mode') == 'embedding'
                 else f"### {str(r.get('task_type', 'unknown')).replace('_', ' ').title()} Skills")
        lines = [title]
        for s in r['task_specific_skills']:
            lines.append(f"- **{s.get('title', '')}**: {s.get('principle', '')}")
            if s.get('when_to_apply'):
                lines.append(f"  _Apply when: {s['when_to_apply']}_")
        sections.append('\n'.join(lines))
    if r.get('mistakes_to_avoid'):
        lines = ['### Mistakes to Avoid']
        for m in r['mistakes_to_avoid']:
            if m.get('description'):
                lines.append(f"- **Don't**: {m['description']}")
                if m.get('how_to_avoid'):
                    lines.append(f"  **Instead**: {m['how_to_avoid']}")
        sections.append('\n'.join(lines))
    return f'{HEADER}\n\n' + '\n\n'.join(sections) if sections else None

def max_injected(bank: dict) -> str:
    cats = list(bank.get('task_specific_skills', {})) or [None]
    best = ''
    for c in cats:
        r = {'general_skills': [s for s in bank['general_skills'] if str(s.get('skill_id', '')).startswith('dyn_')]
             + [s for s in bank['general_skills'] if not str(s.get('skill_id', '')).startswith('dyn_')][:TOP_K],
             'task_specific_skills': bank['task_specific_skills'].get(c, [])[:TS_TOP_K] if c else [],
             'mistakes_to_avoid': bank['common_mistakes'][:MISTAKES_K], 'task_type': c or 'unknown',
             'retrieval_mode': 'template'}
        t = format_for_prompt(r) or ''
        best = t if len(t) > len(best) else best
    return best

def procedure_text(bank: dict | None, retriever: Retriever, domain: str, task) -> str | None:
    if not bank:
        return None
    return format_for_prompt(retriever.retrieve(bank, domain, task.template, task.goal))

DISTILL_SYSTEM = """You are an expert **Experience Abstraction Engine** for the memory of {agent} that works {where}.
You receive one trajectory of the agent (the task goal, every step's Thought / Action / arguments, the text observation
after a step when the environment provides one, the final screenshot) and its outcome from the environment check.

Produce three fields.

1. `contextual_description`: one sentence of the form "{kind} task classified as '[Task Category]' to [Goal with all
   concrete values removed]. [Outcome Description]." where the outcome description is "Solved by [sequential action
   summary]" on success or "Unsolved due to [root cause]" on failure.

2. `refined_trajectory` (SUCCESS only; an empty list on failure), the "Backward Causal Chaining" algorithm: start at the
   step that achieved the goal, repeatedly find the nearest earlier step that produced the precondition it needed, drop
   the steps in between as noise, until the start. Then abstract every step: NEVER output concrete values (names,
   numbers, quoted strings, dates) of the task; replace them by their constraint type, e.g. [Contact_Name], [File_Name],
   [Date], [Target_Object]. Each item: `step_index` (original step number), `action` (the GENERALIZED action),
   `critical_observation` (the GENERALIZED state change it caused), `reasoning` (one highly generalizable sentence on
   its strategic intent; for exploration steps emphasise searching for something unknown, not plain navigation).

3. `strategic_guidelines`:
   - SUCCESS: `planning_pattern` = the successful run abstracted into a logical chain "Step -> Step -> Step" with no
     specific names (use [Object_1], [Location], [Target_Screen], ...), and `mistakes_to_avoid` = [].
   - FAILURE: `planning_pattern` = null and `mistakes_to_avoid` = a list of {{"trigger_condition": the abstract context
     where the agent went wrong, "bad_action": the abstract incorrect action}} naming the root cause. Write universal
     rules without specific names.

Return ONLY a JSON object with the keys `contextual_description`, `refined_trajectory`, `strategic_guidelines`."""

def _kind(domain: str) -> str:
    return {'gui-mobile': 'Phone-use', 'gui-desktop': 'Computer-use', 'gui-web': 'Web-browsing'}.get(
        family_of(domain), 'Game-playing')

def distill(writer, ep: Path, domain: str) -> dict:
    traj = json.loads((Path(ep) / 'traj.json').read_text())
    ok, verdict = outcome(traj)
    spec = DOMAINS[domain]
    lines = step_lines(ep, obs_chars=200)
    if len(lines) > 60:
        lines = lines[:20] + [f'... ({len(lines) - 60} steps omitted) ...'] + lines[-40:]
    user = (f"Task goal: {traj['goal']}\nTask category: {bucket(domain, traj['template'], traj['goal'])}\n"
            f"Outcome: {'SUCCESS' if ok else 'FAILURE'} ({verdict})\n\nTrajectory ({len(traj['report']['steps'])} steps):\n"
            + '\n'.join(lines or ['(no steps)']) + '\n\nThe attached image is the last screenshot the agent saw.')
    img = last_image(ep)
    sys_p = DISTILL_SYSTEM.format(agent=spec.agent, where=spec.where, kind=_kind(domain))
    mem = None
    for _ in range(2):
        try:
            raw = writer.chat([{'role': 'system', 'content': sys_p}, {'role': 'user', 'content': user}],
                              images=[img] if img else None)
        except Exception as e:
            print(f'[distill] {ep.name}: call failed {e!r}'[:300], flush=True)
            raw = ''
        mem = parse_json(raw)
        if mem:
            break
    mem = mem or {}
    sg = mem.get('strategic_guidelines') if isinstance(mem.get('strategic_guidelines'), dict) else {}
    return {'episode': str(ep), 'goal': traj['goal'], 'domain': domain, 'template': traj['template'],
            'category': bucket(domain, traj['template'], traj['goal']), 'success': ok, 'reward': traj['reward'],
            'contextual_description': mem.get('contextual_description', ''),
            'refined_trajectory': mem.get('refined_trajectory') if ok and isinstance(mem.get('refined_trajectory'), list) else [],
            'strategic_guidelines': {'planning_pattern': sg.get('planning_pattern') if ok else None,
                                     'mistakes_to_avoid': sg.get('mistakes_to_avoid') or [] if not ok else []},
            'parsed': bool(mem)}

def extract_patterns(memories: list[dict]) -> str:
    out = []
    for m in memories[:10]:
        steps = [{'action': s.get('action', ''), 'reasoning': s.get('reasoning', '')}
                 for s in (m.get('refined_trajectory') or [])[:5] if isinstance(s, dict)]
        sg = m.get('strategic_guidelines') or {}
        out.append({'goal': m['contextual_description'] or m['goal'], 'steps': steps,
                    'planning_pattern': sg.get('planning_pattern') or '',
                    'mistakes': (sg.get('mistakes_to_avoid') or [])[:3]})
    return json.dumps(out, indent=2, ensure_ascii=False)

_NO_VALUES = ('Do not copy concrete values (names, numbers, quoted strings, file names, dates) of the tasks into a skill: '
              'every skill must also help on an unseen task of this kind.')

def _general_prompt(family, domain, succ, fail, cats) -> str:
    spec = DOMAINS[domain]
    focus = '\n'.join(f'- {x}' for x in FOCUS.get(family, FOCUS['gui-mobile']))
    return f"""You are an expert at distilling agent behavior patterns into concise, actionable skills.

Analyze these successful and failed trajectories from {spec.agent} working {spec.where}.

SUCCESSFUL TRAJECTORIES:
{extract_patterns(succ)}

FAILED TRAJECTORIES:
{extract_patterns(fail)}

Generate 8-12 GENERAL SKILLS that apply across ALL task types. These should be:
1. **Concise** - Each skill should be 1-2 sentences max
2. **Actionable** - Clear what to do, not vague principles
3. **Transferable** - Apply to all task categories ({', '.join(cats) or 'all tasks'})
4. **Failure-aware** - Derived from what went wrong in failures
{_NO_VALUES}

Format as JSON array:
[
    {{
        "skill_id": "gen_001",
        "title": "Short title (3-5 words)",
        "principle": "The core actionable insight in 1-2 sentences",
        "when_to_apply": "Specific trigger condition"
    }}
]

Focus on:
{focus}

Return ONLY the JSON array, no other text."""

def _task_prompt(domain, cat, succ, fail) -> str:
    desc = {'gui-mobile': f'Phone tasks in the {cat} app', 'gui-desktop': f'Desktop tasks in {cat}',
            'game-baba': f"Baba Is AI levels of the '{cat}' rule variant"}.get(family_of(domain), f'{cat} tasks')
    return f"""You are an expert at distilling agent behavior patterns into concise, actionable skills.

Task Type: {cat.upper()}
Description: {desc}

SUCCESSFUL TRAJECTORIES:
{extract_patterns(succ[:8])}

FAILED TRAJECTORIES:
{extract_patterns(fail[:8]) if fail else '[]'}

Generate 4-6 TASK-SPECIFIC SKILLS for {cat} tasks. These should be:
1. **Concise** - 1-2 sentences max per skill
2. **Specific** - Apply specifically to {cat} tasks
3. **Actionable** - Clear steps or decision rules
4. **Pattern-based** - Identify what makes success vs failure
{_NO_VALUES}

Format as JSON array:
[
    {{
        "skill_id": "{_slug(cat)[:3]}_001",
        "title": "Short title (3-5 words)",
        "principle": "The core actionable insight",
        "when_to_apply": "Specific trigger condition"
    }}
]

Return ONLY the JSON array, no other text."""

def _mistakes_prompt(domain, by_cat) -> str:
    spec = DOMAINS[domain]
    data = []
    for cat, ms in by_cat.items():
        for m in [x for x in ms if not x['success']][:5]:
            mk = (m.get('strategic_guidelines') or {}).get('mistakes_to_avoid') or []
            if mk:
                data.append({'task_type': cat, 'goal': m['contextual_description'] or m['goal'], 'mistakes': mk[:3]})
    return f"""You are an expert at analyzing agent failures and distilling them into avoidable mistakes.

Analyze these failure patterns from {spec.agent} working {spec.where}:

{json.dumps(data[:15], indent=2, ensure_ascii=False)}

Generate 8-12 COMMON MISTAKES to avoid. Format as JSON array:
[
    {{
        "mistake_id": "err_001",
        "description": "What the mistake is (1 sentence)",
        "why_it_happens": "Why agents make this mistake (1 sentence)",
        "how_to_avoid": "Concrete actionable fix (1-2 sentences)"
    }}
]
{_NO_VALUES}

Focus on:
- Exploration failures (getting stuck, not finding the target)
- State management errors (forgetting what was already done)
- Goal misunderstanding (wrong object, incomplete task)
- Inefficient action sequences

Return ONLY the JSON array, no other text."""

def json_array(text: str) -> list:
    text = re.sub(r'```(?:json)?', '', text or '')
    a, b = text.find('['), text.rfind(']') + 1
    if a != -1 and b > a:
        for cand in (text[a:b], re.sub(r',\s*([}\]])', r'\1', text[a:b])):
            try:
                v = json.loads(cand)
                return v if isinstance(v, list) else []
            except json.JSONDecodeError:
                pass
    return []

def _ask_array(writer, prompt: str, keys: tuple) -> list[dict]:
    for _ in range(2):
        try:
            raw = writer.chat([{'role': 'user', 'content': prompt}])
        except Exception as e:
            print(f'[skillrl] 27B call failed: {e!r}'[:300], flush=True)
            raw = ''
        items = [x for x in json_array(raw) if isinstance(x, dict) and all(isinstance(x.get(k), str) and x[k].strip() for k in keys)]
        if items:
            return items
    return []

def _clean(items: list[dict], keys: tuple, prefix: str, leak, where: str, dropped: list) -> list[dict]:
    out = []
    for it in items:
        it = {k: re.sub(r'\s+', ' ', str(it.get(k, ''))).strip() for k in keys}
        why = leak.check('\n'.join(it.values()), where) if leak else None
        if why:
            dropped.append({**it, 'leak': why})
            continue
        it[('mistake_id' if prefix == 'err' else 'skill_id')] = f'{prefix}_{len(out) + 1:03d}'
        out.append(it)
    return out

SKILL_KEYS = ('title', 'principle', 'when_to_apply')
MISTAKE_KEYS = ('description', 'why_it_happens', 'how_to_avoid')

def build_bank(writer, family: str, memories: list[dict], leak=None) -> dict:
    from concurrent.futures import ThreadPoolExecutor
    bank = empty_bank(family)
    if not memories:
        return bank
    domain = memories[0]['domain']
    by_cat: dict[str, list[dict]] = {}
    for m in memories:
        by_cat.setdefault(m['category'], []).append(m)
    succ = [m for ms in by_cat.values() for m in [x for x in ms if x['success']][:5]]
    fail = [m for ms in by_cat.values() for m in [x for x in ms if not x['success']][:5]]
    with_task = family not in EMBEDDING_FAMILIES and family != 'game-crafter'
    cats = [c for c in by_cat if c != family]
    jobs = {'general': (_general_prompt(family, domain, succ, fail, cats), SKILL_KEYS),
            'mistakes': (_mistakes_prompt(domain, by_cat), MISTAKE_KEYS)}
    if with_task:
        for c in cats:
            s = [m for m in by_cat[c] if m['success']]
            f = [m for m in by_cat[c] if not m['success']]
            jobs[f'task:{c}'] = (_task_prompt(domain, c, s, f), SKILL_KEYS)
    with ThreadPoolExecutor(len(jobs)) as ex:
        res = dict(zip(jobs, ex.map(lambda kv: _ask_array(writer, *kv), jobs.values())))
    dropped: list = []
    bank['general_skills'] = _clean(res['general'], SKILL_KEYS, 'gen', leak, f'{family}:general', dropped)
    bank['common_mistakes'] = _clean(res['mistakes'], MISTAKE_KEYS, 'err', leak, f'{family}:mistakes', dropped)
    for k, v in res.items():
        if k.startswith('task:'):
            c = k[5:]
            sk = _clean(v, SKILL_KEYS, _slug(c), leak, f'{family}:{c}', dropped)
            if sk:
                bank['task_specific_skills'][c] = sk
    bank['metadata'] = {'source': 'Qwen3.8-27B distillation of the collection / demonstration trajectories',
                        'memories': len(memories),
                        'task_distribution': {c: {'success': sum(m['success'] for m in ms),
                                                  'failure': sum(not m['success'] for m in ms)} for c, ms in by_cat.items()},
                        'leak_dropped': dropped}
    return bank

def _next_dyn(bank: dict) -> int:
    ids = [s.get('skill_id', '') for s in bank['general_skills']] + \
          [s.get('skill_id', '') for v in bank['task_specific_skills'].values() for s in v]
    return 1 + max([int(m[1]) for i in ids if (m := re.match(r'^dyn_(\d+)$', str(i)))] or [0])

def failure_example(ep: Path, domain: str) -> dict:
    traj = json.loads((Path(ep) / 'traj.json').read_text())
    recs = load_records(ep)
    from rsigui.baselines.policy_loop import record_obs
    steps = []
    for i, s in enumerate(traj['report'].get('steps', [])):
        args = json.dumps(s.get('args'), ensure_ascii=False) if s.get('args') is not None else 'unparsable output'
        obs = record_obs(recs[i + 1], 200) if i + 1 < len(recs) else ''
        if s.get('error'):
            obs = (f"error: {s['error']} " + obs).strip()
        steps.append({'action': f"{s.get('summary') or ''} {args}".strip(), 'observation': obs})
    return {'task': traj['goal'], 'task_type': bucket(domain, traj['template'], traj['goal']), 'trajectory': steps}

def updater_prompt(failures: list[dict], bank: dict, next_idx: int) -> str:
    ex = []
    for i, t in enumerate(failures[:5]):
        lines = '\n'.join(f"  Action: {s.get('action', 'unknown')}\n  Observation: {s.get('observation', '')[:200]}"
                          for s in t['trajectory'][-5:])
        ex.append(f"\nExample {i + 1}:\nTask: {t['task']}\nTask Type: {t['task_type']}\nTrajectory (last 5 steps):\n{lines}\n")
    titles = [s['title'] for s in bank.get('general_skills', [])]
    for tt, skills in bank.get('task_specific_skills', {}).items():
        titles += [f"[{tt}] {s.get('title', '')}" for s in skills]
    ids = ', '.join(f'"dyn_{next_idx + j:03d}"' for j in range(MAX_NEW_SKILLS))
    return f"""Analyze these failed agent trajectories and suggest NEW skills to add to the skill bank.

FAILED TRAJECTORIES:
{''.join(ex)}

EXISTING SKILL TITLES (avoid duplicating these):
{titles}

Generate 1-{MAX_NEW_SKILLS} NEW actionable skills that would help avoid these failures.
Each skill must have: skill_id, title (3-5 words), principle (1-2 sentences), when_to_apply.

Use skill_ids: {ids}

Return ONLY a JSON array of skills, no other text.
Example format:
[{{"skill_id": "dyn_{next_idx:03d}", "title": "Verify Object Location First", "principle": "Before attempting to pick up an object, always verify its current location by examining the environment.", "when_to_apply": "When the task requires moving an object but its location is uncertain"}}]
"""

def update_skills(writer, bank: dict, failures: list[dict], leak=None, where: str = '') -> tuple[list[dict], list]:
    if not failures:
        return [], []
    nxt = _next_dyn(bank)
    raw_skills = []
    try:
        raw = writer.chat([{'role': 'user', 'content': updater_prompt(failures, bank, nxt)}])
        raw_skills = [s for s in json_array(raw) if isinstance(s, dict) and all(k in s for k in ('skill_id', 'title', 'principle'))]
    except Exception as e:
        print(f'[skillrl updater] call failed: {e!r}'[:300], flush=True)
    added, dropped = [], []
    for s in raw_skills[:MAX_NEW_SKILLS]:
        s = {k: re.sub(r'\s+', ' ', str(s.get(k, ''))).strip() for k in SKILL_KEYS}
        why = leak.check('\n'.join(s.values()), where) if leak else None
        if why:
            dropped.append({**s, 'leak': why})
            continue
        s['skill_id'] = f'dyn_{nxt + len(added):03d}'
        added.append(s)
    bank['general_skills'].extend(added)
    return added, dropped

REWRITE_SYSTEM = """You write the reasoning of {agent} that works {where}, to teach it to apply its skill bank.
You get the skill bank shown to the agent, the task goal and every step the agent took in a SUCCESSFUL attempt.
For each step listed under STEPS TO WRITE, write the agent's Thought for that step: one or two sentences, in the first
person, explaining why this action is the right next move given the goal and the progress so far, and citing by its
title (in quotes) the skill from the skill bank that the move follows whenever one applies. Do not change, question or
re-describe the arguments of the action; do not mention anything that happens after the step or that the attempt
succeeded. Return ONLY a JSON object {{"thoughts": {{"<step number>": "<thought>", ...}}}}."""

def rewrite_thoughts(writer, ep: Path, domain: str, skills: str | None, step_idx: list[int]) -> dict[int, str]:
    traj = json.loads((Path(ep) / 'traj.json').read_text())
    lines = step_lines(ep, obs_chars=120)
    spec = DOMAINS[domain]
    user = (f"SKILL BANK:\n{skills or '(empty)'}\n\nTASK GOAL: {traj['goal']}\n\nSTEPS:\n" + '\n'.join(lines)
            + f"\n\nSTEPS TO WRITE: {', '.join(str(i + 1) for i in step_idx)}")
    for _ in range(2):
        try:
            raw = writer.chat([{'role': 'system', 'content': REWRITE_SYSTEM.format(agent=spec.agent, where=spec.where)},
                               {'role': 'user', 'content': user}])
        except Exception as e:
            print(f'[skillrl sft] {ep.name}: call failed {e!r}'[:300], flush=True)
            raw = ''
        d = (parse_json(raw) or {}).get('thoughts')
        if isinstance(d, dict) and d:
            out = {}
            for k, v in d.items():
                try:
                    i = int(str(k).strip()) - 1
                except ValueError:
                    continue
                if i in step_idx and isinstance(v, str) and v.strip():
                    out[i] = re.sub(r'\s+', ' ', v).strip()
            return out
    return {}

def replace_thought(raw: str, thought: str) -> str:
    if re.search(r'Thought:\s*.*?(?=\n|Action:)', raw, re.S):
        return re.sub(r'(Thought:\s*).*?(?=\n|Action:)', lambda m: m.group(1) + thought, raw, count=1, flags=re.S)
    return f'Thought: {thought}\n{raw}'

def with_procedure(system: str, procedure: str | None) -> str:
    if not procedure:
        return system
    return system + f'\n# Procedure to follow for this sub-task\n{procedure.strip()}\n'

def step_advantages(eps: list[Path], space, penalty: float = 0.1, eps_std: float = 1e-6) -> tuple[list[dict], dict]:
    rows, flat, invalid = [], [], 0
    for ep in eps:
        R = float(json.loads((Path(ep) / 'traj.json').read_text())['reward'])
        recs = load_records(ep)
        sc = []
        for r in recs:
            ok = record_valid(r, space)
            invalid += not ok
            sc.append(R - (0.0 if ok else penalty))
        rows.append({'ep': ep, 'scores': sc, 'R': R})
        flat += sc
    if len(flat) > 1:
        mu, sd = statistics.fmean(flat), statistics.stdev(flat)
    else:
        mu, sd = 0.0, 1.0
    out = [{'ep': r['ep'], 'adv': [(s - mu) / (sd + eps_std) for s in r['scores']]} for r in rows]
    return out, {'rewards': [r['R'] for r in rows], 'step_samples': len(flat), 'invalid_steps': invalid,
                 'score_std': sd, 'nonzero': sd > 1e-9}

def load_artifact(d: Path, device: str = 'cpu'):
    d = Path(d)
    man = require_frozen(d)
    banks = {fam: json.loads((d / f'{fam}.json').read_text()) for fam in man['families'] if (d / f'{fam}.json').exists()}
    emb = None
    if any(f in EMBEDDING_FAMILIES for f in banks):
        from rsigui.baselines.embed import Embedder
        emb = Embedder(EMBED_MODEL, device=device, cache=None)
    retr = Retriever(emb)

    def procedure_for(domain: str, task) -> str | None:
        try:
            bank = banks.get(family_of(domain))
        except KeyError:
            return None
        return procedure_text(bank, retr, domain, task)
    return procedure_for

__all__ = ['category', 'bucket', 'empty_bank', 'Retriever', 'format_for_prompt', 'max_injected', 'procedure_text',
           'distill', 'build_bank', 'failure_example', 'update_skills', 'rewrite_thoughts', 'replace_thought',
           'with_procedure', 'step_advantages', 'load_artifact', 'success']
