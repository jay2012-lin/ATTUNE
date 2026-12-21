from __future__ import annotations

import base64
import copy
import io
import json
import random
import re
import statistics
import time
from pathlib import Path

from rsigui.baselines import skillrl as S
from rsigui.baselines.common import parse_json, require_frozen
from rsigui.baselines.policy_loop import last_image, load_records, record_obs, record_valid
from rsigui.domains import DOMAINS, family_of, success

TRACE_STEPS, OBS_CHARS, ACT_CHARS = 12, 900, 220
REVIEW_MAX_TOKENS = 1024
REVIEW_WEIGHT = 0.2
PROBE_K, GAMMA_WL = 4, 0.2
TOOLS = ('propose_skill', 'update_skill', 'keep_skill')
MUTATE = {'added', 'updated'}

REVIEW_REWARD = {'valid': 0.1, 'parse_error': -2.0, 'invalid_arguments': -1.0, 'unknown_tool': -1.5,
                 'duplicate': -0.5, 'env_action': -3.0, 'missing_thought': -0.5, 'missing_tool_call': -0.5,
                 'placeholder': -1.5, 'truncated': -2.0}
ACTION_PENALTY = {'invalid': 0.5, 'truncated': -2.0, 'missing_action': -2.0, 'missing_thought': -1.0, 'empty': -2.0,
                  'repetition': -0.5}
REPETITION_THRESHOLD = 8
REPETITION_PATTERNS = ("i'm stuck", 'i am stuck', 'maybe', 'but ', 'i think', 'perhaps', 'nothing happens')
FINAL_LINE = 'Now output only the final skill-management decision using the required <tool_call> JSON format.'
_ENV_WORDS = {'click', 'double_click', 'right_click', 'long_press', 'type', 'swipe', 'scroll', 'drag', 'press', 'key',
              'hotkey', 'wait', 'terminate', 'answer', 'system_button', 'goto', 'go_back', 'move', 'do', 'noop',
              'sleep', 'idle', 'up', 'down', 'left', 'right'}

SKILL_TOOLS = [
    {"type": "function", "function": {
        "name": "propose_skill",
        "description": "Add a genuinely new reusable skill to the skill bank.",
        "parameters": {"type": "object", "required": ["category", "title", "principle", "when_to_apply", "evidence"],
                       "properties": {
                           "category": {"type": "string", "description": 'the Skill Category shown below, or "general"'},
                           "title": {"type": "string", "description": "short canonical title (3-5 words)"},
                           "principle": {"type": "string", "description": "the reusable rule in 1-2 sentences"},
                           "when_to_apply": {"type": "string", "description": "the trigger condition"},
                           "evidence": {"type": "string", "description": "what in this episode supports the skill"}}}}},
    {"type": "function", "function": {
        "name": "update_skill",
        "description": "Revise one of the retrieved skills.",
        "parameters": {"type": "object", "required": ["skill_id", "title", "principle", "when_to_apply", "reason"],
                       "properties": {
                           "skill_id": {"type": "string", "description": "the exact title (or id) of a retrieved skill"},
                           "title": {"type": "string"}, "principle": {"type": "string"},
                           "when_to_apply": {"type": "string"},
                           "reason": {"type": "string", "description": "why the skill must change"}}}}},
    {"type": "function", "function": {
        "name": "keep_skill",
        "description": "Leave the skill bank unchanged.",
        "parameters": {"type": "object", "required": ["reason"],
                       "properties": {"reason": {"type": "string",
                                                 "description": "the observed pattern and why the bank already covers "
                                                                "it or why it is not a reusable lesson"}}}}},
]

REVIEW_SYSTEM = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>

# Response format

Response format:
1) Thought: one to three short sentences deciding what the skill bank needs.
2) A single <tool_call>...</tool_call> block calling exactly one of the skill-management functions."""

class Retriever(S.Retriever):
    def retrieve(self, bank: dict, domain: str, template: str, goal: str) -> dict:
        r = super().retrieve(bank, domain, template, goal)
        if r['retrieval_mode'] == 'template':
            cat = S.category(domain, template, goal)
            full = bank.get('task_specific_skills', {}).get(cat, []) if cat else []
            dyn = [s for s in full if str(s.get('skill_id', '')).startswith('dyn_')]
            static = [s for s in full if not str(s.get('skill_id', '')).startswith('dyn_')]
            r['task_specific_skills'] = dyn + static[:max(0, S.TS_TOP_K - len(dyn))]
        return r

def retrieved_skills(r: dict) -> list[dict]:
    return list(r.get('general_skills', [])) + list(r.get('task_specific_skills', []))

def review_category(domain: str, template: str, goal: str) -> str:
    if family_of(domain) in S.EMBEDDING_FAMILIES:
        return 'general'
    return S.category(domain, template, goal) or 'general'

def episode_trace(ep: Path, last: int = TRACE_STEPS) -> str:
    traj = json.loads((Path(ep) / 'traj.json').read_text())
    steps = traj['report'].get('steps', [])
    recs = load_records(ep)
    lines = []
    for i in range(max(0, len(steps) - last), len(steps)):
        s = steps[i]
        args = json.dumps(s.get('args'), ensure_ascii=False) if s.get('args') is not None else 'unparsable output'
        act = f"{s.get('summary') or ''} {args}".strip()
        if s.get('error'):
            act += f" (error: {s['error']})"
        line = f"Step {i + 1}: Action: {act[:ACT_CHARS]}"
        obs = record_obs(recs[i + 1], OBS_CHARS) if i + 1 < len(recs) else ''
        if obs:
            line += f'\nObservation: {obs}'
        lines.append(line)
    head = f'({len(steps)} steps in total; the last {len(lines)} are shown; end status: {traj["report"].get("status")}'
    if traj['report'].get('answer'):
        head += f', answer submitted: {traj["report"]["answer"]}'
    return head + ')\n' + ('\n'.join(lines) or 'No steps were recorded.')

def review_messages(domain: str, goal: str, category: str, ok: bool, reward: float, retrieved_text: str | None,
                    trace: str, action_tool: str) -> list[dict]:
    from rsigui.evolve.phase import FAMILY_GUIDE
    fam = family_of(domain)
    spec = DOMAINS[domain]
    what, actions, vocab, _ = FAMILY_GUIDE.get(fam, FAMILY_GUIDE['gui-mobile'])
    cat_rule = (["- For task-specific skills, set category to the Skill Category shown below.",
                 '- Use category="general" only if the lesson is clearly reusable across multiple task types.']
                if category != 'general' else ['- Set category to "general".'])
    lines = [
        f"You are reviewing a completed episode of {spec.agent} working {spec.where} ({what}).",
        "Decide whether the skill bank should be updated based on reusable evidence from this episode.",
        "",
        "Rules:",
        "- Call at most one skill-management tool.",
        "- Choose the tool that best reflects whether the episode reveals a reusable lesson that is missing or incorrect in the current bank.",
        "- Use propose_skill only for a genuinely new reusable lesson.",
        "- Use update_skill only when an existing retrieved skill should be revised.",
        "- Use keep_skill only when the current retrieved skills already cover the observed strategy or failure pattern well enough.",
        "- Base your decision on the task, the episode evidence (trajectory and final screenshot), and the current retrieved skills.",
        "- Compare the observed pattern against the retrieved skills explicitly; do not choose keep_skill just because the task category already has some skills.",
        "- Success alone is not a reason to keep_skill: if a successful episode demonstrates a concise reusable strategy that is not already covered, propose_skill or update_skill.",
        "- Failure alone is not a reason to change the bank: if the failure does not reveal a concrete reusable lesson beyond the current retrieved skills, use keep_skill.",
        "- For failed episodes, treat repeated actions that changed nothing, invalid or unparsable actions, missed visible targets, ending too early or never ending, and losing track of what the goal requires as strong evidence for propose_skill or update_skill unless an existing retrieved skill already states that rule explicitly.",
        "- For successful episodes, prefer propose_skill or update_skill when the success depends on a reusable tactic, ordering rule, or search heuristic that is not already stated explicitly in the retrieved skills.",
        f"- Add or revise a skill only if it is generic, concise, and useful for future episodes of this kind ({vocab}).",
        "- Do not propose or update a skill that merely restates an already retrieved skill with minor wording changes.",
        f"- Only write skills grounded in {what} and in what this episode shows; reject lessons about entities or scenes the episode does not support.",
        "- Do not store task-instance details such as concrete names, numbers, quoted text, file names, dates, screen coordinates, or one-off episode narration unless the lesson is clearly reusable.",
        "- Do not include meta-commentary about skill-bank decisions, prompt quality, guidance quality, success/failure labels, or whether the bank should change.",
        "- Do not output placeholders, ellipses, half-finished text, or copied trajectory fragments.",
        "- For propose_skill or update_skill, make the title short and canonical, and make principle/when_to_apply concise reusable rules rather than episode summaries.",
        "- For update_skill, set skill_id to the exact title of a retrieved skill (only retrieved skills can be updated).",
        f"- Do not call {action_tool} or any other environment action ({actions}); the episode is already over.",
        "- First write the Thought line, then output exactly one skill-management tool call in JSON.",
        "- Keep the Thought extremely short: 1-3 sentences, no bullet points, no long episode recap, and no copied trajectory details.",
        "- The JSON must be enclosed in <tool_call> </tool_call> tags and must be the final content.",
        *cat_rule,
        "",
        "Output requirements:",
        "- Your final content must be exactly one skill-management tool call wrapped in <tool_call>...</tool_call>.",
        "- Inside <tool_call>...</tool_call>, output only valid JSON with keys 'name' and 'arguments'.",
        "- If you propose or update a skill, output compact reusable text, not long paragraphs.",
        "- Copy argument field names exactly, including required fields such as evidence for propose_skill.",
        "- Do not use markdown code fences.",
        "",
        "Valid output formats:",
        'Thought: ...\n<tool_call>{"name": "keep_skill", "arguments": {"reason": "..."}}</tool_call>',
        f'Thought: ...\n<tool_call>{{"name": "propose_skill", "arguments": {{"category": "{category}", "title": "...", "principle": "...", "when_to_apply": "...", "evidence": "..."}}}}</tool_call>',
        'Thought: ...\n<tool_call>{"name": "update_skill", "arguments": {"skill_id": "...", "title": "...", "principle": "...", "when_to_apply": "...", "reason": "..."}}</tool_call>',
        "",
        f"Task: {goal}",
        f"Skill Category: {category}",
        f"Episode Outcome: {'Success' if ok else 'Failure'}",
        f"Episode Reward: {round(float(reward), 4)}",
        "",
        "Retrieved Skills:",
        retrieved_text or "No retrieved skills were available.",
        "",
        "Episode Trajectory:",
        trace,
        "END EPISODE TRAJECTORY.",
        "",
        "The attached image is the last screenshot the agent saw.",
        FINAL_LINE,
    ]
    system = REVIEW_SYSTEM.format(tools='\n'.join(json.dumps(t) for t in SKILL_TOOLS))
    return [{'role': 'system', 'content': system},
            {'role': 'user', 'content': [{'type': 'text', 'text': '\n'.join(lines)}, {'type': 'image'}]}]

def review_context(ep: Path, domain: str, bank: dict, retriever, space) -> dict:
    traj = json.loads((Path(ep) / 'traj.json').read_text())
    r = retriever.retrieve(bank, domain, traj['template'], traj['goal'])
    cat = review_category(domain, traj['template'], traj['goal'])
    ok = success(domain, float(traj['reward']))
    msgs = review_messages(domain, traj['goal'], cat, ok, traj['reward'], S.format_for_prompt(r),
                           episode_trace(ep), space.tool['function']['name'])
    img = last_image(ep)
    if img is None:
        from PIL import Image
        img = Image.new('RGB', (256, 256), 'white')
    return {'messages': msgs, 'retrieved': retrieved_skills(r), 'category': cat, 'image': img,
            'success': ok, 'reward': float(traj['reward']), 'template': traj['template'], 'goal': traj['goal']}

def png_bytes(img) -> bytes:
    buf = io.BytesIO()
    img.convert('RGB').save(buf, format='PNG')
    return buf.getvalue()

def write_review_record(d: Path, messages: list[dict], img, raw: str, finish: str | None, extra: dict | None = None):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    (d / 'step_000.png').write_bytes(png_bytes(img))
    (d / 'steps.jsonl').write_text(json.dumps({'i': 0, 'messages': messages, 'image': 'step_000.png', 'raw': raw,
                                               'finish': finish, **(extra or {})}, ensure_ascii=False) + '\n')

def chat_messages(messages: list[dict], img) -> list[dict]:
    url = 'data:image/png;base64,' + base64.b64encode(png_bytes(img)).decode()
    out = []
    for m in messages:
        if isinstance(m['content'], str):
            out.append(m)
        else:
            out.append({'role': m['role'], 'content': [p if p.get('type') != 'image' else
                                                       {'type': 'image_url', 'image_url': {'url': url}}
                                                       for p in m['content']]})
    return out

class ReviewLLM:

    def __init__(self, url: str):
        from openai import OpenAI
        self.client = OpenAI(base_url=url, api_key='EMPTY', timeout=600)

    def ask(self, model: str, messages: list[dict], img) -> tuple[str, str | None]:
        from rsigui.sampling import POLICY_TRAIN, request_kwargs
        kw, xb = request_kwargs(POLICY_TRAIN)
        last = None
        for _ in range(3):
            try:
                r = self.client.chat.completions.create(
                    model=model, messages=chat_messages(messages, img), max_tokens=REVIEW_MAX_TOKENS, **kw,
                    extra_body={'chat_template_kwargs': {'enable_thinking': False}, **xb})
                return r.choices[0].message.content or '', r.choices[0].finish_reason
            except Exception as e:
                last = e
                time.sleep(5)
        raise RuntimeError(f'review call failed: {last!r}')

def _norm(t) -> str:
    return ' '.join(str(t).strip().lower().split())

def _parse_call(raw: str) -> tuple[str | None, dict, str | None]:
    m = re.search(r'<tool_call>\s*(.*?)\s*</tool_call>', raw or '', re.S)
    if m:
        try:
            call = json.loads(m.group(1))
        except json.JSONDecodeError as e:
            return None, {}, f'invalid_json: {e}'
    else:
        call = parse_json(raw or '')
        if call is None:
            return None, {}, 'no tool call'
    if not isinstance(call, dict):
        return None, {}, 'tool_call_payload_is_not_object'
    name, args = call.get('name'), call.get('arguments', {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass
    if not isinstance(name, str) or not name:
        return None, {}, 'missing_tool_name'
    if not isinstance(args, dict):
        return None, {}, 'tool_arguments_are_not_object'
    return name, args, None

def _iter_skills(bank: dict):
    for s in bank.get('general_skills', []):
        yield 'general', s
    for c, ss in bank.get('task_specific_skills', {}).items():
        for s in ss:
            yield c, s

def _missing(args: dict, fields: list[str]) -> list[str]:
    return [f for f in fields if not isinstance(args.get(f), str) or not args[f].strip()]

def _env_action_name(name: str, space) -> bool:
    n = _norm(name).replace(' ', '_')
    if not n or n in TOOLS:
        return False
    fn = space.tool.get('function', {}) if space is not None else {}
    enum = ((fn.get('parameters') or {}).get('properties') or {}).get('action', {}).get('enum') or []
    return n == _norm(fn.get('name', '')) or n in {_norm(x) for x in enum} or n in _ENV_WORDS

def parse_review(raw: str, finish: str | None, ctx: dict, bank: dict, leak=None, space=None, where: str = '') -> dict:
    raw = raw or ''
    low = raw.lower()
    name, args, err = _parse_call(raw)
    res = {'tool': name, 'args': args, 'edit': None, 'flags': []}
    if err is not None:
        res.update(status='parse_error', message=err)
    elif name == 'propose_skill':
        miss = _missing(args, ['category', 'title', 'principle', 'when_to_apply', 'evidence'])
        cat = str(args.get('category', '')).strip()
        if miss:
            res.update(status='invalid_arguments', message=f'missing fields: {miss}')
        elif cat not in {'general', ctx['category']}:
            res.update(status='invalid_arguments',
                       message=f"invalid category '{cat}'; use '{ctx['category']}' or 'general'")
        elif any(_norm(s.get('title', '')) == _norm(args['title']) or _norm(s.get('principle', '')) == _norm(args['principle'])
                 for _, s in _iter_skills(bank)):
            res.update(status='duplicate')
        else:
            res.update(status='added', edit={'op': 'propose', 'category': cat,
                                              **{k: re.sub(r'\s+', ' ', args[k]).strip() for k in S.SKILL_KEYS}})
    elif name == 'update_skill':
        miss = _missing(args, ['skill_id', 'title', 'principle', 'when_to_apply', 'reason'])
        if miss:
            res.update(status='invalid_arguments', message=f'missing fields: {miss}')
        else:
            sid = str(args['skill_id']).strip()
            hit = next((s for s in ctx['retrieved'] if s.get('skill_id') == sid), None) or \
                next((s for s in ctx['retrieved'] if _norm(s.get('title', '')) == _norm(sid)), None)
            if hit is None:
                res.update(status='not_found', message=f'{sid!r} is not a retrieved skill')
            else:
                res.update(status='updated', edit={'op': 'update', 'skill_id': hit['skill_id'], 'old': dict(hit),
                                                    **{k: re.sub(r'\s+', ' ', args[k]).strip() for k in S.SKILL_KEYS}})
    elif name == 'keep_skill':
        res.update(status='invalid_arguments', message="missing fields: ['reason']") if _missing(args, ['reason']) \
            else res.update(status='kept')
    else:
        res.update(status='unknown_tool', message=f'unsupported skill tool {name!r}')
    if res['edit'] and leak is not None:
        why = leak.check('\n'.join(res['edit'][k] for k in S.SKILL_KEYS), where)
        if why:
            res.update(status='leak_rejected', message=why, edit=None)
    sh = REVIEW_REWARD[res['status']] if res['status'] in ('parse_error', 'invalid_arguments', 'unknown_tool') \
        else REVIEW_REWARD['valid']
    if 'thought:' not in low:
        res['flags'].append('missing_thought')
    if '<tool_call>' not in low or '</tool_call>' not in low:
        res['flags'].append('missing_tool_call')
    if name and _env_action_name(name, space):
        res['flags'].append('env_action')
    vals = {'...', '…', '<th>', '<think>', '</think>', '<tool_call>', '</tool_call>'}
    if '<th>' in low or any(isinstance(v, str) and v.strip().lower() in vals for v in args.values()):
        res['flags'].append('placeholder')
    if res['status'] == 'duplicate':
        res['flags'].append('duplicate')
    if finish == 'length':
        res['flags'].append('truncated')
    res['shaping'] = round(sh + sum(REVIEW_REWARD[f] for f in res['flags']), 4)
    return res

def apply_edit(bank: dict, edit: dict) -> dict:
    b = copy.deepcopy(bank)
    if edit['op'] == 'propose':
        s = {'skill_id': f'dyn_{S._next_dyn(b):03d}', **{k: edit[k] for k in S.SKILL_KEYS}}
        if edit['category'] == 'general':
            b['general_skills'].append(s)
        else:
            b['task_specific_skills'].setdefault(edit['category'], []).append(s)
    else:
        for _, s in _iter_skills(b):
            if s.get('skill_id') == edit['skill_id']:
                s.update({k: edit[k] for k in S.SKILL_KEYS})
                break
    return b

def probe_score(traj: dict) -> float:
    ok = success(traj['domain'], float(traj['reward']))
    budget = max(1, int(traj.get('step_budget') or 1))
    return float(ok) + (float(ok) * (budget - int(traj['executor_steps'])) / budget)

def utility(before: list[float], after: list[float], gamma_wl: float = GAMMA_WL) -> dict:
    deltas = [a - b for a, b in zip(after, before)]
    if not deltas:
        return {'utility': 0.0, 'deltas': [], 'win': 0, 'lose': 0, 'mean_delta': 0.0}
    win, lose = sum(d > 0 for d in deltas), sum(d < 0 for d in deltas)
    mean = statistics.fmean(deltas)
    return {'utility': max(0.0, mean + gamma_wl * (win - lose) / len(deltas)), 'deltas': deltas, 'win': win,
            'lose': lose, 'mean_delta': mean}

def sample_probes(rt, rng: random.Random, domain: str, template: str, seed: int, goal: str, k: int = PROBE_K,
                  embedder=None, tries: int = 400) -> tuple[list[tuple], str]:
    if family_of(domain) in S.EMBEDDING_FAMILIES:
        from rsigui.envs import web
        pool = {}
        for _ in range(tries):
            t, s = rt.sample_train(rng)
            if t != template:
                pool.setdefault(t, s)
            if len(pool) >= 64:
                break
        cands = sorted(pool)
        if embedder is not None and len(cands) > 8:
            import numpy as np
            V = embedder.encode([goal] + [web.make_task(t, pool[t]).goal for t in cands])
            near = [cands[i] for i in np.argsort(-(V[1:] @ V[0]), kind='stable')[:8]]
            how = 'embedding-nearest-8'
        else:
            near, how = cands, 'random'
        pick = rng.sample(near, min(k, len(near)))
        return [(t, pool[t]) for t in pick], how
    cat = S.category(domain, template, goal)
    out, seen, loose = [], {(template, seed)}, []
    for _ in range(tries):
        t, s = rt.sample_train(rng)
        if (t, s) in seen:
            continue
        seen.add((t, s))
        if cat is None or S.category(domain, t, '') == cat:
            out.append((t, s))
            if len(out) >= k:
                return out, 'same-category'
        elif len(loose) < k:
            loose.append((t, s))
    return (out + loose)[:k], 'same-category+fallback'

def action_penalty(rec: dict, space) -> tuple[float, list[str]]:
    raw = rec.get('raw') or ''
    low = raw.lower()
    flags = []
    if not raw.strip():
        flags.append('empty')
    if rec.get('finish') == 'length':
        flags.append('truncated')
    if '<tool_call>' not in low or '</tool_call>' not in low:
        flags.append('missing_action')
    if 'thought:' not in low:
        flags.append('missing_thought')
    if any(low.count(p) >= REPETITION_THRESHOLD for p in REPETITION_PATTERNS):
        flags.append('repetition')
    pen = sum(ACTION_PENALTY[f] for f in flags)
    if not record_valid(rec, space):
        flags.append('invalid')
        pen -= ACTION_PENALTY['invalid']
    return pen, flags

def _standardise(xs: list[float], eps: float = 1e-6) -> list[float]:
    if len(xs) < 2:
        return [0.0] * len(xs)
    mu, sd = statistics.fmean(xs), statistics.stdev(xs)
    return [(x - mu) / (sd + eps) for x in xs]

def action_rows(eps: list[Path], space) -> tuple[list[dict], dict]:
    rows, flat, counts = [], [], {}
    for ep in eps:
        R = float(json.loads((Path(ep) / 'traj.json').read_text())['reward'])
        sc = []
        for r in load_records(ep):
            pen, flags = action_penalty(r, space)
            for f in flags:
                counts[f] = counts.get(f, 0) + 1
            sc.append(R + pen)
        rows.append({'ep': ep, 'scores': sc, 'R': R})
        flat += sc
    z = iter(_standardise(flat))
    out = [{'ep': r['ep'], 'adv': [next(z) for _ in r['scores']]} for r in rows]
    return out, {'rewards': [r['R'] for r in rows], 'step_samples': len(flat), 'penalties': counts,
                 'score_std': statistics.stdev(flat) if len(flat) > 1 else 0.0}

def review_rows(items: list[tuple[Path, float]], weight: float = REVIEW_WEIGHT) -> list[dict]:
    adv = _standardise([s for _, s in items])
    return [{'ep': d, 'adv': [weight * a]} for (d, _), a in zip(items, adv)]

def load_artifact(d: Path, device: str = 'cpu'):
    d = Path(d)
    man = require_frozen(d)
    banks = {f: json.loads((d / f'{f}.json').read_text()) for f in man['families'] if (d / f'{f}.json').exists()}
    emb = None
    if any(f in S.EMBEDDING_FAMILIES for f in banks):
        from rsigui.baselines.embed import Embedder
        emb = Embedder(S.EMBED_MODEL, device=device, cache=None)
    retr = Retriever(emb)

    def procedure_for(domain: str, task) -> str | None:
        try:
            bank = banks.get(family_of(domain))
        except KeyError:
            return None
        return S.procedure_text(bank, retr, domain, task)
    return procedure_for

__all__ = ['Retriever', 'review_category', 'episode_trace', 'review_messages', 'review_context', 'write_review_record',
           'ReviewLLM', 'parse_review', 'apply_edit', 'probe_score', 'utility', 'sample_probes', 'action_penalty',
           'action_rows', 'review_rows', 'load_artifact']
