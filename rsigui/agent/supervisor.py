from __future__ import annotations

import base64
import io
import json
import re
from dataclasses import dataclass

from openai import OpenAI
from PIL import Image

from rsigui.core.sigma import SharedState
from rsigui.skills.library import visible

SYSTEM = """You are the Supervisor of a phone-use agent. You do not touch the screen yourself: each turn you emit
exactly one orchestration event, and a GUI executor carries out sub-goals for you on the device.

# Events
- gui_do(subgoal): the executor performs `subgoal` (a short, self-contained instruction) on the phone.
- invoke_skill(skill_id, subgoal): the executor performs `subgoal` following the procedure of skill `skill_id`.
- answer(text): give the final answer when the task asks for information.
- finish(): stop; the task will be checked.
{skills}
# Output format
Thought: one or two sentences about what to do next.
<tool_call>
{{"name": <event name>, "arguments": <arguments as a JSON object>}}
</tool_call>

Rules: emit exactly one event. Break the task into sub-goals the executor can finish in a few steps.
Check the screen before finishing; call finish() once the task is complete (after answer() if one is needed)."""

STATE = """Task: {goal}
Turn {turn} of {max_turns}. Executor step budget left: {budget}.
Completed events (canonical order):
{events}
Current screen: app = {app}
Visible elements: {elements}"""

def skills_block(library) -> str:
    vis = visible(library)
    if not vis:
        return ''
    lines = ['\n# Available skills (use with invoke_skill)']
    for s in vis:
        lines.append(f'## {s.skill_id}: {s.name}\n{s.description}\n{s.body}')
    return '\n'.join(lines) + '\n'

def element_digest(elements: list[dict], limit: int = 40) -> str:
    out = []
    for e in elements:
        t = (e.get('text') or e.get('desc') or '').strip()
        if t and len(out) < limit:
            out.append(t[:40])
    return '; '.join(out) if out else '(none)'

def events_block(state: SharedState) -> str:
    if not state.events:
        return '(none)'
    lines = []
    for i, e in enumerate(state.events, 1):
        if e.kind == 'invoke_skill':
            head = f'invoke_skill({e.skill_id}, "{e.text}")'
        elif e.kind == 'gui_do':
            head = f'gui_do("{e.text}")'
        elif e.kind == 'answer':
            head = f'answer("{e.text}")'
        else:
            head = f'{e.kind}()'
        tail = '' if e.status is None else f' -> {e.status}' + (f', answer="{e.answer}"' if e.answer else '')
        lines.append(f'{i}. {head}{tail}')
    return '\n'.join(lines)

def render_messages(goal: str, library, state: SharedState, screen, turn: int, max_turns: int,
                    budget: int) -> tuple[list[dict], str]:
    system = SYSTEM.format(skills=skills_block(library))
    user = STATE.format(goal=goal, turn=turn, max_turns=max_turns, budget=budget,
                        events=events_block(state), app=screen.package() or 'unknown',
                        elements=element_digest(screen.elements))
    msgs = [{'role': 'system', 'content': system},
            {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': user}]}]
    return msgs, user

def to_openai(msgs: list[dict], image: Image.Image) -> list[dict]:
    buf = io.BytesIO()
    image.save(buf, format='PNG')
    url = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
    out = []
    for m in msgs:
        if isinstance(m['content'], str):
            out.append(m)
        else:
            out.append({'role': m['role'], 'content': [
                {'type': 'image_url', 'image_url': {'url': url}} if c['type'] == 'image' else c
                for c in m['content']]})
    return out

@dataclass
class Event:
    name: str
    args: dict

    def to_json(self) -> dict:
        return {'name': self.name, 'arguments': self.args}

def parse_event(text: str, skill_ids: set[str]) -> tuple[str, Event, str]:
    m = re.search(r'<tool_call>\s*(\{.*\})\s*</tool_call>', text, re.S)
    if not m:
        raise ValueError('no <tool_call>')
    call = json.loads(m.group(1))
    name, args = call.get('name'), call.get('arguments') or {}
    if name == 'gui_do' and str(args.get('subgoal', '')).strip():
        ev = Event('gui_do', {'subgoal': str(args['subgoal'])})
    elif name == 'invoke_skill' and args.get('skill_id') in skill_ids and str(args.get('subgoal', '')).strip():
        ev = Event('invoke_skill', {'skill_id': args['skill_id'], 'subgoal': str(args['subgoal'])})
    elif name == 'answer':
        ev = Event('answer', {'text': str(args.get('text', ''))})
    elif name == 'finish':
        ev = Event('finish', {})
    else:
        raise ValueError(f'illegal event {name!r}')
    reasoning = text[:m.start()].strip()
    return reasoning, ev, text[m.start():m.end()]

_TEXT = r'[^"\\\n]{1,300}'

def event_regex(skill_ids: set[str]) -> str:
    events = [r'\{"name": "gui_do", "arguments": \{"subgoal": "' + _TEXT + r'"\}\}',
              r'\{"name": "answer", "arguments": \{"text": "' + _TEXT + r'"\}\}',
              r'\{"name": "finish", "arguments": \{\}\}']
    if skill_ids:
        ids = '|'.join(re.escape(s) for s in sorted(skill_ids))
        events.append(r'\{"name": "invoke_skill", "arguments": \{"skill_id": "(' + ids + r')", "subgoal": "'
                      + _TEXT + r'"\}\}')
    return r'Thought: [^\n<]{1,600}\n<tool_call>\n(' + '|'.join(events) + r')\n</tool_call>'

class Supervisor:
    def __init__(self, base_url: str = 'http://localhost:8000/v1', model: str = 'qwen3.5-9b',
                 temperature: float = 1.0, max_tokens: int = 512, image_side: int = 1280):
        self.client = OpenAI(base_url=base_url, api_key='EMPTY', timeout=300)
        self.model, self.temperature, self.max_tokens, self.image_side = model, temperature, max_tokens, image_side

    def act(self, msgs: list[dict], image: Image.Image, skill_ids: set[str], retries: int = 2):
        last = ''
        for _ in range(retries + 1):
            r = self.client.chat.completions.create(
                model=self.model, messages=to_openai(msgs, image), max_tokens=self.max_tokens,
                temperature=self.temperature,
                extra_body={'structured_outputs': {'regex': event_regex(skill_ids)}})
            last = r.choices[0].message.content or ''
            try:
                reasoning, ev, span = parse_event(last, skill_ids)
                return last, reasoning, ev, span, (r.usage.prompt_tokens, r.usage.completion_tokens)
            except Exception:
                continue
        return last, '', Event('finish', {}), '', (0, 0)
