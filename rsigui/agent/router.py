from __future__ import annotations

import json
import re
from dataclasses import dataclass

from openai import OpenAI
from PIL import Image

from rsigui.agent.supervisor import Event, to_openai
from rsigui.domains import DOMAINS, family_of
from rsigui.skills.library import visible

SYSTEM = """You are the Supervisor of {agent}. A GUI executor carries out the whole task {where};
you decide which procedure it follows, and when to stop.

# Events
- run(skill_id): the executor works on the task, continuing from the current screen, following the procedure
  of skill `skill_id`; use "none" to let it work without a procedure.
- finish(): stop; the task will be checked.
{skills}
# Output format
Thought: one or two sentences.
<tool_call>
{{"name": <event name>, "arguments": <arguments as a JSON object>}}
</tool_call>

Rules: emit exactly one event. Call finish() when the screen shows the task is done or nothing more can be
done; otherwise run the executor again, possibly with a procedure that fits the remaining problem."""

STATE = """Task: {goal}
Turn {turn} of {max_turns}. Executor step budget left: {budget}.
Executor runs so far:
{runs}
Current screen: {ctx} = {app}"""

def domain_skills(library, domain: str = 'androidworld') -> list:
    fam = family_of(domain)
    return [s for s in visible(library) if fam in s.families]

def skills_block(library, domain: str = 'androidworld') -> str:
    vis = domain_skills(library, domain)
    if not vis:
        return '\n# Available skills\n(none yet: use run with skill_id "none")\n'
    lines = ['\n# Available skills (skill_id: what it does)', '- none: no procedure']
    lines += [f'- {s.skill_id}: {s.description}' for s in vis]
    return '\n'.join(lines) + '\n'

def legal_events(library, allow_finish: bool = True, domain: str = 'androidworld') -> list[Event]:
    return [Event('run', {'skill_id': 'none'})] + \
        [Event('run', {'skill_id': s.skill_id}) for s in domain_skills(library, domain)] + \
        ([Event('finish', {})] if allow_finish else [])

def span(ev: Event) -> str:
    return '<tool_call>\n' + json.dumps({'name': ev.name, 'arguments': ev.args}) + '\n</tool_call>'

def legal_spans(library, allow_finish: bool = True, domain: str = 'androidworld') -> list[str]:
    return [span(e) for e in legal_events(library, allow_finish, domain)]

def route_regex(library, allow_finish: bool = True, domain: str = 'androidworld') -> str:
    alts = '|'.join(re.escape(s) for s in legal_spans(library, allow_finish, domain))
    return r'Thought: [^\n<]{1,400}\n(' + alts + r')'

def runs_block(runs: list[dict]) -> str:
    if not runs:
        return '(none)'
    return '\n'.join(f"{i}. run({r['skill_id']}) -> status={r['status']}, steps={r['n_steps']}"
                     + (f", answer=\"{r['answer']}\"" if r.get('answer') else '')
                     + (f". Last actions: {r['tail']}" if r.get('tail') else '')
                     for i, r in enumerate(runs, 1))

def render_messages(goal, library, runs, screen, turn, max_turns, budget, domain: str = 'androidworld'):
    d = DOMAINS[domain]
    system = SYSTEM.format(agent=d.agent, where=d.where, skills=skills_block(library, domain))
    user = STATE.format(goal=goal, turn=turn, max_turns=max_turns, budget=budget, runs=runs_block(runs),
                        ctx=d.context, app=screen.package() or 'unknown')
    return [{'role': 'system', 'content': system},
            {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': user}]}]

@dataclass
class RouterChoice:
    raw: str
    reasoning: str
    event: Event
    span: str
    usage: tuple

class Router:
    def __init__(self, base_url='http://localhost:8002/v1', model='qwen3.5-9b', temperature=1.0, max_tokens=256):
        self.client = OpenAI(base_url=base_url, api_key='EMPTY', timeout=300)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens

    def act(self, msgs, image: Image.Image, library, allow_finish: bool = True,
            domain: str = 'androidworld', sampling: dict | None = None, seed: int | None = None) -> RouterChoice:
        from rsigui.sampling import request_kwargs
        kw, extra = request_kwargs(sampling or {'temperature': self.temperature, 'top_p': 1.0})
        spans = legal_spans(library, allow_finish, domain)
        events = legal_events(library, allow_finish, domain)
        for attempt in range(3):
            r = self.client.chat.completions.create(
                model=self.model, messages=to_openai(msgs, image), max_tokens=self.max_tokens, **kw,
                seed=None if seed is None else seed + attempt,
                extra_body={'structured_outputs': {'regex': route_regex(library, allow_finish, domain)}, **extra})
            raw = r.choices[0].message.content or ''
            for ev, sp in zip(events, spans):
                if raw.endswith(sp):
                    return RouterChoice(raw, raw[:-len(sp)].strip(), ev, sp,
                                        (r.usage.prompt_tokens, r.usage.completion_tokens))
        ev = events[-1]
        return RouterChoice('Thought: fallback.\n' + span(ev), 'Thought: fallback.', ev, span(ev), (0, 0))
