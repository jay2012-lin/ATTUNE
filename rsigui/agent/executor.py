from __future__ import annotations

import base64
import io
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from openai import OpenAI
from PIL import Image

from rsigui import actor as _actor

MOBILE_USE = {
    "type": "function", "function": {
        "name": "mobile_use",
        "description": "Use a touchscreen to interact with a mobile device.\n* The screen's resolution is 999x999.\n"
                       "* Click buttons and icons at the centre of the element.",
        "parameters": {"type": "object", "required": ["action"], "properties": {
            "action": {"type": "string", "enum": ["click", "long_press", "swipe", "type", "answer",
                                                  "system_button", "wait", "terminate"],
                       "description": "click/long_press: (x, y); swipe: from coordinate to coordinate2; "
                                      "type: text into the focused field; answer: report information asked "
                                      "for; system_button: Back/Home/Enter; terminate: end the sub-task."},
            "coordinate": {"type": "array"}, "coordinate2": {"type": "array"},
            "text": {"type": "string"}, "time": {"type": "number"},
            "button": {"type": "string", "enum": ["Back", "Home", "Menu", "Enter"]},
            "status": {"type": "string", "enum": ["success", "failure"]}}}}}

SYSTEM = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tool}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>

# Response format

Response format for every step:
1) Thought: one concise sentence explaining the next move.
2) Action: a short imperative describing what to do.
3) A single <tool_call>...</tool_call> block.

Rules:
- Output exactly in the order: Thought, Action, <tool_call>.
- When the sub-task is done (or impossible), use action=terminate with status success or failure.
{procedure}"""

USER = """The sub-task: {goal}
Task progress (operations you have already done in this sub-task): {steps}"""

@dataclass
class ActionSpace:
    name: str
    tool: dict
    to_action: Callable[[dict, int, int], dict | None]
    preamble: str = ''
    answer_ends: bool = False

def _b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()

def downscale(img: Image.Image, max_side: int = 1280) -> Image.Image:
    w, h = img.size
    s = max_side / max(w, h)
    return img if s >= 1 else img.resize((round(w * s), round(h * s)), Image.BILINEAR)

class ExecutorUnreachable(RuntimeError):
    pass

CONNECTION_STRIKES = 3

def check_server(rep, e: Exception) -> None:
    import openai
    if not isinstance(e, openai.APIConnectionError):
        return
    tail = rep.steps[-CONNECTION_STRIKES:]
    if len(tail) == CONNECTION_STRIKES and all((s.error or '').startswith(('Connection error', 'Request timed out'))
                                               for s in tail):
        raise ExecutorUnreachable(f'model server unreachable: {str(e)[:120]}')

def parse_tool_call(text: str) -> tuple[str, str, dict]:
    m = re.search(r'<tool_call>\s*(\{.*\})\s*</tool_call>', text, re.S)
    if not m:
        raise ValueError('no <tool_call>')
    call = json.loads(m.group(1))
    thought = (re.search(r'Thought:\s*(.*?)(?:\n|Action:)', text, re.S) or [None, ''])[1].strip()
    summary = (re.search(r'Action:\s*(.*?)(?:\n|<tool_call>)', text, re.S) or [None, ''])[1].strip().strip('"')
    args = call.get('arguments', {}) if isinstance(call, dict) else None
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = None
    if not isinstance(args, dict):
        raise ValueError(f'tool-call arguments are not an object: {str(args)[:80]!r}')
    return thought, summary, args

def to_aw_action(args: dict, width: int, height: int) -> dict | None:
    a = args.get('action')

    def xy(key):
        c = args.get(key) or []
        if len(c) == 4:
            c = [(c[0] + c[2]) / 2, (c[1] + c[3]) / 2]
        return round(float(c[0]) / 999 * width), round(float(c[1]) / 999 * height)

    if a in ('click', 'long_press'):
        x, y = xy('coordinate')
        return {'action_type': a, 'x': x, 'y': y}
    if a == 'type':
        return {'action_type': 'input_text', 'text': args.get('text', '')}
    if a == 'swipe':
        (x1, y1), (x2, y2) = xy('coordinate'), xy('coordinate2')
        dx, dy = x2 - x1, y2 - y1
        d = ('left' if dx > 0 else 'right') if abs(dx) > abs(dy) else ('up' if dy > 0 else 'down')
        return {'action_type': 'scroll', 'direction': d}
    if a == 'system_button':
        b = args.get('button')
        return {'action_type': {'Back': 'navigate_back', 'Home': 'navigate_home',
                                'Enter': 'keyboard_enter'}.get(b, 'wait')}
    if a == 'wait':
        return {'action_type': 'wait'}
    if a == 'answer':
        return {'action_type': 'answer', 'text': args.get('text', '')}
    return None

MOBILE = ActionSpace('mobile_use', MOBILE_USE, to_aw_action)

@dataclass
class ExecutorStep:
    thought: str
    summary: str
    args: dict | None
    error: str | None = None
    sec: float = 0.0

@dataclass
class ExecutorReport:
    goal: str
    skill_id: str | None
    status: str
    steps: list[ExecutorStep] = field(default_factory=list)
    answer: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    wall_sec: float = 0.0

    def text(self, max_steps: int = 12) -> str:
        acts = '; '.join(s.summary or (s.args or {}).get('action', '?') for s in self.steps[-max_steps:])
        out = f'status={self.status}, steps={len(self.steps)}'
        if self.answer:
            out += f', answer="{self.answer}"'
        return out + (f'. Actions: {acts}' if acts else '')

    def to_json(self) -> dict:
        return {'goal': self.goal, 'skill_id': self.skill_id, 'status': self.status, 'answer': self.answer,
                'n_steps': len(self.steps), 'tokens_in': self.tokens_in, 'tokens_out': self.tokens_out,
                'wall_sec': round(self.wall_sec, 1),
                'steps': [{'thought': s.thought, 'summary': s.summary, 'args': s.args, 'error': s.error,
                           'sec': round(s.sec, 2)} for s in self.steps]}

class GUIExecutor:
    def __init__(self, base_url: str = _actor.EXECUTOR_URL, model: str = _actor.NAME,
                 max_tokens: int = 512, temperature: float = 0.0, settle_sec: float = 1.0,
                 image_side: int = 1280, action_space: ActionSpace = MOBILE, history_window: int | None = None):
        self.client = OpenAI(base_url=base_url, api_key='EMPTY', timeout=300)
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature
        self.settle_sec, self.image_side = settle_sec, image_side
        self.space, self.history_window = action_space, history_window

    def run(self, env, goal: str, max_steps: int, procedure: str | None = None,
            skill_id: str | None = None, prior: list[str] | None = None, sampling: dict | None = None,
            seed_key: str | None = None) -> ExecutorReport:
        from rsigui.sampling import request_kwargs, seed_for
        kw, extra = request_kwargs(sampling or {'temperature': self.temperature, 'top_p': 1.0})
        proc = '' if not procedure else f'\n# Procedure to follow for this sub-task\n{procedure.strip()}\n'
        system = SYSTEM.format(tool=json.dumps(self.space.tool), procedure=proc)
        if self.space.preamble:
            system = self.space.preamble.strip() + '\n\n' + system
        rep = ExecutorReport(goal=goal, skill_id=skill_id, status='budget')
        t0 = time.time()
        for _ in range(max_steps):
            ts = time.time()
            scr = env.screen(with_elements=False)
            shot = scr.image
            hist = list(prior or []) + [s.summary for s in rep.steps]
            first = 0
            if self.history_window is not None and len(hist) > self.history_window:
                first = len(hist) - self.history_window
            done = ', '.join(f'Step {first + i + 1}: {x}' for i, x in enumerate(hist[first:])) or 'none'
            user = USER.format(goal=goal, steps=done)
            if scr.text:
                user += '\nCurrent observation:\n' + scr.text
            msgs = [{'role': 'system', 'content': system},
                    {'role': 'user', 'content': [
                        {'type': 'text', 'text': user},
                        {'type': 'image_url',
                         'image_url': {'url': 'data:image/png;base64,' + _b64(downscale(shot, self.image_side))}}]}]
            try:
                seed = None if seed_key is None else seed_for(seed_key, 'exec', len(prior or []) + len(rep.steps))
                r = self.client.chat.completions.create(
                    model=self.model, messages=msgs, max_tokens=self.max_tokens, seed=seed, **kw,
                    extra_body={'chat_template_kwargs': {'enable_thinking': False}, **extra})
                rep.tokens_in += r.usage.prompt_tokens
                rep.tokens_out += r.usage.completion_tokens
                thought, summary, args = parse_tool_call(r.choices[0].message.content or '')
            except Exception as e:
                rep.steps.append(ExecutorStep('', '', None, error=str(e)[:200], sec=time.time() - ts))
                check_server(rep, e)
                continue
            if args.get('action') == 'answer' and not str(args.get('text') or '').strip():
                rest = {k: v for k, v in args.items() if k not in ('action', 'text')}
                if rest:
                    args = {'action': 'answer', 'text': json.dumps(rest, ensure_ascii=False)}
            step = ExecutorStep(thought, summary, args)
            rep.steps.append(step)
            if args.get('action') == 'terminate':
                rep.status = 'success' if args.get('status', 'success') == 'success' else 'failure'
                try:
                    act = self.space.to_action(args, *shot.size)
                    if act is not None:
                        env.act(act)
                except Exception as e:
                    step.error = str(e)[:200]
                step.sec = time.time() - ts
                break
            try:
                act = self.space.to_action(args, *shot.size)
            except Exception as e:
                step.error = f'bad action: {str(e)[:150]}'
                step.sec = time.time() - ts
                continue
            if args.get('action') == 'answer':
                rep.answer = args.get('text', '')
            try:
                if act is not None:
                    env.act(act)
            except Exception as e:
                step.error = str(e)[:200]
            time.sleep(self.settle_sec)
            step.sec = time.time() - ts
            if args.get('action') == 'answer' and self.space.answer_ends:
                rep.status = 'success'
                break
            if getattr(env, 'done', False):
                rep.status = 'env_done'
                break
        rep.wall_sec = time.time() - t0
        if rep.steps and all(s.error for s in rep.steps):
            rep.status = 'error'
        return rep
