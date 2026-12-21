from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path

from PIL import Image

TAU = float(os.environ.get('PRISM_L1_TAU', '0.5'))
CHECK_W = 0.2
NOTE = ('Your own check of the current screen says the task is NOT complete yet. Do not stop now: look at the screen, '
        'find what is still missing or wrong for the goal (fields, saved state, the answer), and continue the task.')
_lock = threading.Lock()

def _b64(img: Image.Image) -> str:
    import base64
    import io
    b = io.BytesIO()
    img.save(b, format='PNG')
    return base64.b64encode(b.getvalue()).decode()

def ask(executor, env, goal: str, answer: str | None, sample: bool) -> tuple[float, str]:
    from rsigui.certo.verifier import SELF_Q, SELF_WHERE
    img = env.screen(with_elements=False).image.convert('RGB')
    img.thumbnail((768, 768))
    dom = getattr(env, 'domain', 'androidworld')
    ans = f'The agent submitted this answer: {str(answer)[:300]}\n' if answer else ''
    q = SELF_Q.format(where=SELF_WHERE.get(dom, 'GUI'), goal=goal[:600], ans=ans)
    msgs = [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + _b64(img)}},
                                         {'type': 'text', 'text': q}]}]
    r = executor.client.chat.completions.create(
        model=executor.model, messages=msgs, max_tokens=1, temperature=1.0 if sample else 0.0, logprobs=True,
        top_logprobs=20, extra_body={'chat_template_kwargs': {'enable_thinking': False}})
    c = r.choices[0]
    p = None
    try:
        top = c.logprobs.content[0].top_logprobs
        py = sum(math.exp(t.logprob) for t in top if t.token.strip().lower() == 'yes')
        pn = sum(math.exp(t.logprob) for t in top if t.token.strip().lower() == 'no')
        p = py / (py + pn) if py + pn > 0 else None
    except (AttributeError, IndexError, TypeError):
        pass
    said = 'yes' if (c.message.content or '').strip().lower().startswith('yes') else 'no'
    return (p if p is not None else (0.95 if said == 'yes' else 0.05)), said

def install(should, training: bool) -> None:
    from rsigui.agent import executor as X
    if getattr(X.GUIExecutor.run, '_l1', False):
        return
    orig = X.GUIExecutor.run

    def run(self, env, goal, max_steps, procedure=None, skill_id=None, prior=None, sampling=None, seed_key=None):
        rep = orig(self, env, goal, max_steps, procedure, skill_id, prior, sampling, seed_key)
        if not (rep.status == 'success' or rep.answer is not None) or not should(self):
            return rep
        loc = getattr(self, '_local', None)
        rec_dir, rec_i = (getattr(loc, 'dir', None), getattr(loc, 'i', 0)) if loc is not None else (None, 0)
        try:
            if rec_dir is not None:
                (rec_dir / 'check').mkdir(exist_ok=True)
                loc.dir, loc.i = rec_dir / 'check', 0
            p, said = ask(self, env, goal, rep.answer, sample=training)
        except Exception as e:
            print(f'[l1] check failed: {e!r}'[:200], flush=True)
            return rep
        finally:
            if rec_dir is not None:
                loc.dir, loc.i = rec_dir, rec_i
        cont = (said == 'no') if training else (p < TAU)
        left = max_steps - len(rep.steps)
        row = {'goal': goal[:200], 'seed_key': seed_key, 'p_yes': round(p, 4), 'said': said, 'steps': len(rep.steps),
               'left': left, 'answer': rep.answer, 'continued': bool(cont and left > 0)}
        if cont and left > 0:
            hist = list(prior or []) + [st.summary for st in rep.steps]
            proc = ((procedure.strip() + '\n') if procedure else '') + NOTE
            rep2 = orig(self, env, goal, left, proc, skill_id, hist, sampling, seed_key)
            rep.steps += rep2.steps
            rep.status = rep2.status
            rep.answer = rep2.answer if rep2.answer is not None else rep.answer
            rep.tokens_in += rep2.tokens_in
            rep.tokens_out += rep2.tokens_out
            rep.wall_sec += rep2.wall_sec
            row.update(after_status=rep.status, after_steps=len(rep.steps))
        if rec_dir is not None:
            (rec_dir / 'check' / 'check.json').write_text(json.dumps(row))
        elif os.environ.get('PRISM_L1_LOG'):
            with _lock, open(os.environ['PRISM_L1_LOG'], 'a') as f:
                f.write(json.dumps(row) + '\n')
        return rep
    run._l1 = True
    X.GUIExecutor.run = run

def check_samples(ep_dirs: list[Path], domain: str, n_mb: int, seed: str) -> tuple[list[dict], dict]:
    import random

    from rsigui.domains import success
    rows = []
    for ep in ep_dirs:
        c, t = Path(ep) / 'check' / 'check.json', Path(ep) / 'traj.json'
        if not (c.exists() and t.exists() and (Path(ep) / 'check' / 'steps.jsonl').exists()):
            continue
        y = success(domain, float(json.loads(t.read_text())['reward']))
        said = json.loads(c.read_text())['said']
        rows.append((Path(ep) / 'check', 1.0 if (said == 'yes') == bool(y) else -1.0, bool(y), said))
    if not rows:
        return [], {'check_samples': 0}
    mu = sum(r for _, r, _, _ in rows) / len(rows)
    sd = math.sqrt(sum((r - mu) ** 2 for _, r, _, _ in rows) / len(rows)) or 1.0
    rng = random.Random(seed)
    out = [{'ep': str(d), 'i': 0, 'adv': CHECK_W * (r - mu) / sd, 'w': 1.0, 'mb': rng.randrange(max(1, n_mb))}
           for d, r, _, _ in rows]
    false_claims = [s for _, _, y, s in rows if not y]
    return out, {'check_samples': len(rows), 'check_acc': round(sum(r > 0 for _, r, _, _ in rows) / len(rows), 4),
                 'check_no_on_false_claims': round(sum(s == 'no' for s in false_claims) / max(1, len(false_claims)), 4)}
