from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
OUT = ROOT / 'runs/prism10/fmtaug'
REQ0 = ROOT / 'runs/prism8/final/train/j8_final_s3_iter01.json'
K_VAR = 3

def _num(a):
    m = re.findall(r'-?\$?\d[\d,]*\.?\d*', a or '')
    return m[-1] if m else None

FORMATS = [
    ('When you finish, reply with the answer action holding a JSON object {"kind": "lookup" | "change", "done": true '
     '| false, "result": [the values you found] for a lookup, otherwise null}.',
     lambda k, a: {'kind': 'lookup' if k == 'info' else 'change', 'done': True, 'result': [a] if k == 'info' else None}),
    ('At the end, use the answer action with JSON: {"type": "QUERY" | "ACTION", "outcome": "OK" | "FAILED", '
     '"data": a list of the requested values or null}.',
     lambda k, a: {'type': 'QUERY' if k == 'info' else 'ACTION', 'outcome': 'OK', 'data': [a] if k == 'info' else None}),
    ('Finish with the answer action and a JSON object with the keys "status" ("SUCCESS" or "ERROR") and "answer" '
     '(the requested information, or null if the task only asks you to do something).',
     lambda k, a: {'status': 'SUCCESS', 'answer': a if k == 'info' else None}),
    ('Your final action must be answer, with a JSON object {"request": "read" | "write", "state": "completed" | '
     '"failed", "values": [...] or null}.',
     lambda k, a: {'request': 'read' if k == 'info' else 'write', 'state': 'completed',
                   'values': [a] if k == 'info' else None}),
    ('Report the outcome with the answer action as JSON: {"task_category": "INFORMATION" | "OPERATION", '
     '"result_status": "DONE" | "NOT_POSSIBLE", "payload": the requested values as a list, else null, "note": null}.',
     lambda k, a: {'task_category': 'INFORMATION' if k == 'info' else 'OPERATION', 'result_status': 'DONE',
                   'payload': [a] if k == 'info' else None, 'note': None}),
]

def _insert(text: str, instr: str) -> str | None:
    for mark in ('\nTask progress', '\nCurrent observation'):
        j = text.find(mark)
        if j > 0:
            return text[:j] + '\n' + instr + text[j:]
    return None

def build() -> None:
    from rsigui.baselines.policy_loop import load_records, tool_call
    req = json.loads(REQ0.read_text())
    rng = random.Random('prism10-fmtaug')
    cache, new, n_src = {}, [], 0
    for s in req['samples']:
        ep = s['ep']
        dom = ep.split('/iter01/')[-1].split('/')[0]
        if dom not in ('androidworld', 'osworld', 'vwa_shopping') or s.get('raw') is not None:
            continue
        if ep not in cache:
            cache[ep] = load_records(Path(ep))
        rec = cache[ep][s['i']]
        fn, args = tool_call(rec['raw'])
        if not args or args.get('action') not in ('answer', 'terminate'):
            continue
        if args['action'] == 'terminate' and args.get('status', 'success') != 'success':
            continue
        kind = 'info' if args['action'] == 'answer' else 'action'
        ans = str(args.get('text', '')).strip() if kind == 'info' else None
        thought = rec['raw'].split('<tool_call>')[0]
        thought = thought[:thought.rfind('Action:')].strip() if 'Action:' in thought else thought.strip()
        n_src += 1
        for v, (instr, mk) in enumerate(rng.sample(FORMATS, K_VAR)):
            msgs = json.loads(json.dumps(rec['messages']))
            user = msgs[-1]['content']
            ok = False
            for part in (user if isinstance(user, list) else []):
                if part.get('type') == 'text':
                    t2 = _insert(part['text'], instr)
                    if t2:
                        part['text'], ok = t2, True
                    break
            if not ok:
                continue
            reply = json.dumps(mk(kind, ans), ensure_ascii=False)
            raw = (f'{thought}\nAction: Report the result in the format the task asks for.\n<tool_call>\n'
                   + json.dumps({'name': fn, 'arguments': {'action': 'answer', 'text': reply}}, ensure_ascii=False)
                   + '\n</tool_call>')
            d = OUT / 'eps' / f'{Path(ep).name}_{s["i"]}_v{v}'
            d.mkdir(parents=True, exist_ok=True)
            img = d / Path(rec['image']).name
            if not img.exists():
                os.symlink(Path(ep) / rec['image'], img)
            (d / 'steps.jsonl').write_text(json.dumps({'i': 0, 'messages': msgs, 'image': img.name, 'raw': raw,
                                                       'finish': 'stop'}, ensure_ascii=False) + '\n')
            new.append({**{k: v_ for k, v_ in s.items() if k not in ('ep', 'i')}, 'ep': str(d), 'i': 0})
    out = {**req, 'samples': req['samples'] + new, 'out': str(OUT / 'adapter')}
    (OUT / 'req.json').write_text(json.dumps(out))
    print(f'{n_src} completion steps -> {len(new)} format samples; request {len(out["samples"])} samples')
    print(open(OUT / 'eps' / Path(new[0]['ep']).name / 'steps.jsonl').read()[-900:])

def train(gpus: str) -> None:
    import kto_worker
    r = kto_worker.launch(OUT / 'req.json', gpus)
    print(json.dumps({k: v for k, v in r.items() if k != 'grad_norms'}))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build', 'train'])
    ap.add_argument('--gpus', default='6,7')
    a = ap.parse_args()
    build() if a.cmd == 'build' else train(a.gpus)

if __name__ == '__main__':
    main()
