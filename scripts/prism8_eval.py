from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

HAND_HEAD = '## Takeover note'
HAND_NOTE = ('Another agent already worked on this task (its steps are listed as the task progress) and declared it '
             'complete, but a check of the current screen says the task is NOT complete. Inspect the current screen, '
             'find what is still missing or wrong, fix exactly that, and only then finish the task.')
CLAIM_DOMAINS = {'androidworld', 'osworld', 'vwa_shopping', 'mobileworld', 'webarena_reddit', 'webarena_shopping_admin'}
DEV = ROOT / os.environ.get('PRISM8_DEV', 'splits/prism8_dev.json')
_lock = threading.Lock()

def install_l1(dom: str, tau: float, log: Path) -> None:
    import prism6_l1v3 as L1v3
    from rsigui.agent import executor as X
    orig = X.GUIExecutor.run

    def run(self, env, goal, max_steps, procedure=None, skill_id=None, prior=None, sampling=None, seed_key=None):
        rep = orig(self, env, goal, max_steps, procedure, skill_id, prior, sampling, seed_key)
        if dom not in CLAIM_DOMAINS or not (rep.status == 'success' or rep.answer is not None):
            return rep
        left = max_steps - len(rep.steps)
        try:
            p, said = L1v3.ask(self, env, goal, rep.answer, sample=False)
        except Exception as e:
            print(f'[l1] check failed: {e!r}'[:200], flush=True)
            return rep
        row = {'seed_key': seed_key, 'domain': dom, 'p_yes': round(p, 4), 'steps': len(rep.steps), 'left': left,
               'answer': rep.answer, 'tau': tau, 'continued': False}
        if p < tau and left > 0:
            hist = list(prior or []) + [s.summary for s in rep.steps]
            proc = ((procedure.strip() + '\n\n') if procedure else '') + HAND_HEAD + '\n' + HAND_NOTE
            rep2 = orig(self, env, goal, left, proc, skill_id, hist, sampling, seed_key)
            rep.steps += rep2.steps
            rep.status = rep2.status
            rep.answer = rep2.answer if rep2.answer is not None else rep.answer
            rep.tokens_in += rep2.tokens_in
            rep.tokens_out += rep2.tokens_out
            rep.wall_sec += rep2.wall_sec
            row.update(continued=True, after_status=rep.status, after_steps=len(rep.steps))
        with _lock, open(log, 'a') as f:
            f.write(json.dumps(row) + '\n')
        return rep
    X.GUIExecutor.run = run

def install_dev() -> None:
    from rsigui import runtime
    items = json.loads(DEV.read_text())
    orig = runtime.build

    def build(domain, *a, **k):
        rt = orig(domain, *a, **k)
        f = rt.split_items

        def split_items(name):
            return [tuple(x) for x in items[domain]] if name == 'dev' else f(name)
        rt.split_items = split_items
        return rt
    runtime.build = build

def main():
    args = sys.argv[1:]
    dom = args[args.index('--domain') + 1]
    out = ROOT / args[args.index('--out') + 1]
    out.mkdir(parents=True, exist_ok=True)
    tau = float(os.environ.get('PRISM8_L1_TAU', '0') or 0)
    install_l1(dom, tau, out / 'l1_checks.jsonl')
    if args[args.index('--split') + 1] == 'dev':
        install_dev()
    if os.environ.get('PRISM10_NOREPEAT') == '1':
        import prism10_norepeat
        prism10_norepeat.install(log=out / 'norepeat.jsonl')
    import prism6_joint_eval as JE
    sys.argv = [str(ROOT / 'scripts/prism6_joint_eval.py'), 'eval'] + args
    os.environ.pop('PRISM_L1', None)
    JE.main()

if __name__ == '__main__':
    main()
