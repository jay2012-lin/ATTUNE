from __future__ import annotations

import json
import os
import runpy
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

GATED_FAMILIES = ('gui-mobile', 'gui-desktop')
NAV_K = 5
CLAIM_DOMAINS = {'androidworld', 'osworld', 'vwa_shopping', 'mobileworld', 'webarena_reddit',
                 'webarena_shopping_admin'}
DOMAINS = ('androidworld', 'osworld', 'vwa_shopping', 'crafter', 'babaisai')

def make(run: Path, arm: str, k: int) -> Path:
    import prism6_multi as MU
    import prism6_joint as PJ
    from rsigui.domains import family_of
    out = run / 'snapshots' / arm / f'k{k:02d}'
    out.mkdir(parents=True, exist_ok=True)
    fl = MU.ARMS[arm]
    fams = {}
    if 'skill' in fl:
        for d in DOMAINS:
            p = run / 'skills' / arm / d / f'bank_k{k + 1:02d}.json'
            if p.exists():
                fams[family_of(d)] = p.read_text()
    for fam, txt in fams.items():
        (out / f'{fam}.json').write_text(txt)
    st = json.loads((run / 'state.json').read_text())
    cfg = st.get('config') or {}
    lora = (run / 'adapters' / arm / f'iter{k:02d}' / 'policy') if k > 0 else None
    meta = {'run': str(run), 'arm': arm, 'k': k, 'families': sorted(fams), 'gate_all': 'gate_all' in fl,
            'lora': str(lora) if lora else None, **cfg}
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))
    return out

def load_artifact(d: Path):
    from rsigui.baselines import skillrl as S
    from rsigui.domains import family_of
    d = Path(d)
    meta = json.loads((d / 'meta.json').read_text())
    banks = {f: json.loads((d / f'{f}.json').read_text()) for f in meta['families']}
    emb = None
    if any(f in S.EMBEDDING_FAMILIES for f in banks):
        from rsigui.baselines.embed import Embedder
        emb = Embedder(S.EMBED_MODEL, device='cpu', cache=None)
    retr = S.Retriever(emb)
    gate_all = meta.get('gate_all', False)
    loo = os.environ.get('PRISM_LOO')
    nav = {}
    if meta.get('nav'):
        nav = {p.stem: json.loads(p.read_text()) for p in (d / 'nav').glob('*.json')}
    nav_emb = [emb]
    nav_cache: dict = {}

    def nav_text(domain: str, task, fam: str) -> str | None:
        cat = 'site' if fam == 'gui-web' else S.category(domain, task.template, task.goal)
        routes = (nav.get(fam) or {}).get(cat or '', {}).get('routes', [])
        if not routes:
            return None
        if len(routes) > NAV_K:
            if nav_emb[0] is None:
                from rsigui.baselines.embed import Embedder
                nav_emb[0] = Embedder(S.EMBED_MODEL, device='cpu', cache=None)
            key = (fam, cat)
            if key not in nav_cache:
                nav_cache[key] = nav_emb[0].encode([str(r['intent']) for r in routes])
            s = nav_cache[key] @ nav_emb[0].encode([task.goal])[0]
            routes = [routes[i] for i in sorted(range(len(routes)), key=lambda i: -s[i])[:NAV_K]]
        lines = ['### Navigation Map (routes that verifiably worked)']
        lines += [f"- {r['intent']}: {r['path']}" for r in routes]
        return '\n'.join(lines)

    def procedure_for(domain: str, task) -> str | None:
        txt = _procedure_for(domain, task)
        if not nav or (loo and loo == 'none'):
            return txt
        try:
            fam = family_of(domain)
        except KeyError:
            return txt
        if fam not in nav:
            return txt
        nt = nav_text(domain, task, fam)
        if not nt:
            return txt
        return (txt + '\n\n' + nt) if txt else nt

    def _procedure_for(domain: str, task) -> str | None:
        try:
            fam = family_of(domain)
        except KeyError:
            return None
        bank = banks.get(fam)
        if bank is None:
            return None
        if loo and fam in GATED_FAMILIES:
            if loo == 'none':
                return None
            cat = S.category(domain, task.template, task.goal)
            bank = {**bank, 'task_specific_skills': {c: v for c, v in bank['task_specific_skills'].items()
                                                     if c != cat}}
            return S.procedure_text(bank, retr, domain, task)
        if not gate_all and fam in GATED_FAMILIES:
            cat = S.category(domain, task.template, task.goal)
            if cat is None or cat not in bank['task_specific_skills']:
                if meta.get('unseen_general'):
                    return S.procedure_text({**bank, 'task_specific_skills': {}}, retr, domain, task)
                return None
        return S.procedure_text(bank, retr, domain, task)
    return procedure_for

AW_FONT = [0.85, 1.0, 1.15, 1.3]
AW_DENSITY = [360, 420, 480]

def _adb(env, *cmd: str) -> None:
    import subprocess
    from urllib.parse import urlparse
    name = f'rsigui_aw_{urlparse(env.base).port - 15000}'
    subprocess.run(['docker', 'exec', name, 'adb', 'shell', *cmd], timeout=60, capture_output=True, check=True)

def wrap_episodes(dom: str, out: Path) -> None:
    import random
    from rsigui.baselines import collect
    orig = collect.executor_episode
    perturb = os.environ.get('PRISM_PERTURB') == '1'
    stuck = os.environ.get('PRISM_STUCK') == '1' and dom in CLAIM_DOMAINS

    def episode(env, task, executor, cfg, out_dir, procedure=None, model=None):
        key = f'{task.template}:{getattr(task, "seed", "")}'
        e, aw = env, False
        if perturb:
            if dom == 'androidworld':
                rng = random.Random(f'pval:{key}')
                _adb(env, 'settings', 'put', 'system', 'font_scale', str(rng.choice(AW_FONT)))
                _adb(env, 'wm', 'density', str(rng.choice(AW_DENSITY)))
                _adb(env, 'cmd', 'uimode', 'night', 'yes' if rng.random() < 0.5 else 'no')
                aw = True
            else:
                import prism6_multi as MU
                e = MU.PerturbedEnv(env, f'pval:{dom}:{key}')
        if stuck:
            import prism6_l1v3 as L1v3
            e = L1v3.StuckEnv(e, log=str(out / 'stuck.jsonl'), key=key)
        try:
            return orig(e, task, executor, cfg, out_dir, procedure, model)
        finally:
            if aw:
                try:
                    _adb(env, 'settings', 'put', 'system', 'font_scale', '1.0')
                    _adb(env, 'wm', 'density', 'reset')
                    _adb(env, 'cmd', 'uimode', 'night', 'no')
                except Exception as ex:
                    print(f'[perturb] reset failed: {ex!r}'[:200], flush=True)
    collect.executor_episode = episode

def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'make':
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument('cmd')
        ap.add_argument('--run', required=True)
        ap.add_argument('--arm', required=True)
        ap.add_argument('--k', type=int, required=True)
        a = ap.parse_args()
        make(ROOT / a.run, a.arm, a.k)
        return
    assert sys.argv[1] == 'eval', 'usage: prism6_joint_eval.py make|eval ...'
    args = sys.argv[2:]
    mod = types.ModuleType('rsigui.baselines.prism6_joint')
    mod.load_artifact = load_artifact
    sys.modules['rsigui.baselines.prism6_joint'] = mod
    dom = args[args.index('--domain') + 1]
    out = ROOT / args[args.index('--out') + 1]
    out.mkdir(parents=True, exist_ok=True)
    if os.environ.get('PRISM_L1') in ('1', '3'):
        import prism6_l1 as L1v2
        import prism6_l1v3 as L1v3
        L1 = L1v3 if os.environ['PRISM_L1'] == '3' else L1v2
        os.environ.setdefault('PRISM_L1_LOG', str(out / 'l1_checks.jsonl'))
        L1.install(lambda ex: dom in CLAIM_DOMAINS, training=False)
    if os.environ.get('PRISM_PERTURB') == '1' or os.environ.get('PRISM_STUCK') == '1':
        wrap_episodes(dom, out)
    sys.argv = [str(ROOT / 'scripts/eval_method.py'), '--method', 'prism6_joint'] + args
    runpy.run_path(str(ROOT / 'scripts/eval_method.py'), run_name='__main__')

if __name__ == '__main__':
    main()
