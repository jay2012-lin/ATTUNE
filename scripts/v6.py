from __future__ import annotations

import os

os.environ.setdefault('VERITAS_DIR', 'runs/veritas6')

import argparse
import collections
import json
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import prism13_pilot as P
import veritas as VT

import v5 as B

V6 = ROOT / os.environ['VERITAS_DIR']
assert B.V5 == V6, (B.V5, V6)
VT.V = V6
P.OUT = V6
VT.PILOT_ARMS = ()
DOMS = VT.DOMS
GUI = B.GUI
GAMES = B.GAMES
NEW = {1: 240, 2: 150, 3: 120, 4: 90}
if os.environ.get('V6_ONESHOT'):
    NEW = {1: 600, 2: 0, 3: 0, 4: 0}
REPLAY_FRAC = 0.4
COLD = VT.COLD
M4B = B.M4B
if os.environ.get('V6_ACTOR') == '9b':
    COLD = VT.COLD = B.COLD = ROOT / 'runs/baselines_rsi/skillmaster/adapters/sft_review/policy'
    M4B = B.M4B = os.path.join(os.environ.get('MODEL_DIR', 'models'), 'Qwen3.5-9B')
HOLD_AW = ('Expense', 'SimpleSms', 'Notes')
HOLD_OSW = 'thunderbird'
OODVAL = ROOT / 'splits/v6_oodval.json'
SEEDS = (('a', 1800), ('b', 1801), ('c', 1802))
NOTEA = bool(os.environ.get('V6_NOTEACHER'))

def cum(r: int) -> int:
    return sum(NEW[k] for k in range(1, r + 1))

def held(d: str, tp) -> bool:
    return (d == 'androidworld' and str(tp).startswith(HOLD_AW)) or (d == 'osworld' and HOLD_OSW in str(tp))

SELF_SKILL = {'title': 'Verify completion before ending the task', 'skill_id': 'v6_selfcheck',
              'principle': P.SELF_CHECK.split('\n', 1)[1].replace('\n', ' '),
              'when_to_apply': 'Every time you are about to terminate with status success or give the final answer.'}

def post_lib(lib: Path) -> None:
    meta = json.loads((lib / 'meta.json').read_text())
    fams = list(meta.get('families') or [])
    for fam in ('gui-mobile', 'gui-desktop', 'gui-web'):
        f = lib / f'{fam}.json'
        b = json.loads(f.read_text()) if f.exists() else {
            'family': fam, 'general_skills': [], 'task_specific_skills': {}, 'common_mistakes': [], 'metadata': {}}
        if not any(g.get('skill_id') == 'v6_selfcheck' for g in b['general_skills']):
            b['general_skills'].append(dict(SELF_SKILL))
        f.write_text(json.dumps(b, indent=1))
        if fam not in fams:
            fams.append(fam)
    meta.update(families=fams, unseen_general=True)
    (lib / 'meta.json').write_text(json.dumps(meta, indent=1))

def init() -> None:
    V6.mkdir(parents=True, exist_ok=True)
    (V6 / 'adapters').mkdir(exist_ok=True)
    lib0 = V6 / 'lib0f'
    if not lib0.exists():
        shutil.copytree(ROOT / 'runs/veritas/lib_empty', lib0)
        post_lib(lib0)
    if not OODVAL.exists():
        from rsigui.envs import games, osworld as O, web
        rng = random.Random('v6-oodval')
        aw = json.loads((ROOT / 'splits/androidworld.json').read_text())
        dev = json.loads((ROOT / 'splits/prism8_dev.json').read_text())
        out = {}
        out['androidworld'] = sorted({(x['template'], x['seed']) for x in aw['val'] if held('androidworld', x['template'])}
                                     | {tuple(x) for x in dev['androidworld'] if held('androidworld', x[0])})
        od = [tuple(x) for x in dev['osworld'] if held('osworld', x[0])]
        rest = sorted(set(O.split_items('generated')) - set(od))
        rest = [x for x in rest if held('osworld', x[0])]
        out['osworld'] = sorted(od) + rng.sample(rest, max(0, 50 - len(od)))
        wd = json.loads(web.WAV_DATASET.read_text())
        ws = json.loads((ROOT / 'splits/web.json').read_text())
        for site, dom in (('reddit', 'webarena_reddit'), ('shopping_admin', 'webarena_shopping_admin')):
            test = {x['task_id'] for x in ws['ood_test'][site]}
            pool = sorted(t['task_id'] for t in wd if t.get('sites') == [site] and t['task_id'] not in test)
            out[dom] = [(f'webarena/{i}', 0) for i in sorted(rng.sample(pool, 30))]
        envs = sorted({e for e, _ in games.split_items('ood_test', 'minihack')})
        out['minihack'] = [(e, 2_000_000_000 + k) for e in envs for k in range(4)]
        OODVAL.write_text(json.dumps({d: [list(x) for x in v] for d, v in out.items()}, indent=0))
        print('oodval', {d: len(v) for d, v in out.items()}, flush=True)
    print('init ok', flush=True)

def ledger() -> dict:
    tot = {d: B.count(d) for d in DOMS}
    for arm in sorted((V6 / 'eps').iterdir()) if (V6 / 'eps').exists() else []:
        print(f'{arm.name:6s} ' + ' '.join(f'{d[:5]} {len(list((arm / d).glob("*/traj.json"))):4d}' for d in DOMS))
    print('TOTAL  ' + ' '.join(f'{d[:5]} {tot[d]:4d}' for d in DOMS) + f'   (budget {cum(4)})', flush=True)
    return tot

def _res(arm: str, d: str, tp, s, g: int = 0):
    tj = P.ep_dir(arm, d, tp, s, g) / 'traj.json'
    return float(json.loads(tj.read_text())['reward']) if tj.exists() else None

def _replay(r: int, d: str, k: int, rng: random.Random) -> list:
    seen = collections.Counter()
    solved = set()
    claim_eps = set()
    for q in range(1, r):
        p = V6 / 'claims' / f'r{q}.json'
        if p.exists():
            claim_eps |= {x['ep'] for x in json.loads(p.read_text())['neg']}
    cand = {}
    for q in range(1, r):
        for tp, s in json.loads((V6 / f'tasks_r{q}.json').read_text())[d]:
            key = (str(tp), s)
            rs = _res(f'vs{q}', d, tp, s)
            if rs is None:
                continue
            seen[key] += 1
            if VT.ok(d, rs):
                solved.add(key)
                continue
            t_ok = any((x := _res(f'vt{q}', d, tp, s, g)) is not None and VT.ok(d, x) for g in (0, 1))
            pri = 1 if t_ok else (2 if str(P.ep_dir(f'vs{q}', d, tp, s, 0)) in claim_eps else 3)
            cand[key] = (min(pri, cand.get(key, (9, None))[0]), [tp, s])
    pool = [(pri, rng.random(), x) for key, (pri, x) in cand.items() if key not in solved and seen[key] <= 2]
    pool.sort(key=lambda z: (z[0], z[1]))
    out = [x for _, _, x in pool[:k]]
    print(f'{d}: replay {len(out)} / {len(pool)} candidates; priorities '
          f'{collections.Counter(p for p, _, _ in pool[:k])}', flush=True)
    return out

def tasks(r: int) -> None:
    from rsigui import runtime
    p = V6 / f'tasks_r{r}.json'
    if p.exists():
        print('exists', p)
        return
    dev = {d: {tuple(x) for x in v} for d, v in json.loads((ROOT / 'splits/prism8_dev.json').read_text()).items()}
    ood = {d: {tuple(x) for x in v} for d, v in json.loads(OODVAL.read_text()).items()}
    used = collections.defaultdict(set)
    for q in range(1, r):
        for d, v in json.loads((V6 / f'tasks_r{q}.json').read_text()).items():
            used[d] |= {(str(a), b) for a, b in v}
    out = {}
    for d in DOMS:
        rng = random.Random(f'v6-r{r}:{d}')
        n = NEW[r] if NOTEA else NEW[r] // 2
        rep = _replay(r, d, int(round(REPLAY_FRAC * n)), rng) if r > 1 else []
        rt = runtime.build(d, 1, VT.ENV_S[d][1], 'http://localhost:8040/v1')
        bad = dev.get(d, set()) | ood.get(d, set()) | {tuple(x) for x in rt.split_items('val')}
        groups = collections.defaultdict(list)
        seen = set()
        for _ in range(20000):
            k = tuple(rt.sample_train(rng))
            if k in seen or k in bad or (str(k[0]), k[1]) in used[d] or held(d, k[0]):
                continue
            seen.add(k)
            groups[str(k[0]) if d != 'crafter' else 'all'].append(list(k))
            if len(seen) >= 6 * n:
                break
        keys = list(groups)
        rng.shuffle(keys)
        fresh, i = [], 0
        while len(fresh) < n - len(rep) and any(groups.values()):
            g = groups[keys[i % len(keys)]]
            if g:
                fresh.append(g.pop(0))
            i += 1
        out[d] = rep + fresh
        print(f'{d}: {len(out[d])} tasks ({len(rep)} replay, {len(fresh)} fresh over {len(keys)} templates)', flush=True)
    p.write_text(json.dumps(out, indent=0))

def student(r: int, url: str) -> None:
    P.T_MODEL = f'v6-s{r - 1}'
    envs = dict(VT.ENV_S)
    if NOTEA:
        envs = {d: (VT.ENV_S[d][0] + VT.ENV_T[d][0], VT.ENV_S[d][1]) for d in envs}
        assert all(VT.ENV_T[d][1] == VT.ENV_S[d][1] + VT.ENV_S[d][0] for d in envs)
    P.collect_arm(url, f'vs{r}', list(DOMS), 1, envs, 0, V6 / f'lib{r - 1}f', f'tasks_r{r}.json')
    (V6 / f'STUDENT_DONE_r{r}').write_text(str(time.time()))

def teacher(r: int, url: str, think_baba: int) -> None:
    B.PER_ROUND = cum(r) / r
    B.teacher(r, url, think_baba)

def para(r: int, url: str) -> None:
    import requests
    from concurrent.futures import ThreadPoolExecutor
    goals = set()
    for arm in (f'vs{r}', f'vt{r}'):
        for tj in (V6 / 'eps' / arm).glob('*/*/traj.json'):
            t = json.loads(tj.read_text())
            if t['domain'] in GUI and VT.ok(t['domain'], float(t['reward'])) and t.get('goal'):
                goals.add(t['goal'])

    def one(g):
        for _ in range(3):
            try:
                q = requests.post(f'{url}/chat/completions', timeout=600, json={
                    'model': 'qwen3.8-27b-author', 'max_tokens': 400, 'temperature': 0.7,
                    'chat_template_kwargs': {'enable_thinking': False},
                    'messages': [{'role': 'user', 'content':
                                  'Rewrite this task instruction for a GUI agent with different wording and sentence '
                                  'structure. Keep EVERY name, number, date, quoted string, file name and requirement '
                                  'exactly; do not add or drop anything. Output only the rewritten instruction.\n\n'
                                  f'Instruction: {g}'}]})
                q.raise_for_status()
                t = (q.json()['choices'][0]['message'].get('content') or '').strip()
                return g, t if t and t != g else None
            except Exception as e:
                print('para error', str(e)[:120], flush=True)
                time.sleep(20)
        return g, None
    with ThreadPoolExecutor(32) as pool:
        res = {g: t for g, t in pool.map(one, sorted(goals)) if t}
    (V6 / 'para').mkdir(exist_ok=True)
    (V6 / 'para' / f'r{r}.json').write_text(json.dumps(res, indent=0))
    print(f'V6_PARA r{r}: {len(res)} / {len(goals)} goals', flush=True)

def _cf_setup(r: int):
    import vc_opd_cf as CF
    CF.V = V6 / f'cf_r{r}'
    (CF.V / 'scores').mkdir(parents=True, exist_ok=True)
    CF.jobs = lambda: [j for j in json.loads((V6 / 'scores' / f'r{r}.json').read_text()) if j['dom'] in GAMES]
    return CF

def cf_map(r: int) -> dict:
    p = V6 / f'cf_r{r}' / 'scores' / 'r1cf.json'
    return {(x['ep'], str(x['i'])): x['tlp_cf'] for x in json.loads(p.read_text())} if p.exists() else {}

def _raw_trust(r: int) -> dict:
    rec = json.loads((V6 / 'trust' / f'r{r}.json').read_text())
    return {tuple(k.split(':')): v['raw'] for k, v in rec.items()}

def trust(r: int, n_boot: int = 500, q: float = 0.10):
    import vc_opd
    sc = json.loads((V6 / 'scores' / f'r{r}.json').read_text())
    cf = cf_map(r)
    reg = collections.defaultdict(list)
    succ, a0s = {}, {}
    for e in sc:
        a0 = int(e.get('a0') or 0)
        a0s[(e['ep'], str(e['i']))] = a0
        succ[e['ep']] = bool(e['succ']) and e['succ'] != 'False'
        th = e['tlp_p'][:a0]
        ac = cf.get((e['ep'], str(e['i']))) if e['dom'] in GAMES else e['tlp_p'][a0:]
        for g, t in (('th', th), ('ac', ac)):
            if t:
                reg[(e['dom'], g, e['ep'])].append(sum(t) / len(t))
    raw, point = {}, {}
    for d in DOMS:
        for g in ('th', 'ac'):
            eps = [(sum(v) / len(v), succ[k[2]]) for k, v in reg.items() if k[0] == d and k[1] == g]
            pos = [m for m, s in eps if s]
            neg = [m for m, s in eps if not s]
            if len(pos) < 3 or len(neg) < 3:
                raw[(d, g)] = point[(d, g)] = 0.0
                continue
            point[(d, g)] = vc_opd._auc(pos, neg)
            rng = random.Random(f'v6-boot-{r}-{d}-{g}')
            bs = sorted(vc_opd._auc([rng.choice(pos) for _ in pos], [rng.choice(neg) for _ in neg])
                        for _ in range(n_boot))
            raw[(d, g)] = max(0.0, 2 * bs[int(q * n_boot)] - 1)
    top = max(raw.values()) or 1.0
    lam = {k: v / top for k, v in raw.items()}
    rec = {f'{d}:{g}': {'auc': round(point[(d, g)], 3), 'raw': round(raw[(d, g)], 3), 'w': round(lam[(d, g)], 3)}
           for d, g in raw}
    (V6 / 'trust').mkdir(exist_ok=True)
    (V6 / 'trust' / f'r{r}.json').write_text(json.dumps(rec, indent=1))
    print('V6_TRUST r%d ' % r + ' '.join(f'{k[:5]}{k[-3:]} auc {v["auc"]:.2f} raw {v["raw"]:.2f} w {v["w"]:.2f};'
                                         for k, v in rec.items()), flush=True)
    return lam, succ, a0s, cf

def _aug_copy(s: dict, tag: str, idx: int, r: int, edit_msgs=None, edit_img=None):
    from rsigui.baselines.policy_loop import load_records
    rec = load_records(Path(s['ep']))[s['i']]
    msgs = json.loads(json.dumps(rec['messages']))
    if s.get('system') is not None:
        msgs[0] = {'role': 'system', 'content': s['system']}
    if edit_msgs is not None and not edit_msgs(msgs):
        return None
    d = V6 / 'aug' / f'r{r}' / f'{tag}_{Path(s["ep"]).parent.name}_{Path(s["ep"]).name}_{s["i"]}_{idx}'
    d.mkdir(parents=True, exist_ok=True)
    src = Path(s['ep']) / rec['image']
    img = d / Path(rec['image']).name
    if edit_img is not None:
        edit_img(src, img)
    elif not img.exists() and not img.is_symlink():
        os.symlink(src, img)
    (d / 'steps.jsonl').write_text(json.dumps({'i': 0, 'messages': msgs, 'image': img.name, 'raw': rec['raw'],
                                               'finish': 'stop'}, ensure_ascii=False) + '\n')
    return {'ep': str(d), 'i': 0, 'w': 1.0, 'mb': 0, 'label': 1}

def imgaug(sft: list, r: int, frac: float = 0.3) -> list:
    from PIL import Image, ImageEnhance
    rng = random.Random(f'v6-img-{r}')
    gui = [s for s in sft if any(f'/{g}/' in s['ep'] for g in GUI) and s.get('raw') is None]
    out = []
    for k, s in enumerate(rng.sample(gui, int(frac * len(gui)))):
        b, c, col = rng.uniform(.8, 1.2), rng.uniform(.8, 1.2), rng.uniform(.7, 1.3)

        def ed(src, dst, b=b, c=c, col=col):
            im = Image.open(src).convert('RGB')
            im = ImageEnhance.Color(ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(b)).enhance(c)).enhance(col)
            im.save(dst)
        try:
            x = _aug_copy(s, 'img', k, r, edit_img=ed)
        except Exception as e:
            print('imgaug skip', str(e)[:100], flush=True)
            x = None
        if x:
            out.append(x)
    print(f'imgaug r{r}: {len(out)} / {len(gui)} GUI SFT steps', flush=True)
    return out

def paraaug(sft: list, r: int, frac: float = 0.3) -> list:
    pm = {}
    for q in range(1, r + 1):
        p = V6 / 'para' / f'r{q}.json'
        if p.exists():
            pm.update(json.loads(p.read_text()))
    if not pm:
        return []
    rng = random.Random(f'v6-para-{r}')
    goal_of = {}
    gui = [s for s in sft if any(f'/{g}/' in s['ep'] for g in GUI) and s.get('raw') is None]
    out = []
    for k, s in enumerate(rng.sample(gui, int(frac * len(gui)))):
        if s['ep'] not in goal_of:
            goal_of[s['ep']] = json.loads((Path(s['ep']) / 'traj.json').read_text()).get('goal')
        g = goal_of[s['ep']]
        if not g or g not in pm:
            continue

        def ed(msgs, g=g, n=pm[g]):
            hit = False
            for m in msgs:
                if isinstance(m['content'], str):
                    if g in m['content']:
                        m['content'] = m['content'].replace(g, n)
                        hit = True
                else:
                    for part in m['content']:
                        if part.get('type') == 'text' and g in part['text']:
                            part['text'] = part['text'].replace(g, n)
                            hit = True
            return hit
        try:
            x = _aug_copy(s, 'para', k, r, edit_msgs=ed)
        except Exception as e:
            print('paraaug skip', str(e)[:100], flush=True)
            x = None
        if x:
            out.append(x)
    print(f'paraaug r{r}: {len(out)} samples', flush=True)
    return out

def build(r: int) -> None:
    lib = V6 / os.environ.get('V6_TRAINLIB', f'lib{r}f')
    rng = random.Random(f'v6-build-{r}')
    sft_new = VT.sft_samples(lib, f'v6r{r}n', [f'vs{r}'] if NOTEA else [f'vs{r}', f'vt{r}'])
    old_arms = [f'{a}{q}' for q in range(1, r) for a in (('vs',) if NOTEA else ('vs', 'vt'))]
    sft_old = VT.sft_samples(lib, f'v6r{r}o', old_arms) if old_arms else []
    rng.shuffle(sft_old)
    sft_old = sft_old[:len(sft_new)]
    lam, succ, a0s, cf = trust(r) if not NOTEA else ({}, {}, {}, {})
    rt = {} if NOTEA else _raw_trust(r)
    gtop = max([lam_raw for (d, g), lam_raw in rt.items() if d in GAMES] + [0.0]) or 1.0
    lam = {**{(d, g): 1.0 for d in GUI for g in ('th', 'ac')},
           **{(d, g): v / gtop for (d, g), v in rt.items() if d in GAMES}}
    for g in ('th', 'ac'):
        lam[('crafter', g)] = 0.0
    for d in GAMES:
        lam[(d, 'ac')] = 0.0
    print('V6_LAMBDA r%d ' % r + ' '.join(f'{d[:5]}:{g} {v:.2f}' for (d, g), v in sorted(lam.items())), flush=True)
    opd, drop = [], collections.Counter()
    for x in ([] if NOTEA else json.loads((V6 / 'scores' / f'r{r}.json').read_text())):
        d = x['dom']
        a0 = x.get('a0')
        th, ac = lam.get((d, 'th'), 0.0), lam.get((d, 'ac'), 0.0)
        tlp = x['tlp_p']
        if a0 is None:
            drop['no_a0'] += 1
            continue
        if d in GAMES:
            c = cf.get((x['ep'], str(x['i'])))
            if c is not None and len(c) == len(tlp) - a0:
                tlp = tlp[:a0] + c
            else:
                ac = 0.0
        if th <= 0 and ac <= 0:
            drop[f'lam0_{d[:5]}'] += 1
            continue
        opd.append({'ep': x['ep'], 'i': x['i'], 'w': 1.0, 'mb': 0, 'label': 1, 'ids': x['ids'], 'tlp': tlp,
                    'a0': a0, 'tw0': max(th, 1e-6), 'aw': max(ac, 1e-6), 'pos_only': bool(succ.get(x['ep']))})
    cneg, cpos, oneg, opos = [], [], [], []
    for q in range(1, r + 1):
        p = V6 / 'claims' / f'r{q}.json'
        if p.exists():
            c = json.loads(p.read_text())
            (cneg if q == r else oneg).extend(c['neg'])
            (cpos if q == r else opos).extend(c['pos'])
    rng.shuffle(oneg)
    rng.shuffle(opos)
    oneg, opos = oneg[:max(len(cneg), 1)], opos[:max(len(cpos), 1)]
    if NOTEA:
        cpos, opos = [], []
    sft = sft_new + sft_old
    fa = B.fmtaug(sft, r)
    ia = imgaug(sft_new, r)
    pa = [] if NOTEA else paraaug(sft_new, r)
    samples = sft + opd + cneg + cpos + oneg + opos + fa + ia + pa
    init_ad = str(COLD) if r == 1 else str(V6 / 'adapters' / f's{r - 1}' / 'policy')
    lr = 5e-5 if r == 1 else 2.5e-5
    (V6 / 'train').mkdir(exist_ok=True)
    abl = os.environ.get('V6_ABL', '')
    if abl:
        parts = {'sft': sft_new, 'replay': sft_old, 'opd': opd, 'l2': cneg + cpos + oneg + opos, 'aug': fa + ia + pa}
        drop_parts = {'noL2': ['l2'], 'noOPD': ['opd'], 'noReplay': ['replay'], 'noAug': ['aug']}[abl]
        samples = [s for k, v in parts.items() if k not in drop_parts for s in v]
        v, seed = next(x for x in SEEDS if x[0] == os.environ.get('V6_ABL_SEED', 'a'))
        sfx = '' if v == 'a' else f'_{v}'
        req = {'mode': 'opd', 'samples': samples, 'out': str(V6 / 'adapters' / f'abl{r}_{abl}{sfx}'), 'adapter_init': init_ad,
               'lr': lr, 'epochs': 1, 'mini_batch': 16, 'seed': seed + 10 * r, 'lora_rank': 16, 'lora_alpha': 32,
               'adv_clip': 10, 'model_path': M4B}
        (V6 / 'train' / f'abl{r}_{abl}{sfx}.json').write_text(json.dumps(req))
        print(f'V6_ABL_REQ r{r} {abl}{sfx} seed {seed + 10 * r}: dropped {drop_parts} | total {len(samples)}', flush=True)
        return
    for v, seed in SEEDS:
        req = {'mode': 'opd', 'samples': samples, 'out': str(V6 / 'adapters' / f's{r}{v}'), 'adapter_init': init_ad,
               'lr': lr, 'epochs': 1, 'mini_batch': 16, 'seed': seed + 10 * r, 'lora_rank': 16, 'lora_alpha': 32,
               'adv_clip': 10, 'model_path': M4B}
        (V6 / 'train' / f's{r}{v}.json').write_text(json.dumps(req))
    print(f'V6_REQ r{r}: init {"cold" if r == 1 else f"s{r - 1}"} lr {lr} | SFT new {len(sft_new)} replay {len(sft_old)}'
          f' | OPD {len(opd)} (dropped {dict(drop)}) | claims -{len(cneg)}/+{len(cpos)} replay -{len(oneg)}/+{len(opos)}'
          f' | fmt {len(fa)} img {len(ia)} para {len(pa)} | total {len(samples)}', flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['init', 'ledger', 'tasks', 'student', 'teacher', 'score', 'merge', 'cfscore',
                                    'cfmerge', 'claims', 'para', 'postlib', 'trust', 'build'])
    ap.add_argument('--r', type=int, default=1)
    ap.add_argument('--url', default='http://localhost:8020/v1')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=7)
    ap.add_argument('--max-tokens', type=int, default=20000)
    ap.add_argument('--think-baba', type=int, default=4096)
    ap.add_argument('--lib', default='')
    a = ap.parse_args()
    if a.cmd == 'init':
        init()
    elif a.cmd == 'ledger':
        ledger()
    elif a.cmd == 'tasks':
        tasks(a.r)
    elif a.cmd == 'student':
        student(a.r, a.url)
    elif a.cmd == 'teacher':
        teacher(a.r, a.url, a.think_baba)
    elif a.cmd == 'score':
        VT.verified = lambda r: {}
        VT.score(a.r, a.shard, a.nshard, a.max_tokens)
    elif a.cmd == 'merge':
        VT.merge(a.r, a.nshard)
    elif a.cmd == 'cfscore':
        _cf_setup(a.r).score(a.shard, a.nshard)
    elif a.cmd == 'cfmerge':
        _cf_setup(a.r).merge(a.nshard)
        print(f'V6_CF_MERGED {a.r}', flush=True)
    elif a.cmd == 'claims':
        B.claims(a.r, a.url)
    elif a.cmd == 'para':
        para(a.r, a.url)
    elif a.cmd == 'postlib':
        post_lib(Path(a.lib))
    elif a.cmd == 'trust':
        trust(a.r)
    else:
        build(a.r)

if __name__ == '__main__':
    main()
