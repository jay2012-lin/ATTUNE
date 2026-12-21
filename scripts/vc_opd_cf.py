from __future__ import annotations
import os

import argparse
import base64
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
V = ROOT / 'runs/veritas'
T27 = os.path.join(os.environ.get('MODEL_DIR', 'models'), 'Qwen3.8-27B')
END = '<|im_end|>'
GAMES = ('crafter', 'babaisai')

def jobs():
    return json.loads((V / 'scores/r1.json').read_text())

def score(shard: int, nshard: int, max_tokens: int = 24000) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from rsigui.baselines.policy_loop import _load_sample
    js = jobs()[shard::nshard]
    proc = AutoProcessor.from_pretrained(T27)
    model = AutoModelForImageTextToText.from_pretrained(T27, dtype=torch.bfloat16, device_map='cuda:0').eval()
    cache, out, st_, t0 = {}, [], {'ok': 0, 'mis': 0, 'skip': 0}, time.time()
    for k, j in enumerate(js):
        a0 = j.get('a0')
        if a0 is None:
            st_['skip'] += 1
            continue
        st = _load_sample({'ep': j['ep'], 'i': j['i']}, cache)
        i_tc = st.raw.find('<tool_call>')
        pre = proc.apply_chat_template(st.messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        n_p = proc(text=[pre], images=[st.image], return_tensors='pt')['input_ids'].shape[1]
        enc = proc(text=[pre + st.raw[i_tc:] + END], images=[st.image], return_tensors='pt')
        L = enc['input_ids'].shape[1]
        if L > max_tokens:
            st_['skip'] += 1
            continue
        enc = {x: v.to('cuda:0') for x, v in enc.items()}
        with torch.no_grad():
            lg = model(**enc, use_cache=False, logits_to_keep=L - n_p + 1).logits[0].float()[:-1]
        ids = enc['input_ids'][0, n_p:]
        lp = torch.log_softmax(lg[: ids.numel()], -1).gather(1, ids[:, None]).squeeze(1)
        if ids.tolist() != j['ids'][a0:]:
            st_['mis'] += 1
            continue
        st_['ok'] += 1
        out.append({'ep': j['ep'], 'i': j['i'], 'tlp_cf': [round(float(x), 4) for x in lp]})
        if k % 100 == 0:
            print(f'cf shard {shard}: {k}/{len(js)} {time.time() - t0:.0f}s {st_}', flush=True)
    (V / 'scores').mkdir(exist_ok=True)
    (V / 'scores' / f'r1cf.part{shard}.json').write_text(json.dumps(out))
    print(f'CF_SHARD_DONE {shard} {st_}', flush=True)

def merge(nshard: int) -> None:
    allr = []
    for k in range(nshard):
        allr += json.loads((V / 'scores' / f'r1cf.part{k}.json').read_text())
    (V / 'scores/r1cf.json').write_text(json.dumps(allr))
    import vc_opd
    cf = {(x['ep'], str(x['i'])): x['tlp_cf'] for x in allr}
    ep, succ = {}, {}
    for j in jobs():
        t = cf.get((j['ep'], str(j['i'])))
        if t:
            ep.setdefault((j['dom'], j['ep']), []).append(sum(t) / len(t))
            succ[j['ep']] = bool(j['succ'])
    for d in sorted({k[0] for k in ep}):
        ks = [k for k in ep if k[0] == d]
        m = {k: sum(ep[k]) / len(ep[k]) for k in ks}
        print(f'CF {d:13s} n_ep {len(ks)} counterfactual action AUC '
              f'{vc_opd._auc([m[k] for k in ks if succ[k[1]]], [m[k] for k in ks if not succ[k[1]]]):.3f} '
              f'mean lp {sum(m.values()) / len(m):.3f}', flush=True)
    print('CF_MERGED', len(allr), flush=True)

def _msgs_for_vllm(ep: Path, rec: dict) -> list:
    out = []
    for m in rec['messages']:
        c = m['content']
        if isinstance(c, list):
            parts = []
            for x in c:
                if x.get('type') == 'image':
                    b = base64.b64encode((ep / rec['image']).read_bytes()).decode()
                    parts.append({'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{b}'}})
                else:
                    parts.append({'type': 'text', 'text': x.get('text', '')})
            c = parts
        out.append({'role': m['role'], 'content': c})
    return out

def relabel(url: str) -> None:
    import requests

    from rsigui.baselines.policy_loop import load_records
    todo = [j for j in jobs() if j['dom'] in GAMES]
    p = V / 'relabel_r1.json'
    done = {(x['ep'], str(x['i'])): x for x in json.loads(p.read_text())} if p.exists() else {}
    recs: dict = {}

    def one(j):
        key = (j['ep'], str(j['i']))
        if key in done:
            return done[key]
        if j['ep'] not in recs:
            recs[j['ep']] = load_records(Path(j['ep']))
        rec = recs[j['ep']][int(j['i'])]
        think = j['dom'] == 'babaisai'
        for _ in range(3):
            try:
                r = requests.post(f'{url}/chat/completions', timeout=1800, json={
                    'model': 'qwen3.8-27b-author', 'messages': _msgs_for_vllm(Path(j['ep']), rec),
                    'max_tokens': 6000 if think else 1024, 'temperature': 0.3, 'top_p': 0.95,
                    'chat_template_kwargs': {'enable_thinking': think}})
                r.raise_for_status()
                txt = (r.json()['choices'][0]['message'].get('content') or '').strip()
                if '<tool_call>' in txt and txt.rstrip().endswith('</tool_call>'):
                    return {'ep': j['ep'], 'i': j['i'], 'dom': j['dom'], 'raw': txt}
            except Exception as e:
                print('relabel error', str(e)[:150], flush=True)
        return None

    with ThreadPoolExecutor(48) as pool:
        res = [x for x in pool.map(one, todo) if x]
    p.write_text(json.dumps(res))
    by: dict = {}
    for x in res:
        by[x['dom']] = by.get(x['dom'], 0) + 1
    print('RELABEL_DONE', len(res), '/', len(todo), by, flush=True)

def build() -> None:
    import vc_opd
    a = json.loads((V / 'train/s1p.json').read_text())
    lr, succ, a0s = vc_opd.region_trust([1], normalize=False)
    cf = {(x['ep'], str(x['i'])): x['tlp_cf'] for x in json.loads((V / 'scores/r1cf.json').read_text())}
    ep, sc = {}, {}
    for j in jobs():
        t = cf.get((j['ep'], str(j['i'])))
        if t:
            ep.setdefault((j['dom'], j['ep']), []).append(sum(t) / len(t))
            sc[j['ep']] = bool(j['succ'])
    lam_cf = {}
    for d in sorted({k[0] for k in ep}):
        ks = [k for k in ep if k[0] == d]
        m = {k: sum(ep[k]) / len(ep[k]) for k in ks}
        lam_cf[d] = max(0.0, 2 * vc_opd._auc([m[k] for k in ks if sc[k[1]]], [m[k] for k in ks if not sc[k[1]]]) - 1)
    raw = {**{(d, 'th'): v for (d, g), v in lr.items() if g == 'th'}, **{(d, 'ac'): v for d, v in lam_cf.items()}}
    top = max(raw.values()) or 1.0
    lam = {k: v / top for k, v in raw.items()}
    print('dRC lambda', {f'{d[:5]}:{g}': round(v, 2) for (d, g), v in lam.items()}, flush=True)
    drc = []
    for s in a['samples']:
        if 'tlp' in s:
            d = s['ep'].split('/eps/')[1].split('/')[1]
            key = (s['ep'], str(s['i']))
            a0 = a0s.get(key)
            th, ac = lam.get((d, 'th'), 0.0), lam.get((d, 'ac'), 0.0)
            if a0 is None or key not in cf or len(cf[key]) != len(s['tlp']) - a0 or (th <= 0 and ac <= 0):
                continue
            s = dict(s, tlp=s['tlp'][:a0] + cf[key], a0=a0, tw0=th, aw=ac, pos_only=bool(succ.get(s['ep'])))
        drc.append(s)
    rl = json.loads((V / 'relabel_r1.json').read_text())
    dg = [s for s in a['samples'] if not ('tlp' in s and any(f'/{g}/' in s['ep'] for g in GAMES))]
    dg += [{'ep': x['ep'], 'i': x['i'], 'w': 1.0, 'mb': 0, 'label': 1, 'raw': x['raw']} for x in rl]
    for k, smp, seed in (('dRC', drc, 1507), ('dG', dg, 1508)):
        req = dict(a, samples=smp, seed=seed, out=str(V / 'adapters' / k))
        (V / 'train' / f'{k}.json').write_text(json.dumps(req))
        print(k, len(smp), 'OPD', sum('tlp' in s for s in smp), 'relabel', sum('raw' in s for s in smp), flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['score', 'merge', 'relabel', 'build'])
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=7)
    ap.add_argument('--url', default='http://localhost:8040/v1')
    a = ap.parse_args()
    {'score': lambda: score(a.shard, a.nshard), 'merge': lambda: merge(a.nshard), 'relabel': lambda: relabel(a.url),
     'build': build}[a.cmd]()
